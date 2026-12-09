# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Ascend NPU acceleration for the GDN chunk forward (Qwen3.5 GatedDeltaNet).

torch_npu's ``npu_chunk_gated_delta_rule`` is a *pure forward* varlen-packed 3D kernel:
its backward returns no input gradients, so it can only serve inference / prefill paths
where gradients are not required. This module converts the model's 4D ``(B, T, H, D)``
layout into the op's 3D packed layout, applies the q/k L2 normalisation that
``use_qk_l2norm_in_kernel=True`` semantics require (the op does not do it internally),
passes a zero initial state, and guards the supported shape range. Any failure (op
missing, shape unsupported, training, exceptions) falls back to the existing fla /
transformers reference path — CUDA / ROCm / CPU paths are untouched.
"""

import torch


def _npu_op_available():
    """True only when the Ascend NPU runtime and npu_chunk_gated_delta_rule are present.

    Defensive style: never touch ``torch.npu`` / ``torch.ops.npu`` on hosts where they do
    not exist (plain torch without torch_npu), so this never raises on a CUDA / CPU box.
    """
    try:
        if getattr(torch, "npu", None) is None:
            return False
        if not torch.npu.is_available():
            return False
        ops_npu = getattr(torch.ops, "npu", None)
        if ops_npu is None:
            return False
        return hasattr(ops_npu, "npu_chunk_gated_delta_rule")
    except Exception:
        return False


def _npu_shape_ok(Nk, Nv, Dk, Dv):
    """The fused kernel's supported shape range (Qwen3.5-0.8B: 16/16/128/128 qualifies)."""
    try:
        return (
            Nk is not None
            and Nv is not None
            and Dk is not None
            and Dv is not None
            and 0 < Nk <= 64
            and 0 < Nv <= 64
            and Dk == 128
            and Dv == 128
            and Nv % Nk == 0
        )
    except TypeError:
        return False


def _l2norm(x, dim=-1, eps=1e-6):
    """Same normalisation as transformers' qwen3_5 ``l2norm`` (the op does not normalise)."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def gdn_chunk_forward_npu(q, k, v, g, beta, *, cu_seqlens=None, chunk_size=64):
    """Run the GDN chunk kernel through ``npu_chunk_gated_delta_rule`` on 4D inputs.

    Args are the transformers ``Qwen3_5GatedDeltaNet`` chunk inputs: q/k/v ``(B, T, H, D)``
    bf16, g ``(B, T, Nv)`` float32, beta ``(B, T, Nv)``. Returns ``(o, final_state)``
    matching ``torch_chunk_gated_delta_rule``'s ``(core_attn_out, last_recurrent_state)``.
    ``chunk_size`` is accepted for signature compatibility; the kernel handles any length.
    """
    B, T, Nk, Dk = q.shape
    Nv, Dv = v.shape[2], v.shape[3]
    # L2-normalise q / k first: npu_chunk_gated_delta_rule does not do it internally.
    qn = _l2norm(q, dim=-1, eps=1e-6)
    kn = _l2norm(k, dim=-1, eps=1e-6)
    # 4D -> 3D varlen-packed (T_total = B * T for a non-packed batch).
    q3 = qn.reshape(B * T, Nk, Dk)
    k3 = kn.reshape(B * T, Nk, Dk)
    v3 = v.reshape(B * T, Nv, Dv)
    b3 = beta.reshape(B * T, Nv)
    g3 = g.float().reshape(B * T, Nv)
    if cu_seqlens is None:
        actual_seq_lengths = torch.full((B,), T, dtype=torch.int32, device=q.device)
        n_seq = B
    else:
        actual_seq_lengths = torch.diff(cu_seqlens).to(dtype=torch.int32)
        n_seq = actual_seq_lengths.shape[0]
    initial_state = torch.zeros(n_seq, Nv, Dv, Dk, dtype=q.dtype, device=q.device)
    scale = Dk ** -0.5
    o3, final_state = torch.ops.npu.npu_chunk_gated_delta_rule(
        q3,
        k3,
        v3,
        beta=b3,
        g=g3,
        initial_state=initial_state,
        actual_seq_lengths=actual_seq_lengths,
        scale=scale,
    )
    o = o3.reshape(B, T, Nv, Dv)
    return o, final_state


def gdn_chunk_forward(q, k, v, g=None, beta=None, *, cu_seqlens=None, chunk_size=64, **kwargs):
    """Unified GDN chunk forward: NPU inference acceleration, reference fallback otherwise.

    The caller (routing) is responsible for only connecting the NPU path when gradients are
    not required; this selector re-checks the no-gradient precondition so a training input
    (``requires_grad=True``) never reaches the pure-forward kernel. Any NPU op exception
    falls through to the transformers torch reference (never silent).
    """
    use_npu = (
        q.device.type == "npu"
        and _npu_op_available()
        and not torch.is_grad_enabled()
        and not any(t.requires_grad for t in (q, k, v) if t is not None)
        and q.dim() == 4
        and k.dim() == 4
        and v.dim() == 4
        and g is not None
        and beta is not None
        and _npu_shape_ok(q.shape[2], v.shape[2], q.shape[3], v.shape[3])
        and kwargs.get("initial_state") is None
        and not kwargs.get("output_final_state", False)
        # The op always applies L2 normalisation externally; only engage for callers that
        # request that semantic (transformers always passes use_qk_l2norm_in_kernel=True).
        and kwargs.get("use_qk_l2norm_in_kernel") is not False
    )
    if use_npu:
        try:
            return gdn_chunk_forward_npu(
                q, k, v, g, beta, cu_seqlens=cu_seqlens, chunk_size=chunk_size
            )
        except Exception:
            # Fall through to the reference path on any npu op failure (never silent).
            pass
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    # chunk_size is an explicit keyword here; drop a caller-supplied one from kwargs so the
    # explicit parameter wins and the reference call does not get a duplicate keyword.
    kwargs.pop("chunk_size", None)
    return torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, chunk_size=chunk_size, **kwargs)
