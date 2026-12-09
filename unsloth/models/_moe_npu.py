# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Ascend NPU: make the MoE backend default to ``grouped_mm``.

``unsloth_zoo.temporary_patches.moe_utils._grouped_mm_probe_device()`` only recognises
cuda / xpu, so on an Ascend NPU host it returns ``None`` and ``select_moe_backend()``
falls back to ``native_torch`` even though ``torch._grouped_mm`` is fully available on
the NPU (probed on 910B3 / torch_npu 2.10.0.post7, fp16 and bf16). This module installs
an NPU-aware probe that *delegates* to the zoo's original cuda -> xpu -> None logic when
the NPU is unavailable (the original branches are never deleted, G5), resets the latched
"unsupported / native_torch" caches, and also covers the byte-identical compiled cache
copy ``unsloth_cached_moe_utils`` that ``get_forward_moe_backend()`` prefers over this
module. Every access is defensive: on a CUDA / CPU box, or when a zoo symbol is missing,
``patch_moe_backend_npu()`` is a silent no-op so ``import unsloth`` and model loading
never break.

Part 2 — CUDA-only capability probes (same root cause): ``moe_routed._bf16_supported``
(and the same ``torch.cuda.get_device_capability`` family ``sub_sm80_devices`` /
``routed_16bit_supported``) and ``moe_fused_swiglu._bf16_capable`` hard-call
``torch.cuda.get_device_capability``, which returns ``None`` on the NPU and raises a
``TypeError`` (probed on 910B3 / torch_npu 2.10.0.post7). On the NPU the correct semantics
are ``_bf16_supported -> False`` (the routed bf16 Triton kernels are CUDA-only, so the bf16
plan short-circuits and grouped_mm / native runs), ``_bf16_capable -> True`` (NPU supports
bf16 fused swiglu), ``sub_sm80_devices -> frozenset()`` and ``routed_16bit_supported ->
True`` (no NPU device is below sm80); every replacement *delegates* to the zoo original
off-NPU so CUDA / CPU behaviour is unchanged (G5). Installed together with the grouped_mm
probe by ``patch_moe_backend_npu()`` (which now also calls ``patch_moe_routed_npu()`` and
``patch_moe_fused_swiglu_npu()``); the loader hooks re-apply them after every model load.
"""

import functools
import sys

import torch

# Sentinels: set once the matching patch has run on an NPU host. Patches are re-applied
# on later calls (cheap, harmless, and needed to re-clear caches after a model load
# latched them), while every wrapper keeps its own sentinel attribute, so nothing is ever
# double-wrapped.
_MOE_NPU_PATCHED = False
_MOE_ROUTED_NPU_PATCHED = False
_MOE_FUSED_SWIGLU_NPU_PATCHED = False


def _npu_available():
    """True only when the Ascend NPU runtime is present and usable.

    Defensive style: never touch ``torch.npu`` on hosts where it does not exist (plain
    torch without torch_npu), so this never raises on a CUDA / CPU box.
    """
    try:
        if getattr(torch, "npu", None) is None:
            return False
        return bool(torch.npu.is_available())
    except Exception:
        return False


def _make_grouped_mm_probe_device_npu(original_probe):
    """Build the NPU-aware ``_grouped_mm_probe_device`` replacement for one module.

    ``original_probe`` is the module's own zoo function (with its cuda -> xpu -> None
    branches); on the NPU it returns the typed npu device, otherwise it falls through to
    the original, so CUDA / XPU / CPU hosts behave exactly as before (G5: the original
    branches are kept by delegation, never deleted). A sentinel attribute makes re-patching
    idempotent: repeated calls never nest wrappers.
    """
    def probe():
        try:
            if getattr(torch, "npu", None) is not None and torch.npu.is_available():
                return torch.device("npu", torch.npu.current_device())
        except Exception:
            pass
        # Original unsloth_zoo logic preserved for non-NPU hosts.
        return original_probe()

    probe._unsloth_moe_npu_probe = True
    return probe


def _patch_moe_utils_module(module):
    """Apply the NPU-aware probe + cache reset to one moe_utils module instance.

    ``module`` is either the zoo ``unsloth_zoo.temporary_patches.moe_utils`` module or its
    byte-identical compiled cache copy ``unsloth_cached_moe_utils``; each carries its own
    module globals (``_TORCH_GROUPED_MM_SUPPORTED`` / ``_SELECTED_MOE_BACKEND``), so both
    need the same treatment. Returns True when the probe was (re)installed.
    """
    if module is None:
        return False
    if not hasattr(module, "_grouped_mm_probe_device"):
        return False
    try:
        current = module._grouped_mm_probe_device
        if not getattr(current, "_unsloth_moe_npu_probe", False):
            # Keep a named reference to the original so it is never garbage collected and
            # remains inspectable; the replacement delegates back to it off-NPU.
            module._unsloth_original_grouped_mm_probe_device = current
            module._grouped_mm_probe_device = _make_grouped_mm_probe_device_npu(current)
        # The latched "not supported / native_torch" answers were computed without the
        # NPU probe; clear them so the next selection re-probes and picks grouped_mm.
        module._TORCH_GROUPED_MM_SUPPORTED = None
        if hasattr(module, "_TRANSPOSED_VIEW_GROUPED_MM_SAFE"):
            module._TRANSPOSED_VIEW_GROUPED_MM_SAFE = None
        if hasattr(module, "_GROUPED_MM_HOME"):
            module._GROUPED_MM_HOME = None
        for table_attr in ("_TORCH_GROUPED_MM_SUPPORTED_BY_KIND", "_TRANSPOSED_VIEW_SAFE_BY_KIND"):
            table = getattr(module, table_attr, None)
            if table is not None:
                try:
                    table.clear()
                except Exception:
                    pass
        clear = getattr(module, "_clear_selected_moe_backend", None)
        if callable(clear):
            clear()
        return True
    except Exception:
        return False


def _wrap_cached_moe_utils_loader(zoo):
    """Patch the compiled cache copy whenever zoo loads (or reuses) it.

    ``get_forward_moe_backend()`` prefers the cache copy and selects a backend eagerly
    right after loading it, so the wrapper applies the NPU patch *before* that eager
    selection runs. Idempotent: the wrapper carries a sentinel attribute, so repeated
    installs are no-ops (and never nest).
    """
    loader = getattr(zoo, "_load_cached_moe_utils_module", None)
    if loader is None:
        return False
    if getattr(loader, "_unsloth_moe_npu", False):
        return True

    @functools.wraps(loader)
    def wrapped(*args, **kwargs):
        module = loader(*args, **kwargs)
        try:
            _patch_moe_utils_module(module)
        except Exception:
            pass  # the zoo module itself is still patched; never break the load
        return module

    wrapped._unsloth_moe_npu = True
    try:
        zoo._load_cached_moe_utils_module = wrapped
    except Exception:
        return False
    return True


def _make_bf16_supported_npu(original):
    """Build the NPU-aware ``moe_routed._bf16_supported`` replacement.

    On the NPU the routed bf16 Triton kernels are CUDA-only, so ``_bf16_supported`` must
    return False (``_bf16_plan`` then short-circuits and the call falls back to grouped_mm /
    native). Off-NPU it delegates to the zoo original (cuda capability logic kept, G5). A
    sentinel attribute makes re-patching idempotent (never nests wrappers)."""
    def bf16_supported(device):
        if _npu_available():
            return False
        return original(device)
    bf16_supported._unsloth_moe_npu_bf16_supported = True
    return bf16_supported


def _make_sub_sm80_devices_npu(original):
    """Build the NPU-aware ``moe_routed.sub_sm80_devices`` replacement.

    No NPU device is below sm80, so the NPU has an empty sub-sm80 set. Off-NPU delegates
    to the zoo original (which enumerates the CUDA devices below sm80, kept for G5)."""
    def sub_sm80_devices():
        if _npu_available():
            return frozenset()
        return original()
    sub_sm80_devices._unsloth_moe_npu_sub_sm80 = True
    return sub_sm80_devices


def _make_routed_16bit_supported_npu(original):
    """Build the NPU-aware ``moe_routed.routed_16bit_supported`` replacement.

    Equivalent to "not a sub-sm80 device": always True on the NPU. Off-NPU delegates to
    the zoo original (conserved for G5)."""
    def routed_16bit_supported(device):
        if _npu_available():
            return True
        return original(device)
    routed_16bit_supported._unsloth_moe_npu_routed_16bit = True
    return routed_16bit_supported


def _make_bf16_capable_npu(original):
    """Build the NPU-aware ``moe_fused_swiglu._bf16_capable`` replacement.

    The NPU supports bf16 fused swiglu, so return True. Off-NPU delegates to the zoo
    original (its ``_CACHE`` / ``torch.compiler.is_compiling()`` logic is untouched — the
    NPU branch never reaches it). A sentinel makes re-patching idempotent."""
    def bf16_capable(gate_up):
        if _npu_available():
            return True
        return original(gate_up)
    bf16_capable._unsloth_moe_npu_bf16_capable = True
    return bf16_capable


def _patch_one(module, attr, factory, sentinel):
    """Install one NPU-aware replacement for ``module.<attr>`` (idempotent).

    Keeps a named reference to the original as ``module._unsloth_original_<attr>`` so it is
    never garbage collected and stays inspectable; the replacement delegates to it off-NPU.
    Returns True when the attribute exists (whether newly patched or already patched)."""
    if module is None or not hasattr(module, attr):
        return False
    try:
        current = getattr(module, attr)
        if not getattr(current, sentinel, False):
            setattr(module, "_unsloth_original_" + attr, current)
            setattr(module, attr, factory(current))
        return True
    except Exception:
        return False


def patch_moe_routed_npu():
    """Neutralise the CUDA-only device-capability probes in ``moe_routed`` on the NPU.

    ``moe_routed._bf16_supported`` (and the same ``torch.cuda.get_device_capability`` family
    ``sub_sm80_devices`` / ``routed_16bit_supported``) hard-call the CUDA capability query,
    which returns ``None`` on the NPU and raises ``TypeError``. This installs NPU
    replacements that return the correct NPU semantics (False / frozenset() / True) and
    *delegate* to the zoo originals off-NPU (CUDA / CPU behaviour unchanged, G5). Idempotent
    and defensive: off NPU, or when the zoo module / symbols are missing, a silent no-op.

    Returns True when the zoo module was patched.
    """
    global _MOE_ROUTED_NPU_PATCHED
    if not _npu_available():
        return False
    try:
        from unsloth_zoo.temporary_patches import moe_routed as zoo
    except Exception:
        return False

    _patch_one(zoo, "_bf16_supported", _make_bf16_supported_npu, "_unsloth_moe_npu_bf16_supported")
    _patch_one(zoo, "sub_sm80_devices", _make_sub_sm80_devices_npu, "_unsloth_moe_npu_sub_sm80")
    _patch_one(zoo, "routed_16bit_supported", _make_routed_16bit_supported_npu, "_unsloth_moe_npu_routed_16bit")
    _MOE_ROUTED_NPU_PATCHED = True
    return True


def patch_moe_fused_swiglu_npu():
    """Neutralise the CUDA-only bf16 capability probe in ``moe_fused_swiglu`` on the NPU.

    ``moe_fused_swiglu._bf16_capable`` hard-calls ``torch.cuda.get_device_capability(index)[0]``,
    which is ``None`` on the NPU and raises ``TypeError``. This installs an NPU replacement
    that returns True (NPU supports bf16 fused swiglu) and delegates to the zoo original
    off-NPU (its ``_CACHE`` / compiling logic untouched, CUDA / CPU unchanged, G5).
    Idempotent and defensive: off NPU, or when the symbol is missing, a silent no-op.

    Returns True when the zoo module was patched.
    """
    global _MOE_FUSED_SWIGLU_NPU_PATCHED
    if not _npu_available():
        return False
    try:
        from unsloth_zoo.temporary_patches import moe_fused_swiglu as zoo
    except Exception:
        return False

    _patch_one(zoo, "_bf16_capable", _make_bf16_capable_npu, "_unsloth_moe_npu_bf16_capable")
    _MOE_FUSED_SWIGLU_NPU_PATCHED = True
    return True


def patch_moe_backend_npu():
    """Make ``select_moe_backend()`` default to ``grouped_mm`` and install the MoE CUDA-only guards on Ascend NPU hosts.

    Idempotent and defensive. Off NPU, or when the zoo module / symbols are unavailable,
    this is a silent no-op so ``import unsloth`` and model loading never break. On NPU it:

      1. patches the zoo ``moe_utils`` module's device probe (delegating to the original
         cuda/xpu logic off-NPU),
      2. resets the latched "unsupported / native_torch" caches and clears the selected
         backend so the next ``select_moe_backend()`` re-probes and picks grouped_mm,
      3. patches any already-loaded compiled cache copy (``unsloth_cached_moe_utils``,
         which is loaded eagerly during ``import unsloth``),
      4. wraps ``_load_cached_moe_utils_module`` so every future cache load is patched
         before its eager backend selection,
      5. installs the routed / fused-swiglu CUDA-only capability guards
         (``patch_moe_routed_npu()`` + ``patch_moe_fused_swiglu_npu()``), same root cause.

    Returns True when the zoo module was patched.
    """
    global _MOE_NPU_PATCHED
    if not _npu_available():
        return False
    try:
        from unsloth_zoo.temporary_patches import moe_utils as zoo
    except Exception:
        return False

    patched = _patch_moe_utils_module(zoo)

    # Patch compiled cache copies that are already loaded (import-time eager loads included).
    try:
        cached = getattr(zoo, "_CACHED_MOE_UTILS_MODULE", None)
        if cached is not None:
            _patch_moe_utils_module(cached)
    except Exception:
        pass
    try:
        cached = sys.modules.get("unsloth_cached_moe_utils", None)
        if cached is not None:
            _patch_moe_utils_module(cached)
    except Exception:
        pass

    _wrap_cached_moe_utils_loader(zoo)
    # Same-root-cause CUDA-only capability probes in the routed / fused-swiglu zoo modules;
    # each is idempotent and a silent no-op when its symbol is missing.
    try:
        patch_moe_routed_npu()
    except Exception:
        pass
    try:
        patch_moe_fused_swiglu_npu()
    except Exception:
        pass
    _MOE_NPU_PATCHED = True
    return patched
