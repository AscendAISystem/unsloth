# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""bitsandbytes.utils subset for Unsloth's bitsandbytes stand-in."""

import json

import torch


def pack_dict_to_tensor(source_dict):
    """JSON of the non-tensor quant state fields as a uint8 tensor (bitsandbytes' state_dict format)."""
    return torch.tensor(list(json.dumps(source_dict).encode("utf-8")), dtype = torch.uint8)


def unpack_tensor_to_dict(tensor_data):
    return json.loads(bytes(tensor_data.cpu().numpy()).decode("utf-8"))


def sync_gpu(t: torch.Tensor):
    if t.device.type == "cuda":
        torch.cuda.synchronize()
    elif t.device.type == "xpu":
        torch.xpu.synchronize()
    elif t.device.type == "npu":
        # Ascend NPU (W18, R-44): the stand-in exposes the same synchronization surface as bitsandbytes.
        torch.npu.synchronize()


def __getattr__(name):
    """NF4 / FP4 quant-dequant replacement surface (W18, R-44). bitsandbytes keeps these in
    `bitsandbytes.functional`; re-exported lazily here (PEP 562) so the stand-in's `utils` module is
    a complete drop-in for callers that read them off `bitsandbytes.utils`, including the Ascend
    NPU path. Lazy, because `functional` imports `pack_dict_to_tensor` / `unpack_tensor_to_dict`
    from this module: a module-level re-export would be a circular import."""
    if name in ("dequantize_nf4", "quantize_nf4"):
        from .functional import dequantize_nf4, quantize_nf4
        globals()["dequantize_nf4"] = dequantize_nf4
        globals()["quantize_nf4"] = quantize_nf4
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
