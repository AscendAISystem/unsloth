# Unsloth on Ascend NPU (Huawei)

This guide covers running Unsloth on **Huawei Ascend NPUs** (validated on Ascend 910B3).
It is separate from AMD's Ryzen AI NPU support — see the README section "Ascend NPU
(Huawei 昇腾)" for the quick-start pointer, and the AMD guides for AMD/Intel GPUs.

> **How Unsloth runs on Ascend**: Unsloth uses the **CPU-only PyTorch build plus
> `torch_npu`** (never the CUDA torch build). The library is fully wired to the NPU via
> `transfer_to_npu` (see below), so after installation you use the normal
> `FastLanguageModel` API with `device = "npu"`.

---

## 1. Environment requirements

| Item | Requirement (route A, validated) |
|------|----------------------------------|
| OS | Linux `aarch64` (tested on kernel 3.11.15; any Linux ≥ 3.9,<3.15 works) |
| Hardware | Ascend 910B3 × N (64 GB HBM per card; 8 cards validated) |
| CANN toolkit | 9.2.0 at `/usr/local/Ascend` (driver + firmware installed; `npu-smi` reports the cards) |
| Python | 3.11.x (cp311 `aarch64` wheels are complete) |
| PyTorch | `2.10.0+cpu` (CPU build, **not** CUDA) |
| torch_npu | `2.10.0.post7` |
| Transformers | `5.14.1` |
| Triton / Triton-Ascend | `3.6.0` / `3.6.0.post2` |
| vLLM / vLLM-Ascend (optional) | `0.30.0` / `0.30.0` |

---

## 2. Route A installation (pip)

Install the CANN toolkit system-wide first, then the Python stack. Order matters:
**CPU torch → torch_npu → Unsloth → (optional) vLLM → triton-ascend**.

```bash
# 1) CPU-only torch, then the Ascend backend (PyPI has cp311 aarch64 wheels).
pip install torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install torch-npu==2.10.0.post7

# 2) Unsloth itself (editable install from the repository checkout).
pip install -e <path-to-unsloth-repo> --no-deps

# 3) Transformers / triton / triton-ascend (route A version matrix).
pip install transformers==5.14.1 triton==3.6.0
pip install triton-ascend==3.6.0.post2 \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi   # default index lacks this version

# 4) Optional: vLLM + vLLM-Ascend (RL rollouts / vLLM integration).
#    The vllm 0.30.0 PyPI wheel hard-pins torch==2.13.0 (which would overwrite torch_npu),
#    so it must be built from source:
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.30.0 \
  pip install -v --no-binary vllm "vllm==0.30.0" \
  --extra-index-url https://download.pytorch.org/whl/cpu/
pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu/ \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
  "vllm-ascend==0.30.0"
```

> **Note on `install.sh`**: the bundled `install.sh` installer is CUDA/ROCm-only. On an
> Ascend host it detects the NPU (`/dev/davinci*`) and prints a pointer to this guide
> instead of running. Use the pip commands above.

### Post-install self-check

Any failure below means the version matrix is misaligned — roll back to the previous
stable combination (see §7).

```bash
python -c "import torch, torch_npu; assert torch.__version__.startswith('2.10'); assert torch_npu.__version__=='2.10.0.post7'; assert torch.npu.is_available()"
python -c "import unsloth; from unsloth import FastLanguageModel; print('unsloth import ok')"
python -c "import vllm; from vllm.sampling_params import SamplingParams; sp=SamplingParams(temperature=0.7,top_p=0.9); assert sp.temperature==0.7"
python -c "import vllm_ascend; print('vllm-ascend ok')"
pip check
```

---

## 3. `transfer_to_npu` and the opt-out

The library applies a global `cuda → npu` overlay (`transfer_to_npu`) so that normal
PyTorch/Unsloth code (which references `torch.cuda.*` and `cuda` devices) transparently
maps to the NPU. The overlay is injected by `_gpu_init` on Ascend hosts and does not run
on dual CUDA+NPU machines (to avoid corrupting the CUDA path).

- `UNSLOTH_TRANSFER_TO_NPU=0` **disables** the global overlay (opt-out).
- After the overlay is injected, the real `torch.cuda.is_available()` value is restored,
  so CUDA-detection code still behaves correctly on dual-GPU hosts.

---

## 4. Behaviour differences vs CUDA (read before running)

1. **`load_in_4bit` defaults to `False` on NPU.** On CUDA the QLoRA default is `True`;
   on NPU it defaults to bf16 so that NF4 is not silently applied. Pass
   `load_in_4bit=True` explicitly to opt in to 4-bit (uses the unsloth NF4 kernel shim).
2. **NF4 4-bit performance is degraded.** NF4 dequantization runs as pure-torch
   composition (no Triton/GEMM fusion): roughly 37 s/token for 8B inference and
   ~75 s/step for training — a known degradation tier.
3. **Precision is not yet GPU-baseline verified.** Several replacement points are marked
   "unknown to verify"; no "no accuracy loss" claim is made.

---

## 5. Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `UNSLOTH_TRANSFER_TO_NPU` | `1` | Global `cuda→npu` overlay (`transfer_to_npu`) switch; `0` opts out. Dual CUDA+NPU hosts skip injection automatically. |
| `CUDA_VISIBLE_DEVICES` → `ASCEND_RT_VISIBLE_DEVICES` | — | `_gpu_init` maps `CUDA_VISIBLE_DEVICES` to `ASCEND_RT_VISIBLE_DEVICES` (Ascend wins when both set; mapping happens before the overlay). |
| `ASCEND_RT_VISIBLE_DEVICES` | empty (all cards) | NPU card visibility, e.g. `0,1`; combine with `torchrun` for multi-card selection. |
| `HCCL_IF_BASE_PORT` / `HCCL_NPU_SOCKET_PORT_RANGE` | — | Multi-card HCCL communication ports (use for multi-host or port-conflict setups). |
| `UNSLOTH_COMPILE_DISABLE` | `0` | `1` = fully eager. Visual `torch.compile` backward has a fatal defect on torch_npu (`cannot determine truth value of Relational: s27 > 1`); set `1` for vision training. |
| `UNSLOTH_FORCE_SINGLE_COMPILE_WORKER` | `0` | Single compile worker (avoids multi-worker compile races; recommended `1` for triton-ascend). |
| `UNSLOTH_BNB_SHIM` | `0` | bnb_shim: use unsloth's own NF4 kernel instead of bitsandbytes on NPU (auto-enabled when bitsandbytes is unavailable). |
| `UNSLOTH_DISABLE_STATISTICS` | `0` | Disable statistics downloads (recommended `1` for tests/benchmarks). |

---

## 6. vLLM-Ascend and the GDN patch

The route A matrix applies a **conditional GatedDeltaNet (Qwen3.5) patch** to
`vllm-ascend==0.30.0` in `site-packages` (backups under `/tmp/routeA_*_backup.*`).

> **⚠️ The GDN patch must be re-applied after every `vllm-ascend` reinstall.** There is
> no automated re-apply in this release; if the patch is missing, Qwen3.5 GDN features
> may fall back or fail. The current `fla_npu` (26.7.0.dev0) lacks `causal_conv1d_fn`;
> GDN is not required for the validated dense/MoE paths.

---

## 7. Known limitations / degradation (user-visible)

- **Studio (web UI) is not available on NPU** — `install.sh` installs CUDA-only
  llama-server and `unsloth studio --api-only` fails. Serve via library-mode FastAPI
  (OpenAI-compatible endpoints) instead.
- **The official CLI (`unsloth train`) does not run on NPU yet** (its import chain
  requires `structlog`); train from library mode.
- **Speculative decoding has no native NPU path** (zoo MTP head raises
  `NotImplementedError` for llama) → reference fallback + eager generate.
- **softcap / sparse / MTP** use reference fallbacks; **DPO fused preference loss** is
  disabled (uses the TRL non-fused path).
- **Vision training is fully eager** (`UNSLOTH_COMPILE_DISABLE=1`).
- **Context-parallel long sequences are slow** (full logits gather per step over HCCL,
  ~30 s/step at 8K seq).

---

## 8. Rollback (route A → previous baseline)

```bash
pip install torch-npu==2.10.0.post2 transformers==5.12.0 triton==3.5.0 triton-ascend==3.2.2
pip uninstall -y vllm vllm-ascend torchaudio
```

If you installed the `ascend` extra from `pyproject.toml`, you can also remove it with:

```bash
pip uninstall -y torch-npu triton-ascend
```
