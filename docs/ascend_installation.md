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
| OS | Linux `aarch64` (tested on kernel 5.10.0) |
| Hardware | Ascend 910B3 × N (64 GB HBM per card; 8 cards validated) |
| CANN toolkit | 9.2.0 at `/usr/local/Ascend` (driver + firmware installed; `npu-smi` reports the cards) |
| Python | 3.11.x (tested on 3.11.15; any Python ≥ 3.9,<3.15 works — cp311 `aarch64` wheels are complete) |
| PyTorch | `2.10.0+cpu` (CPU build, **not** CUDA) |
| torch_npu | `2.10.0.post7` |
| Transformers | `5.14.1` |
| Triton / Triton-Ascend | `3.6.0` / `3.6.0.post2` |
| vLLM / vLLM-Ascend (optional) | `0.30.0` / `0.30.0` |

---

## 2. Route A installation (pip)

Install the CANN toolkit system-wide first, then the Python stack. Order matters:
**CPU torch → torch_npu → Unsloth → transformers / triton / triton-ascend → (optional) vLLM + vLLM-Ascend**.

`requirements-ascend-routeA.txt` (repo root) is the single validated version matrix. It already
pins `torch-npu` / `transformers` / `triton` / `triton-ascend` / `unsloth_zoo`, the transitive
stack (`numpy` / `pyarrow` / `trl` / `datasets` / …), **and** the runtime extras that
`pip install -e . --no-deps` skips for the CLI/Studio entry points
(`structlog` / `json5` / `nest-asyncio` / `typer<0.29` / `pydantic`). Install it with `-r` —
do not hand-pick a subset, or `unsloth_cli train` / `studio` will fail on missing imports.

```bash
# 0) Source the CANN toolkit environment FIRST — a clean shell has none of it, and
#    `import torch_npu` / `import unsloth` will fail or misbehave without it:
source /usr/local/Ascend/ascend-toolkit/set_env.sh
#    (driver firmware too, if present) and confirm the CANN libs are on the path:
#    echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -q '/usr/local/Ascend' || echo "CANN not sourced"

# 1) CPU-only torch first (PyPI has cp311 aarch64 wheels). torch-npu comes from the
#    requirements file in step 2, pinned alongside the rest of the matrix.
pip install torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu

# 2) Transformers / triton / triton-ascend + torch-npu + unsloth_zoo + runtime extras +
#    the validated transitive pins — all from the version matrix. This is the exact step
#    the clean-install verification (reports/适配review/clean_install_verify_v2) ran:
pip install -r <path-to-unsloth-repo>/requirements-ascend-routeA.txt

# 3) Unsloth itself (editable, from the repository checkout). `--no-deps` so pip does NOT
#    re-resolve the CUDA triton/torch defaults; step 2 already provided everything it needs
#    (including unsloth_zoo and the CLI/Studio runtime extras):
pip install -e <path-to-unsloth-repo> --no-deps

# 4) Optional: vLLM + vLLM-Ascend (RL rollouts / vLLM integration). NOT installed by the
#    requirements file on purpose (a plain `vllm==0.30.0` would resolve the PyPI wheel, which
#    hard-pins torch==2.13.0 and overwrites torch_npu's torch). Build from source + --no-deps:
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.30.0 \
  pip install -v --no-binary vllm "vllm==0.30.0" \
  --extra-index-url https://download.pytorch.org/whl/cpu/
pip install --no-deps \
  --extra-index-url https://download.pytorch.org/whl/cpu/ \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi \
  "vllm-ascend==0.30.0"
```

> **Where to run this from (cwd namespace-shadowing caveat).** Run the commands from a
> directory that does **not** contain an `unsloth/` checkout or a `triton/` source tree —
> e.g. `cd /tmp` — so Python does not shadow the installed packages with the in-repo
> directories (the clean-install verification ran under `/tmp/opencode`). The editable
> `pip install -e <path>` in step 3 still points at the checkout explicitly.

> **Note on `install.sh`**: the bundled `install.sh` installer is CUDA/ROCm-only. On an
> Ascend host it detects the NPU (`/dev/davinci*`) and prints a pointer to this guide
> instead of running. Use the pip commands above.

### Post-install self-check

Any failure below means the version matrix is misaligned — roll back to the previous
stable combination (see §8). (The two vllm lines are only mandatory if you installed
fast_inference / vLLM-Ascend per step 4; a plain route-A install skips them.)

```bash
python -c "import torch, torch_npu; assert torch.__version__.startswith('2.10'); assert torch_npu.__version__=='2.10.0.post7'; assert torch.npu.is_available()"
python -c "import unsloth; from unsloth import FastLanguageModel; print('unsloth import ok')"
python -c "import unsloth_cli, structlog, json5, nest_asyncio, typer, pydantic; print('cli/studio runtime extras ok')"
# Only if you installed fast_inference / vLLM-Ascend (route A step 4, optional) — the
# plain route-A install above does NOT include vllm/vllm-ascend, so these two will
# legitimately fail if you skipped step 4:
python -c "import vllm; from vllm.sampling_params import SamplingParams; sp=SamplingParams(temperature=0.7,top_p=0.9); assert sp.temperature==0.7"
python -c "import vllm_ascend; print('vllm-ascend ok')"
pip check
```

> `pip check` on an Ascend host reports CANN system wheels (installed into site-packages via
> `PYTHONPATH` rather than pip, e.g. `cannsim` / `auto_tune`) as "missing distributions".
> Those are expected and harmless; the venv-internal stack (torch / torch-npu / unsloth /
> transformers / triton / accelerate / peft / …) must resolve clean. See
> `reports/适配review/clean_install_verify_v2/venv4/04_checks.log` for the raw output of the
> validated clean install.

> **⚠️ Known-good transitive pins (20261214 clean-install verification).** A *fresh*
> resolution of `unsloth_zoo` pulls very new `trl`/`datasets`/`pyarrow` that require
> NumPy ≥ 2.0, which conflicts with `triton-ascend`'s `numpy<=1.26.4` pin. If
> `import unsloth` fails with `pyarrow requires NumPy 2.0 or newer` (or a
> `datasets.features.features.Array2DExtensionType already defined` ArrowKeyError),
> pin the transitive stack to the validated combo (same as this host's runtime, and
> already covered by `pip install -r requirements-ascend-routeA.txt`):

```bash
pip install "numpy==1.26.4" "pyarrow==16.1.0" "trl==0.29.1" "datasets==3.4.1" "accelerate==1.15.0" "peft==0.21.2"
```

> This was verified in an isolated clean venv (`venv4`, `include-system-site-packages=false`,
> route A: `pip install -r requirements-ascend-routeA.txt` → editable `--no-deps`) — with the
> CANN env sourced, `import unsloth` succeeds, `torch.npu.is_available()` is True, and
> `unsloth_cli train --help` exits 0. Full commands/logs/`pip freeze`/`pip check` are archived
> in `reports/适配review/clean_install_verify_v2/venv4/`.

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
2. **NF4 4-bit inference is accelerated; training is still degraded.** On NPU the NF4
   inference dequantization uses a Triton dequant kernel (F34): ~11.8 s/token for 8B
   generation (vs the pure-torch baseline of ~37.3 s/token, ≈3.15×). NF4 QLoRA
   training still runs the bnb_shim pure-torch dequant path (no Triton/GEMM fusion),
   ~75 s/step for 8B — a known degradation tier.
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

### Multi-card parallel launch

`ASCEND_RT_VISIBLE_DEVICES` selects the cards and `UNSLOTH_PARALLEL` declares the parallel
layout; launch with `torchrun --nproc-per-node <N>` where `N` matches the visible card
count. Common forms (examples use cards `0,1` and an 8-card set):

```bash
# Tensor parallel (TP) — 2 cards
UNSLOTH_PARALLEL="tp=2" ASCEND_RT_VISIBLE_DEVICES=0,1 \
  torchrun --nproc-per-node 2 train.py

# 3D parallel (TP x PP x DP) — 8 cards
UNSLOTH_PARALLEL="tp=2,pp=2,dp=2" ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  torchrun --nproc-per-node 8 train.py

# FSDP2 sharding — 2 cards
UNSLOTH_PARALLEL="fsdp=2" ASCEND_RT_VISIBLE_DEVICES=0,1 \
  torchrun --nproc-per-node 2 train.py
```

Card selection goes through `ASCEND_RT_VISIBLE_DEVICES` (see §5), and the HCCL
communication ports are adjustable with `HCCL_IF_BASE_PORT` / `HCCL_NPU_SOCKET_PORT_RANGE`
(§5) for multi-host or port-conflict setups. Before a `fast_inference`, RL-rollout (vLLM
engine) or TP inference run, `source scripts/ascend_env.sh` first (vLLM-Ascend custom-op
registration and GDN patch — see §6).

---

## 6. vLLM-Ascend and the GDN patch

The route A matrix applies a **conditional GatedDeltaNet (Qwen3.5) patch** to
`vllm-ascend==0.30.0` in `site-packages` (backups under `/tmp/routeA_*_backup.*`).

> **⚠️ The GDN patch must be re-applied after every `vllm-ascend` reinstall.** Re-apply
> it (idempotent) with:
> ```bash
> source scripts/ascend_env.sh --apply-gdn   # re-patch, then verify
> ```
> or, if you prefer to patch before sourcing the env:
> ```bash
> python3 scripts/ascend_gdn_repatch.py     # uses the installed vllm_ascend package
> ```
> `source scripts/ascend_env.sh --check` reports whether the guard is present. The
> current `fla_npu` (26.7.0.dev0) lacks `causal_conv1d_fn`; GDN is not required for the
> validated dense/MoE paths.

### vLLM-Ascend custom ops and `fast_inference`

`fast_inference=True` on Ascend uses the vLLM engine, which needs vLLM-Ascend's custom
operators registered via the CANN custom-op search path. If they are missing, engine
start fails with e.g. `aclnnAddRmsNormBias ... tiling function does not exist`.

**Use the bundled env-prep script** (idempotent; sources CANN, registers the vLLM-Ascend
custom ops, checks the GDN patch, verifies `torch_npu`):

```bash
source scripts/ascend_env.sh          # or: source scripts/ascend_env.sh --check (report-only)
```

Then load with `fast_inference=True`. **On the validated route A matrix (torch 2.10.0+cpu
+ torch_npu 2.10.0.post7 + vllm-ascend 0.30.0) you must pass `enforce_eager=True`**:

```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    "Qwen/Qwen3-0.6B", fast_inference=True, enforce_eager=True,
)
```

> **Why `enforce_eager=True`**: vLLM-Ascend 0.30.0's compilation pass registers an
> Inductor config key `graph_fusion_manager` that does **not** exist in torch 2.10.0
> (it lands in torch 2.13+), so the default compiled path crashes with
> `torch._inductor.config.graph_fusion_manager does not exist`. Eager mode skips that
> pass and starts the engine normally (engine start ≈30 s, generate works). This is a
> vllm-ascend × torch version-matrix constraint, not an Unsloth adaptation bug.

The pinned version matrix lives in [`requirements-ascend-routeA.txt`](../requirements-ascend-routeA.txt).

This env is also required by **RL/GRPO rollouts** that colocate a rollout engine and by
TP inference. If the env is lost after an environment refresh, re-run
`source scripts/ascend_env.sh` before starting the engine (this is an environment-prep
item, not a code regression).

---

## 7. Known limitations / degradation (user-visible)

- **Studio web/API server works on NPU** — the official `unsloth studio run --api-only`
  was validated end-to-end on 910B3 (`/v1/chat/completions` returned valid text, HTTP 200).
  Two prerequisites: satisfy the "not set up" gate by creating its venv
  (`python3 -m venv --system-site-packages ${UNSLOTH_STUDIO_HOME:-$HOME/.unsloth}/unsloth_studio`,
  which reuses the already-installed deps), and `pip install diceware` (used to bootstrap
  the admin password). Serve with `--max-seq-length 8192` and send `enable_tools: false` in
  the request body: the default server-side tools schema inflates the prompt
  (~37 → ~2150 tokens) and overflows the default 2048 context (HTTP 400). Note that
  `install.sh` itself is still CUDA/ROCm-only — on an NPU host it detects `/dev/davinci*`
  and prints a pointer to this guide.
- **The official CLI (`unsloth train`) works on NPU** — validated end-to-end on 910B3
  (a 2-step LoRA run completed with exit 0 and the adapter written to disk). It needs
  `structlog` on its import chain; its output directory must live under
  `$HOME/.unsloth/studio/outputs` (storage-root constraint — other paths are rejected);
  and pass `--no-load-in-4bit` (no bitsandbytes on NPU — bf16 is the default semantics).
- **Native MTP works on NPU for the `qwen3_5` family** (`Qwen35MTPHead` draft/verify/accept
  validated end-to-end, acceptance_rate ≈ 0.27); other families still use the reference
  fallback. The native vLLM GDN speculative end-to-end path is not wired up yet
  (vllm-ascend × vllm version mismatch).
- **softcap / sparse attention** use reference fallbacks. **Native MTP** uses the
  `Qwen35MTPHead` for the `qwen3_5` family (see above) and the reference fallback for
  other families. **DPO fused preference loss is
  enabled on NPU by default** (the `unsloth_zoo` fused-loss torch body, numerically
  correct on 910B3); set `UNSLOTH_FUSED_PREFERENCE_LOSS=0` to fall back to the TRL
  non-fused path. This also affects ORPO / CPO / DPO-v1 (same switch); only DPO was
  validated end-to-end — treat ORPO/CPO/DPO-v1 as experimental.
- **Vision training is fully eager** (`UNSLOTH_COMPILE_DISABLE=1`).
- **Context-parallel long sequences are slow** (full logits gather per step over HCCL,
  ~30 s/step at 8K seq).
- **fast_inference is experimental.** It requires the route-A version matrix and
  `enforce_eager=True`; degraded/repeated output was observed and a repetition guard
  (repetition_penalty=1.2) was added and tested, but output semantics are **not yet
  canonical** (e.g. generic phrasing such as "I'm sorry for the inconvenience…").
- **Diffusion LM (LLaDA-8B) is functional only.** Its sampling verification asserts
  output length + printable characters; output **semantics are not ground-truth
  validated** (observed unusual phrasing such as "Bailing. How can I assist you today?").
- **Validated on 910B3 (A2) only — A3/A5 NPUs were not executed.**

---

## 8. Rollback (route A → previous baseline)

```bash
pip install torch-npu==2.10.0.post2 transformers==5.12.0 triton==3.5.0 triton-ascend==3.2.2
pip uninstall -y vllm vllm-ascend torchaudio
```

> Note: there is no `unsloth[ascend]` extras entry in `pyproject.toml` — that extra is
> intentionally absent so a stray `pip install unsloth[ascend]` fails loudly instead of
> pulling unverified versions. Route A is installed exclusively via the pinned
> requirements file above. To uninstall the Ascend runtime afterwards:

```bash
pip uninstall -y torch-npu triton-ascend
```
