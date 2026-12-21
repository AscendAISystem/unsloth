#!/usr/bin/env bash
# ascend_env.sh — Ascend NPU (Huawei) environment preparation for Unsloth route A
#
# Prepares a shell for:
#   * CANN toolkit runtime (needed by torch_npu / vllm-ascend / triton-ascend)
#   * vLLM-Ascend custom-op registration (fast_inference / RL rollouts / TP inference)
#   * vLLM-Ascend GDN patch presence check (lost on every vllm-ascend reinstall)
#
# Usage:
#   source scripts/ascend_env.sh            # in a bash/zsh shell before running python
#   source scripts/ascend_env.sh --check    # report-only, exit 1 if anything is broken
#   source scripts/ascend_env.sh --apply-gdn  # re-apply the GDN guard first, then check
#
# Idempotent: safe to source multiple times. Only exports env vars — installs nothing.

set -u
ASCEND_ENV_CHECK=0
ASCEND_ENV_APPLY_GDN=0
for _arg in "$@"; do
    case "$_arg" in
        --check)      ASCEND_ENV_CHECK=1 ;;
        --apply-gdn)  ASCEND_ENV_APPLY_GDN=1 ;;
    esac
done
unset _arg

_fail() { printf '[ascend_env] ❌ %s\n' "$1" >&2; ASCEND_ENV_BROKEN=1; }
_ok()   { printf '[ascend_env] ✔ %s\n' "$1"; }

ASCEND_ENV_BROKEN=0
CANN_ROOT="${ASCEND_ENV_CANN_ROOT:-/usr/local/Ascend}"

# --- 1) CANN toolkit runtime --------------------------------------------------
if [ -f "$CANN_ROOT/ascend-toolkit/set_env.sh" ]; then
    # shellcheck disable=SC1091
    # shellcheck source=/dev/null
    source "$CANN_ROOT/ascend-toolkit/set_env.sh"
    _ok "CANN toolkit env sourced ($CANN_ROOT/ascend-toolkit/set_env.sh)"
else
    _fail "CANN set_env.sh not found at $CANN_ROOT/ascend-toolkit/set_env.sh — clean shells cannot import torch_npu without it"
fi

if [ -f "$CANN_ROOT/driver/tools/upgrade-tool" ] || [ -d "$CANN_ROOT/driver" ]; then
    : # driver present; harmless if not, npu-smi still works via the toolkit
fi

# --- 2) vLLM-Ascend custom ops (fast_inference / RL rollout / TP) -------------
# Missing registration ⇒ engine start fails with
#   aclnnAddRmsNormBias ... tiling function does not exist
# Note: `import vllm_ascend` logs INFO to stdout (not stderr), which would pollute
# command substitution — use find_spec to locate the package without importing it.
_VLLM_ASCEND="$(python3 -c 'import importlib.util as i; s=i.find_spec("vllm_ascend"); print(s.submodule_search_locations[0] if s else "")' 2>/dev/null)"
if [ -n "$_VLLM_ASCEND" ] && [ -d "$_VLLM_ASCEND/_cann_ops_custom/vendors/custom_transformer" ]; then
    export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-$_VLLM_ASCEND/_cann_ops_custom/vendors/custom_transformer}"
    if [ -d "$ASCEND_CUSTOM_OPP_PATH/op_impl" ]; then
        export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_impl/ai_core/tbe/custom${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        _ok "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
        _ok "vLLM-Ascend custom ops registered (custom_transformer)"
    else
        _fail "ASCEND_CUSTOM_OPP_PATH set but $ASCEND_CUSTOM_OPP_PATH/op_impl missing — wrong vllm_ascend layout?"
    fi
else
    _fail "vllm_ascend not importable (or has no _cann_ops_custom) — fast_inference/RL rollouts need it"
fi
unset _VLLM_ASCEND

# --- 3) vLLM-Ascend GDN patch presence ---------------------------------------
# The route A GDN (Qwen3.5) conditional patch lives in site-packages and is LOST on
# every vllm-ascend reinstall. Marker = the try/except around the causal_conv1d_fn
# import in vllm_ascend/patch/worker/__init__.py. If missing, warn — not fatal for
# dense/MoE (GDN only matters for Qwen3.5).
if [ "$ASCEND_ENV_APPLY_GDN" -eq 1 ]; then
    # Re-apply the guard before checking. Must locate the script dir via BASH_SOURCE
    # (not $0) because this file is sourced, not executed.
    _SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    python3 "$_SCRIPT_DIR/ascend_gdn_repatch.py"
    _GDN_RC=$?
    unset _SCRIPT_DIR
    if [ "$_GDN_RC" -eq 0 ]; then
        _ok "vLLM-Ascend GDN guard re-applied (idempotent)"
    else
        _fail "vLLM-Ascend GDN re-apply failed (rc=$_GDN_RC) — see output above"
    fi
    unset _GDN_RC
fi
if python3 -c 'import vllm_ascend.patch.worker as w, inspect; src=inspect.getsource(w); assert "causal_conv1d_fn" in src and "try" in src and "except" in src, "no guarded GDN block"' >/dev/null 2>&1; then
    _ok "vLLM-Ascend GDN guarded patch present (re-applied)"
else
    _fail "vLLM-Ascend GDN patch NOT present — re-apply after each vllm-ascend reinstall (see docs/ascend_installation.md §6)"
fi

# --- 4) sanity: torch_npu / npu availability ---------------------------------
if python3 -c 'import torch_npu, torch; assert torch.npu.is_available()' >/dev/null 2>&1; then
    _ok "torch_npu import + npu available"
else
    _fail "torch_npu not importable / npu not available"
fi

if [ "$ASCEND_ENV_BROKEN" -eq 1 ]; then
    printf '[ascend_env] status: BROKEN (see items above)\n' >&2
    return 1 2>/dev/null || exit 1
fi
printf '[ascend_env] status: OK — ready for Unsloth fast_inference / RL rollouts\n'
return 0 2>/dev/null || exit 0
