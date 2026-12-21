#!/usr/bin/env python3
"""Re-apply the route A GDN guard to an installed vllm-ascend package.

vllm-ascend 0.30.0's Qwen3.5 GDN patch expects ``causal_conv1d_fn``, which the
base-image ``flash-linear-attention-npu`` (26.7.0.dev0) lacks. The route A
matrix guards the two import sites with try/except so a reinstall of
``vllm-ascend`` overwrites them. This script re-applies (idempotently) those two
guards after a reinstall.

Idempotent: a file already carrying the marker ``Route A workaround (20261202)``
is left untouched. Each modified file is first backed up to
``<name>.routeA.bak`` (never overwritten).
"""

import argparse
import pathlib
import sys

MARKER = "Route A workaround (20261202)"

# File A: vllm_ascend/patch/worker/__init__.py
_A_OLD = "    import vllm_ascend.patch.worker.patch_qwen3_5  # noqa\n"
_A_NEW = (
    "    try:\n"
    "        import vllm_ascend.patch.worker.patch_qwen3_5  # noqa\n"
    "    except ImportError as _e:\n"
    "        # Route A workaround (20261202): base image flash-linear-attention-npu 26.7.0.dev0\n"
    "        # lacks causal_conv1d_fn expected by vllm-ascend 0.30.0's Qwen3.5 GDN patch.\n"
    "        # GDN is not exercised by unsloth V15 (Qwen3-0.6B dense GRPO) / V19 (Llama speculative).\n"
    '        import logging; logging.getLogger("vllm_ascend").warning("Qwen3.5 GDN patch skipped (fla_npu missing causal_conv1d_fn): %s", _e)\n'
)

# File B: vllm_ascend/utils.py
_B_OLD = (
    "        from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention\n"
    "\n"
    '        REGISTERED_ASCEND_OPS["GatedDeltaNetAttention"] = AscendGatedDeltaNetAttention\n'
)
_B_NEW = (
    "        try:\n"
    "            from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention\n"
    '            REGISTERED_ASCEND_OPS["GatedDeltaNetAttention"] = AscendGatedDeltaNetAttention\n'
    "        except ImportError as _e:\n"
    "            # Route A workaround (20261202): base flash-linear-attention-npu 26.7.0.dev0\n"
    "            # lacks causal_conv1d_fn expected by vllm-ascend 0.30.0's Qwen3.5 GDN customop.\n"
    "            # GDN not exercised by unsloth V15 (Qwen3-0.6B dense GRPO) / V19 (Llama speculative).\n"
    '            import logging; logging.getLogger("vllm_ascend").warning("GDN customop skipped (fla_npu missing causal_conv1d_fn): %s", _e)\n'
)

_TARGETS = [
    ("patch/worker/__init__.py", _A_OLD, _A_NEW),
    ("utils.py", _B_OLD, _B_NEW),
]


def _default_root() -> pathlib.Path:
    import vllm_ascend

    return pathlib.Path(vllm_ascend.__file__).parent


def _patch_file(path: pathlib.Path, old: str, new: str) -> bool:
    """Patch one file. Returns True on success, False if the snippet was missing."""
    if not path.is_file():
        print(f"WARN: file not found: {path}")
        return False

    text = path.read_text(encoding="utf-8")

    if MARKER in text:
        print(f"already patched: {path}")
        return True

    if old not in text:
        print(f"WARN: snippet not found in {path}")
        return False

    backup = path.with_name(path.name + ".routeA.bak")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")

    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"patched: {path} (backup: {backup})")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-apply the route A GDN guard to an installed vllm-ascend package.",
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=None,
        help="vllm_ascend package directory (default: the installed vllm_ascend.__file__.parent)",
    )
    args = parser.parse_args()

    root = args.root if args.root is not None else _default_root()

    ok = True
    for rel, old, new in _TARGETS:
        if not _patch_file(root / rel, old, new):
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
