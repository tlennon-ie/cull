"""Entry point for cull's audio tools. Runs INSIDE the audio environment.

    python cli.py <tool>      # JSON payload on stdin, one result line on stdout

This file and its siblings must not import anything from cull's main package:
they run in a different interpreter (CUDA torch, transformers 4.57) and only
see this folder. Heavy imports happen inside each tool so ``env_check`` can
report exactly what is missing instead of crashing.

Protocol: progress and library noise go to stderr. The LAST stdout line that
starts with ``CULL_AUDIO_RESULT `` is a JSON object: ``{"ok": true, ...}`` or
``{"ok": false, "error": "<message for the user>"}``.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import traceback

RESULT_PREFIX = "CULL_AUDIO_RESULT "
TOOLS = ("env_check", "analyze", "transcribe", "music_caption", "separate", "speaker")


class ToolError(Exception):
    """A failure the user can act on; its text is returned as the error."""


def emit(payload: dict) -> None:
    sys.stdout.write("\n" + RESULT_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in TOOLS:
        emit({"ok": False, "error": f"usage: cli.py <{'|'.join(TOOLS)}>"})
        return 2
    # Never reach the network for weights: every model is a local path.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        module = importlib.import_module(argv[1])
        result = module.run(payload)
    except ToolError as exc:
        emit({"ok": False, "error": str(exc)})
        return 1
    except Exception as exc:  # noqa: BLE001 - report, never hang the caller
        traceback.print_exc(file=sys.stderr)
        emit({"ok": False, "error": f"{argv[1]} failed: {type(exc).__name__}: {exc}"})
        return 1
    emit({"ok": True, **result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
