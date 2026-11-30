"""Run audio models in a separate Python environment.

cull's main environment is deliberately small (CPU torch, current
transformers). The local audio models need CUDA torch and transformers 4.57,
so every model call is a SUBPROCESS in an "audio environment":

  * the dedicated one cull creates (``<repo>/.venv-audio``, see
    ``requirements-audio.txt`` and ``tools/setup_audio_env.py``), or
  * any compatible interpreter the user names in ``CULL_AUDIO_PYTHON`` (for
    example a ComfyUI or Twill environment).

Which interpreter is used, and which model folder each tool loads, is the
user's configuration — nothing is hardcoded and nothing is downloaded: tools
run with the Hugging Face hub switched offline and take local paths only.

    CULL_AUDIO_PYTHON            interpreter for audio tools
    CULL_AUDIO_MODEL_MUSIC       music caption / tag model folder (MOSS-Music)
    CULL_AUDIO_MODEL_ASR         speech recognition model folder (Qwen3-ASR)
    CULL_AUDIO_MODEL_SEPARATOR   vocal separation weights (Mel-Band RoFormer)
    CULL_AUDIO_MODEL_SPEAKER     speaker embedding model (wespeaker ONNX)

These settings name code that cull will execute (an interpreter, and model
folders whose bundled code is loaded), so they are read from the machine's
environment / ``.env`` ONLY — never add them to the dashboard's web-editable
settings — and must be absolute local paths (no network shares).

One process handles one batch and then exits, which is what releases the GPU.
A tool that needs the GPU first checks that enough memory is free and refuses
to load otherwise, so it never fights another job for the card.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from pipeline_logging import get_logger

load_dotenv()

logger = get_logger(__name__)

ENV_PYTHON: str = "CULL_AUDIO_PYTHON"
MODEL_ENV: dict[str, str] = {
    "music": "CULL_AUDIO_MODEL_MUSIC",
    "asr": "CULL_AUDIO_MODEL_ASR",
    "separator": "CULL_AUDIO_MODEL_SEPARATOR",
    "speaker": "CULL_AUDIO_MODEL_SPEAKER",
}
TOOLS: tuple[str, ...] = (
    "env_check", "analyze", "transcribe", "music_caption", "separate", "speaker",
)
TOOLS_DIR: Path = Path(__file__).resolve().parent / "audio_tools"
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_TIMEOUT_S: int = 3600
_RESULT_PREFIX: str = "CULL_AUDIO_RESULT "


class AudioRuntimeError(RuntimeError):
    """The audio environment is missing, misconfigured, or a tool failed.

    The message is written for the user and says what to do next.
    """


def default_env_dir() -> Path:
    """Where the dedicated audio environment lives: ``<repo>/.venv-audio``.

    Beside the code, not under the data folder: ``PIPELINE_BASE_DIR`` may point
    at a library on another drive, and a multi-GB Python environment does not
    belong in (or move with) a dataset folder.
    """
    return REPO_ROOT / ".venv-audio"


def _env_python(env_dir: Path) -> Path:
    return env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _local_path(raw: str, setting: str) -> Path:
    """``raw`` as a path, refusing anything that is not an absolute local path.

    A relative path would depend on the working directory, and a network
    share would let another machine supply the code that gets executed.
    """
    # Decide on the NORMALISED form, the way the OS will read it: mixed
    # separators ("\/host/share", "/\host") and device prefixes all
    # normalise to a drive that starts with two backslashes.
    normalised = os.path.normpath(raw.replace("/", os.sep)) if os.name == "nt" else raw
    drive = os.path.splitdrive(normalised)[0]
    if drive.startswith("\\\\") or normalised.startswith(("\\\\", "//")):
        raise AudioRuntimeError(f"{setting} must be a local path, not a network share")
    path = Path(raw)
    if not path.is_absolute():
        raise AudioRuntimeError(f"{setting} must be an absolute path")
    return path


def python_path() -> Path | None:
    """The interpreter audio tools run in, or ``None`` when there is none.

    ``CULL_AUDIO_PYTHON`` wins; otherwise the dedicated environment if it
    has been created.
    """
    configured = os.environ.get(ENV_PYTHON, "").strip()
    if configured:
        return _local_path(configured, ENV_PYTHON)
    candidate = _env_python(default_env_dir())
    return candidate if candidate.is_file() else None


def model_path(role: str) -> Path | None:
    """The configured local path for a model ``role`` (see :data:`MODEL_ENV`)."""
    raw = os.environ.get(MODEL_ENV[role], "").strip()
    return _local_path(raw, MODEL_ENV[role]) if raw else None


def require_model(role: str) -> Path:
    """The configured model path for ``role``; raise if unset or missing."""
    path = model_path(role)
    if path is None:
        raise AudioRuntimeError(
            f"no {role} model is configured; set {MODEL_ENV[role]} to its local path")
    if not path.exists():
        raise AudioRuntimeError(f"{MODEL_ENV[role]} points at a path that does not exist")
    return path


def _require_python() -> Path:
    python = python_path()
    if python is None:
        raise AudioRuntimeError(
            "no audio environment: create one with 'python tools/setup_audio_env.py', or "
            f"set {ENV_PYTHON} to a compatible interpreter (see requirements-audio.txt)")
    if not python.is_file():
        raise AudioRuntimeError(f"{ENV_PYTHON} points at an interpreter that does not exist")
    return python


def _child_env() -> dict[str, str]:
    """The tool's environment: offline hubs, UTF-8 pipes, no inherited PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8",
               PYTHONUTF8="1")
    return env


def _parse_result(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_RESULT_PREFIX):
            try:
                payload = json.loads(line[len(_RESULT_PREFIX):])
            except json.JSONDecodeError:
                return None
            return payload if isinstance(payload, dict) else None
    return None


def run_tool(
    tool: str, payload: dict[str, Any], *, timeout: int = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Run one audio tool in the audio environment and return its result.

    Raises:
        AudioRuntimeError: no usable interpreter, the tool crashed or timed
            out, or it reported an error (e.g. the GPU is busy).
    """
    if tool not in TOOLS:
        raise AudioRuntimeError(f"unknown audio tool {tool!r}")
    python = _require_python()
    command = [str(python), str(TOOLS_DIR / "cli.py"), tool]
    try:
        result = subprocess.run(
            command, input=json.dumps(payload), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout, env=_child_env(),
            check=False)
    except subprocess.TimeoutExpired:
        raise AudioRuntimeError(f"audio tool {tool} timed out after {timeout} s") from None
    except OSError as exc:
        raise AudioRuntimeError(f"could not start the audio environment: {exc}") from exc
    parsed = _parse_result(result.stdout)
    if parsed is None:
        logger.warning("audio tool %s gave no result (exit %s): %s",
                       tool, result.returncode, result.stderr.strip()[-600:])
        raise AudioRuntimeError(
            f"audio tool {tool} failed without a result (exit {result.returncode}); "
            "run 'cull audio env check' to see what this environment is missing")
    if not parsed.get("ok"):
        raise AudioRuntimeError(str(parsed.get("error") or f"audio tool {tool} failed"))
    return parsed


def describe() -> dict[str, Any]:
    """Current configuration (paths only) — safe to show a user."""
    try:
        python = python_path()
    except AudioRuntimeError:
        python = None
    return {
        "python": str(python) if python else None,
        "python_source": ENV_PYTHON if os.environ.get(ENV_PYTHON, "").strip()
        else ("dedicated" if python else None),
        "dedicated_env": str(default_env_dir()),
        "models": {
            role: {"env": key, "path": str(model_path(role)) if model_path(role) else None,
                   "exists": bool(model_path(role) and model_path(role).exists())}
            for role, key in MODEL_ENV.items()
        },
    }


def check() -> dict[str, Any]:
    """Configuration plus what the interpreter can really import and run."""
    info = describe()
    try:
        info["environment"] = run_tool("env_check", {}, timeout=300)
    except AudioRuntimeError as exc:
        info["environment"] = {"ok": False, "error": str(exc)}
    return info


__all__ = [
    "ENV_PYTHON", "MODEL_ENV", "TOOLS", "AudioRuntimeError", "default_env_dir",
    "python_path", "model_path", "require_model", "run_tool", "describe", "check",
]

if __name__ == "__main__":  # pragma: no cover - manual diagnostic
    json.dump(check(), sys.stdout, indent=2)
