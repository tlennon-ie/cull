"""Create (or update) cull's dedicated audio-model environment.

    python tools/setup_audio_env.py            # create/update <repo>/.venv-audio
    python tools/setup_audio_env.py --check    # only report what is there
    python tools/setup_audio_env.py --dir D    # use another location

The environment holds CUDA torch, transformers 4.57 and the audio libraries
listed in ``requirements-audio.txt``. Installing it DOWNLOADS several GB of
Python packages (torch alone is about 3 GB) — so this script never runs on its
own: you start it, it shows what it will install, and asks before it does.
It downloads no model weights; models are local paths you configure.

``uv`` is used when available (fast, cached); otherwise the standard ``venv``
module and ``pip``. To use an environment you already have instead, set
``CULL_AUDIO_PYTHON`` and run ``cull audio env-check``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline_code"))

import audio_runtime  # noqa: E402

REQUIREMENTS = REPO_ROOT / "requirements-audio.txt"
PYTHON_VERSION = "3.12"


def _env_python(env_dir: Path) -> Path:
    return env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _run(command: list[str]) -> None:
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def create(env_dir: Path) -> None:
    """Create the environment if needed and install the pinned requirements."""
    python = _env_python(env_dir)
    uv = shutil.which("uv")
    if uv:
        if not python.is_file():
            _run([uv, "venv", str(env_dir), "--python", PYTHON_VERSION])
        _run([uv, "pip", "install", "--python", str(python),
              "--index-strategy", "unsafe-best-match", "-r", str(REQUIREMENTS)])
        return
    if not python.is_file():
        _run([sys.executable, "-m", "venv", str(env_dir)])
    _run([str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)])


def _keep_out_of_git(env_dir: Path) -> None:
    """Make the environment folder ignore itself (uv does this; venv does not)."""
    marker = env_dir / ".gitignore"
    if env_dir.is_dir() and not marker.exists():
        marker.write_text("*" + os.linesep, encoding="utf-8")


def report(env_dir: Path) -> int:
    """Print what the environment can run; exit code 0 only if it works."""
    os.environ[audio_runtime.ENV_PYTHON] = str(_env_python(env_dir))
    info = audio_runtime.check()
    environment = info.get("environment", {})
    print(json.dumps({"python": info["python"], "environment": environment}, indent=2))
    return 0 if environment.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=None,
                        help="Environment folder (default: <repo>/.venv-audio).")
    parser.add_argument("--check", action="store_true", help="Report only; install nothing.")
    parser.add_argument("--yes", action="store_true", help="Do not ask before downloading.")
    args = parser.parse_args(argv)
    env_dir = (args.dir or audio_runtime.default_env_dir()).resolve()
    if args.check:
        return report(env_dir)
    print(f"Audio environment: {env_dir}")
    print(f"Requirements:      {REQUIREMENTS}")
    print("This downloads several GB of Python packages (CUDA torch is about 3 GB).")
    print("No model weights are downloaded.")
    if not args.yes and input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing installed.")
        return 1
    try:
        create(env_dir)
        _keep_out_of_git(env_dir)
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"error: environment setup failed: {exc}", file=sys.stderr)
        return 1
    return report(env_dir)


if __name__ == "__main__":
    raise SystemExit(main())
