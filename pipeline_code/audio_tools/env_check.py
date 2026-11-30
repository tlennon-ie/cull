"""Report what this interpreter can run (audio environment only).

Imports each dependency and says, per tool, whether it is usable here and why
not — so a user who points cull at their own environment sees exactly what is
missing or mismatched instead of a crash mid-run.
"""
from __future__ import annotations

import importlib
import sys

PACKAGES = ("torch", "torchaudio", "transformers", "librosa", "soundfile", "numpy",
            "onnxruntime", "qwen_asr", "bs_roformer", "accelerate", "safetensors",
            "speechbrain")
NEEDS = {
    "analyze": ("librosa", "numpy"),
    "transcribe": ("torch", "transformers", "qwen_asr", "librosa"),
    "music_caption": ("torch", "torchaudio", "transformers", "librosa"),
    "separate": ("torch", "bs_roformer", "safetensors", "librosa", "soundfile"),
    "speaker": ("onnxruntime", "torch", "torchaudio", "librosa"),
}
# MOSS-Music and Qwen3-ASR ship model code written for this series.
TRANSFORMERS_SERIES = "4.57"
NEEDS_TRANSFORMERS_4 = ("transcribe", "music_caption")


def _versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            found[name] = str(getattr(module, "__version__", "installed"))
        except Exception as exc:  # noqa: BLE001 - a broken install is "missing"
            print(f"{name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            found[name] = None
    return found


def run(payload: dict) -> dict:
    versions = _versions()
    cuda = {"available": False}
    if versions["torch"]:
        import torch
        cuda["available"] = bool(torch.cuda.is_available())
        if cuda["available"]:
            free, total = torch.cuda.mem_get_info()
            cuda.update(device=torch.cuda.get_device_name(0),
                        free_gb=round(free / 2**30, 1), total_gb=round(total / 2**30, 1))
    tools: dict[str, dict] = {}
    for tool, needs in NEEDS.items():
        missing = [name for name in needs if not versions.get(name)]
        problems = [f"missing package: {name}" for name in missing]
        current = versions.get("transformers") or ""
        if tool in NEEDS_TRANSFORMERS_4 and current and \
                not current.startswith(TRANSFORMERS_SERIES):
            problems.append(
                f"transformers {current} installed; this model code needs "
                f"{TRANSFORMERS_SERIES}.x")
        if tool == "music_caption" and versions["torch"] and not cuda["available"]:
            problems.append("needs a CUDA GPU")
        tools[tool] = {"usable": not problems, "problems": problems}
    return {"python": sys.version.split()[0], "executable": sys.executable,
            "packages": versions, "cuda": cuda, "tools": tools}
