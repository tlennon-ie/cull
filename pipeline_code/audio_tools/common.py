"""Helpers shared by the audio tools (audio environment only)."""
from __future__ import annotations

import os
import sys
from typing import Any

from cli import ToolError


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def require_file(path: Any, what: str) -> str:
    if not isinstance(path, str) or not os.path.exists(path):
        raise ToolError(f"{what} not found: {path!r}")
    return path


def load_audio(path: str, sample_rate: int, *, mono: bool = True, offset: float = 0.0,
               duration: float | None = None):
    """Decode ``path`` to float32 at ``sample_rate`` -> ``(samples, sample_rate)``."""
    import librosa

    try:
        return librosa.load(path, sr=sample_rate, mono=mono, offset=offset, duration=duration)
    except Exception as exc:  # noqa: BLE001 - any decoder failure is the same to the user
        raise ToolError(f"could not decode {os.path.basename(path)}: {exc}") from exc


def claim_gpu(needed_gb: float, what: str) -> str:
    """Return ``"cuda"`` if at least ``needed_gb`` of GPU memory is free.

    Refuses rather than competing with another job for the card.
    """
    import torch

    if not torch.cuda.is_available():
        raise ToolError(
            f"{what} needs a CUDA GPU, but this environment's torch has no CUDA support")
    free, total = torch.cuda.mem_get_info()
    free_gb, total_gb = free / 2**30, total / 2**30
    log(f"gpu: {free_gb:.1f} GB free of {total_gb:.1f} GB; {what} needs about {needed_gb:.0f} GB")
    if free_gb < needed_gb:
        raise ToolError(
            f"GPU is busy: {free_gb:.1f} GB free of {total_gb:.1f} GB, but {what} needs "
            f"about {needed_gb:.0f} GB. Wait for the other job to finish and retry.")
    return "cuda"


def release_gpu() -> None:
    try:
        import gc

        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort; the process exit frees it anyway
        pass
