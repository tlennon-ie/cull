"""Speech / sung-lyric transcription with Qwen3-ASR (audio environment only).

Returns exactly what the model heard, per file: text and detected language.
Nothing is added — no punctuation fixes, no section labels, no guesses for
silent audio (an empty result stays empty).

Long audio is transcribed in windows of ``chunk_s`` seconds; the pieces are
joined with single spaces in order.
"""
from __future__ import annotations

import os

from cli import ToolError
from common import claim_gpu, load_audio, log, release_gpu, require_file

ASR_SR = 16000
DEFAULT_CHUNK_S = 30.0
GPU_NEED_GB = 3.0


def _load(model_dir: str, device: str):
    import torch
    from qwen_asr import Qwen3ASRModel

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return Qwen3ASRModel.from_pretrained(
        model_dir, dtype=dtype, device_map=device, max_new_tokens=448)


def transcribe_file(model, path: str, language: str | None, chunk_s: float) -> dict:
    samples, rate = load_audio(path, ASR_SR)
    step = int(chunk_s * rate)
    texts: list[str] = []
    languages: list[str] = []
    for start in range(0, len(samples), step):
        window = samples[start:start + step]
        if len(window) < rate // 4:  # under 0.25 s: nothing to hear
            continue
        result = model.transcribe(audio=(window, rate), language=language)[0]
        text = (result.text or "").strip()
        if text:
            texts.append(text)
            if result.language:
                languages.append(str(result.language))
    detected = max(set(languages), key=languages.count) if languages else None
    return {"file": path, "text": " ".join(texts), "language": detected,
            "duration_s": round(len(samples) / rate, 3)}


def run(payload: dict) -> dict:
    model_dir = require_file(payload.get("model"), "ASR model folder")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise ToolError("transcribe needs a non-empty 'files' list")
    language = payload.get("language") or None
    chunk_s = float(payload.get("chunk_s") or DEFAULT_CHUNK_S)
    device = "cpu" if payload.get("device") == "cpu" else claim_gpu(GPU_NEED_GB, "Qwen3-ASR")
    log(f"loading ASR model on {device}")
    model = _load(model_dir, device)
    results, failed = [], []
    try:
        for path in files:
            try:
                log(f"transcribe {os.path.basename(str(path))}")
                results.append(transcribe_file(
                    model, require_file(path, "audio file"), language, chunk_s))
            except ToolError as exc:
                failed.append({"file": path, "reason": str(exc)})
    finally:
        del model
        release_gpu()
    return {"results": results, "failed": failed, "method": "Qwen3-ASR",
            "model": os.path.basename(os.path.normpath(model_dir)), "device": device}
