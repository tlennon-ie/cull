"""Speech / sung-lyric transcription (audio environment only).

Two local model families are supported, chosen from the folder's own
``config.json``: Qwen3-ASR (``qwen3_asr``) and IBM Granite speech
(``granite_speech``). The result always names the engine that produced it.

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
GPU_NEED_GB = 6.0


GRANITE_PROMPT = "<|audio|>can you transcribe the speech into a written format?"
ENGINES = {"qwen3_asr": "Qwen3-ASR", "granite_speech": "Granite speech"}


def engine_of(model_dir: str) -> str:
    """``qwen3_asr`` or ``granite_speech``, read from the model's config."""
    import json

    try:
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as handle:
            model_type = str(json.load(handle).get("model_type") or "")
    except (OSError, ValueError) as exc:
        raise ToolError(f"cannot read the ASR model's config.json: {exc}") from exc
    if model_type not in ENGINES:
        raise ToolError(
            f"unsupported ASR model type {model_type!r}; supported: {sorted(ENGINES)}")
    return model_type


class _Result:
    def __init__(self, text: str, language: str | None) -> None:
        self.text, self.language = text, language


class _Granite:
    """Granite speech behind the same ``transcribe`` call as Qwen3-ASR."""

    def __init__(self, model_dir: str, device: str) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_dir, local_files_only=True, torch_dtype=dtype).to(device).eval()
        self.prompt = self.processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": GRANITE_PROMPT}], tokenize=False,
            add_generation_prompt=True)

    def transcribe(self, audio, language=None):
        import torch

        samples, _rate = audio
        inputs = self.processor(self.prompt, torch.from_numpy(samples).unsqueeze(0),
                                device=self.device, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=448, do_sample=False,
                                         num_beams=1)
        text = self.processor.tokenizer.batch_decode(
            output[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0]
        return [_Result(text, None)]  # this model does not report a language


def _load(model_dir: str, device: str):
    import torch

    if engine_of(model_dir) == "granite_speech":
        return _Granite(model_dir, device)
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
    engine = ENGINES[engine_of(model_dir)]
    device = "cpu" if payload.get("device") == "cpu" else claim_gpu(GPU_NEED_GB, engine)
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
    return {"results": results, "failed": failed, "method": engine,
            "model": os.path.basename(os.path.normpath(model_dir)), "device": device}
