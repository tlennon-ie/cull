"""Music description, tags and sung lyrics with MOSS-Music (audio environment only).

One load serves a whole batch. For each file the model is asked only for the
``tasks`` requested (``caption``, ``tags``, ``lyrics``); its raw answers are
returned unchanged so a person can review them — the model is known to get
some tags wrong and to ignore length limits.

The weight folder ships its own model code (loaded from that local folder
with ``trust_remote_code``). Its bundled minimal config leaves the audio
settings as a plain dict while the model code reads them as attributes, so
they are wrapped in an attribute-dict here; no value is added or changed.
"""
from __future__ import annotations

import os

from cli import ToolError
from common import claim_gpu, load_audio, log, release_gpu, require_file

MODEL_SR = 16000
GPU_NEED_GB = 19.0
DEFAULT_MAX_SECONDS = 240.0
INSTRUMENTAL = "[Instrumental]"

PROMPTS = {
    "caption": (
        "Describe this music in one paragraph of at most 80 words: genre, mood, "
        "instrumentation, tempo feel, production and vocal style. Do not state BPM, key, "
        "time signature or chords, and do not quote lyrics."),
    "tags": (
        "Give comma-separated tags for this music covering genre, mood, vocal or "
        "instrumental, instruments and tempo feel. Output only the tags on one line, with "
        "no labels."),
    "lyrics": (
        "Transcribe the sung lyrics exactly as heard, one line per sung line. Do not add "
        f"section labels. If nothing is sung, answer exactly: {INSTRUMENTAL}"),
}


class _AttrDict(dict):
    """A dict whose keys also read as attributes; missing keys stay missing."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def _load(model_dir: str):
    import torch
    from transformers import AutoConfig, AutoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    processor = AutoProcessor.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True)
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    if isinstance(config.audio_config, dict):
        config.audio_config = _AttrDict(config.audio_config)
    model_class = get_class_from_dynamic_module(
        "modeling_moss_music.MossMusicModel", model_dir, local_files_only=True)
    model = model_class.from_pretrained(
        model_dir, config=config, local_files_only=True, torch_dtype=torch.bfloat16)
    return processor, model.to("cuda").eval()


def _ask(processor, model, samples, prompt: str, max_new_tokens: int) -> str:
    import torch

    inputs = processor(text=prompt, audios=[samples])
    inputs = {key: value.to("cuda") for key, value in inputs.items()}
    inputs["audio_input_mask"] = inputs["input_ids"] == processor.audio_token_id
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_len = inputs["input_ids"].shape[1]
    new_tokens = output[0][prompt_len:] if output.shape[1] > prompt_len else output[0]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()


def run(payload: dict) -> dict:
    model_dir = require_file(payload.get("model"), "music model folder")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise ToolError("music_caption needs a non-empty 'files' list")
    tasks = payload.get("tasks") or ["caption", "tags"]
    unknown = [task for task in tasks if task not in PROMPTS]
    if unknown:
        raise ToolError(f"unknown task(s) {unknown}; choose from {sorted(PROMPTS)}")
    max_seconds = float(payload.get("max_seconds") or DEFAULT_MAX_SECONDS)
    claim_gpu(GPU_NEED_GB, "MOSS-Music")
    log("loading MOSS-Music")
    processor, model = _load(model_dir)
    results, failed = [], []
    try:
        for path in files:
            try:
                samples, rate = load_audio(
                    require_file(path, "audio file"), MODEL_SR, duration=max_seconds)
                entry = {"file": path, "heard_seconds": round(len(samples) / rate, 3)}
                for task in tasks:
                    log(f"{task}: {os.path.basename(str(path))}")
                    limit = 1024 if task == "lyrics" else 320
                    entry[task] = _ask(processor, model, samples, PROMPTS[task], limit)
                results.append(entry)
            except ToolError as exc:
                failed.append({"file": path, "reason": str(exc)})
    finally:
        del model
        release_gpu()
    return {"results": results, "failed": failed, "method": "MOSS-Music",
            "model": os.path.basename(os.path.normpath(model_dir)), "tasks": list(tasks),
            "max_seconds": max_seconds}
