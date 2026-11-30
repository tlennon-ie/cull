"""Speaker embeddings with a wespeaker ONNX model (audio environment only).

For each file, fixed-length windows are embedded and returned as unit
vectors. Deciding what the similarities MEAN — flagging likely outliers for a
person to check — happens in cull (``audio_speaker.py``), not here.

This is not diarization: a window with two overlapping voices still yields
one embedding. Nothing here can verify that a clip has a single speaker.
"""
from __future__ import annotations

import os

from cli import ToolError
from common import load_audio, log, require_file

SPEAKER_SR = 16000
DEFAULT_WINDOW_S = 3.0
DEFAULT_HOP_S = 1.5
MIN_WINDOW_S = 1.0


def _onnx_path(model: str) -> str:
    if os.path.isfile(model):
        return model
    candidates = sorted(f for f in os.listdir(model) if f.lower().endswith(".onnx"))
    if len(candidates) != 1:
        raise ToolError(
            f"expected exactly one .onnx file in the speaker model folder, found "
            f"{len(candidates)}")
    return os.path.join(model, candidates[0])


def _embed(session, input_name: str, window):
    import numpy as np
    import torch
    import torchaudio.compliance.kaldi as kaldi

    feats = kaldi.fbank(
        torch.from_numpy(window).unsqueeze(0) * 32768, num_mel_bins=80, frame_length=25,
        frame_shift=10, dither=0.0, sample_frequency=SPEAKER_SR, window_type="hamming",
        use_energy=False)
    feats = feats - feats.mean(dim=0, keepdim=True)
    vector = session.run(None, {input_name: feats.unsqueeze(0).numpy()})[0][0]
    norm = float(np.linalg.norm(vector))
    return (vector / norm) if norm > 0 else vector


def embed_file(session, input_name: str, path: str, window_s: float, hop_s: float) -> dict:
    samples, rate = load_audio(path, SPEAKER_SR)
    size, hop = int(window_s * rate), int(hop_s * rate)
    windows = []
    for start in range(0, max(len(samples) - int(MIN_WINDOW_S * rate), 1), hop):
        chunk = samples[start:start + size]
        if len(chunk) < int(MIN_WINDOW_S * rate):
            break
        windows.append({
            "start_s": round(start / rate, 3), "end_s": round((start + len(chunk)) / rate, 3),
            "rms": round(float((chunk ** 2).mean() ** 0.5), 5),
            "embedding": [round(float(v), 6) for v in _embed(session, input_name, chunk)],
        })
    return {"file": path, "duration_s": round(len(samples) / rate, 3), "windows": windows}


def run(payload: dict) -> dict:
    import onnxruntime as ort

    onnx = _onnx_path(require_file(payload.get("model"), "speaker model"))
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise ToolError("speaker needs a non-empty 'files' list")
    window_s = float(payload.get("window_s") or DEFAULT_WINDOW_S)
    hop_s = float(payload.get("hop_s") or DEFAULT_HOP_S)
    # CPU is plenty for a ResNet34 embedder and never competes for the GPU.
    session = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    results, failed = [], []
    for path in files:
        try:
            log(f"embed {os.path.basename(str(path))}")
            results.append(embed_file(
                session, input_name, require_file(path, "audio file"), window_s, hop_s))
        except ToolError as exc:
            failed.append({"file": path, "reason": str(exc)})
    return {"results": results, "failed": failed, "method": "wespeaker ONNX embeddings",
            "model": os.path.basename(onnx), "window_s": window_s, "hop_s": hop_s}
