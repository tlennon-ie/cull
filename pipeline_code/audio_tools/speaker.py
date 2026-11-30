"""Speaker embeddings (audio environment only).

Two local models are supported: a wespeaker ONNX export (``.onnx``) and a
speechbrain ECAPA-TDNN checkpoint (``embedding_model.ckpt``). Their cosine
scales differ, so thresholds calibrated for one do not carry to the other.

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


def _model_file(model: str) -> str:
    """The single ``.onnx`` or ``.ckpt`` file a speaker model path refers to."""
    if os.path.isfile(model):
        return model
    candidates = sorted(f for f in os.listdir(model) if f.lower().endswith((".onnx", ".ckpt")))
    if len(candidates) != 1:
        raise ToolError(
            f"expected exactly one .onnx or .ckpt file in the speaker model folder, found "
            f"{len(candidates)}")
    return os.path.join(model, candidates[0])


class _Wespeaker:
    method = "wespeaker ONNX embeddings"

    def __init__(self, path: str) -> None:
        import onnxruntime as ort

        # CPU is plenty for a ResNet34 embedder and never competes for the GPU.
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, window):
        return _embed(self.session, self.input_name, window)


class _Ecapa:
    """speechbrain ECAPA-TDNN (the spkrec-ecapa-voxceleb architecture)."""

    method = "ECAPA-TDNN embeddings (speechbrain)"

    def __init__(self, path: str) -> None:
        import torch
        try:
            from speechbrain.lobes.features import Fbank
            from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
            from speechbrain.processing.features import InputNormalization
        except ImportError as exc:
            raise ToolError("an ECAPA checkpoint needs the 'speechbrain' package in the "
                            "audio environment") from exc
        self.model = ECAPA_TDNN(
            input_size=80, channels=[1024, 1024, 1024, 1024, 3072],
            kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
            attention_channels=128, lin_neurons=192)
        state = torch.load(path, map_location="cpu", weights_only=True)
        try:
            self.model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ToolError("the ECAPA checkpoint does not match the spkrec-ecapa-voxceleb "
                            "architecture: " + str(exc).splitlines()[0]) from exc
        self.model.eval()
        self.fbank = Fbank(n_mels=80)
        self.norm = InputNormalization(norm_type="sentence", std_norm=False)

    def embed(self, window):
        import numpy as np
        import torch

        with torch.no_grad():
            feats = self.norm(self.fbank(torch.from_numpy(window).unsqueeze(0)), torch.ones(1))
            vector = self.model(feats).squeeze().numpy()
        norm = float(np.linalg.norm(vector))
        return (vector / norm) if norm > 0 else vector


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


def embed_file(embedder, path: str, window_s: float, hop_s: float) -> dict:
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
            "embedding": [round(float(v), 6) for v in embedder.embed(chunk)],
        })
    return {"file": path, "duration_s": round(len(samples) / rate, 3), "windows": windows}


def run(payload: dict) -> dict:
    model_file = _model_file(require_file(payload.get("model"), "speaker model"))
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise ToolError("speaker needs a non-empty 'files' list")
    window_s = float(payload.get("window_s") or DEFAULT_WINDOW_S)
    hop_s = float(payload.get("hop_s") or DEFAULT_HOP_S)
    embedder = _Ecapa(model_file) if model_file.lower().endswith(".ckpt") \
        else _Wespeaker(model_file)
    results, failed = [], []
    for path in files:
        try:
            log(f"embed {os.path.basename(str(path))}")
            results.append(embed_file(
                embedder, require_file(path, "audio file"), window_s, hop_s))
        except ToolError as exc:
            failed.append({"file": path, "reason": str(exc)})
    return {"results": results, "failed": failed, "method": embedder.method,
            "model": os.path.basename(model_file), "window_s": window_s, "hop_s": hop_s}
