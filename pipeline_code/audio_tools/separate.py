"""Vocal separation with Mel-Band RoFormer (audio environment only).

Writes the isolated vocals of each input as a 44.1 kHz stereo FLAC in
``out_dir``. Optional: it exists so lyric transcription can be tried on
vocals alone. Whether that actually helps is measured, not assumed.

The model class comes from the ``BS-RoFormer`` package; the weights are a
local ``.safetensors`` file and must match the class exactly (strict load) —
a mismatch is reported rather than loaded partially.
"""
from __future__ import annotations

import os

from cli import ToolError
from common import claim_gpu, load_audio, log, release_gpu, require_file

SEPARATION_SR = 44100
CHUNK = 352800          # 8 s at 44.1 kHz: the window the model was trained on
OVERLAP = 2
GPU_NEED_GB = 4.0
CONFIG = dict(
    dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1,
    freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8, attn_dropout=0.0,
    ff_dropout=0.0, flash_attn=True, dim_freqs_in=1025, sample_rate=SEPARATION_SR,
    stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048, stft_normalized=False,
    mask_estimator_depth=2, multi_stft_resolution_loss_weight=1.0,
    multi_stft_resolutions_window_sizes=(4096, 2048, 1024, 512, 256),
    multi_stft_hop_size=147, multi_stft_normalized=False,
)


def _load(weights: str):
    from bs_roformer import MelBandRoformer
    from safetensors.torch import load_file

    model = MelBandRoformer(**CONFIG).eval()
    state = {key: value.float() for key, value in load_file(weights).items()}
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ToolError(
            "the separation weights do not match the installed BS-RoFormer model class "
            "(see requirements-audio.txt for the pinned version): "
            + str(exc).splitlines()[0]) from exc
    return model.to("cuda")


def _window(fade: int):
    import torch

    window = torch.ones(CHUNK)
    window[:fade] = torch.linspace(0, 1, fade)
    window[-fade:] = torch.linspace(1, 0, fade)
    return window


def separate_vocals(model, stereo):
    """Overlap-add the model over ``stereo`` (2, N) -> vocals (2, N)."""
    import torch
    import torch.nn.functional as F

    total = stereo.shape[1]
    step, fade = CHUNK // OVERLAP, CHUNK // 10
    window = _window(fade)
    vocals = torch.zeros_like(stereo)
    weight = torch.zeros_like(stereo)
    for start in range(0, total, step):
        part = stereo[:, start:start + CHUNK]
        length = part.shape[1]
        if length < CHUNK:
            part = F.pad(part, (0, CHUNK - length))
        with torch.no_grad():
            out = model(part.unsqueeze(0).to("cuda"))[0].float().cpu()
        current = window.clone()
        if start == 0:
            current[:fade] = 1
        if start + CHUNK >= total:
            current[-fade:] = 1
        vocals[:, start:start + length] += out[:, :length] * current[:length]
        weight[:, start:start + length] += current[:length]
    return vocals / weight.clamp(min=1e-8)


def run(payload: dict) -> dict:
    import numpy as np
    import soundfile as sf
    import torch

    weights = require_file(payload.get("model"), "separation weights")
    files = payload.get("files")
    out_dir = payload.get("out_dir")
    if not isinstance(files, list) or not files or not isinstance(out_dir, str):
        raise ToolError("separate needs a non-empty 'files' list and an 'out_dir'")
    os.makedirs(out_dir, exist_ok=True)
    claim_gpu(GPU_NEED_GB, "Mel-Band RoFormer")
    log("loading Mel-Band RoFormer")
    model = _load(weights)
    results, failed = [], []
    try:
        for path in files:
            try:
                samples, _ = load_audio(require_file(path, "audio file"), SEPARATION_SR,
                                        mono=False)
                if samples.ndim == 1:
                    samples = np.stack([samples, samples])
                dest = os.path.join(
                    out_dir, os.path.splitext(os.path.basename(path))[0] + ".vocals.flac")
                if os.path.exists(dest):
                    raise ToolError(f"refusing to overwrite {os.path.basename(dest)}")
                log(f"separate {os.path.basename(path)}")
                vocals = separate_vocals(model, torch.from_numpy(samples[:2].copy()).float())
                sf.write(dest, vocals.numpy().T, SEPARATION_SR, format="FLAC")
                results.append({
                    "file": path, "vocals": dest,
                    "duration_s": round(samples.shape[1] / SEPARATION_SR, 3),
                    "vocal_rms": round(float(vocals.pow(2).mean().sqrt()), 5),
                    "mix_rms": round(float(np.sqrt((samples ** 2).mean())), 5),
                })
            except ToolError as exc:
                failed.append({"file": path, "reason": str(exc)})
    finally:
        del model
        release_gpu()
    return {"results": results, "failed": failed, "method": "Mel-Band RoFormer",
            "model": os.path.basename(weights)}
