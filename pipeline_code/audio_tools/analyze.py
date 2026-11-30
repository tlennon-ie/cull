"""Signal analysis with librosa — duration, tempo and key. No model.

Everything here is a MEASUREMENT or a labelled ESTIMATE:

  * ``duration_s`` — from the number of decoded samples, exact.
  * ``bpm``        — a beat-tracker estimate. Trackers commonly lock onto half
                     or double the felt tempo, so both alternatives are
                     returned and the value is flagged as such.
  * ``keyscale``   — the best match of the averaged chroma against the
                     Krumhansl major/minor key profiles, with its correlation
                     and the runner-up. A weak or close match is flagged.
"""
from __future__ import annotations

import os

from cli import ToolError
from common import load_audio, log, require_file

ANALYSIS_SR = 22050
# Krumhansl-Kessler key profiles (major, minor), starting at the tonic.
_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
_NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_WEAK_KEY_R = 0.5
_CLOSE_KEY_MARGIN = 0.05


def _key(chroma_mean) -> dict:
    import numpy as np

    scored = []
    for shift in range(12):
        for profile, mode in ((_MAJOR, "major"), (_MINOR, "minor")):
            r = float(np.corrcoef(np.roll(np.array(profile), shift), chroma_mean)[0, 1])
            scored.append((r, f"{_NOTES[shift]} {mode}"))
    scored.sort(reverse=True)
    (best_r, best), (next_r, runner_up) = scored[0], scored[1]
    return {
        "keyscale": best, "key_correlation": round(best_r, 3),
        "key_runner_up": runner_up, "key_runner_up_correlation": round(next_r, 3),
        "key_uncertain": bool(best_r < _WEAK_KEY_R or best_r - next_r < _CLOSE_KEY_MARGIN),
    }


def analyze_file(path: str) -> dict:
    import librosa
    import numpy as np

    samples, rate = load_audio(path, ANALYSIS_SR)
    if samples.size == 0:
        raise ToolError(f"{os.path.basename(path)} decoded to no audio")
    result = {"file": path, "duration_s": round(samples.size / rate, 3),
              "method": f"librosa {librosa.__version__}"}
    tempo, beats = librosa.beat.beat_track(y=samples, sr=rate)
    bpm = float(np.atleast_1d(tempo)[0])
    if bpm > 0 and len(beats) >= 8:
        result.update(bpm=round(bpm, 1), bpm_half=round(bpm / 2, 1),
                      bpm_double=round(bpm * 2, 1), bpm_may_be_half_or_double=True)
    else:
        result["bpm"] = None  # no steady beat found: leave it empty, do not guess
    chroma = librosa.feature.chroma_cqt(y=samples, sr=rate).mean(axis=1)
    if float(np.ptp(chroma)) > 0:
        result.update(_key(chroma), key_is_estimate=True)
    else:
        result["keyscale"] = None
    return result


def run(payload: dict) -> dict:
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise ToolError("analyze needs a non-empty 'files' list")
    results, failed = [], []
    for path in files:
        try:
            log(f"analyze {os.path.basename(str(path))}")
            results.append(analyze_file(require_file(path, "audio file")))
        except ToolError as exc:
            failed.append({"file": path, "reason": str(exc)})
    return {"results": results, "failed": failed}
