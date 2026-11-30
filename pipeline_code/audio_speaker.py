"""Flag clips that may not be the same speaker as the rest of a speech set.

Input: unit-length speaker embeddings for fixed windows of each clip (from
the ``speaker`` audio tool). Each clip's windows are averaged into a centroid
and compared with the set:

  * ``clip_similarity``   — cosine of the clip's centroid to the set's
                            reference voice (the centroid of all clips).
  * ``window_spread``     — the lowest cosine between any two windows of
                            the clip; a low value means the voice changes
                            inside the clip. (Pairwise, because comparing
                            windows with the clip's own average hides a
                            second voice that is part of that average.)

A clip is FLAGGED for a person to listen to when either falls below its
threshold. That is all this does:

  * It is not diarization. Two people talking over each other still yield
    one embedding per window, so overlapping voices can be missed.
  * A clip that is not flagged is NOT verified single-speaker.
  * The default thresholds are starting points, not calibrated values; the
    report includes the distribution so they can be set from real samples.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Uncalibrated starting points; tune on real clips of the target voice.
DEFAULT_CLIP_THRESHOLD: float = 0.45
DEFAULT_WINDOW_THRESHOLD: float = 0.30
# Quiet windows carry no voice; their embeddings are noise.
MIN_WINDOW_RMS: float = 0.005
NOT_VERIFIED: str = (
    "Outlier check only: not diarization, may miss overlapping voices. Clips that are "
    "not flagged are NOT verified single-speaker."
)


@dataclass(frozen=True)
class ClipScore:
    """One clip's similarity to the set and its internal consistency."""

    file: str
    windows: int
    clip_similarity: float | None
    window_spread: float | None
    flagged: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file, "windows": self.windows,
            "clip_similarity": self.clip_similarity, "window_spread": self.window_spread,
            "flagged": self.flagged, "reasons": list(self.reasons),
        }


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def _voiced(windows: list[dict[str, Any]]) -> np.ndarray:
    rows = [w["embedding"] for w in windows if float(w.get("rms", 1.0)) >= MIN_WINDOW_RMS]
    return np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 0))


def score_clips(
    clips: list[dict[str, Any]], *, clip_threshold: float = DEFAULT_CLIP_THRESHOLD,
    window_threshold: float = DEFAULT_WINDOW_THRESHOLD,
) -> list[ClipScore]:
    """Score every clip against the set (see module docstring)."""
    voiced = {clip["file"]: _voiced(clip.get("windows", [])) for clip in clips}
    centroids = {f: _unit(m.mean(axis=0)) for f, m in voiced.items() if m.size}
    reference = _unit(np.mean(list(centroids.values()), axis=0)) if centroids else None
    scores: list[ClipScore] = []
    for clip in clips:
        name, matrix = clip["file"], voiced[clip["file"]]
        if not matrix.size or reference is None:
            scores.append(ClipScore(name, 0, None, None, True, ("no voiced audio to compare",)))
            continue
        similarity = float(centroids[name] @ reference)
        spread = float((matrix @ matrix.T).min())
        reasons = []
        if len(centroids) > 1 and similarity < clip_threshold:
            reasons.append(f"voice differs from the rest of the set ({similarity:.2f})")
        if len(matrix) > 1 and spread < window_threshold:
            reasons.append(f"voice changes within the clip ({spread:.2f})")
        scores.append(ClipScore(name, len(matrix), round(similarity, 4), round(spread, 4),
                                bool(reasons), tuple(reasons)))
    return scores


def summarize(scores: list[ClipScore], *, clip_threshold: float, window_threshold: float) -> dict:
    """Report with the similarity distribution, for setting thresholds."""
    similarities = [s.clip_similarity for s in scores if s.clip_similarity is not None]
    spreads = [s.window_spread for s in scores if s.window_spread is not None]

    def spread_of(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        return {name: round(float(np.percentile(values, q)), 4)
                for name, q in (("min", 0), ("p10", 10), ("median", 50), ("max", 100))}

    return {
        "clips": len(scores),
        "flagged_count": sum(1 for s in scores if s.flagged),
        "flagged": [s.to_dict() for s in scores if s.flagged],
        "clip_similarity": spread_of(similarities),
        "window_spread": spread_of(spreads),
        "thresholds": {"clip": clip_threshold, "window": window_threshold,
                       "calibrated": False},
        "scores": [s.to_dict() for s in scores],
        "caveat": NOT_VERIFIED,
    }


__all__ = [
    "DEFAULT_CLIP_THRESHOLD", "DEFAULT_WINDOW_THRESHOLD", "NOT_VERIFIED", "ClipScore",
    "score_clips", "summarize",
]
