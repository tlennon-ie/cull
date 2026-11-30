"""Model-free audio segmentation: split long recordings at silences.

No voice-activity model is used. ffmpeg's ``silencedetect`` measures where
the signal stays below a noise floor; :func:`plan_segments` (pure) turns those
silences into segments within a minimum / maximum length; :func:`split_file`
cuts them losslessly to FLAC in a derived folder, each with a
``<stem>.clip.json`` record of its source (name + sha256), cut times and the
settings used. The source is only read.

Every setting is adjustable because no single threshold suits all recordings.
A stretch longer than ``max_seconds`` with no silence inside is cut at the
limit and flagged ``hard_cut`` so a reviewer can check the join — it is never
hidden.
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import media_probe
from cull_dataset import sha256_file
from pipeline_logging import get_logger

logger = get_logger(__name__)

RECORD_SUFFIX: str = ".clip.json"
SEGMENT_EXT: str = ".flac"
_TIMEOUT_S: int = 1800
_START_RE = re.compile(r"silence_start:\s*(-?[\d.]+)")
_END_RE = re.compile(r"silence_end:\s*(-?[\d.]+)")


class SegmentError(RuntimeError):
    """A recording could not be analysed or cut."""


@dataclass(frozen=True)
class SplitSettings:
    """Adjustable splitter settings.

    ``noise_db``: level below which audio counts as silence. ``min_silence_s``:
    how long it must stay there to be a split point. ``min_seconds`` /
    ``max_seconds``: bounds on a segment. ``pad_s``: silence kept at each edge.
    """

    noise_db: float = -40.0
    min_silence_s: float = 0.4
    min_seconds: float = 2.0
    max_seconds: float = 30.0
    pad_s: float = 0.1

    def __post_init__(self) -> None:
        if not (self.noise_db < 0 and self.min_silence_s > 0 and self.pad_s >= 0
                and 0 < self.min_seconds <= self.max_seconds):
            raise ValueError(
                "need noise_db < 0, min_silence_s > 0, pad_s >= 0 and "
                "0 < min_seconds <= max_seconds")


@dataclass(frozen=True)
class Segment:
    """One planned segment, in seconds of the source."""

    start_s: float
    end_s: float
    hard_cut: bool = False

    @property
    def duration_s(self) -> float:
        return round(self.end_s - self.start_s, 3)


# ── Planning (pure) ──────────────────────────────────────────────────────────


def _sounding_spans(
    duration_s: float, silences: list[tuple[float, float]], pad_s: float,
) -> list[tuple[float, float]]:
    """Stretches between silences, padded by ``pad_s`` and clipped to the file."""
    spans: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in sorted(silences):
        start, end = max(0.0, start), min(duration_s, end)
        if start > cursor:
            spans.append((max(0.0, cursor - pad_s), min(duration_s, start + pad_s)))
        cursor = max(cursor, end)
    if cursor < duration_s:
        spans.append((max(0.0, cursor - pad_s), duration_s))
    return [(a, b) for a, b in spans if b - a > 0]


def _merge_short(spans: list[tuple[float, float]], settings: SplitSettings) -> list[list[float]]:
    """Join a too-short span to its neighbour when the result stays within the maximum."""
    merged: list[list[float]] = []
    for start, end in spans:
        last = merged[-1] if merged else None
        short = (end - start) < settings.min_seconds or \
            (last is not None and (last[1] - last[0]) < settings.min_seconds)
        if last is not None and short and (end - last[0]) <= settings.max_seconds:
            last[1] = end
        else:
            merged.append([start, end])
    return merged


def plan_segments(
    duration_s: float, silences: list[tuple[float, float]], settings: SplitSettings,
) -> list[Segment]:
    """Segments of ``min_seconds``..``max_seconds`` cut at the given silences.

    Short stretches are merged with a neighbour where that fits; a stretch
    still shorter than the minimum is dropped; one longer than the maximum is
    cut at the limit and marked ``hard_cut``.
    """
    if duration_s <= 0:
        return []
    segments: list[Segment] = []
    for start, end in _merge_short(_sounding_spans(duration_s, silences, settings.pad_s), settings):
        cursor, pieces = start, []
        while end - cursor > settings.max_seconds:
            pieces.append((cursor, cursor + settings.max_seconds, True))
            cursor += settings.max_seconds
        pieces.append((cursor, end, bool(pieces)))
        segments += [
            Segment(round(a, 3), round(b, 3), hard)
            for a, b, hard in pieces if b - a >= settings.min_seconds
        ]
    return segments


# ── ffmpeg ───────────────────────────────────────────────────────────────────


def _ffmpeg() -> str:
    binary = media_probe.ffmpeg_path()
    if binary is None:
        raise SegmentError("ffmpeg not found; install ffmpeg to split audio")
    return binary


def detect_silences(audio: Path, settings: SplitSettings) -> list[tuple[float, float]]:
    """``(start, end)`` of every silence ffmpeg finds with ``settings``.

    Raises:
        SegmentError: ffmpeg is missing or the analysis failed.
    """
    command = [_ffmpeg(), "-hide_banner", "-nostats", "-i", str(audio), "-vn", "-af",
               f"silencedetect=noise={settings.noise_db:g}dB:d={settings.min_silence_s:g}",
               "-f", "null", "-"]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SegmentError(f"silence detection failed for {audio.name}: {exc}") from exc
    if result.returncode != 0:
        raise SegmentError(
            f"silence detection failed for {audio.name}: {result.stderr.strip()[-200:]}")
    starts = [float(v) for v in _START_RE.findall(result.stderr)]
    ends = [float(v) for v in _END_RE.findall(result.stderr)]
    # A silence still open at the end of the file has no silence_end line.
    ends += [float("inf")] * (len(starts) - len(ends))
    return list(zip(starts, ends))


def _cut(source: Path, dest: Path, segment: Segment) -> None:
    command = [_ffmpeg(), "-v", "error", "-y", "-i", str(source), "-vn",
               "-ss", f"{segment.start_s:.3f}", "-t", f"{segment.duration_s:.3f}",
               "-map_metadata", "-1", "-c:a", "flac", str(dest)]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SegmentError(f"could not cut {source.name}: {exc}") from exc
    if result.returncode != 0 or not dest.is_file():
        dest.unlink(missing_ok=True)
        raise SegmentError(f"could not cut {source.name}: {result.stderr.strip()[-200:]}")


def split_file(
    source: Path, out_dir: Path, settings: SplitSettings | None = None,
) -> list[dict[str, Any]]:
    """Cut ``source`` into FLAC segments in ``out_dir``; return their records.

    Segments are named ``<stem>_001.flac`` … and never overwrite a file.

    Raises:
        SegmentError: the recording cannot be measured, analysed or cut, or an
            output name is already taken.
    """
    settings = settings or SplitSettings()
    info = media_probe.probe(source)
    if info is None or not info.has_audio or not info.duration_s:
        raise SegmentError(f"{source.name} could not be measured as audio")
    silences = [(a, min(b, info.duration_s)) for a, b in detect_silences(source, settings)]
    segments = plan_segments(info.duration_s, silences, settings)
    digest = sha256_file(source)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for index, segment in enumerate(segments, start=1):
        dest = out_dir / f"{source.stem}_{index:03d}{SEGMENT_EXT}"
        if dest.exists():
            raise SegmentError(f"refusing to overwrite {dest.name}")
        _cut(source, dest, segment)
        record = {
            "clip": dest.name, "source": source.name, "source_sha256": digest,
            "start_s": segment.start_s, "end_s": segment.end_s,
            "duration_s": segment.duration_s, "hard_cut": segment.hard_cut,
            "method": "silence_split", "settings": asdict(settings),
        }
        dest.with_name(f"{dest.stem}{RECORD_SUFFIX}").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="\n")
        records.append(record)
    logger.info("split %s into %d segment(s)", source.name, len(records))
    return records


__all__ = [
    "RECORD_SUFFIX", "SEGMENT_EXT", "SegmentError", "SplitSettings", "Segment",
    "plan_segments", "detect_silences", "split_file",
]
