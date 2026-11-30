"""Non-destructive clip creation with ffmpeg: trim, fps conversion, frame snap,
scene split — always with audio kept in sync and muxed into the clip.

Sources are only ever read. Every derived clip is written to a caller-chosen
derived/export directory with a ``<stem>.clip.json`` record of where it came
from (source name + sha256, cut-in / cut-out times, source and target fps,
frame count, how it was made), so a clip can always be traced and re-cut.

What this module will NOT do: pad a clip with repeated frames to reach a grid
point, or time-stretch video/audio to change its length. fps conversion drops
or repeats frames at the same duration; trimming only shortens.

After encoding, the output is measured again with :mod:`media_probe` and
rejected unless the frame count and frame rate are exactly what was asked for
and, when the source had sound, an audio stream is present.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import media_probe
from cull_dataset import sha256_file
from media_probe import MediaInfo
from pipeline_logging import get_logger

logger = get_logger(__name__)

RECORD_SUFFIX: str = ".clip.json"
CLIP_EXT: str = ".mp4"
ENCODE_TIMEOUT_S: int = 1800
DEFAULT_SCENE_THRESHOLD: float = 0.4
DEFAULT_MIN_SCENE_S: float = 1.0
# Visually near-lossless H.264 + AAC: a frame-accurate cut or an fps change
# cannot be done without re-encoding.
_VIDEO_ARGS: tuple[str, ...] = ("-c:v", "libx264", "-preset", "medium", "-crf", "17",
                                "-pix_fmt", "yuv420p")
_AUDIO_ARGS: tuple[str, ...] = ("-c:a", "aac", "-b:a", "192k")
_PTS_RE = re.compile(r"pts_time:([0-9.]+)")


class ClipDeriveError(RuntimeError):
    """A clip could not be created or did not come out as specified."""


@dataclass(frozen=True)
class ClipSpec:
    """One clip to cut from ``source``: ``frame_count`` frames at ``fps`` from ``start_s``."""

    source: Path
    frame_count: int
    fps: Fraction
    start_s: float = 0.0
    keep_audio: bool = True

    @property
    def duration(self) -> Fraction:
        return Fraction(self.frame_count) / self.fps

    @property
    def end_s(self) -> float:
        return round(self.start_s + float(self.duration), 6)


@dataclass(frozen=True)
class DerivedClip:
    """A written clip, its measured properties and its provenance record."""

    path: Path
    info: MediaInfo
    record: dict[str, Any]


def _rate(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def build_command(ffmpeg: str, spec: ClipSpec, dest: Path, *, with_audio: bool) -> list[str]:
    """The ffmpeg command for ``spec`` (pure — nothing is run)."""
    duration = f"{float(spec.duration):.6f}"
    command = [ffmpeg, "-v", "error", "-y"]
    if spec.start_s > 0:
        command += ["-ss", f"{spec.start_s:.6f}"]
    command += ["-i", str(spec.source), "-map", "0:v:0"]
    if with_audio:
        command += ["-map", "0:a:0"]
    command += ["-vf", f"fps={_rate(spec.fps)}", "-frames:v", str(spec.frame_count),
                *_VIDEO_ARGS]
    # Video length is set by the frame count alone (a global -t would drop a
    # frame on sources whose video stream does not start at exactly 0). Audio
    # is trimmed - never stretched - to the same duration.
    command += ["-af", f"atrim=duration={duration}", *_AUDIO_ARGS] if with_audio else ["-an"]
    command += ["-map_metadata", "-1", "-movflags", "+faststart", str(dest)]
    return command


def is_conforming(info: MediaInfo, spec: ClipSpec) -> bool:
    """True when the source already IS the requested clip (copy, no re-encode)."""
    return (
        spec.start_s == 0
        and info.fps == spec.fps
        and info.frame_count == spec.frame_count
        and info.path.suffix.lower() == CLIP_EXT
    )


def _record(spec: ClipSpec, source_info: MediaInfo, method: str) -> dict[str, Any]:
    return {
        "source": spec.source.name,
        "source_sha256": sha256_file(spec.source),
        "start_s": round(spec.start_s, 6),
        "end_s": spec.end_s,
        "source_fps": source_info.fps_float,
        "source_frame_count": source_info.frame_count,
        "fps": round(float(spec.fps), 6),
        "frame_count": spec.frame_count,
        "has_audio": source_info.has_audio and spec.keep_audio,
        "method": method,
    }


def _verify(dest: Path, spec: ClipSpec, expect_audio: bool) -> MediaInfo:
    info = media_probe.probe(dest)
    if info is None:
        raise ClipDeriveError(f"derived clip {dest.name} could not be measured")
    if info.frame_count != spec.frame_count or info.fps != spec.fps:
        raise ClipDeriveError(
            f"derived clip {dest.name} has {info.frame_count} frame(s) at "
            f"{info.fps_float} fps; wanted {spec.frame_count} at {float(spec.fps):g}")
    if expect_audio and not info.has_audio:
        raise ClipDeriveError(f"derived clip {dest.name} lost its audio track")
    return info


def derive_clip(spec: ClipSpec, dest: Path, *, source_info: MediaInfo | None = None) -> DerivedClip:
    """Write the clip ``spec`` describes to ``dest`` (source untouched).

    A source that already matches is copied byte for byte; otherwise it is
    re-encoded. The result is measured and must match ``spec`` exactly.

    Raises:
        ClipDeriveError: no ffmpeg/ffprobe, the source cannot be measured, the
            encode failed, or the output does not match the spec. A partial
            output file is removed.
    """
    info = source_info or media_probe.probe(spec.source)
    if info is None or not info.has_video:
        raise ClipDeriveError(f"{spec.source.name} could not be measured as a video")
    with_audio = info.has_audio and spec.keep_audio
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if is_conforming(info, spec) and (with_audio or not info.has_audio):
            shutil.copyfile(spec.source, dest)
            method = "copy"
        else:
            _encode(spec, dest, with_audio)
            method = "reencode"
        measured = _verify(dest, spec, with_audio)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return DerivedClip(path=dest, info=measured, record=_record(spec, info, method))


def _encode(spec: ClipSpec, dest: Path, with_audio: bool) -> None:
    ffmpeg = media_probe.ffmpeg_path()
    if ffmpeg is None:
        raise ClipDeriveError("ffmpeg not found; install ffmpeg to create clips")
    command = build_command(ffmpeg, spec, dest, with_audio=with_audio)
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=ENCODE_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ClipDeriveError(f"ffmpeg failed for {spec.source.name}: {exc}") from exc
    if result.returncode != 0:
        raise ClipDeriveError(
            f"ffmpeg failed for {spec.source.name}: {result.stderr.strip()[-300:]}")


def write_record(clip_path: Path, record: dict[str, Any]) -> Path:
    """Write ``<stem>.clip.json`` beside ``clip_path`` and return its path."""
    path = clip_path.with_name(f"{clip_path.stem}{RECORD_SUFFIX}")
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
    return path


# ── Scene split ──────────────────────────────────────────────────────────────


def detect_scene_cuts(source: Path, threshold: float = DEFAULT_SCENE_THRESHOLD) -> list[float]:
    """Timestamps (seconds) where ffmpeg's scene score exceeds ``threshold``.

    Raises:
        ClipDeriveError: ffmpeg is missing or the analysis failed.
    """
    ffmpeg = media_probe.ffmpeg_path()
    if ffmpeg is None:
        raise ClipDeriveError("ffmpeg not found; install ffmpeg to detect scenes")
    command = [ffmpeg, "-v", "info", "-i", str(source), "-map", "0:v:0", "-an",
               "-vf", f"select='gt(scene,{threshold:g})',showinfo", "-f", "null", "-"]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=ENCODE_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ClipDeriveError(f"scene detection failed for {source.name}: {exc}") from exc
    if result.returncode != 0:
        raise ClipDeriveError(
            f"scene detection failed for {source.name}: {result.stderr.strip()[-300:]}")
    return sorted({float(match) for match in _PTS_RE.findall(result.stderr)})


def scene_segments(
    cuts: list[float], duration_s: float, min_seconds: float = DEFAULT_MIN_SCENE_S,
) -> list[tuple[float, float]]:
    """``(start, end)`` spans between cuts, dropping spans under ``min_seconds`` (pure)."""
    edges = [0.0, *[c for c in sorted(cuts) if 0 < c < duration_s], duration_s]
    spans = list(zip(edges, edges[1:]))
    return [(start, end) for start, end in spans if end - start >= min_seconds]


def split_scenes(
    source: Path, out_dir: Path, *,
    threshold: float = DEFAULT_SCENE_THRESHOLD, min_seconds: float = DEFAULT_MIN_SCENE_S,
) -> list[DerivedClip]:
    """Cut ``source`` into one clip per detected scene, each with a record.

    Clips keep the source frame rate and are named ``<stem>_s01.mp4``, … A
    source with no detected cut yields one clip of its whole length. Existing
    files in ``out_dir`` are never overwritten.
    """
    info = media_probe.probe(source)
    if info is None or not info.has_video or not info.fps or not info.duration_s:
        raise ClipDeriveError(f"{source.name} could not be measured as a video")
    segments = scene_segments(detect_scene_cuts(source, threshold), info.duration_s, min_seconds)
    clips: list[DerivedClip] = []
    for index, (start, end) in enumerate(segments, start=1):
        dest = out_dir / f"{source.stem}_s{index:02d}{CLIP_EXT}"
        if dest.exists():
            raise ClipDeriveError(f"refusing to overwrite {dest.name}")
        # One frame short of the span: the frame at a cut belongs to the next
        # scene, and container timestamps are not exact to the frame.
        frames = int(Fraction(end - start).limit_denominator(100000) * info.fps) - 1
        if frames < 1:
            continue
        spec = ClipSpec(source=source, frame_count=frames, fps=info.fps, start_s=start)
        clip = derive_clip(spec, dest, source_info=info)
        write_record(clip.path, clip.record)
        clips.append(clip)
    return clips


__all__ = [
    "RECORD_SUFFIX", "CLIP_EXT", "ClipDeriveError", "ClipSpec", "DerivedClip",
    "build_command", "is_conforming", "derive_clip", "write_record",
    "detect_scene_cuts", "scene_segments", "split_scenes",
]
