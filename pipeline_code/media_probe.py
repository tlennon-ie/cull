"""Measure video and audio files — never guess.

:func:`probe` returns a :class:`MediaInfo` whose every field was read from the
file by ``ffprobe`` (frames are COUNTED by decoding the stream headers, not
estimated from duration x fps). A field the tool could not determine is
``None``; a file that cannot be probed at all returns ``None``.

``ffprobe`` is looked up beside the ffmpeg binary the rest of cull uses
(``FFMPEG_BINARY`` / PATH / imageio-ffmpeg) and then on PATH. It is an
optional tool: without it :func:`probe` returns ``None`` and
:func:`ffprobe_path` says why, so callers can degrade clearly instead of
inventing metadata.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from pipeline_logging import get_logger

logger = get_logger(__name__)

PROBE_TIMEOUT_S: int = 120


@dataclass(frozen=True)
class MediaInfo:
    """Measured properties of one media file. ``None`` = not determined."""

    path: Path
    width: int | None = None
    height: int | None = None
    fps: Fraction | None = None
    frame_count: int | None = None
    duration_s: float | None = None
    has_video: bool = False
    has_audio: bool = False
    sample_rate: int | None = None
    channels: int | None = None
    video_codec: str | None = None
    audio_codec: str | None = None

    @property
    def fps_float(self) -> float | None:
        return round(float(self.fps), 6) if self.fps is not None else None

    def manifest_fields(self) -> dict[str, Any]:
        """The measured ``cull-dataset`` item fields; unknown ones are omitted."""
        fields: dict[str, Any] = {
            "width": self.width,
            "height": self.height,
            "fps": self.fps_float,
            "frame_count": self.frame_count,
            "duration_s": round(self.duration_s, 6) if self.duration_s is not None else None,
            "has_audio": self.has_audio if self.has_video else None,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
        }
        return {name: value for name, value in fields.items() if value is not None}


def ffmpeg_path() -> str | None:
    """The ffmpeg binary cull uses, or ``None`` when none is available."""
    try:
        import video_frames
        return video_frames._resolve_ffmpeg_bin()[0]
    except Exception as exc:  # noqa: BLE001 - optional module / lookup failure
        logger.debug("ffmpeg lookup failed: %s", exc)
        return shutil.which("ffmpeg")


def ffprobe_path() -> str | None:
    """``ffprobe`` beside the resolved ffmpeg binary, else on PATH, else ``None``."""
    ffmpeg = ffmpeg_path()
    if ffmpeg:
        sibling = Path(ffmpeg).with_name("ffprobe" + Path(ffmpeg).suffix)
        if sibling.is_file():
            return str(sibling)
    return shutil.which("ffprobe")


def _fraction(raw: Any) -> Fraction | None:
    """Parse ``"24000/1001"`` / ``"24"``; ``None`` for missing or ``0/0``."""
    try:
        value = Fraction(str(raw))
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def _positive_int(raw: Any) -> int | None:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _positive_float(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def parse_ffprobe(path: Path, payload: dict[str, Any]) -> MediaInfo:
    """Build a :class:`MediaInfo` from ``ffprobe -of json`` output (pure)."""
    streams = [s for s in payload.get("streams") or [] if isinstance(s, dict)]
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and (s.get("disposition") or {}).get("attached_pic") != 1), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    container = payload.get("format") or {}
    duration = _positive_float(container.get("duration"))
    if duration is None and video is not None:
        duration = _positive_float(video.get("duration"))
    if duration is None and audio is not None:
        duration = _positive_float(audio.get("duration"))
    return MediaInfo(
        path=path,
        width=_positive_int(video.get("width")) if video else None,
        height=_positive_int(video.get("height")) if video else None,
        fps=_fraction(video.get("avg_frame_rate")) or _fraction(video.get("r_frame_rate"))
        if video else None,
        # nb_read_frames is the counted value (-count_frames); nb_frames is the
        # container's own claim and is used only when counting was not possible.
        frame_count=(_positive_int(video.get("nb_read_frames"))
                     or _positive_int(video.get("nb_frames"))) if video else None,
        duration_s=duration,
        has_video=video is not None,
        has_audio=audio is not None,
        sample_rate=_positive_int(audio.get("sample_rate")) if audio else None,
        channels=_positive_int(audio.get("channels")) if audio else None,
        video_codec=video.get("codec_name") if video else None,
        audio_codec=audio.get("codec_name") if audio else None,
    )


def probe(path: Path) -> MediaInfo | None:
    """Measure ``path`` with ffprobe. ``None`` when it cannot be probed."""
    binary = ffprobe_path()
    if binary is None:
        logger.warning("ffprobe not found; cannot measure %s", path.name)
        return None
    command = [
        binary, "-v", "error", "-count_frames", "-show_streams", "-show_format",
        "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False)
        if result.returncode != 0:
            logger.warning("ffprobe failed for %s: %s", path.name, result.stderr.strip()[-300:])
            return None
        payload = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.warning("ffprobe failed for %s: %s", path.name, exc)
        return None
    info = parse_ffprobe(path, payload if isinstance(payload, dict) else {})
    return info if (info.has_video or info.has_audio) else None


__all__ = ["MediaInfo", "ffmpeg_path", "ffprobe_path", "parse_ffprobe", "probe"]
