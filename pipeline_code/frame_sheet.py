"""Several frames of a clip, for judging and captioning it honestly.

One frame of a video can be a blur, a fade or a cut — and a caption written
from one frame has to invent the motion. This module provides:

  * :func:`sample_times`  — evenly spaced timestamps inside a clip (pure).
  * :func:`extract_frames` — the frames at those timestamps, via the ffmpeg
    binary (temporary JPEGs the caller removes with :func:`cleanup`).
  * :func:`contact_sheet` — several frames tiled in reading order into ONE
    image, so a single-image classifier sees the clip across time.
"""
from __future__ import annotations

import io
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

from PIL import Image

import media_probe
from pipeline_logging import get_logger

logger = get_logger(__name__)

DEFAULT_FRAMES: int = 4
MAX_FRAMES: int = 9
_TMP_PREFIX: str = "cull_sheet_"
_EXTRACT_TIMEOUT_S: int = 120
_SHEET_CELL: int = 512


def sample_times(duration_s: float, count: int) -> list[float]:
    """``count`` timestamps at the centres of equal slices of the clip.

    Centres (not edges) avoid the first/last frame, which are the likeliest to
    be a fade or a cut.
    """
    count = max(1, min(int(count), MAX_FRAMES))
    if duration_s <= 0:
        return [0.0]
    return [round(duration_s * (index + 0.5) / count, 3) for index in range(count)]


def extract_frames(video: Path, times: Sequence[float]) -> list[Path]:
    """JPEG frames of ``video`` at ``times`` (seconds), in order.

    Returns only the frames that could be extracted (possibly none). The
    files live in a temporary directory; pass them to :func:`cleanup`.
    """
    ffmpeg = media_probe.ffmpeg_path()
    if ffmpeg is None:
        logger.warning("ffmpeg not found; cannot extract frames from %s", video.name)
        return []
    out_dir = Path(tempfile.mkdtemp(prefix=_TMP_PREFIX))
    frames: list[Path] = []
    for index, moment in enumerate(times):
        dest = out_dir / f"frame_{index:02d}.jpg"
        command = [ffmpeg, "-v", "error", "-y", "-ss", f"{moment:.3f}", "-i", str(video),
                   "-frames:v", "1", "-q:v", "3", str(dest)]
        try:
            subprocess.run(command, capture_output=True, timeout=_EXTRACT_TIMEOUT_S, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("frame at %.3fs failed for %s: %s", moment, video.name, exc)
            continue
        if dest.is_file() and dest.stat().st_size > 0:
            frames.append(dest)
    if not frames:
        shutil.rmtree(out_dir, ignore_errors=True)
    return frames


def cleanup(frames: Sequence[Path]) -> None:
    """Remove frames written by :func:`extract_frames` (and their temp dir)."""
    for parent in {frame.parent for frame in frames}:
        if parent.name.startswith(_TMP_PREFIX):
            shutil.rmtree(parent, ignore_errors=True)


def contact_sheet(frames: Sequence[Path]) -> bytes:
    """JPEG bytes of ``frames`` tiled left-to-right, top-to-bottom.

    Raises:
        ValueError: no frames were given.
        OSError: a frame could not be read.
    """
    if not frames:
        raise ValueError("no frames to tile")
    images = []
    for path in frames:
        with Image.open(path) as img:
            frame = img.convert("RGB")
            frame.thumbnail((_SHEET_CELL, _SHEET_CELL))
            images.append(frame)
    columns = math.ceil(math.sqrt(len(images)))
    rows = math.ceil(len(images) / columns)
    cell_w = max(img.width for img in images)
    cell_h = max(img.height for img in images)
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "black")
    for index, img in enumerate(images):
        sheet.paste(img, ((index % columns) * cell_w, (index // columns) * cell_h))
    buffer = io.BytesIO()
    sheet.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


__all__ = ["DEFAULT_FRAMES", "MAX_FRAMES", "sample_times", "extract_frames", "cleanup",
           "contact_sheet"]
