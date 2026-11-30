"""Caption provenance — who wrote the ``<stem>.txt`` beside a media file.

A training caption and a scraped generation prompt look identical on disk.
This module records which one a sidecar is, in ``<stem>.caption.json`` next to
the media file::

    {"source": "vlm", "profile": "natural_language", "model": "qwen3-vl", "reviewed": false}

``source`` is one of ``cull_dataset.CAPTION_SOURCES``:

  * ``vlm``           — written by a vision/audio model
  * ``source_prompt`` — the generation prompt a scraper captured
  * ``human``         — typed or edited by a person
  * ``asr``           — speech recognition output
  * ``sidecar``       — came with the file (user folder); origin unknown

Libraries sorted before this module existed have no record; :func:`resolve`
then infers ``vlm`` only when the text equals the caption stored in the
``.vision.json`` audit record, and otherwise reports ``sidecar`` (unknown).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from cull_dataset import CAPTION_SOURCES
from pipeline_logging import get_logger

logger = get_logger(__name__)

SUFFIX: str = ".caption.json"
UNKNOWN_SOURCE: str = "sidecar"


@dataclass(frozen=True)
class CaptionProvenance:
    """Origin of one caption sidecar."""

    source: str
    profile: str | None = None
    model: str | None = None
    reviewed: bool = False
    # The text a re-caption replaced (e.g. the scraped prompt), kept so
    # re-captioning never destroys what the source provided.
    replaced_text: str | None = None
    # Timestamps (seconds) of the video frames a model caption was written
    # from, so a reviewer can see exactly what the model was shown.
    frames_s: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.source not in CAPTION_SOURCES:
            raise ValueError(
                f"caption source must be one of {list(CAPTION_SOURCES)}, got {self.source!r}"
            )


def provenance_path(media_path: Path) -> Path:
    """``<stem>.caption.json`` beside ``media_path``."""
    return media_path.with_name(f"{media_path.stem}{SUFFIX}")


def _optional_str(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _times(value: Any) -> tuple[float, ...] | None:
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return None
    return tuple(float(v) for v in value)


def read_provenance(media_path: Path) -> CaptionProvenance | None:
    """Return the recorded provenance, or ``None`` if absent or unreadable."""
    path = provenance_path(media_path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CaptionProvenance(
            source=payload["source"],
            profile=_optional_str(payload.get("profile")),
            model=_optional_str(payload.get("model")),
            reviewed=payload.get("reviewed") is True,
            replaced_text=_optional_str(payload.get("replaced_text")),
            frames_s=_times(payload.get("frames_s")),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("ignoring unreadable caption provenance %s: %s", path, exc)
        return None


def write_provenance(media_path: Path, provenance: CaptionProvenance) -> None:
    """Atomically write the provenance sidecar for ``media_path``."""
    path = provenance_path(media_path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(asdict(provenance), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    os.replace(tmp, path)


def mark_reviewed(media_path: Path, *, edited: bool) -> CaptionProvenance:
    """Record a human review of the caption beside ``media_path``.

    ``edited=True`` means the person changed the text, so the source becomes
    ``human``; an approval without edits keeps the original source.
    """
    current = read_provenance(media_path) or CaptionProvenance(source=UNKNOWN_SOURCE)
    updated = replace(current, reviewed=True, source="human" if edited else current.source)
    write_provenance(media_path, updated)
    return updated


def resolve(
    media_path: Path, caption: str, vision_meta: dict[str, Any] | None,
) -> CaptionProvenance:
    """Recorded provenance, else the best honest inference (see module doc)."""
    recorded = read_provenance(media_path)
    if recorded is not None:
        return recorded
    model_caption = (vision_meta or {}).get("caption")
    if isinstance(model_caption, str) and model_caption.strip() \
            and model_caption.strip() == caption.strip():
        return CaptionProvenance(source="vlm")
    return CaptionProvenance(source=UNKNOWN_SOURCE)


__all__ = [
    "SUFFIX", "UNKNOWN_SOURCE", "CaptionProvenance", "provenance_path",
    "read_provenance", "write_provenance", "mark_reviewed", "resolve",
]
