"""The audio library — music tracks and speech clips for training datasets.

Audio does not go through the vision queue (there is nothing to classify
visually). It is ingested from the user's own folders into
``data/audio/<slug>/<source>/`` and exported from there::

    song.flac                 the audio, original bytes
    song.track.json           structured record (see :class:`TrackRecord`)
    song.txt                  description (music) or transcript (speech)
    song.caption.json         provenance of that text (caption_provenance)

Nothing about a track is ever invented. Lyrics, BPM, key, time signature and
language come ONLY from files the user supplied next to the audio:

    song.txt                  description / style text (speech: the transcript)
    song.lrc | song.lyrics.txt   lyrics (.lrc timestamps are stripped)
    song.meta.json            {"bpm": 92, "keyscale": "C major",
                               "timesignature": "4/4", "language": "en",
                               "instrumental": true}

Duration, sample rate and channels are measured at export time. Quality
checks (silence, peaks at full scale) are measured with ffmpeg when it is
available and recorded as flags, never used to silently drop a track.

Identical audio (same sha256) is ingested once. Sources are only read.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator

import caption_provenance
import media_probe
import paths
from cull_dataset import sha256_file
from pipeline_logging import get_logger

logger = get_logger(__name__)

AUDIO_EXT: tuple[str, ...] = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac")
ROLES: tuple[str, ...] = ("music", "speech")
RECORD_SUFFIX: str = ".track.json"
META_SUFFIX: str = ".meta.json"
LYRICS_SUFFIXES: tuple[str, ...] = (".lrc", ".lyrics.txt")
USER: str = "user"

SILENCE_NOISE_DB: int = -50
SILENCE_MIN_S: float = 0.5
MOSTLY_SILENT_RATIO: float = 0.5
FULL_SCALE_DB: float = -0.1
QUIET_MEAN_DB: float = -60.0
_ANALYZE_TIMEOUT_S: int = 600

_LRC_TIME_RE = re.compile(r"\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]")
_LRC_META_RE = re.compile(r"^\[(?:ar|ti|al|au|by|re|ve|length|offset|la|id):.*\]$", re.IGNORECASE)
_SOURCE_RE = re.compile(r"[a-z0-9_]{1,64}\Z")
_MEAN_RE = re.compile(r"mean_volume:\s*(-?[\d.]+|-inf) dB")
_MAX_RE = re.compile(r"max_volume:\s*(-?[\d.]+|-inf) dB")
_SILENCE_RE = re.compile(r"silence_duration:\s*([\d.]+)")


class AudioLibraryError(ValueError):
    """An audio-library request cannot be carried out. The message is client-safe."""


@dataclass(frozen=True)
class TrackRecord:
    """What is known about one track. Unknown fields stay ``None`` / empty.

    ``sources`` says where each supplied field came from (``"user"`` for a
    file beside the audio; later ``"analysis"`` / ``"asr"``).
    """

    role: str = "music"
    tags: str | None = None
    lyrics: str | None = None
    instrumental: bool = False
    bpm: float | None = None
    keyscale: str | None = None
    timesignature: str | None = None
    language: str | None = None
    sha256: str = ""
    origin: str = ""
    quality_flags: tuple[str, ...] = ()
    mean_db: float | None = None
    max_db: float | None = None
    silence_ratio: float | None = None
    sources: dict[str, str] = field(default_factory=dict)
    # Model / analysis results awaiting a person's decision (see audio_enrich).
    proposals: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass(frozen=True)
class Track:
    """One library track: its audio file, record and text sidecar."""

    path: Path
    record: TrackRecord
    source: str

    @property
    def text(self) -> str:
        """The description (music) or transcript (speech); ``""`` when absent."""
        sidecar = self.path.with_suffix(".txt")
        try:
            return sidecar.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""


# ── Paths + records ──────────────────────────────────────────────────────────


def library_dir(slug: str) -> Path:
    """``<base>/audio/<slug>`` — the audio library of one job."""
    return paths.base_dir() / "audio" / paths.validate_slug(slug)


def record_path(audio: Path) -> Path:
    return audio.with_name(f"{audio.stem}{RECORD_SUFFIX}")


def read_record(audio: Path) -> TrackRecord | None:
    """The record beside ``audio``, or ``None`` if absent or unreadable."""
    path = record_path(audio)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        known = {k: payload[k] for k in TrackRecord.__dataclass_fields__ if k in payload}
        known["quality_flags"] = tuple(known.get("quality_flags") or ())
        known["sources"] = dict(known.get("sources") or {})
        known["proposals"] = {
            str(name): [dict(entry) for entry in entries if isinstance(entry, dict)]
            for name, entries in dict(known.get("proposals") or {}).items()
            if isinstance(entries, list)
        }
        record = TrackRecord(**known)
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("ignoring unreadable track record %s: %s", path, exc)
        return None
    return record if record.role in ROLES else None


def write_record(audio: Path, record: TrackRecord) -> None:
    """Atomically write the record beside ``audio``."""
    path = record_path(audio)
    tmp = path.with_name(path.name + ".tmp")
    payload = {**asdict(record), "quality_flags": list(record.quality_flags)}
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


# ── User sidecars (the only source of lyrics / BPM / key) ────────────────────


def parse_lrc(text: str) -> str:
    """Lyrics text from ``.lrc`` content: timestamps and header tags removed.

    Section lines such as ``[Chorus]`` are kept.
    """
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if _LRC_META_RE.match(line):
            continue
        lines.append(_LRC_TIME_RE.sub("", line).strip())
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _read_text(path: Path) -> str:
    """Text of a user sidecar; a symlinked sidecar is treated as absent."""
    if path.is_symlink():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _user_lyrics(audio: Path) -> str | None:
    for suffix in LYRICS_SUFFIXES:
        candidate = audio.with_name(f"{audio.stem}{suffix}")
        if candidate.is_file():
            lyrics = parse_lrc(_read_text(candidate))
            return lyrics or None
    return None


def _positive_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value > 0 and value == value and value != float("inf") else None


def _short_text(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) and len(value) <= 64 else None


def user_metadata(audio: Path) -> dict[str, Any]:
    """Fields from ``<stem>.meta.json`` that are well-formed; the rest are ignored."""
    path = audio.with_name(f"{audio.stem}{META_SUFFIX}")
    if not path.is_file():
        return {}
    try:
        payload = json.loads(_read_text(path))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("ignoring unreadable %s: %s", path.name, exc)
        return {}
    if not isinstance(payload, dict):
        return {}
    fields: dict[str, Any] = {
        "bpm": _positive_number(payload.get("bpm")),
        "keyscale": _short_text(payload.get("keyscale")),
        "timesignature": _short_text(payload.get("timesignature")),
        "language": _short_text(payload.get("language")),
    }
    if payload.get("instrumental") is True:
        fields["instrumental"] = True
    return {name: value for name, value in fields.items() if value is not None}


def record_from_user_files(audio: Path, role: str) -> TrackRecord:
    """A record holding only what the user's files beside ``audio`` state."""
    supplied = user_metadata(audio)
    lyrics = _user_lyrics(audio) if role == "music" else None
    if lyrics is not None:
        supplied["lyrics"] = lyrics
    return TrackRecord(
        role=role, sha256=sha256_file(audio), origin=audio.name,
        sources={name: USER for name in supplied}, **supplied,
    )


# ── Quality (measured, best-effort) ──────────────────────────────────────────


def _db(raw: str | None) -> float | None:
    if raw is None:
        return None
    return float("-inf") if raw == "-inf" else float(raw)


def quality_flags(
    mean_db: float | None, max_db: float | None, silence_ratio: float | None,
) -> tuple[str, ...]:
    """Human-readable flags from measured levels (pure)."""
    flags: list[str] = []
    if mean_db is not None and mean_db < QUIET_MEAN_DB:
        flags.append("silent")
    elif silence_ratio is not None and silence_ratio > MOSTLY_SILENT_RATIO:
        flags.append("mostly_silent")
    if max_db is not None and max_db >= FULL_SCALE_DB:
        flags.append("peaks_at_full_scale")
    return tuple(flags)


def analyze(audio: Path, duration_s: float | None) -> dict[str, Any]:
    """Measured levels of ``audio``; ``{}`` when ffmpeg is missing or fails."""
    ffmpeg = media_probe.ffmpeg_path()
    if ffmpeg is None:
        return {}
    command = [ffmpeg, "-hide_banner", "-nostats", "-i", str(audio), "-vn", "-af",
               f"volumedetect,silencedetect=noise={SILENCE_NOISE_DB}dB:d={SILENCE_MIN_S}",
               "-f", "null", "-"]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=_ANALYZE_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("audio analysis failed for %s: %s", audio.name, exc)
        return {}
    if result.returncode != 0:
        return {}
    mean = _MEAN_RE.search(result.stderr)
    peak = _MAX_RE.search(result.stderr)
    silent = sum(float(v) for v in _SILENCE_RE.findall(result.stderr))
    mean_db, max_db = _db(mean.group(1) if mean else None), _db(peak.group(1) if peak else None)
    ratio = round(min(silent / duration_s, 1.0), 4) if duration_s else None
    finite = lambda v: v if v is None or v != float("-inf") else -120.0  # noqa: E731
    return {
        "mean_db": finite(mean_db), "max_db": finite(max_db), "silence_ratio": ratio,
        "quality_flags": quality_flags(mean_db, max_db, ratio),
    }


# ── Ingest ───────────────────────────────────────────────────────────────────


def _existing_hashes(root: Path) -> set[str]:
    return {record.sha256 for track in _walk(root) if (record := track.record).sha256}


def _unique_dest(folder: Path, name: str) -> Path:
    stem, ext = Path(name).stem, Path(name).suffix.lower()
    candidate, attempt = folder / f"{stem}{ext}", 0
    while candidate.exists() or record_path(candidate).exists():
        attempt += 1
        candidate = folder / f"{stem}_{attempt}{ext}"
    return candidate


def _ingest_one(audio: Path, dest_dir: Path, role: str) -> Path:
    record = record_from_user_files(audio, role)
    dest = _unique_dest(dest_dir, audio.name)
    text_source = audio.with_suffix(".txt")
    shutil.copyfile(audio, dest)
    if text_source.is_file() and _read_text(text_source).strip():
        dest.with_suffix(".txt").write_text(
            _read_text(text_source).strip() + "\n", encoding="utf-8", newline="\n")
        caption_provenance.write_provenance(
            dest, caption_provenance.CaptionProvenance(source="sidecar"))
    info = media_probe.probe(dest)
    measured = analyze(dest, info.duration_s if info else None)
    write_record(dest, replace(record, **measured))
    return dest


def ingest_folder(
    slug: str, src_dir: str | Path, *, source: str = "local", role: str = "music",
) -> dict[str, Any]:
    """Copy the audio files of ``src_dir`` (not recursive) into the library.

    Video files are never touched: extracting audio from video is a separate,
    explicit step. Identical audio already in the library is skipped.
    """
    if role not in ROLES:
        raise AudioLibraryError(f"role must be one of {list(ROLES)}")
    if not _SOURCE_RE.match(source or ""):
        raise AudioLibraryError("source must match [a-z0-9_]{1,64}")
    folder = Path(src_dir)
    if not folder.is_dir():
        raise AudioLibraryError("the input folder does not exist")
    root = library_dir(slug)
    dest_dir = root / source
    dest_dir.mkdir(parents=True, exist_ok=True)
    seen = _existing_hashes(root)
    ingested: list[str] = []
    duplicates: list[str] = []
    failed: list[dict[str, str]] = []
    # Symlinks are never followed: a link could pull an arbitrary file in.
    for audio in sorted(p for p in folder.iterdir()
                        if p.is_file() and not p.is_symlink()
                        and p.suffix.lower() in AUDIO_EXT):
        digest = sha256_file(audio)
        if digest in seen:
            duplicates.append(audio.name)
            continue
        try:
            ingested.append(_ingest_one(audio, dest_dir, role).name)
            seen.add(digest)
        except OSError as exc:
            logger.warning("audio ingest failed for %s: %s", audio.name, exc)
            failed.append({"file": audio.name, "reason": "could not be copied"})
    return {
        "slug": slug, "source": source, "role": role, "library_dir": str(dest_dir),
        "ingested_count": len(ingested), "duplicate_count": len(duplicates),
        "ingested": ingested, "duplicates": duplicates, "failed": failed,
    }


# ── Iteration ────────────────────────────────────────────────────────────────


def _walk(root: Path) -> Iterator[Track]:
    if not root.is_dir():
        return
    # Symlinks are never followed: a linked folder or file is not library content.
    for source_dir in sorted(p for p in root.iterdir()
                             if p.is_dir() and not p.is_symlink()):
        for audio in sorted(p for p in source_dir.iterdir()
                            if p.is_file() and not p.is_symlink()
                            and p.suffix.lower() in AUDIO_EXT):
            record = read_record(audio)
            if record is not None:
                yield Track(path=audio, record=record, source=source_dir.name)


def iter_tracks(slug: str, role: str | None = None) -> Iterator[Track]:
    """Library tracks of ``slug`` in a deterministic order (optionally one role)."""
    for track in _walk(library_dir(slug)):
        if role is None or track.record.role == role:
            yield track


__all__ = [
    "AUDIO_EXT", "ROLES", "RECORD_SUFFIX", "AudioLibraryError", "TrackRecord", "Track",
    "library_dir", "record_path", "read_record", "write_record", "parse_lrc",
    "user_metadata", "record_from_user_files", "quality_flags", "analyze",
    "ingest_folder", "iter_tracks",
]
