"""Model- and analysis-produced values for audio tracks, as REVIEWABLE proposals.

Nothing a model or an analysis produces becomes part of a track on its own.
Each result is stored in the track record as a *proposal* that says which
method and model produced it::

    "proposals": {"lyrics": [
        {"value": "...", "method": "Qwen3-ASR", "model": "Qwen3-ASR-0.6B",
         "note": "sung lyrics; no section tags", "status": "proposed"},
        {"value": "...", "method": "MOSS-Music", ...}]}

A person then accepts (optionally after editing), rejects, or re-runs it.
Only an ACCEPTED value is written to the track's real fields and exported; a
field nothing produced stays empty.

Fields: ``description`` / ``transcript`` (the ``.txt`` sidecar), ``tags``,
``lyrics``, ``bpm``, ``keyscale``.

The model work itself runs in the separate audio environment
(:mod:`audio_runtime`); this module only decides what to ask for and where the
answers go.
"""
from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import audio_library
import audio_runtime
import caption_provenance
from audio_library import Track, TrackRecord
from pipeline_logging import get_logger

logger = get_logger(__name__)

FIELDS: tuple[str, ...] = ("description", "transcript", "tags", "lyrics", "bpm", "keyscale")
TEXT_FIELDS: frozenset[str] = frozenset({"description", "transcript"})
INSTRUMENTAL: str = "[Instrumental]"
LYRIC_ENGINES: tuple[str, ...] = ("qwen", "moss", "both")
PROPOSED, ACCEPTED, REJECTED = "proposed", "accepted", "rejected"
EDITED: str = "human"
# A transcription that is mostly one phrase repeated is a decoding loop, not lyrics.
_LOOP_MIN_WORDS: int = 40
_LOOP_DISTINCT_RATIO: float = 0.08


class EnrichError(ValueError):
    """A proposal request cannot be carried out. The message is client-safe."""


# ── Proposals on one track (pure, apart from the record file) ────────────────


def _record(audio: Path) -> TrackRecord:
    record = audio_library.read_record(audio)
    if record is None:
        raise EnrichError(f"{audio.name} is not a track in the audio library")
    return record


def propose(
    audio: Path, field: str, value: Any, *, method: str, model: str | None = None,
    note: str = "",
) -> None:
    """Store ``value`` as a proposal for ``field`` (replacing an earlier one
    from the same method). Never changes the accepted value."""
    if field not in FIELDS:
        raise EnrichError(f"unknown field {field!r}; choose from {list(FIELDS)}")
    record = _record(audio)
    entry = {"value": value, "method": method, "model": model, "note": note,
             "status": PROPOSED}
    kept = [p for p in record.proposals.get(field, []) if p.get("method") != method]
    proposals = {**record.proposals, field: [*kept, entry]}
    audio_library.write_record(audio, replace(record, proposals=proposals))


def _find(record: TrackRecord, field: str, method: str | None) -> dict[str, Any]:
    candidates = [p for p in record.proposals.get(field, []) if p.get("status") == PROPOSED]
    if method is not None:
        candidates = [p for p in candidates if p.get("method") == method]
    if not candidates:
        raise EnrichError(f"no open proposal for {field!r}" + (f" from {method}" if method else ""))
    if len(candidates) > 1:
        methods = sorted(str(p.get("method")) for p in candidates)
        raise EnrichError(f"{field!r} has proposals from {methods}; name the method to use")
    return candidates[0]


def _set_status(record: TrackRecord, field: str, chosen: dict[str, Any], status: str) -> dict:
    updated = [
        {**p, "status": status} if p is chosen else p for p in record.proposals.get(field, [])
    ]
    return {**record.proposals, field: updated}


def _write_text(audio: Path, text: str, source: str, model: str | None) -> None:
    sidecar = audio.with_suffix(".txt")
    tmp = sidecar.with_name(sidecar.name + ".tmp")
    tmp.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, sidecar)
    caption_provenance.write_provenance(audio, caption_provenance.CaptionProvenance(
        source=source, model=model, reviewed=True))


def _bpm(value: Any) -> float:
    """A finite, positive tempo (``nan`` / ``inf`` would corrupt the record)."""
    try:
        bpm = float(value)
    except (TypeError, ValueError):
        raise EnrichError("bpm must be a number") from None
    if not math.isfinite(bpm) or bpm <= 0:
        raise EnrichError("bpm must be a positive number")
    return bpm


def fields_for(role: str) -> tuple[str, ...]:
    """The fields a track of ``role`` can carry."""
    return ("transcript",) if role == "speech" else tuple(
        f for f in FIELDS if f != "transcript")


def accept(
    audio: Path, field: str, *, method: str | None = None, edited_value: Any = None,
) -> TrackRecord:
    """Accept a proposal — a person's decision. ``edited_value`` replaces the
    proposed text and marks the value as human-written."""
    record = _record(audio)
    chosen = _find(record, field, method)
    edited = edited_value is not None and edited_value != chosen["value"]
    value = edited_value if edited else chosen["value"]
    source = EDITED if edited else str(chosen["method"])
    proposals = _set_status(record, field, chosen, ACCEPTED)
    changes: dict[str, Any] = {"proposals": proposals}
    if field in TEXT_FIELDS:
        if not str(value).strip():
            raise EnrichError(f"cannot accept an empty {field}")
        provenance = "human" if edited else ("asr" if field == "transcript" else "vlm")
        _write_text(audio, str(value), provenance, chosen.get("model"))
    elif field == "lyrics" and str(value).strip() == INSTRUMENTAL:
        changes.update(lyrics=None, instrumental=True)
    elif field == "lyrics":
        changes.update(lyrics=str(value).strip(), instrumental=False)
    elif field == "bpm":
        changes["bpm"] = _bpm(value)
    else:
        changes[field] = str(value).strip()
    sources = {**record.sources, field: source}
    updated = replace(record, sources=sources, **changes)
    audio_library.write_record(audio, updated)
    return updated


def reject(audio: Path, field: str, *, method: str | None = None) -> TrackRecord:
    """Reject a proposal; the accepted value (if any) is untouched."""
    record = _record(audio)
    chosen = _find(record, field, method)
    updated = replace(record, proposals=_set_status(record, field, chosen, REJECTED))
    audio_library.write_record(audio, updated)
    return updated


def set_value(audio: Path, field: str, value: Any) -> TrackRecord:
    """Set (or, with an empty value, clear) a field by hand. Recorded as human."""
    if field not in FIELDS:
        raise EnrichError(f"unknown field {field!r}; choose from {list(FIELDS)}")
    record = _record(audio)
    if field not in fields_for(record.role):
        raise EnrichError(f"a {record.role} track has no {field!r} field")
    text = "" if value is None else str(value).strip()
    sources = {k: v for k, v in record.sources.items() if k != field}
    if text:
        sources[field] = EDITED
    changes: dict[str, Any] = {"sources": sources}
    if field in TEXT_FIELDS:
        pass  # the sidecar is written after the record, below
    elif field == "lyrics":
        instrumental = text == INSTRUMENTAL
        changes.update(lyrics=None if (instrumental or not text) else text,
                       instrumental=instrumental)
    elif field == "bpm":
        changes["bpm"] = _bpm(text) if text else None
    else:
        changes[field] = text or None
    updated = replace(record, **changes)
    audio_library.write_record(audio, updated)
    if field in TEXT_FIELDS and text:
        _write_text(audio, text, "human", None)
    elif field in TEXT_FIELDS:
        audio.with_suffix(".txt").unlink(missing_ok=True)
        caption_provenance.provenance_path(audio).unlink(missing_ok=True)
    return updated


def open_proposals(slug: str, role: str | None = None) -> list[dict[str, Any]]:
    """Every proposal still waiting for a decision, with its origin."""
    rows: list[dict[str, Any]] = []
    for track in audio_library.iter_tracks(slug, role=role):
        for field, entries in sorted(track.record.proposals.items()):
            rows += [
                {"track": f"{track.source}/{track.path.name}", "path": str(track.path),
                 "field": field, **entry}
                for entry in entries if entry.get("status") == PROPOSED
            ]
    return rows


# ── Running the tools over a library ─────────────────────────────────────────


def _has_value(track: Track, field: str) -> bool:
    if field in TEXT_FIELDS:
        return bool(track.text)
    if field == "lyrics":
        return bool(track.record.lyrics) or track.record.instrumental
    return getattr(track.record, field, None) not in (None, "")


def _targets(
    tracks: Iterable[Track], fields: Iterable[str], redo: bool,
    only: Iterable[Path] | None = None,
) -> list[Track]:
    """Tracks missing at least one of ``fields`` (all tracks when ``redo``).

    ``only`` restricts the run to those audio files and always re-runs them
    (a person asked for exactly these).
    """
    if only is not None:
        chosen = {Path(p).resolve() for p in only}
        return [t for t in tracks if t.path.resolve() in chosen]
    wanted = list(fields)
    return [t for t in tracks if redo or any(not _has_value(t, f) for f in wanted)]


def _by_file(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(Path(r["file"])): r for r in result.get("results", [])}


def looks_like_a_loop(text: str) -> bool:
    """True for a long transcription made of very few distinct words."""
    words = text.lower().split()
    return len(words) >= _LOOP_MIN_WORDS and len(set(words)) / len(words) < _LOOP_DISTINCT_RATIO


def analyze_library(
    slug: str, *, role: str = "music", redo: bool = False,
    only: Iterable[Path] | None = None,
) -> dict[str, Any]:
    """Propose BPM and key from signal analysis (no model). Estimates only."""
    tracks = _targets(audio_library.iter_tracks(slug, role=role), ("bpm", "keyscale"), redo,
                      only)
    if not tracks:
        return {"analyzed": 0, "proposed": 0, "failed": []}
    result = audio_runtime.run_tool("analyze", {"files": [str(t.path) for t in tracks]})
    found, proposed = _by_file(result), 0
    for track in tracks:
        entry = found.get(str(track.path))
        if entry is None:
            continue
        if entry.get("bpm"):
            propose(track.path, "bpm", entry["bpm"], method="librosa beat tracking",
                    note=f"estimate; may be half or double the real tempo "
                         f"({entry['bpm_half']} / {entry['bpm_double']})")
            proposed += 1
        if entry.get("keyscale"):
            doubt = " - weak or ambiguous match" if entry.get("key_uncertain") else ""
            propose(track.path, "keyscale", entry["keyscale"],
                    method="librosa chroma key estimate",
                    note=f"estimate (r={entry['key_correlation']}; runner-up "
                         f"{entry['key_runner_up']} r={entry['key_runner_up_correlation']})"
                         f"{doubt}")
            proposed += 1
    return {"analyzed": len(found), "proposed": proposed, "failed": result.get("failed", [])}


def caption_library(
    slug: str, *, tasks: tuple[str, ...] = ("caption", "tags"), redo: bool = False,
    max_seconds: float | None = None, only: Iterable[Path] | None = None,
) -> dict[str, Any]:
    """Propose music descriptions / tags (and optionally lyrics) with the
    configured music model. Its answers are stored unchanged for review."""
    field_of = {"caption": "description", "tags": "tags", "lyrics": "lyrics"}
    unknown = [t for t in tasks if t not in field_of]
    if unknown:
        raise EnrichError(f"unknown task(s) {unknown}; choose from {sorted(field_of)}")
    model = audio_runtime.require_model("music")
    tracks = _targets(audio_library.iter_tracks(slug, role="music"),
                      [field_of[t] for t in tasks], redo, only)
    if not tracks:
        return {"captioned": 0, "proposed": 0, "failed": []}
    payload: dict[str, Any] = {"model": str(model), "tasks": list(tasks),
                               "files": [str(t.path) for t in tracks]}
    if max_seconds:
        payload["max_seconds"] = max_seconds
    result = audio_runtime.run_tool("music_caption", payload)
    found, proposed = _by_file(result), 0
    heard = result.get("max_seconds")
    for track in tracks:
        entry = found.get(str(track.path))
        if entry is None:
            continue
        for task in tasks:
            value = str(entry.get(task) or "").strip()
            if not value:
                continue  # the model produced nothing: leave the field empty
            note = f"heard the first {entry.get('heard_seconds', heard)} s"
            if task == "lyrics":
                note += "; no section tags added"
                if looks_like_a_loop(value):
                    note += "; LIKELY A DECODING LOOP (few distinct words) - check before use"
            propose(track.path, field_of[task], value, method=str(result["method"]),
                    model=result.get("model"), note=note)
            proposed += 1
    return {"captioned": len(found), "proposed": proposed, "failed": result.get("failed", [])}


def _separated(tracks: list[Track], work_dir: Path) -> dict[str, str]:
    """Vocal stems for ``tracks`` -> ``{original path: vocals path}``."""
    result = audio_runtime.run_tool("separate", {
        "model": str(audio_runtime.require_model("separator")),
        "files": [str(t.path) for t in tracks], "out_dir": str(work_dir)})
    return {str(Path(r["file"])): r["vocals"] for r in result.get("results", [])}


def transcribe_library(
    slug: str, *, role: str = "speech", redo: bool = False, separate: bool = False,
    language: str | None = None, work_dir: Path | None = None,
    only: Iterable[Path] | None = None,
) -> dict[str, Any]:
    """Propose transcripts (speech) or sung lyrics (music) with the ASR model.

    ``separate`` isolates vocals first (music only); the stems go to
    ``work_dir`` and are not added to the library.
    """
    field = "transcript" if role == "speech" else "lyrics"
    model = audio_runtime.require_model("asr")
    tracks = _targets(audio_library.iter_tracks(slug, role=role), (field,), redo, only)
    if not tracks:
        return {"transcribed": 0, "proposed": 0, "failed": []}
    inputs = {str(t.path): str(t.path) for t in tracks}
    if separate:
        if role != "music" or work_dir is None:
            raise EnrichError("vocal separation applies to music and needs a work folder")
        inputs.update(_separated(tracks, work_dir))
    payload: dict[str, Any] = {"model": str(model), "files": list(inputs.values())}
    if language:
        payload["language"] = language
    result = audio_runtime.run_tool("transcribe", payload)
    found, proposed = _by_file(result), 0
    method = str(result["method"]) + (" on separated vocals" if separate else "")
    for track in tracks:
        entry = found.get(str(Path(inputs[str(track.path)])))
        text = str((entry or {}).get("text") or "").strip()
        if not text:
            continue  # nothing heard: leave the field empty
        note = f"detected language: {entry.get('language') or 'unknown'}"
        if role == "music":
            note += "; no section tags added"
        propose(track.path, field, text, method=method, model=result.get("model"), note=note)
        proposed += 1
    return {"transcribed": len(found), "proposed": proposed,
            "failed": result.get("failed", []), "method": method}


def lyrics_library(
    slug: str, *, engine: str = "qwen", redo: bool = False, separate: bool = False,
    work_dir: Path | None = None, only: Iterable[Path] | None = None,
) -> dict[str, Any]:
    """Propose sung lyrics with the chosen engine; ``both`` stores one proposal
    from each so they can be compared side by side."""
    if engine not in LYRIC_ENGINES:
        raise EnrichError(f"engine must be one of {list(LYRIC_ENGINES)}")
    report: dict[str, Any] = {"engine": engine}
    if engine in ("qwen", "both"):
        report["qwen"] = transcribe_library(
            slug, role="music", redo=redo or engine == "both", separate=separate,
            work_dir=work_dir, only=only)
    if engine in ("moss", "both"):
        report["moss"] = caption_library(
            slug, tasks=("lyrics",), redo=redo or engine == "both", only=only)
    return report


__all__ = [
    "FIELDS", "LYRIC_ENGINES", "INSTRUMENTAL", "EnrichError", "propose", "accept", "reject",
    "set_value", "fields_for",
    "open_proposals", "looks_like_a_loop", "analyze_library", "caption_library",
    "transcribe_library", "lyrics_library",
]
