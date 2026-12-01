"""Write ``kind="music"`` and ``kind="speech"`` ``cull-dataset`` exports from
the audio library (:mod:`audio_library`).

Music: one structured record per track is rendered into the caption layout of
the chosen profile (ACE-Step tags or YuE2 sections) by :mod:`caption_layouts`.
Speech: the sidecar is exactly the transcript, one line, never a trigger word.

Targets are ``.wav`` or ``.flac``: a track already in one of those formats is
copied byte for byte, anything else is decoded to FLAC in the export (the
library file is untouched). ``duration_s`` / ``sample_rate`` / ``channels``
are measured from the exported file; ``bpm`` / ``keyscale`` / ``language``
appear only when the user supplied them. Nothing is invented and no track is
segmented, trimmed or resampled: every trainer resamples and windows on its
own. What each trainer does with long clips is recorded in
:mod:`audio_trainer_rules` and shown by ``cull export report``.

The same refusals as other kinds apply: no text, a scraped or unknown-origin
text (unless ``allow_source_prompts``), and — for speech — an unreviewed ASR
transcript.
"""
from __future__ import annotations

import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import audio_library
import caption_layouts
import caption_provenance
import cull_dataset as cd
import cull_dataset_export as cde
import media_probe
from audio_library import Track
from caption_profiles import CaptionProfile
from pipeline_logging import get_logger

logger = get_logger(__name__)

AUDIO_KINDS: tuple[str, ...] = ("music", "speech")
COPY_EXT: tuple[str, ...] = (".wav", ".flac")
TRANSCODE_EXT: str = ".flac"
_ENCODE_TIMEOUT_S: int = 1800


@dataclass(frozen=True)
class _PlannedTrack:
    item_id: str
    split: str
    track: Track
    caption: str
    caption_source: str
    reviewed: bool
    provenance_recorded: bool
    render_error: str = ""

    @property
    def origin(self) -> str:
        return f"{self.track.source}/{self.track.path.name}"


def _music_text(track: Track, profile: CaptionProfile | None) -> str:
    """Tags for a tag-style profile (YuE2) when the track has them, else the
    prose description."""
    if profile is not None and profile.style == "music_tags" and track.record.tags:
        return track.record.tags
    return track.text


def _caption_record(
    track: Track, kind: str, profile: CaptionProfile | None = None,
) -> caption_layouts.CaptionRecord:
    record = track.record
    if kind == "speech":
        return caption_layouts.CaptionRecord(text=track.text)
    return caption_layouts.CaptionRecord(
        text=_music_text(track, profile), lyrics=record.lyrics,
        instrumental=record.instrumental,
        bpm=record.bpm, keyscale=record.keyscale, timesignature=record.timesignature,
        language=record.language,
    )


def _plan(
    tracks: Sequence[Track], kind: str, profile: CaptionProfile, trigger: str,
    train_val_split: float | None,
) -> list[_PlannedTrack]:
    used: set[str] = set()
    planned: list[_PlannedTrack] = []
    for track in tracks:
        item_id = cde.make_item_id(track.path.stem, used)
        text, error = "", ""
        if track.text or (kind == "music" and _music_text(track, profile)):
            try:
                text = caption_layouts.render(
                    profile, _caption_record(track, kind, profile), trigger)
            except caption_layouts.CaptionRenderError as exc:
                error = str(exc)
        recorded = caption_provenance.read_provenance(track.path)
        planned.append(_PlannedTrack(
            item_id=item_id, split=cde.split_for(item_id, train_val_split), track=track,
            caption=text,
            caption_source=recorded.source if recorded else caption_provenance.UNKNOWN_SOURCE,
            reviewed=bool(recorded and recorded.reviewed),
            provenance_recorded=recorded is not None, render_error=error,
        ))
    return planned


def _check_plan(planned: Sequence[_PlannedTrack], kind: str, allow_source_prompts: bool) -> None:
    what = "transcript" if kind == "speech" else "description"
    broken = [p for p in planned if p.render_error]
    if broken:
        raise cde._fail(f"have a {what} that cannot be rendered ({broken[0].render_error})", broken)
    empty = [p for p in planned if not p.caption]
    if empty:
        raise cde._fail(f"have no {what}", empty)
    drafts = [p for p in planned if p.caption_source == "asr" and not p.reviewed]
    if drafts:
        raise cde._fail("have an unreviewed ASR transcript (review it before export)", drafts)
    unknown = [p for p in planned
               if p.caption_source == cde.SOURCE_PROMPT or not p.provenance_recorded]
    if unknown and not allow_source_prompts:
        raise cde._fail(
            f"have a {what} that is a scraped prompt or of unknown origin (review it, or "
            "pass allow_source_prompts to export it as it is)", unknown)


def _transcode(source: Path, dest: Path) -> None:
    ffmpeg = media_probe.ffmpeg_path()
    if ffmpeg is None:
        raise cd.DatasetContractError(
            f"{source.name} must be converted to FLAC but ffmpeg was not found; install "
            "ffmpeg, or supply .wav / .flac files")
    command = [ffmpeg, "-v", "error", "-y", "-i", str(source), "-vn", "-map_metadata", "-1",
               "-c:a", "flac", str(dest)]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=_ENCODE_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise cd.DatasetContractError(f"could not convert {source.name} to FLAC: {exc}") from exc
    if result.returncode != 0:
        dest.unlink(missing_ok=True)
        raise cd.DatasetContractError(
            f"could not convert {source.name} to FLAC: {result.stderr.strip()[-200:]}")


def _write_item(
    out_dir: Path, planned: _PlannedTrack, profile: CaptionProfile, trigger: str, kind: str,
) -> dict[str, Any]:
    """Write one target + sidecar and return its manifest item."""
    track, record = planned.track, planned.track.record
    data_dir = cd.data_dir_for(planned.split)
    source_ext = track.path.suffix.lower()
    ext = source_ext if source_ext in COPY_EXT else TRANSCODE_EXT
    target = f"{data_dir}/{planned.item_id}{ext}"
    caption_file = f"{data_dir}/{planned.item_id}{cd.CAPTION_EXT}"
    (out_dir / data_dir).mkdir(parents=True, exist_ok=True)
    if ext == source_ext:
        shutil.copyfile(track.path, out_dir / target)
    else:
        _transcode(track.path, out_dir / target)
    info = media_probe.probe(out_dir / target)
    caption = planned.caption
    if kind == "music" and info is not None and info.duration_s:
        # The measured length goes into the layout (ACE-Step reads <DURATION>).
        music = _caption_record(track, kind, profile)
        caption = caption_layouts.render(
            profile, caption_layouts.CaptionRecord(
                **{**music.__dict__, "duration_s": round(info.duration_s, 3)}), trigger)
    (out_dir / caption_file).write_text(caption, encoding="utf-8", newline="\n")
    supplied = {"language": record.language, "bpm": record.bpm, "keyscale": record.keyscale}
    if kind == "speech":
        supplied = {"language": record.language}
    return {
        "id": planned.item_id, "split": planned.split, "target": target,
        "caption_file": caption_file, "controls": [], "references": [],
        "sha256": cd.sha256_file(out_dir / target),
        "caption_source": planned.caption_source, "reviewed": planned.reviewed,
        **(info.manifest_fields() if info else {}),
        **{name: value for name, value in supplied.items() if value is not None},
    }


def _warnings(
    out_dir: Path, items: Sequence[dict[str, Any]], planned: Sequence[_PlannedTrack],
    profile: CaptionProfile, trigger: str,
) -> list[cd.Issue]:
    found: list[cd.Issue] = []
    by_id = {p.item_id: p for p in planned}
    for item in items:
        text = (out_dir / item["caption_file"]).read_text(encoding="utf-8")
        found += caption_layouts.validate_sidecar(profile, text, trigger, item_id=item["id"])
        for flag in by_id[item["id"]].track.record.quality_flags:
            found.append(cd.Issue("warning", f"audio_{flag}",
                                  f"measured audio check: {flag.replace('_', ' ')}", item["id"]))
        if "duration_s" not in item:
            found.append(cd.Issue("warning", "unmeasured_audio",
                                  "duration could not be measured (ffprobe missing)", item["id"]))
    return found


def write_audio_export(
    slug: str,
    out_dir: Path,
    *,
    kind: str,
    caption_profile: str | None = None,
    trigger_word: str | None = None,
    train_val_split: float | None = None,
    allow_source_prompts: bool = False,
) -> dict[str, Any]:
    """Write a ``music`` or ``speech`` export of ``slug``'s audio library.

    Raises:
        cull_dataset.DatasetContractError: bad request, empty library, a
            trigger word on a speech export, or tracks that must not be
            exported (``item_ids`` names them). Nothing but partial data files
            is left behind; no manifest.
    """
    trigger = " ".join((trigger_word or "").split())
    cde.check_request(out_dir, kind)
    profile = cde.resolve_profile(kind, caption_profile)
    if kind == "speech" and trigger:
        raise cd.DatasetContractError("speech transcripts never carry a trigger word")
    tracks = list(audio_library.iter_tracks(slug, role=kind))
    planned = _plan(tracks, kind, profile, trigger, train_val_split)
    if not planned:
        raise cd.DatasetContractError(
            f"nothing to export: the audio library of {slug!r} has no {kind} tracks "
            f"(add some with 'cull audio ingest --role {kind}')")
    _check_plan(planned, kind, allow_source_prompts)

    out_dir.mkdir(parents=True, exist_ok=True)
    items = [_write_item(out_dir, p, profile, trigger, kind) for p in planned]
    issues = _warnings(out_dir, items, planned, profile, trigger)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        bad = {i.item_id for i in errors}
        raise cde._fail(
            f"have an invalid {profile.id!r} sidecar ([{errors[0].code}] {errors[0].message})",
            [p for p in planned if p.item_id in bad])
    manifest = cd.build_manifest(
        kind=kind, caption_profile=profile.id, trigger_word=trigger, items=items)
    report = cd.finalize_export(out_dir, manifest)
    logger.info("wrote %d %s item(s) -> %s", len(items), kind, out_dir)
    return {
        "sample_count": len(items), "kind": kind, "caption_profile": profile.id,
        "trigger_word": trigger, "manifest": str(out_dir / cd.MANIFEST_NAME),
        "splits": dict(sorted(Counter(p.split for p in planned).items())),
        "caption_sources": dict(sorted(Counter(p.caption_source for p in planned).items())),
        "total_duration_s": round(sum(item.get("duration_s", 0.0) for item in items), 3),
        "warnings": [i.to_dict() for i in (*issues, *report.warnings)],
    }


__all__ = ["AUDIO_KINDS", "write_audio_export"]
