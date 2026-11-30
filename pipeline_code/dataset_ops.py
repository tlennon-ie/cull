"""Dataset-preparation operations shared by the CLI, MCP server and dashboard.

Each function takes plain arguments and returns a JSON-serialisable dict (or
raises a ``ValueError`` subclass with a client-safe message), so every surface
exposes the same behaviour without re-implementing it:

  * :func:`list_caption_profiles` — the :mod:`caption_profiles` table.
  * :func:`recaption_job`         — caption sorted items for a profile, in
                                    place (:mod:`recaption`).
  * :func:`ingest_edit_pairs`     — queue edit pairs from matched folders
                                    (:mod:`feed_edit_pairs`).

Nothing here downloads a model or starts a server: re-captioning talks only to
a vision endpoint the user already configured.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import caption_profiles
import cull_dataset
import job_config
import paths
import recaption
from pipeline_logging import get_logger

logger = get_logger(__name__)

DEFAULT_PAIR_SOURCE: str = "edit_pairs"
_SOURCE_RE = re.compile(r"[a-z0-9_]{1,64}\Z")


class DatasetOpError(ValueError):
    """A dataset operation cannot run as requested. The message is client-safe."""


def list_caption_profiles(kind: str | None = None) -> dict[str, Any]:
    """The caption-profile table, optionally restricted to one dataset kind."""
    if kind is not None and kind not in cull_dataset.KINDS:
        raise DatasetOpError(f"kind must be one of {list(cull_dataset.KINDS)}, got {kind!r}")
    chosen = (
        caption_profiles.profiles_for_kind(kind) if kind
        else tuple(caption_profiles.PROFILES.values())
    )
    return {
        "note": "A listed profile is a caption format, not proof that a trainer "
                "supports the model. Token limits were read from "
                "trainer source for the upgrade brief; re-confirm against a pinned trainer.",
        "profiles": [
            {
                "id": p.id, "label": p.label, "kinds": list(p.kinds), "style": p.style,
                "layout": p.layout, "token_limit": p.token_limit,
                "over_limit": p.over_limit, "lyrics_token_limit": p.lyrics_token_limit,
                "takes_trigger": p.takes_trigger, "confirmed_in": p.confirmed_in,
                "note": p.note,
            }
            for p in chosen
        ],
    }


def _require_job(slug: str) -> job_config.Job:
    if not job_config.JOB_SLUG_RE.fullmatch(slug or ""):
        raise DatasetOpError(f"invalid job slug: {slug!r}")
    job = job_config.get_job(slug)
    if job is None:
        raise DatasetOpError(f"unknown job: {slug!r}")
    return job


def _captioner_for(
    job: job_config.Job, base_url: str | None, model: str | None, api_key: str | None,
) -> recaption.OpenAICompatCaptioner:
    """An explicit endpoint when both URL and model are given, else the job's fleet."""
    if base_url or model:
        if not (base_url and model):
            raise DatasetOpError("pass both base_url and model, or neither")
        return recaption.OpenAICompatCaptioner(
            base_url=base_url, model=model, api_key=api_key or "")
    vision = job_config.effective_config(job).get("vision") or {}
    try:
        return recaption.captioner_from_fleet(list(vision.get("workers") or []))
    except recaption.RecaptionError as exc:
        raise DatasetOpError(str(exc)) from None


def recaption_job(
    slug: str,
    profile: str,
    *,
    categories: Iterable[str] | None = None,
    include_unreviewed: bool = False,
    limit: int | None = None,
    dry_run: bool = False,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    captioner: recaption.Captioner | None = None,
) -> dict[str, Any]:
    """(Re)caption the sorted library of ``slug`` for caption ``profile``.

    Never re-sorts. Human-written and reviewed captions are never replaced.
    ``dry_run`` lists what would be captioned without calling the model.
    """
    job = _require_job(slug)
    if limit is not None and limit <= 0:
        raise DatasetOpError("limit must be a positive integer")
    try:
        recaption.resolve_image_profile(profile)
        chosen = captioner or _captioner_for(job, base_url, model, api_key)
        report = recaption.recaption_library(
            job.slug, profile, chosen, categories=categories,
            include_unreviewed=include_unreviewed, limit=limit, dry_run=dry_run,
        )
    except recaption.RecaptionError as exc:
        raise DatasetOpError(str(exc)) from None
    return {"slug": job.slug, **report.to_dict()}


def ingest_edit_pairs(
    slug: str,
    targets_dir: str | Path,
    control_dirs: Sequence[str | Path],
    *,
    source: str = DEFAULT_PAIR_SOURCE,
) -> dict[str, Any]:
    """Queue edit pairs for ``slug`` from a targets folder + ordered control folders.

    Files are paired by identical stem only; nothing is guessed. Unmatched and
    ambiguous stems are reported, never resolved. The user's folders are only
    read. Pairs land in ``data/queue/<slug>/<source>/`` and are classified like
    any other item, keeping their controls and instruction.
    """
    import edit_pairs
    import feed_edit_pairs

    job = _require_job(slug)
    if not _SOURCE_RE.match(source or ""):
        raise DatasetOpError("source must match [a-z0-9_]{1,64}")
    dest = paths.queue_dir(job.slug) / source
    try:
        report = feed_edit_pairs.ingest_folders(
            Path(targets_dir), [Path(d) for d in control_dirs], dest)
    except edit_pairs.EditPairError as exc:
        raise DatasetOpError(str(exc)) from None
    return {"slug": job.slug, "source": source, "queue_dir": str(dest), **report.to_dict()}


# ── Edit pairs: inspect + manual pairing (paths are pre-validated by callers) ─


def pair_info(target: Path) -> dict[str, Any]:
    """Describe the edit pair of ``target`` (``is_pair: False`` for a plain image)."""
    import caption_provenance
    import edit_pairs

    try:
        pair = edit_pairs.read_pair(target)
    except edit_pairs.EditPairError as exc:
        raise DatasetOpError(f"invalid edit pair: {exc}") from None
    if pair is None:
        return {"target": str(target), "is_pair": False}
    provenance = caption_provenance.read_provenance(target)
    return {
        "target": str(target),
        "is_pair": True,
        "controls": [str(path) for path in pair.controls],
        "missing_controls": [str(path) for path in pair.missing_controls],
        "instruction": pair.instruction,
        "caption_source": provenance.source if provenance else None,
        "reviewed": bool(provenance and provenance.reviewed),
    }


def pair_manually(
    target: Path,
    controls: Sequence[Path],
    *,
    instruction: str | None = None,
    replace: bool = False,
) -> dict[str, Any]:
    """Make ``target`` an edit pair with the given ordered control images.

    The pairing is exactly what the caller chose — nothing is matched or
    guessed, and control images are copied, never moved. An instruction typed
    here is recorded as human-written and reviewed.
    """
    import caption_provenance
    import edit_pairs

    try:
        edit_pairs.write_pair(target, list(controls), instruction=instruction, replace=replace)
    except edit_pairs.EditPairError as exc:
        raise DatasetOpError(str(exc)) from None
    if instruction is not None and instruction.strip():
        caption_provenance.write_provenance(
            target, caption_provenance.CaptionProvenance(source="human", reviewed=True))
    return pair_info(target)


# ── Video references: ingest target clips with ordered references ────────────

DEFAULT_REFS_SOURCE: str = "video_refs"
_REF_TARGET_SUFFIXES: tuple[str, ...] = (".mp4", ".mov", ".webm", ".mkv")
_VISUAL_ONLY_MARK: str = ".visual"


def _reference_sources(folder: Path) -> list[Any]:
    """The references in one per-target folder, ordered by file name. A video
    named ``<name>.visual.<ext>`` is a visual-only reference."""
    import reference_sets

    # Symlinks are never followed: a link could pull an arbitrary file into
    # the dataset. check_sources rejects any that are passed explicitly.
    files = sorted((p for p in folder.iterdir() if p.is_file() and not p.is_symlink()),
                   key=lambda p: p.name)
    return [
        reference_sets.ReferenceSource(
            path=p, visual_only=p.stem.lower().endswith(_VISUAL_ONLY_MARK))
        for p in files
    ]


def _stage_reference_item(target: Path, sources: list[Any], dest: Path) -> None:
    """Copy references, caption (+ provenance) and finally the target into ``dest``."""
    import shutil

    import caption_provenance
    import reference_sets

    reference_sets.check_sources(target, sources)
    stem = target.stem
    try:
        reference_sets.install_refs(dest, stem, sources)
        caption = target.with_suffix(".txt")
        if caption.is_file():
            shutil.copyfile(caption, dest / f"{stem}.txt")
            caption_provenance.write_provenance(
                dest / target.name, caption_provenance.CaptionProvenance(source="sidecar"))
        shutil.copyfile(target, dest / target.name)  # last: a worker pops by media file
    except BaseException:
        for leftover in dest.glob(f"{stem}.*"):
            leftover.unlink(missing_ok=True)
        raise


def ingest_reference_sets(
    slug: str, targets_dir: str | Path, refs_dir: str | Path, *,
    source: str = DEFAULT_REFS_SOURCE,
) -> dict[str, Any]:
    """Queue video targets with their ordered references for ``slug``.

    ``refs_dir`` holds one sub-folder per target, named like the target's
    stem; its files, in file-name order, are that target's references (at most
    12; images, videos, audio). Nothing is guessed: a target without a folder
    or a folder without a target is reported. Sources are only read.
    """
    import reference_sets

    job = _require_job(slug)
    if not _SOURCE_RE.match(source or ""):
        raise DatasetOpError("source must match [a-z0-9_]{1,64}")
    targets_root, refs_root = Path(targets_dir), Path(refs_dir)
    if not targets_root.is_dir() or not refs_root.is_dir():
        raise DatasetOpError("targets_dir and refs_dir must be existing folders")
    dest = paths.queue_dir(job.slug) / source
    dest.mkdir(parents=True, exist_ok=True)
    targets = {p.stem: p for p in sorted(targets_root.iterdir())
               if p.is_file() and not p.is_symlink()
               and p.suffix.lower() in _REF_TARGET_SUFFIXES}
    folders = {p.name: p for p in sorted(refs_root.iterdir())
               if p.is_dir() and not p.is_symlink()}
    report: dict[str, list[Any]] = {"ingested": [], "unmatched": [], "skipped": []}
    for stem in sorted(set(targets) | set(folders)):
        if stem not in targets or stem not in folders:
            missing = "no reference folder" if stem in targets else "no target video"
            report["unmatched"].append({"stem": stem, "reason": missing})
            continue
        if any(dest.glob(f"{stem}.*")):
            report["skipped"].append({"stem": stem, "reason": "already in the queue"})
            continue
        try:
            sources = _reference_sources(folders[stem])
            _stage_reference_item(targets[stem], sources, dest)
        except (reference_sets.ReferenceSetError, OSError) as exc:
            report["skipped"].append({"stem": stem, "reason": str(exc)})
            continue
        report["ingested"].append({"stem": stem, "references": len(sources)})
    return {
        "slug": job.slug, "source": source, "queue_dir": str(dest),
        **{f"{key}_count": len(value) for key, value in report.items()}, **report,
    }


# ── Audio: ingest music / speech into the audio library ──────────────────────


def ingest_audio(
    slug: str, src_dir: str | Path, *, source: str = "local", role: str = "music",
) -> dict[str, Any]:
    """Copy a folder of audio files into ``slug``'s audio library.

    ``role`` is ``music`` (``<stem>.txt`` = description, ``.lrc`` /
    ``.lyrics.txt`` = lyrics) or ``speech`` (``<stem>.txt`` = transcript).
    BPM, key, time signature and language come only from ``<stem>.meta.json``.
    Identical audio is ingested once; sources are only read.
    """
    import audio_library

    job = _require_job(slug)
    try:
        return audio_library.ingest_folder(job.slug, src_dir, source=source, role=role)
    except audio_library.AudioLibraryError as exc:
        raise DatasetOpError(str(exc)) from None


def audio_env_check() -> dict[str, Any]:
    """Which interpreter and model paths the audio tools use, and what that
    interpreter can actually run."""
    import audio_runtime
    return audio_runtime.check()


def _audio_call(func: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run an audio enrichment step, turning its errors into one client-safe type."""
    import audio_enrich
    import audio_runtime
    try:
        return func(*args, **kwargs)
    except (audio_enrich.EnrichError, audio_runtime.AudioRuntimeError) as exc:
        raise DatasetOpError(str(exc)) from None


def audio_analyze(slug: str, *, role: str = "music", redo: bool = False) -> dict[str, Any]:
    """Propose BPM and key for a job's tracks from librosa signal analysis."""
    import audio_enrich
    job = _require_job(slug)
    return {"slug": job.slug, **_audio_call(
        audio_enrich.analyze_library, job.slug, role=role, redo=redo)}


def audio_caption(
    slug: str, *, tasks: Sequence[str] = ("caption", "tags"), redo: bool = False,
    max_seconds: float | None = None,
) -> dict[str, Any]:
    """Propose music descriptions / tags with the configured music model."""
    import audio_enrich
    job = _require_job(slug)
    return {"slug": job.slug, **_audio_call(
        audio_enrich.caption_library, job.slug, tasks=tuple(tasks), redo=redo,
        max_seconds=max_seconds)}


def audio_transcribe(
    slug: str, *, redo: bool = False, language: str | None = None,
) -> dict[str, Any]:
    """Propose transcripts for a job's speech clips with the configured ASR model."""
    import audio_enrich
    job = _require_job(slug)
    return {"slug": job.slug, **_audio_call(
        audio_enrich.transcribe_library, job.slug, role="speech", redo=redo,
        language=language)}


def audio_lyrics(
    slug: str, *, engine: str = "qwen", redo: bool = False, separate: bool = False,
) -> dict[str, Any]:
    """Propose sung lyrics (``qwen`` / ``moss`` / ``both``), optionally from
    separated vocals. Stems are written under ``<data>/derived/<slug>/vocals``."""
    import audio_enrich
    job = _require_job(slug)
    import uuid
    work = paths.base_dir() / "derived" / job.slug / "vocals" / uuid.uuid4().hex[:8]
    return {"slug": job.slug, **_audio_call(
        audio_enrich.lyrics_library, job.slug, engine=engine, redo=redo,
        separate=separate, work_dir=work if separate else None)}


def audio_speakers(
    slug: str, *, clip_threshold: float | None = None, window_threshold: float | None = None,
) -> dict[str, Any]:
    """Flag speech clips whose voice may differ from the rest. Not diarization,
    and never a verification that a clip is single-speaker."""
    import audio_library
    import audio_runtime
    import audio_speaker

    job = _require_job(slug)
    clips = [str(t.path) for t in audio_library.iter_tracks(job.slug, role="speech")]
    if not clips:
        raise DatasetOpError(f"the audio library of {job.slug!r} has no speech clips")
    clip_t = audio_speaker.DEFAULT_CLIP_THRESHOLD if clip_threshold is None else clip_threshold
    window_t = audio_speaker.DEFAULT_WINDOW_THRESHOLD if window_threshold is None \
        else window_threshold
    try:
        result = audio_runtime.run_tool("speaker", {
            "model": str(audio_runtime.require_model("speaker")), "files": clips})
    except audio_runtime.AudioRuntimeError as exc:
        raise DatasetOpError(str(exc)) from None
    scores = audio_speaker.score_clips(
        result["results"], clip_threshold=clip_t, window_threshold=window_t)
    return {"slug": job.slug, "method": result.get("method"), "model": result.get("model"),
            "failed": result.get("failed", []),
            **audio_speaker.summarize(scores, clip_threshold=clip_t, window_threshold=window_t)}


def audio_proposals(slug: str, *, role: str | None = None) -> dict[str, Any]:
    """Every model / analysis value still waiting for a person's decision."""
    import audio_enrich
    job = _require_job(slug)
    rows = audio_enrich.open_proposals(job.slug, role=role)
    return {"slug": job.slug, "open_count": len(rows), "proposals": rows}


def _library_track(slug: str, track: str) -> Path:
    """Resolve ``<source>/<file>`` inside ``slug``'s audio library (no escapes)."""
    import audio_library
    root = audio_library.library_dir(slug).resolve()
    problem = DatasetOpError("track must be '<source>/<file>' inside the job's audio library")
    try:
        candidate = (root / track).resolve()
    except (OSError, ValueError):
        raise problem from None
    # Exactly <library>/<source>/<audio file> with a track record: sidecars and
    # anything deeper or elsewhere are not tracks.
    if (candidate.parent.parent != root or not candidate.is_file()
            or candidate.suffix.lower() not in audio_library.AUDIO_EXT
            or audio_library.read_record(candidate) is None):
        raise problem
    return candidate


def audio_decide(
    slug: str, track: str, field: str, decision: str, *, method: str | None = None,
    edited_value: Any = None,
) -> dict[str, Any]:
    """Accept (optionally with an edited value) or reject one proposal."""
    import audio_enrich
    job = _require_job(slug)
    if decision not in ("accept", "reject"):
        raise DatasetOpError("decision must be 'accept' or 'reject'")
    audio = _library_track(job.slug, track)
    if decision == "accept":
        _audio_call(audio_enrich.accept, audio, field, method=method, edited_value=edited_value)
    else:
        _audio_call(audio_enrich.reject, audio, field, method=method)
    return {"slug": job.slug, "track": track, "field": field, "decision": decision}


def audio_set_field(slug: str, track: str, field: str, value: Any) -> dict[str, Any]:
    """Set or clear one field by hand (recorded as human-written)."""
    import audio_enrich
    job = _require_job(slug)
    _audio_call(audio_enrich.set_value, _library_track(job.slug, track), field, value)
    return {"slug": job.slug, "track": track, "field": field}


_REDO_FIELDS: tuple[str, ...] = ("description", "tags", "lyrics", "transcript", "bpm",
                                 "keyscale")


def audio_redo(
    slug: str, track: str, field: str, *, engine: str = "qwen", separate: bool = False,
) -> dict[str, Any]:
    """Re-run the model or analysis for ONE field of ONE track; the result is a
    new proposal (the accepted value is untouched)."""
    import audio_enrich
    import audio_library
    job = _require_job(slug)
    if field not in _REDO_FIELDS:
        raise DatasetOpError(f"field must be one of {list(_REDO_FIELDS)}")
    only = [_library_track(job.slug, track)]
    role = audio_library.read_record(only[0]).role
    if field not in audio_enrich.fields_for(role):
        raise DatasetOpError(f"a {role} track has no {field!r} field")
    if field in ("bpm", "keyscale"):
        report = _audio_call(audio_enrich.analyze_library, job.slug, only=only)
    elif field in ("description", "tags"):
        task = "caption" if field == "description" else "tags"
        report = _audio_call(audio_enrich.caption_library, job.slug, tasks=(task,), only=only)
    elif field == "transcript":
        report = _audio_call(audio_enrich.transcribe_library, job.slug, role="speech",
                             only=only)
    else:
        import shutil
        import uuid
        work = paths.base_dir() / "derived" / job.slug / "vocals" / uuid.uuid4().hex[:8]
        try:
            report = _audio_call(
                audio_enrich.lyrics_library, job.slug, engine=engine, separate=separate,
                work_dir=work if separate else None, only=only)
        finally:
            shutil.rmtree(work, ignore_errors=True)  # stems are only an ASR input
    return {"slug": job.slug, "track": track, "field": field, **report}


def audio_tracks(slug: str, *, role: str | None = None) -> dict[str, Any]:
    """Every track of a job's audio library with its values, where each value
    came from, and the proposals waiting for a decision (for review)."""
    import audio_library
    job = _require_job(slug)
    rows = []
    for item in audio_library.iter_tracks(job.slug, role=role):
        record = item.record
        text_field = "transcript" if record.role == "speech" else "description"
        values = {text_field: item.text or None, "tags": record.tags,
                  "lyrics": "[Instrumental]" if record.instrumental else record.lyrics,
                  "bpm": record.bpm, "keyscale": record.keyscale}
        if record.role == "speech":
            values = {"transcript": values["transcript"]}
        import caption_provenance
        provenance = caption_provenance.read_provenance(item.path)
        sources = dict(record.sources)
        if item.text and text_field not in sources:
            sources[text_field] = provenance.source if provenance else "unknown"
        rows.append({
            "track": f"{item.source}/{item.path.name}", "role": record.role,
            "values": values, "sources": sources,
            "reviewed": bool(provenance and provenance.reviewed),
            "quality_flags": list(record.quality_flags),
            "proposals": {
                name: [e for e in entries if e.get("status") == "proposed"]
                for name, entries in record.proposals.items()
                if any(e.get("status") == "proposed" for e in entries)
            },
        })
    return {"slug": job.slug, "track_count": len(rows),
            "open_count": sum(len(v) for r in rows for v in r["proposals"].values()),
            "tracks": rows}


def audio_track_path(slug: str, track: str) -> Path:
    """The audio file of ``track`` (validated to be inside the job's library)."""
    return _library_track(_require_job(slug).slug, track)


_AUDIO_SUFFIXES: tuple[str, ...] = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac")


def split_audio(
    source: str | Path, out_dir: str | Path, **settings: float,
) -> dict[str, Any]:
    """Split a recording (or every audio file in a folder) at silences.

    Model-free: ``noise_db`` / ``min_silence_s`` / ``min_seconds`` /
    ``max_seconds`` / ``pad_s`` are adjustable. Segments are lossless FLAC in
    ``out_dir`` (outside the pipeline trees) with a record of source and cut
    times; a stretch cut at the maximum length is flagged ``hard_cut``.
    Sources are only read.
    """
    import audio_segment

    src, dest = Path(source), Path(out_dir)
    for root in (paths.sorted_root(), paths.queue_root(), paths.base_dir() / "audio"):
        try:
            dest.resolve().relative_to(root.resolve())
        except ValueError:
            continue
        raise DatasetOpError("out_dir must be outside the pipeline's data trees")
    try:
        chosen = audio_segment.SplitSettings(
            **{k: v for k, v in settings.items() if v is not None})
    except (TypeError, ValueError) as exc:
        raise DatasetOpError(f"invalid split settings: {exc}") from None
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.is_file() and not p.is_symlink()
                       and p.suffix.lower() in _AUDIO_SUFFIXES)
    elif src.is_file() and not src.is_symlink():
        files = [src]
    else:
        raise DatasetOpError("source must be an existing audio file or folder")
    if not files:
        raise DatasetOpError("no audio files found in the source folder")
    segments: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for path in files:
        try:
            segments += audio_segment.split_file(path, dest, chosen)
        except audio_segment.SegmentError as exc:
            failed.append({"source": path.name, "reason": str(exc)})
    return {
        "out_dir": str(dest), "segment_count": len(segments),
        "hard_cut_count": sum(1 for s in segments if s["hard_cut"]),
        "segments": segments, "failed": failed,
    }


# ── Video: scene split into a derived folder ─────────────────────────────────

_VIDEO_SUFFIXES: tuple[str, ...] = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")


def split_scenes(
    source: str | Path, out_dir: str | Path, *,
    threshold: float | None = None, min_seconds: float | None = None,
) -> dict[str, Any]:
    """Cut a video file (or every video in a folder) into one clip per scene.

    Sources are only read. Clips and their ``<stem>.clip.json`` records (source
    name + sha256, cut times) are written to ``out_dir``, which must not be
    inside the pipeline's queue/sorted trees - import it as a local folder so
    each scene is classified and captioned on its own.
    """
    import clip_derive

    src, dest = Path(source), Path(out_dir)
    for root in (paths.sorted_root(), paths.queue_root()):
        try:
            dest.resolve().relative_to(root.resolve())
        except ValueError:
            continue
        raise DatasetOpError("out_dir must be outside the pipeline's queue/sorted trees")
    if src.is_dir():
        files = sorted(p for p in src.iterdir()
                       if p.is_file() and not p.is_symlink()
                       and p.suffix.lower() in _VIDEO_SUFFIXES)
    elif src.is_file():
        files = [src]
    else:
        raise DatasetOpError("source must be an existing video file or folder")
    if not files:
        raise DatasetOpError("no video files found in the source folder")
    options = {k: v for k, v in (("threshold", threshold), ("min_seconds", min_seconds))
               if v is not None}
    clips: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for path in files:
        try:
            made = clip_derive.split_scenes(path, dest, **options)
        except clip_derive.ClipDeriveError as exc:
            failed.append({"source": path.name, "reason": str(exc)})
            continue
        clips += [{"clip": c.path.name, **c.record} for c in made]
    return {"out_dir": str(dest), "clip_count": len(clips), "clips": clips, "failed": failed}


__all__ = [
    "DatasetOpError", "DEFAULT_PAIR_SOURCE", "list_caption_profiles",
    "recaption_job", "ingest_edit_pairs", "pair_info", "pair_manually", "split_scenes",
    "DEFAULT_REFS_SOURCE", "ingest_reference_sets", "ingest_audio", "split_audio",
    "audio_env_check", "audio_analyze", "audio_caption", "audio_transcribe", "audio_lyrics",
    "audio_speakers", "audio_proposals", "audio_decide", "audio_set_field", "audio_redo",
    "audio_tracks", "audio_track_path",
]
