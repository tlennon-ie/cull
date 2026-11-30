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
                       if p.is_file() and p.suffix.lower() in _VIDEO_SUFFIXES)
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
]
