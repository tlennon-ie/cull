"""Write a ``cull-dataset`` v1 export from sorted samples.

The contract (layout, manifest fields, validation) lives in
:mod:`cull_dataset`; this module turns the KEPT samples that
``export_profiles.iter_samples`` yields into that layout. It is reached through
``export_profiles.export_dataset(slug, "cull-dataset", out_dir, **opts)``.

Guarantees:

  * COPY-ONLY — sources under ``data/sorted`` are only read.
  * Deterministic — same library + options => same ids, splits and manifest.
  * Fails loudly — every problem names the offending item ids, and nothing is
    written when the plan is invalid. The manifest is written last, so an
    interrupted export has none and cannot be mistaken for a dataset.
  * Captions are rendered through :mod:`caption_layouts` for the chosen
    :mod:`caption_profiles` profile, so the trigger word lands where that
    model's trainer reads it. A scraped generation prompt
    (``caption_source == "source_prompt"``) is never exported as a training
    caption unless the caller passes ``allow_source_prompts=True`` — and
    neither is a caption of UNKNOWN origin (no provenance record: a library
    sorted before provenance existed, or a failed record write), because it
    may be one.

``kind="image"`` is written here; ``kind="image_edit"`` is dispatched to
:mod:`cull_dataset_edit_export` with the library's edit pairs (see
:mod:`edit_pairs`). A pair's target is never exported as a plain image, and a
plain image is never exported as an edit item. ``kind="video"`` is dispatched
to :mod:`cull_dataset_video_export` (measured, grid-conformed clips). Other
kinds raise.
"""
from __future__ import annotations

import hashlib
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from PIL import Image

import caption_layouts
import caption_profiles
import caption_provenance
import cull_dataset as cd
import edit_pairs
from caption_profiles import CaptionProfile
from pipeline_logging import get_logger

logger = get_logger(__name__)

PROFILE_NAME: str = "cull-dataset"
DEFAULT_KIND: str = "image"
DEFAULT_CAPTION_PROFILE: str = caption_profiles.DEFAULT_PROFILE
SOURCE_PROMPT: str = "source_prompt"
EDIT_KIND: str = "image_edit"
VIDEO_KIND: str = "video"
VIDEO_REF_KIND: str = "video_ref"
# music / speech are written from the audio library, not from sorted samples
# (see cull_dataset_audio_export; export_profiles dispatches them).
AUDIO_KINDS: tuple[str, ...] = ("music", "speech")
SUPPORTED_KINDS: tuple[str, ...] = ("image", EDIT_KIND, VIDEO_KIND, VIDEO_REF_KIND, *AUDIO_KINDS)

_ID_STRIP_RE = re.compile(r"[^A-Za-z0-9_-]+")
_FALLBACK_ID: str = "item"
_MAX_IDS_IN_MESSAGE: int = 20


class SampleLike(Protocol):
    """The slice of ``export_profiles.Sample`` this exporter reads."""

    image_path: Path
    caption: str
    meta: dict[str, Any] | None
    category: str
    source: str
    stem: str

    @property
    def is_video(self) -> bool: ...


@dataclass(frozen=True)
class _Planned:
    """One item, fully decided before any byte is written."""

    item_id: str
    split: str
    sample: SampleLike
    caption: str
    caption_source: str
    reviewed: bool = False
    provenance_recorded: bool = False
    written_for: str | None = None
    render_error: str = ""

    @property
    def may_be_scraped(self) -> bool:
        """A scraped prompt, or text whose origin nobody recorded."""
        unknown = not self.provenance_recorded and self.caption_source != "vlm"
        return self.caption_source == SOURCE_PROMPT or unknown

    @property
    def origin(self) -> str:
        sample = self.sample
        return f"{sample.category}/{sample.source}/{sample.image_path.name}"


# ── Planning (pure) ──────────────────────────────────────────────────────────


def make_item_id(stem: str, used: set[str]) -> str:
    """Map a source stem to a contract id (``[A-Za-z0-9_-]+``), unique in ``used``.

    Uniqueness is case-insensitive so two ids can never collide on a
    case-insensitive filesystem. ``used`` (casefolded ids) is updated.
    """
    base = _ID_STRIP_RE.sub("_", stem).strip("_") or _FALLBACK_ID
    candidate = base
    attempt = 0
    while candidate.casefold() in used:
        attempt += 1
        candidate = f"{base}_{attempt}"
    used.add(candidate.casefold())
    return candidate


def split_for(item_id: str, train_val_split: float | None) -> str:
    """Deterministic ``train``/``val`` assignment from a hash of the id."""
    if not train_val_split or train_val_split <= 0:
        return "train"
    digest = hashlib.sha256(item_id.encode("utf-8")).hexdigest()
    fraction = int(digest[:8], 16) / 0x100000000
    return "val" if fraction < float(train_val_split) else "train"


def render_plain_caption(caption: str, trigger_word: str) -> str:
    """Final plain-layout sidecar text: one paragraph, trigger word first."""
    body = " ".join(caption.split())
    return caption_layouts.with_trigger(body, trigger_word)


def _render(profile: CaptionProfile, caption: str, trigger_word: str) -> tuple[str, str]:
    """``(sidecar_text, error)`` for one source caption; empty text if none."""
    if not caption.strip():
        return "", ""
    try:
        record = caption_layouts.record_from_sidecar(profile, caption)
        return caption_layouts.render(profile, record, trigger_word), ""
    except caption_layouts.CaptionRenderError as exc:
        return "", str(exc)


def _plan(
    samples: Sequence[SampleLike], profile: CaptionProfile, trigger_word: str,
    train_val_split: float | None,
) -> list[_Planned]:
    used: set[str] = set()
    planned: list[_Planned] = []
    for sample in samples:
        item_id = make_item_id(sample.stem, used)
        text, error = _render(profile, sample.caption, trigger_word)
        recorded = caption_provenance.read_provenance(sample.image_path)
        provenance = recorded or caption_provenance.resolve(
            sample.image_path, sample.caption, sample.meta)
        planned.append(_Planned(
            item_id=item_id,
            split=split_for(item_id, train_val_split),
            sample=sample,
            caption=text,
            caption_source=provenance.source,
            reviewed=provenance.reviewed,
            provenance_recorded=recorded is not None,
            written_for=provenance.profile,
            render_error=error,
        ))
    return planned


def _profile_mismatches(planned: Sequence[_Planned], profile: CaptionProfile) -> list[cd.Issue]:
    """Warn when a caption was written for a profile with another writing style
    (e.g. tags exported under a prose model). The ``.txt`` is shared, so only
    the provenance record knows what it was written for."""
    issues: list[cd.Issue] = []
    for item in planned:
        origin = caption_profiles.PROFILES.get(item.written_for or "")
        if origin is not None and origin.style != profile.style:
            issues.append(cd.Issue(
                "warning", "caption_profile_mismatch",
                f"caption was written for {origin.id!r} ({origin.style}); exporting as "
                f"{profile.id!r} ({profile.style}) - re-caption for this profile", item.item_id))
    return issues


def _caption_issues(
    planned: Sequence[_Planned], profile: CaptionProfile, trigger_word: str,
) -> list[cd.Issue]:
    issues: list[cd.Issue] = []
    for item in planned:
        issues.extend(caption_layouts.validate_sidecar(
            profile, item.caption, trigger_word, item_id=item.item_id))
    return issues


def _check_plan(
    planned: Sequence[_Planned], profile: CaptionProfile, trigger_word: str,
    allow_source_prompts: bool,
) -> list[cd.Issue]:
    """Raise on any item that must not be exported; return caption warnings."""
    unrenderable = [p for p in planned if p.render_error]
    if unrenderable:
        raise _fail(
            f"have a caption that does not fit the {profile.id!r} profile "
            f"({unrenderable[0].render_error})", unrenderable)
    uncaptioned = [p for p in planned if not p.caption]
    if uncaptioned:
        raise _fail("have no caption", uncaptioned)
    scraped = [p for p in planned if p.may_be_scraped]
    if scraped and not allow_source_prompts:
        raise _fail(
            "carry a scraped generation prompt or a caption of unknown origin, not a "
            "known training caption (re-caption them, review them in the dashboard, or "
            "pass allow_source_prompts to export the text as it is on purpose)", scraped)
    issues = [*_caption_issues(planned, profile, trigger_word),
              *_profile_mismatches(planned, profile)]
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        bad_ids = {i.item_id for i in errors}
        raise _fail(
            f"have an invalid {profile.id!r} caption ([{errors[0].code}] {errors[0].message})",
            [p for p in planned if p.item_id in bad_ids])
    return [i for i in issues if i.severity == "warning"]


def _fail(problem: str, offenders: Sequence[_Planned]) -> cd.DatasetContractError:
    shown = ", ".join(f"{p.item_id} ({p.origin})" for p in offenders[:_MAX_IDS_IN_MESSAGE])
    more = len(offenders) - _MAX_IDS_IN_MESSAGE
    suffix = f" … and {more} more" if more > 0 else ""
    return cd.DatasetContractError(
        f"{len(offenders)} item(s) {problem}: {shown}{suffix}",
        tuple(p.item_id for p in offenders),
    )


# ── Writing ──────────────────────────────────────────────────────────────────


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as img:
            width, height = img.size
        return int(width), int(height)
    except (OSError, ValueError) as exc:
        logger.warning("could not read dimensions for %s: %s", path, exc)
        return None


def _write_item(out_dir: Path, planned: _Planned, size: tuple[int, int]) -> dict[str, Any]:
    """Copy one target + write its sidecar; return the manifest item."""
    data_dir = cd.data_dir_for(planned.split)
    ext = planned.sample.image_path.suffix.lower()
    target = f"{data_dir}/{planned.item_id}{ext}"
    caption_file = f"{data_dir}/{planned.item_id}{cd.CAPTION_EXT}"
    (out_dir / data_dir).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(planned.sample.image_path, out_dir / target)
    (out_dir / caption_file).write_text(planned.caption, encoding="utf-8", newline="\n")
    return {
        "id": planned.item_id,
        "split": planned.split,
        "target": target,
        "caption_file": caption_file,
        "controls": [],
        "references": [],
        "sha256": cd.sha256_file(out_dir / target),
        "caption_source": planned.caption_source,
        "reviewed": planned.reviewed,
        "width": size[0],
        "height": size[1],
    }


def resolve_profile(kind: str, caption_profile: str | None) -> CaptionProfile:
    """The caption profile for a request, checked against ``kind``."""
    profile_id = caption_profile or caption_profiles.default_profile_for_kind(kind)
    try:
        profile = caption_profiles.get_profile(profile_id)
    except caption_profiles.UnknownCaptionProfile as exc:
        raise cd.DatasetContractError(f"caption_profile: {exc}") from None
    if kind not in profile.kinds:
        usable = [p.id for p in caption_profiles.profiles_for_kind(kind)]
        raise cd.DatasetContractError(
            f"caption_profile {profile.id!r} is not for kind {kind!r}; choose one of {usable}"
        )
    return profile


def check_request(out_dir: Path, kind: str) -> None:
    """Reject an unknown / unimplemented kind or a non-empty output directory."""
    if kind not in cd.KINDS:
        raise cd.DatasetContractError(f"kind must be one of {list(cd.KINDS)}, got {kind!r}")
    if kind not in SUPPORTED_KINDS:
        raise cd.DatasetContractError(
            f"kind {kind!r} is not implemented yet; supported: {list(SUPPORTED_KINDS)}"
        )
    if out_dir.exists() and any(out_dir.iterdir()):
        raise cd.DatasetContractError(
            f"output directory is not empty: {out_dir} (export into a fresh directory)"
        )
    _refuse_library_dir(out_dir)


def _refuse_library_dir(out_dir: Path) -> None:
    """An export inside the queue / sorted trees would be picked up as library
    items by the tools that walk them."""
    import paths

    resolved = out_dir.resolve()
    for root in (paths.sorted_root(), paths.queue_root()):
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        raise cd.DatasetContractError(
            "output directory is inside the pipeline's queue/sorted tree; "
            "export somewhere else (e.g. data/exports/)")


def _write_edit_kind(
    samples: Sequence[SampleLike], stills: Sequence[SampleLike], out_dir: Path,
    profile: CaptionProfile, trigger: str, train_val_split: float | None,
    allow_source_prompts: bool,
) -> dict[str, Any]:
    """Export the library's edit pairs as ``kind="image_edit"``."""
    import cull_dataset_edit_export  # lazy: that module imports this one

    pairs = [s for s in stills if edit_pairs.is_pair(s.image_path)]
    summary = cull_dataset_edit_export.write_edit_export(
        pairs, out_dir, caption_profile=profile.id, trigger_word=trigger,
        train_val_split=train_val_split, allow_source_prompts=allow_source_prompts,
    )
    return {**summary, "skipped_other_media": len(samples) - len(pairs)}


def write_export(
    samples: Sequence[SampleLike],
    out_dir: Path,
    *,
    kind: str | None = None,
    caption_profile: str | None = None,
    trigger_word: str | None = None,
    train_val_split: float | None = None,
    allow_source_prompts: bool = False,
    clip_rule: str | None = None,
    max_frames: int | None = None,
    min_frames: int | None = None,
) -> dict[str, Any]:
    """Write a ``cull-dataset`` export of ``samples`` into the empty ``out_dir``.

    ``clip_rule`` / ``max_frames`` / ``min_frames`` apply to ``kind="video"``
    only (see :mod:`cull_dataset_video_export`).

    Returns the profile summary (merged into ``export_dataset``'s summary).

    Raises:
        cull_dataset.DatasetContractError: unsupported ``kind``, unknown or
            mismatched ``caption_profile``, non-empty ``out_dir``, no
            exportable items, or items with a missing / invalid caption, a
            scraped prompt (unless ``allow_source_prompts``) or an unreadable
            image. ``item_ids`` on the error names every offender.
    """
    kind = kind or DEFAULT_KIND
    trigger = " ".join((trigger_word or "").split())
    check_request(out_dir, kind)
    if kind in AUDIO_KINDS:
        raise cd.DatasetContractError(
            f"kind {kind!r} is exported from the audio library; call "
            "export_profiles.export_dataset, which routes it there")
    profile = resolve_profile(kind, caption_profile)
    caption_profile = profile.id

    if kind in (VIDEO_KIND, VIDEO_REF_KIND):
        import cull_dataset_video_export  # lazy: that module imports this one
        return cull_dataset_video_export.write_video_export(
            samples, out_dir, profile=profile, trigger_word=trigger,
            train_val_split=train_val_split, allow_source_prompts=allow_source_prompts,
            clip_rule=clip_rule, max_frames=max_frames, min_frames=min_frames, kind=kind,
        )
    stills = [s for s in samples if not s.is_video]
    if kind == EDIT_KIND:
        return _write_edit_kind(
            samples, stills, out_dir, profile, trigger, train_val_split, allow_source_prompts)
    images = [s for s in stills if not edit_pairs.is_pair(s.image_path)]
    planned = _plan(images, profile, trigger, train_val_split)
    if not planned:
        raise cd.DatasetContractError(
            f"nothing to export: no {kind} items in the selected KEPT categories"
        )
    caption_warnings = _check_plan(planned, profile, trigger, allow_source_prompts)
    sizes = {p.item_id: _image_size(p.sample.image_path) for p in planned}
    unreadable = [p for p in planned if sizes[p.item_id] is None]
    if unreadable:
        raise _fail("could not be read as an image", unreadable)

    out_dir.mkdir(parents=True, exist_ok=True)
    items = [_write_item(out_dir, p, sizes[p.item_id]) for p in planned]  # type: ignore[arg-type]
    manifest = cd.build_manifest(
        kind=kind, caption_profile=caption_profile, trigger_word=trigger, items=items,
    )
    report = cd.finalize_export(out_dir, manifest)
    manifest_path = out_dir / cd.MANIFEST_NAME

    splits = Counter(p.split for p in planned)
    return {
        "sample_count": len(items),
        "kind": kind,
        "caption_profile": caption_profile,
        "trigger_word": trigger,
        "manifest": str(manifest_path),
        "splits": dict(sorted(splits.items())),
        "caption_sources": dict(sorted(Counter(p.caption_source for p in planned).items())),
        "reviewed_count": sum(1 for p in planned if p.reviewed),
        "unknown_provenance_count": sum(1 for p in planned if not p.provenance_recorded),
        "skipped_other_media": len(samples) - len(images),
        "warnings": [issue.to_dict() for issue in (*caption_warnings, *report.warnings)],
    }


__all__ = [
    "PROFILE_NAME", "SUPPORTED_KINDS", "DEFAULT_KIND", "DEFAULT_CAPTION_PROFILE",
    "make_item_id", "split_for", "render_plain_caption", "resolve_profile",
    "check_request", "write_export",
]
