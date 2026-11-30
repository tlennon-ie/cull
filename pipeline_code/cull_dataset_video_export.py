"""Write a ``kind="video"`` ``cull-dataset`` export: measured, conformed clips.

Every sorted clip is MEASURED with ffprobe (real fps, counted frames, audio
presence) and, when a :mod:`clip_rules` rule applies, conformed into the
export directory: converted to the rule's frame rate and trimmed to the
largest frame count on its grid — never padded, never time-stretched — with
the audio kept in sync and muxed into the file (no audio sidecar). A clip
that already conforms is copied byte for byte. Sources under ``data/sorted``
are only read.

Clips too short for the grid (or that cannot be measured) are REJECTED with a
reason and listed in the summary; the export fails outright when none remain.
How each clip was made (source name + sha256, cut times, fps, method) is
written to ``cull-derivations.json`` beside the manifest.

Captions go through the same profile / provenance / scraped-prompt checks as
images (:mod:`cull_dataset_export`).

``kind="video_ref"`` exports only the clips that carry a reference set
(:mod:`reference_sets`): each ordered reference is copied to
``refs/<id>_<n>.<ext>`` and listed in the item's ``references``. A video
reference marked visual-only, or one with no audio stream, gets
``audio_path: null``. A missing reference file is an export error.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import clip_derive
import clip_rules
import cull_dataset as cd
import cull_dataset_export as cde
import media_probe
import reference_sets
from caption_profiles import CaptionProfile
from clip_rules import ClipRule
from media_probe import MediaInfo
from pipeline_logging import get_logger

logger = get_logger(__name__)

KIND: str = "video"
REF_KIND: str = "video_ref"
DERIVATIONS_NAME: str = "cull-derivations.json"
NO_RULE: str = "none"
# Warn when conforming cut more than this many seconds the caption may describe.
_CAPTION_DRIFT_WARN_S: float = 1.0


@dataclass(frozen=True)
class _Clip:
    """A planned item with its measured source and the clip to cut from it."""

    planned: Any
    info: MediaInfo
    spec: clip_derive.ClipSpec
    dropped_s: float


def resolve_rule(profile: CaptionProfile, clip_rule: str | None) -> ClipRule | None:
    """The clip rule to conform to: explicit, else implied by the profile.

    ``clip_rule="none"`` (or a profile with no implied rule) means clips are
    measured and copied without conforming.
    """
    if clip_rule == NO_RULE:
        return None
    rule_id = clip_rule or clip_rules.PROFILE_RULES.get(profile.id)
    if rule_id is None:
        return None
    try:
        return clip_rules.get_rule(rule_id)
    except clip_rules.UnknownClipRule as exc:
        raise cd.DatasetContractError(f"clip_rule: {exc}") from None


def _plan_clip(
    planned: Any, rule: ClipRule | None, max_frames: int | None, min_frames: int | None,
) -> _Clip | str:
    """A :class:`_Clip` for one item, or the reason it is rejected."""
    source = planned.sample.image_path
    info = media_probe.probe(source)
    if info is None or not info.has_video:
        return "could not be measured as a video"
    if not info.frame_count or info.fps is None:
        return "frame count or frame rate could not be measured"
    if rule is None:
        spec = clip_derive.ClipSpec(source=source, frame_count=info.frame_count, fps=info.fps)
        return _Clip(planned, info, spec, 0.0)
    available = clip_rules.frames_at_fps(info.frame_count, info.fps, rule.fps)
    plan = clip_rules.plan_clip(available, rule, max_frames=max_frames, min_frames=min_frames)
    if isinstance(plan, clip_rules.ClipRejection):
        return plan.reason
    spec = clip_derive.ClipSpec(source=source, frame_count=plan.frame_count, fps=plan.fps)
    return _Clip(planned, info, spec, plan.dropped_frames / float(rule.fps))


def _write_clip(out_dir: Path, clip: _Clip) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create one clip + sidecar; return ``(manifest item, derivation record)``."""
    planned = clip.planned
    data_dir = cd.data_dir_for(planned.split)
    rule_free_copy = clip.spec.frame_count == clip.info.frame_count and \
        clip.spec.fps == clip.info.fps
    ext = clip.info.path.suffix.lower() if rule_free_copy else clip_derive.CLIP_EXT
    target = f"{data_dir}/{planned.item_id}{ext}"
    caption_file = f"{data_dir}/{planned.item_id}{cd.CAPTION_EXT}"
    (out_dir / data_dir).mkdir(parents=True, exist_ok=True)
    if rule_free_copy:
        import shutil
        shutil.copyfile(clip.info.path, out_dir / target)
        measured = media_probe.probe(out_dir / target) or clip.info
        record = {"source": clip.info.path.name, "method": "copy"}
    else:
        derived = clip_derive.derive_clip(clip.spec, out_dir / target, source_info=clip.info)
        measured, record = derived.info, derived.record
    (out_dir / caption_file).write_text(planned.caption, encoding="utf-8", newline="\n")
    item = {
        "id": planned.item_id,
        "split": planned.split,
        "target": target,
        "caption_file": caption_file,
        "controls": [],
        "references": [],
        "sha256": cd.sha256_file(out_dir / target),
        "caption_source": planned.caption_source,
        "reviewed": planned.reviewed,
        **measured.manifest_fields(),
    }
    return item, record


def _check_references(planned: Sequence[Any]) -> dict[str, reference_sets.ReferenceSet]:
    """The reference set of every planned item, or raise naming the offenders."""
    sets: dict[str, reference_sets.ReferenceSet] = {}
    invalid: dict[str, str] = {}
    for item in planned:
        try:
            found = reference_sets.read_refs(item.sample.image_path)
        except reference_sets.ReferenceSetError as exc:
            invalid[item.item_id] = str(exc)
            continue
        if found is None:
            invalid[item.item_id] = "has no reference set"
        elif found.missing:
            invalid[item.item_id] = "missing " + ", ".join(p.name for p in found.missing)
        else:
            sets[item.item_id] = found
    if invalid:
        error = cde._fail(
            "have an invalid or incomplete reference set", [
                p for p in planned if p.item_id in invalid])
        detail = "\n".join(f"  {item_id}: {why}" for item_id, why in sorted(invalid.items()))
        raise cd.DatasetContractError(f"{error}\n{detail}", error.item_ids)
    return sets


def _write_references(
    out_dir: Path, item_id: str, refs: reference_sets.ReferenceSet,
) -> list[dict[str, Any]]:
    """Copy an item's references into ``refs/`` and return their manifest entries."""
    import shutil

    (out_dir / cd.REFS_DIR).mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for index, ref in enumerate(refs.references, start=1):
        rel = f"{cd.REFS_DIR}/{item_id}_{index}{ref.source_ext}"
        shutil.copyfile(ref.path, out_dir / rel)
        entry: dict[str, Any] = {"type": ref.type, "path": rel}
        if ref.type == "video":
            info = media_probe.probe(out_dir / rel)
            if ref.visual_only or info is None or not info.has_audio:
                entry["audio_path"] = None
        entries.append(entry)
    return entries


def _clip_warnings(clips: Sequence[_Clip], rule: ClipRule | None) -> list[cd.Issue]:
    warnings: list[cd.Issue] = []
    for clip in clips:
        item_id = clip.planned.item_id
        if clip.dropped_s > _CAPTION_DRIFT_WARN_S:
            warnings.append(cd.Issue(
                "warning", "caption_may_cover_cut_frames",
                f"{clip.dropped_s:.1f} s were cut from the end; the caption may describe them",
                item_id))
        note = clip_rules.size_warning(clip.info.width, clip.info.height, rule) if rule else None
        if note:
            warnings.append(cd.Issue("warning", "size_not_on_multiple", note, item_id))
    return warnings


def write_video_export(
    samples: Sequence[cde.SampleLike],
    out_dir: Path,
    *,
    profile: CaptionProfile,
    trigger_word: str = "",
    train_val_split: float | None = None,
    allow_source_prompts: bool = False,
    clip_rule: str | None = None,
    max_frames: int | None = None,
    min_frames: int | None = None,
    kind: str = KIND,
) -> dict[str, Any]:
    """Write a ``kind="video"`` (or ``"video_ref"``) export of the video
    ``samples`` into ``out_dir``.

    Raises:
        cull_dataset.DatasetContractError: ffprobe missing, unknown
            ``clip_rule``, no video items, caption problems (as for images),
            or every clip rejected. ``item_ids`` names the offenders.
        clip_derive.ClipDeriveError: an encode failed or came out wrong; no
            manifest is written.
    """
    if media_probe.ffprobe_path() is None or media_probe.ffmpeg_path() is None:
        raise cd.DatasetContractError(
            "video export needs ffmpeg and ffprobe to measure and conform clips; "
            "install ffmpeg (both tools) and retry")
    rule = resolve_rule(profile, clip_rule)
    videos = [s for s in samples if s.is_video]
    if kind == REF_KIND:
        videos = [s for s in videos if reference_sets.is_ref_set(s.image_path)]
    planned = cde._plan(videos, profile, trigger_word, train_val_split)
    if not planned:
        raise cd.DatasetContractError(
            f"nothing to export: no {kind} items in the selected KEPT categories")
    caption_warnings = cde._check_plan(planned, profile, trigger_word, allow_source_prompts)
    ref_sets = _check_references(planned) if kind == REF_KIND else {}

    outcomes = [(p, _plan_clip(p, rule, max_frames, min_frames)) for p in planned]
    clips = [o for _, o in outcomes if isinstance(o, _Clip)]
    rejected = [(p, o) for p, o in outcomes if isinstance(o, str)]
    if not clips:
        raise cde._fail(f"were rejected ({rejected[0][1]})", [p for p, _ in rejected])

    out_dir.mkdir(parents=True, exist_ok=True)
    written = [_write_clip(out_dir, clip) for clip in clips]
    items = [item for item, _ in written]
    for item in items:
        if item["id"] in ref_sets:
            item["references"] = _write_references(out_dir, item["id"], ref_sets[item["id"]])
    derivations = {item["id"]: record for item, record in written}
    (out_dir / DERIVATIONS_NAME).write_text(
        json.dumps(dict(sorted(derivations.items())), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    manifest = cd.build_manifest(
        kind=kind, caption_profile=profile.id, trigger_word=trigger_word, items=items)
    report = cd.finalize_export(out_dir, manifest)
    manifest_path = out_dir / cd.MANIFEST_NAME
    warnings = [*caption_warnings, *_clip_warnings(clips, rule), *report.warnings]
    logger.info("wrote %d %s item(s) -> %s (%d rejected)",
                len(items), kind, out_dir, len(rejected))

    return {
        "sample_count": len(items),
        "kind": kind,
        "caption_profile": profile.id,
        "trigger_word": trigger_word,
        "clip_rule": rule.id if rule else NO_RULE,
        "manifest": str(manifest_path),
        "derivations": str(out_dir / DERIVATIONS_NAME),
        "splits": dict(sorted(Counter(c.planned.split for c in clips).items())),
        "caption_sources": dict(sorted(
            Counter(c.planned.caption_source for c in clips).items())),
        "methods": dict(sorted(Counter(r["method"] for r in derivations.values()).items())),
        "with_audio": sum(1 for item in items if item.get("has_audio")),
        "reference_count": sum(len(item["references"]) for item in items),
        "rejected": [
            {"id": p.item_id, "item": p.origin, "reason": reason} for p, reason in rejected
        ],
        "skipped_other_media": len(samples) - len(videos),
        "warnings": [issue.to_dict() for issue in warnings],
    }


__all__ = ["KIND", "REF_KIND", "DERIVATIONS_NAME", "NO_RULE", "resolve_rule", "write_video_export"]
