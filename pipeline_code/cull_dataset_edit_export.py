"""Write a ``cull-dataset`` v1 export with ``kind="image_edit"``.

Contract rule 4: the target is the edited result, ``control_1`` is the source
image and the caption is the edit instruction. Each sample must be an edit
pair as stored by :mod:`edit_pairs`::

    <export>/
      cull-dataset.json
      data/<id>.<ext>  data/<id>.txt      # target + instruction
      control_1/<id>.<ext>                # control_2/, control_3/ as needed
      val/data, val/control_N             # only with a train/val split

Same guarantees as the ``kind=image`` writer (:mod:`cull_dataset_export`):
copy-only, deterministic, planned in full before any byte is written, manifest
written last, and it refuses a non-empty ``out_dir``. It fails loudly — naming
every offending item id and writing nothing — when an item is not a pair, a
control is missing or unreadable, the instruction is empty, or the instruction
is a VLM draft nobody reviewed.
"""
from __future__ import annotations

import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import caption_provenance
import cull_dataset as cd
import cull_dataset_export as cde
import edit_pairs
from pipeline_logging import get_logger

logger = get_logger(__name__)

KIND: str = "image_edit"
_DRAFT_SOURCE: str = "vlm"


@dataclass(frozen=True)
class _PlannedEdit:
    """One edit item, fully decided before any byte is written."""

    item_id: str
    split: str
    sample: cde.SampleLike
    pair: edit_pairs.EditPair | None
    pair_error: str
    caption: str
    caption_source: str
    reviewed: bool
    provenance_recorded: bool = False

    @property
    def origin(self) -> str:
        sample = self.sample
        return f"{sample.category}/{sample.source}/{sample.image_path.name}"

    @property
    def controls(self) -> tuple[Path, ...]:
        return self.pair.controls if self.pair is not None else ()


# ── Planning (reads only) ────────────────────────────────────────────────────


def _load_pair(target: Path) -> tuple[edit_pairs.EditPair | None, str]:
    """``(pair, "")``, ``(None, "")`` for a plain image, or ``(None, reason)``
    when the pair sidecar is invalid."""
    try:
        return edit_pairs.read_pair(target), ""
    except edit_pairs.EditPairError as exc:
        return None, str(exc)


def _plan_one(
    sample: cde.SampleLike, item_id: str, trigger_word: str, train_val_split: float | None,
) -> _PlannedEdit:
    pair, pair_error = _load_pair(sample.image_path)
    recorded = caption_provenance.read_provenance(sample.image_path)
    instruction = edit_pairs.read_instruction(sample.image_path)
    return _PlannedEdit(
        item_id=item_id,
        split=cde.split_for(item_id, train_val_split),
        sample=sample,
        pair=pair,
        pair_error=pair_error,
        caption=cde.render_plain_caption(instruction, trigger_word) if instruction else "",
        caption_source=recorded.source if recorded else caption_provenance.UNKNOWN_SOURCE,
        reviewed=bool(recorded.reviewed) if recorded else False,
        provenance_recorded=recorded is not None,
    )


def _plan(
    samples: Sequence[cde.SampleLike], trigger_word: str, train_val_split: float | None,
) -> list[_PlannedEdit]:
    used: set[str] = set()
    return [
        _plan_one(sample, cde.make_item_id(sample.stem, used), trigger_word, train_val_split)
        for sample in samples
    ]


def _control_label(control: Path, planned: _PlannedEdit) -> str:
    return f"control_{planned.controls.index(control) + 1}"


def _with_detail(
    error: cd.DatasetContractError, details: dict[str, str],
) -> cd.DatasetContractError:
    """Append per-item detail lines (which control, why) to a contract error."""
    lines = [f"  {item_id}: {detail}" for item_id, detail in sorted(details.items())]
    return cd.DatasetContractError("\n".join([str(error), *lines]), error.item_ids)


def _check_plan(planned: Sequence[_PlannedEdit], allow_source_prompts: bool = False) -> None:
    """Raise for the first class of problem found; later checks assume the
    earlier ones passed (a missing control is only meaningful for a pair)."""
    bad_sidecar = [p for p in planned if p.pair_error]
    if bad_sidecar:
        raise _with_detail(
            cde._fail("have an invalid pair sidecar", bad_sidecar),
            {p.item_id: p.pair_error for p in bad_sidecar},
        )
    not_pairs = [p for p in planned if p.pair is None]
    if not_pairs:
        raise cde._fail("are not an edit pair (no control image)", not_pairs)
    missing = {
        p.item_id: ", ".join(_control_label(c, p) for c in p.pair.missing_controls)
        for p in planned if p.pair is not None and p.pair.missing_controls
    }
    if missing:
        offenders = [p for p in planned if p.item_id in missing]
        raise _with_detail(cde._fail("have a missing control", offenders), missing)
    no_instruction = [p for p in planned if not p.caption]
    if no_instruction:
        raise cde._fail("have no edit instruction", no_instruction)
    drafts = [p for p in planned if p.caption_source == _DRAFT_SOURCE and not p.reviewed]
    if drafts:
        raise cde._fail(
            "have an unreviewed VLM draft instruction (review it before export)", drafts,
        )
    unknown = [
        p for p in planned
        if p.caption_source == cde.SOURCE_PROMPT or not p.provenance_recorded
    ]
    if unknown and not allow_source_prompts:
        raise cde._fail(
            "have an instruction that is a scraped prompt or of unknown origin (review "
            "it in the dashboard, or pass allow_source_prompts to export it as it is)",
            unknown,
        )


def _unreadable_controls(planned: Sequence[_PlannedEdit]) -> dict[str, str]:
    return {
        p.item_id: ", ".join(
            _control_label(c, p) for c in p.controls if cde._image_size(c) is None
        )
        for p in planned
        if any(cde._image_size(c) is None for c in p.controls)
    }


def _measure(planned: Sequence[_PlannedEdit]) -> dict[str, tuple[int, int]]:
    """Target sizes by id; raises when a target or control cannot be read."""
    sizes = {p.item_id: cde._image_size(p.sample.image_path) for p in planned}
    unreadable = [p for p in planned if sizes[p.item_id] is None]
    if unreadable:
        raise cde._fail("could not be read as an image", unreadable)
    bad_controls = _unreadable_controls(planned)
    if bad_controls:
        offenders = [p for p in planned if p.item_id in bad_controls]
        raise _with_detail(cde._fail("have an unreadable control", offenders), bad_controls)
    return {item_id: size for item_id, size in sizes.items() if size is not None}


# ── Writing ──────────────────────────────────────────────────────────────────


def _copy_controls(out_dir: Path, planned: _PlannedEdit) -> list[str]:
    """Copy controls in order into ``control_N/``; return their manifest paths."""
    rels: list[str] = []
    for index, control in enumerate(planned.controls, start=1):
        control_dir = cd.control_dir_for(planned.split, index)
        rel = f"{control_dir}/{planned.item_id}{edit_pairs.control_source_ext(control)}"
        (out_dir / control_dir).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(control, out_dir / rel)
        rels.append(rel)
    return rels


def _write_item(out_dir: Path, planned: _PlannedEdit, size: tuple[int, int]) -> dict[str, Any]:
    """Copy controls + target, write the instruction; return the manifest item."""
    data_dir = cd.data_dir_for(planned.split)
    source = planned.sample.image_path
    target = f"{data_dir}/{planned.item_id}{source.suffix.lower()}"
    caption_file = f"{data_dir}/{planned.item_id}{cd.CAPTION_EXT}"
    controls = _copy_controls(out_dir, planned)
    (out_dir / data_dir).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, out_dir / target)
    (out_dir / caption_file).write_text(planned.caption, encoding="utf-8", newline="\n")
    return {
        "id": planned.item_id,
        "split": planned.split,
        "target": target,
        "caption_file": caption_file,
        "controls": controls,
        "references": [],
        "sha256": cd.sha256_file(out_dir / target),
        "caption_source": planned.caption_source,
        "reviewed": planned.reviewed,
        "width": size[0],
        "height": size[1],
    }


def _check_request(out_dir: Path, caption_profile: str) -> None:
    if not cd.CAPTION_PROFILE_RE.match(caption_profile):
        raise cd.DatasetContractError(
            f"caption_profile must match [a-z0-9_]+, got {caption_profile!r}"
        )
    if out_dir.exists() and any(out_dir.iterdir()):
        raise cd.DatasetContractError(
            f"output directory is not empty: {out_dir} (export into a fresh directory)"
        )


def write_edit_export(
    samples: Sequence[cde.SampleLike],
    out_dir: Path,
    *,
    caption_profile: str | None = None,
    trigger_word: str | None = None,
    train_val_split: float | None = None,
    allow_source_prompts: bool = False,
) -> dict[str, Any]:
    """Write a ``kind="image_edit"`` export of ``samples`` into the empty ``out_dir``.

    Every still-image sample must be an edit pair; video samples are counted
    in ``skipped_other_media`` and not exported. Returns the profile summary.

    Raises:
        cull_dataset.DatasetContractError: non-empty ``out_dir``, nothing to
            export, or items that are not pairs / have an invalid pair sidecar,
            a missing or unreadable control, an unreadable target, no
            instruction, or an unreviewed VLM draft instruction. ``item_ids``
            names every offender and nothing is written.
    """
    out_dir = Path(out_dir)
    caption_profile = caption_profile or cde.DEFAULT_CAPTION_PROFILE
    trigger = (trigger_word or "").strip()
    _check_request(out_dir, caption_profile)

    images = [s for s in samples if not s.is_video]
    planned = _plan(images, trigger, train_val_split)
    if not planned:
        raise cd.DatasetContractError(
            f"nothing to export: no {KIND} items in the selected KEPT categories"
        )
    _check_plan(planned, allow_source_prompts)
    sizes = _measure(planned)

    out_dir.mkdir(parents=True, exist_ok=True)
    items = [_write_item(out_dir, p, sizes[p.item_id]) for p in planned]
    manifest = cd.build_manifest(
        kind=KIND, caption_profile=caption_profile, trigger_word=trigger, items=items,
    )
    report = cd.finalize_export(out_dir, manifest)
    manifest_path = out_dir / cd.MANIFEST_NAME
    caption_warnings = _caption_warnings(planned, caption_profile, trigger)
    logger.info("wrote %d %s item(s) -> %s", len(items), KIND, out_dir)

    return {
        "sample_count": len(items),
        "kind": KIND,
        "caption_profile": caption_profile,
        "trigger_word": trigger,
        "manifest": str(manifest_path),
        "splits": dict(sorted(Counter(p.split for p in planned).items())),
        "caption_sources": dict(sorted(Counter(p.caption_source for p in planned).items())),
        "control_counts": dict(sorted(Counter(str(len(p.controls)) for p in planned).items())),
        "skipped_other_media": len(samples) - len(images),
        "warnings": [issue.to_dict() for issue in (*caption_warnings, *report.warnings)],
    }


def _caption_warnings(
    planned: Sequence[_PlannedEdit], caption_profile: str, trigger: str,
) -> list[cd.Issue]:
    """Length / trigger warnings for the instructions (same checks as images)."""
    import caption_layouts
    import caption_profiles

    profile = caption_profiles.PROFILES.get(caption_profile)
    if profile is None:
        return []
    return [
        issue for p in planned
        for issue in caption_layouts.validate_sidecar(
            profile, p.caption, trigger, item_id=p.item_id)
        if issue.severity == "warning"
    ]


__all__ = ["KIND", "write_edit_export"]
