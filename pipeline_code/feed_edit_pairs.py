"""Ingest edit pairs from the user's matched folders into a destination folder.

Given a targets folder (the edited results) and one or more ORDERED control
folders (``control_dirs[0]`` = control_1 = the source images), files are paired
by identical stem via :func:`edit_pairs.match_folders` and each matched pair is
copied into ``dest_dir`` in the on-disk pair representation (see
:mod:`edit_pairs`). The optional instruction is the target's own
``<stem>.txt`` in the targets folder.

Guarantees:

  * COPY-ONLY — the user's folders are only read.
  * Nothing is guessed — unmatched and ambiguous stems are reported with
    reasons and never ingested; no "before" image is ever synthesised.
  * Never overwrites — a stem that already has files in ``dest_dir`` is
    reported as skipped, so a second run is a no-op.

This is a plain function, not a supervised worker: it is not registered in
``run_pipeline`` and reads no job config.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import edit_pairs
from edit_pairs import MatchedPair, MatchProblem, MatchResult
from pipeline_logging import get_logger

logger = get_logger(__name__)

_ALREADY_PRESENT: str = "destination already has files for this stem"


@dataclass(frozen=True)
class IngestedPair:
    """One pair now present in the destination folder."""

    stem: str
    target: Path
    controls: tuple[Path, ...]
    has_instruction: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "stem": self.stem,
            "target": str(self.target),
            "controls": [str(p) for p in self.controls],
            "has_instruction": self.has_instruction,
        }


@dataclass(frozen=True)
class SkippedPair:
    """A matched pair that was not ingested, and why."""

    stem: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"stem": self.stem, "reason": self.reason}


@dataclass(frozen=True)
class IngestReport:
    """What an ingest did. Only ``ingested`` items were written."""

    ingested: tuple[IngestedPair, ...]
    unmatched: tuple[MatchProblem, ...]
    ambiguous: tuple[MatchProblem, ...]
    skipped: tuple[SkippedPair, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ingested_count": len(self.ingested),
            "unmatched_count": len(self.unmatched),
            "ambiguous_count": len(self.ambiguous),
            "skipped_count": len(self.skipped),
            "ingested": [i.to_dict() for i in self.ingested],
            "unmatched": [p.to_dict() for p in self.unmatched],
            "ambiguous": [p.to_dict() for p in self.ambiguous],
            "skipped": [s.to_dict() for s in self.skipped],
        }


def _source_instruction(target: Path) -> str:
    """The user's ``<stem>.txt`` beside a source target (``""`` when absent)."""
    return edit_pairs.read_instruction(target)


def _ingest_one(match: MatchedPair, dest_dir: Path) -> IngestedPair | SkippedPair:
    if edit_pairs.stem_files(dest_dir, match.stem):
        return SkippedPair(match.stem, _ALREADY_PRESENT)
    instruction = _source_instruction(match.target)
    try:
        pair = edit_pairs.stage_pair(
            dest_dir, match.target, match.controls, instruction=instruction or None,
        )
    except (edit_pairs.EditPairError, OSError) as exc:
        logger.warning("edit pair %s not ingested: %s", match.stem, exc)
        return SkippedPair(match.stem, str(exc))
    return IngestedPair(match.stem, pair.target, pair.controls, bool(instruction))


def ingest_pairs(match: MatchResult, dest_dir: Path) -> IngestReport:
    """Copy every matched pair of ``match`` into ``dest_dir``.

    Unmatched and ambiguous stems pass straight through to the report. A pair
    that cannot be copied (unreadable image, name already present, I/O error)
    is reported in ``skipped`` with the reason and leaves no partial files.
    """
    outcomes = [_ingest_one(pair, dest_dir) for pair in match.matched]
    report = IngestReport(
        ingested=tuple(o for o in outcomes if isinstance(o, IngestedPair)),
        unmatched=match.unmatched,
        ambiguous=match.ambiguous,
        skipped=tuple(o for o in outcomes if isinstance(o, SkippedPair)),
    )
    logger.info(
        "edit-pair ingest -> %s: %d ingested, %d unmatched, %d ambiguous, %d skipped",
        dest_dir, len(report.ingested), len(report.unmatched),
        len(report.ambiguous), len(report.skipped),
    )
    return report


def ingest_folders(
    targets_dir: Path, control_dirs: Sequence[Path], dest_dir: Path,
) -> IngestReport:
    """Match ``targets_dir`` against the ordered ``control_dirs`` and ingest.

    Raises:
        edit_pairs.EditPairError: a folder is missing, used twice, or the
            number of control folders is not 1..3.
    """
    return ingest_pairs(edit_pairs.match_folders(targets_dir, control_dirs), dest_dir)


__all__ = [
    "IngestedPair", "SkippedPair", "IngestReport", "ingest_pairs", "ingest_folders",
]
