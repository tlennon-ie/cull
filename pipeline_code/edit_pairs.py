"""Edit pairs — one target image, 1..3 ordered controls and an instruction.

An *edit item* trains an image-edit model: the **target** is the edited result,
``control_1`` is the source image (further controls are extra inputs, in
order) and the caption is the edit **instruction**.

On-disk representation (everything lives BESIDE the target, in the same queue
or sorted folder)::

    <stem>.png                      # target — the only file with a media suffix
    <stem>.txt                      # the instruction (the usual caption sidecar)
    <stem>.pair.json                # {"format", "version", "controls": [names…]}
    <stem>.control_1.png.ctrl       # control_1 (source), original bytes
    <stem>.control_2.jpg.ctrl       # control_2 … control_3, when present
    <stem>.caption.json             # instruction provenance (caption_provenance)

Controls keep their original bytes but end in ``.ctrl``, so no enumerator that
filters by media suffix (the queue pop, ``export_profiles.iter_samples``,
``hf_export``, ``requeue_sorted``, the index, the CLI/MCP counters) can ever
treat a control as a standalone sample. A hidden sub-directory would NOT give
that guarantee: several of those walk the tree recursively. Because every
companion is named ``<stem>.<something>``, the dashboard's existing
``glob("<stem>.*")`` sibling sweeps already move and delete a pair as a unit.

Rules this module enforces:

  * Pairs are never guessed and a "before" image is never synthesised. The
    matcher pairs files only by identical stem and reports everything else.
  * A pair sidecar may only name its own sibling controls. Any other name
    (separators, ``..``, another stem, a wrong index) is rejected, so a
    crafted sidecar can never point outside its folder.
  * Writes are atomic (temp file + replace) and user files are only copied.

Stdlib + Pillow only; no dependency on the rest of cull beyond logging.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from pipeline_logging import get_logger

logger = get_logger(__name__)

PAIR_FORMAT: str = "cull-edit-pair"
PAIR_VERSION: int = 1
PAIR_SUFFIX: str = ".pair.json"
CONTROL_SUFFIX: str = ".ctrl"
INSTRUCTION_SUFFIX: str = ".txt"
MIN_CONTROLS: int = 1
MAX_CONTROLS: int = 3
# Still-image types a target or control may be (mirrors the feeder's set).
IMAGE_SUFFIXES: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")

_TMP_SUFFIX: str = ".tmp"
_TARGET_ROLE: str = "target"
_EXT_ALTERNATION: str = "|".join(re.escape(s[1:]) for s in IMAGE_SUFFIXES)
_CONTROL_TAIL_RE = re.compile(
    rf"\.control_(?P<index>[1-{MAX_CONTROLS}])\.(?P<ext>{_EXT_ALTERNATION})"
    rf"{re.escape(CONTROL_SUFFIX)}\Z",
)


class EditPairError(ValueError):
    """An edit pair (or a request to create one) is invalid."""


# ── Model ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class EditPair:
    """A target with its ordered controls (``controls[0]`` is control_1)."""

    target: Path
    controls: tuple[Path, ...]

    @property
    def stem(self) -> str:
        return self.target.stem

    @property
    def sidecar(self) -> Path:
        return pair_sidecar_path(self.target)

    @property
    def instruction(self) -> str:
        """The edit instruction from ``<stem>.txt`` (``""`` when absent)."""
        return read_instruction(self.target)

    @property
    def missing_controls(self) -> tuple[Path, ...]:
        """Controls the sidecar lists that are not on disk."""
        return tuple(p for p in self.controls if not p.is_file())


@dataclass(frozen=True)
class MatchedPair:
    """One unambiguous stem match across the targets and control folders."""

    stem: str
    target: Path
    controls: tuple[Path, ...]


@dataclass(frozen=True)
class MatchProblem:
    """A stem that could not be paired. ``role`` is ``target`` or ``control_N``."""

    stem: str
    role: str
    paths: tuple[Path, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stem": self.stem,
            "role": self.role,
            "paths": [str(p) for p in self.paths],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MatchResult:
    """Outcome of matching: nothing in ``unmatched``/``ambiguous`` is paired."""

    matched: tuple[MatchedPair, ...]
    unmatched: tuple[MatchProblem, ...]
    ambiguous: tuple[MatchProblem, ...]


# ── Names ────────────────────────────────────────────────────────────────────


def pair_sidecar_path(target: Path) -> Path:
    """``<stem>.pair.json`` beside ``target``."""
    return target.with_name(f"{target.stem}{PAIR_SUFFIX}")


def instruction_path(target: Path) -> Path:
    """``<stem>.txt`` beside ``target`` — the edit instruction."""
    return target.with_name(f"{target.stem}{INSTRUCTION_SUFFIX}")


def control_file_name(stem: str, index: int, ext: str) -> str:
    """Stored name of control ``index`` (1-based) for the target ``stem``."""
    suffix = ext.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise EditPairError(f"control must be one of {list(IMAGE_SUFFIXES)}, got {ext!r}")
    if not MIN_CONTROLS <= index <= MAX_CONTROLS:
        raise EditPairError(f"control index must be {MIN_CONTROLS}..{MAX_CONTROLS}, got {index}")
    return f"{stem}.control_{index}{suffix}{CONTROL_SUFFIX}"


def control_source_ext(control: Path) -> str:
    """The image suffix a stored control had before ``.ctrl`` (e.g. ``.png``)."""
    match = _CONTROL_TAIL_RE.search(control.name)
    if match is None:
        raise EditPairError(f"not a stored control file: {control.name!r}")
    return f".{match.group('ext').lower()}"


def _parse_control_name(stem: str, name: str) -> tuple[int, str] | None:
    """``(index, ext)`` when ``name`` is a control of ``stem``, else ``None``."""
    prefix_len = len(stem)
    if name[:prefix_len] != stem:
        return None
    match = _CONTROL_TAIL_RE.fullmatch(name[prefix_len:])
    if match is None:
        return None
    return int(match.group("index")), f".{match.group('ext').lower()}"


# ── Reading ──────────────────────────────────────────────────────────────────


def _load_sidecar(sidecar: Path) -> list[Any]:
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EditPairError(f"pair sidecar {sidecar.name} is not readable JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EditPairError(f"pair sidecar {sidecar.name} must be a JSON object")
    if payload.get("format") != PAIR_FORMAT:
        raise EditPairError(f"pair sidecar {sidecar.name} has format {payload.get('format')!r}")
    version = payload.get("version")
    if version != PAIR_VERSION or isinstance(version, bool):
        raise EditPairError(f"pair sidecar {sidecar.name} has unsupported version {version!r}")
    controls = payload.get("controls")
    if not isinstance(controls, list) or not MIN_CONTROLS <= len(controls) <= MAX_CONTROLS:
        raise EditPairError(
            f"pair sidecar {sidecar.name} must list {MIN_CONTROLS}..{MAX_CONTROLS} controls"
        )
    return controls


def _checked_control(folder: Path, stem: str, index: int, raw: Any) -> Path:
    """Resolve control ``index`` from a sidecar entry, or raise.

    The entry must be exactly this target's own control name — a bare sibling
    file name, never a path — and must not resolve (via a link) elsewhere.
    """
    parsed = _parse_control_name(stem, raw) if isinstance(raw, str) else None
    if parsed is None or parsed[0] != index:
        raise EditPairError(
            f"pair sidecar for {stem!r}: control_{index} must be a sibling file named "
            f"'{stem}.control_{index}.<ext>{CONTROL_SUFFIX}', got {raw!r}"
        )
    path = folder / raw
    if path.resolve().parent != folder.resolve():
        raise EditPairError(f"pair sidecar for {stem!r}: control_{index} escapes its folder")
    return path


def read_pair(target: Path) -> EditPair | None:
    """The pair ``target`` belongs to, or ``None`` when it is a plain image.

    Control files are NOT required to exist (see
    :attr:`EditPair.missing_controls`) so callers can name what is missing.

    Raises:
        EditPairError: the sidecar is malformed or names anything other than
            this target's own sibling controls.
    """
    sidecar = pair_sidecar_path(target)
    if not sidecar.is_file():
        return None
    names = _load_sidecar(sidecar)
    controls = tuple(
        _checked_control(target.parent, target.stem, index, raw)
        for index, raw in enumerate(names, start=1)
    )
    return EditPair(target=target, controls=controls)


def is_pair(target: Path) -> bool:
    """True when a pair sidecar sits beside ``target`` (valid or not)."""
    return pair_sidecar_path(target).is_file()


def read_instruction(target: Path) -> str:
    """The stripped instruction text beside ``target`` (``""`` when absent)."""
    path = instruction_path(target)
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("could not read instruction %s: %s", path, exc)
        return ""


# ── Writing ──────────────────────────────────────────────────────────────────


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + _TMP_SUFFIX)
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _copy_atomic(source: Path, dest: Path) -> None:
    tmp = dest.with_name(dest.name + _TMP_SUFFIX)
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _sidecar_text(names: Sequence[str]) -> str:
    payload = {"format": PAIR_FORMAT, "version": PAIR_VERSION, "controls": list(names)}
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def write_instruction(target: Path, text: str) -> None:
    """Atomically write the instruction sidecar beside ``target``."""
    _write_text_atomic(instruction_path(target), text.strip())


def _check_readable_image(path: Path, what: str) -> None:
    if not path.is_file():
        raise EditPairError(f"{what} does not exist: {path}")
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise EditPairError(f"{what} must be one of {list(IMAGE_SUFFIXES)}: {path.name}")
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception as exc:  # noqa: BLE001 - Pillow raises many types for bad files
        raise EditPairError(f"{what} is not a readable image: {path.name} ({exc})") from exc


def _check_control_sources(target_source: Path, sources: Sequence[Path]) -> None:
    if not MIN_CONTROLS <= len(sources) <= MAX_CONTROLS:
        raise EditPairError(
            f"an edit pair needs {MIN_CONTROLS}..{MAX_CONTROLS} controls, got {len(sources)}"
        )
    resolved_target = target_source.resolve()
    for index, source in enumerate(sources, start=1):
        _check_readable_image(source, f"control_{index}")
        if source.resolve() == resolved_target:
            raise EditPairError(
                f"control_{index} is the target file itself; a target cannot be its own control"
            )


def _install_controls(folder: Path, stem: str, sources: Sequence[Path]) -> tuple[Path, ...]:
    """Copy validated control sources beside the target and write the sidecar."""
    names = [
        control_file_name(stem, index, source.suffix)
        for index, source in enumerate(sources, start=1)
    ]
    for source, name in zip(sources, names):
        _copy_atomic(source, folder / name)
    _write_text_atomic(folder / f"{stem}{PAIR_SUFFIX}", _sidecar_text(names))
    return tuple(folder / name for name in names)


def write_pair(
    target: Path,
    control_sources: Sequence[Path],
    *,
    instruction: str | None = None,
    replace: bool = False,
) -> EditPair:
    """Make the existing image ``target`` an edit pair (manual pairing).

    Control sources are COPIED beside the target in order (``control_sources[0]``
    becomes control_1); the originals are never touched. ``instruction``, when
    given, is written to ``<stem>.txt``.

    Raises:
        EditPairError: bad control count, unreadable image, a control that is
            the target itself, or an existing pair without ``replace=True``.
    """
    _check_readable_image(target, "target")
    _check_control_sources(target, control_sources)
    stale = companions_for(target.parent, target.stem)
    if stale and not replace:
        raise EditPairError(f"{target.name} is already a pair; pass replace=True to re-pair it")
    controls = _install_controls(target.parent, target.stem, control_sources)
    keep = {*controls, pair_sidecar_path(target)}
    for leftover in stale:
        if leftover not in keep:
            leftover.unlink(missing_ok=True)
    if instruction is not None:
        write_instruction(target, instruction)
    return EditPair(target=target, controls=controls)


def stage_pair(
    dest_dir: Path,
    target_source: Path,
    control_sources: Sequence[Path],
    *,
    instruction: str | None = None,
) -> EditPair:
    """Copy a whole pair into ``dest_dir`` (ingest). Sources are only read.

    The target lands LAST, so a queue watching ``dest_dir`` can never pop a
    target whose controls are not there yet. On failure every file this call
    created is removed.

    Raises:
        EditPairError: invalid sources (see :func:`write_pair`).
        FileExistsError: ``dest_dir`` already holds a file for this stem.
        OSError: a copy failed.
    """
    _check_readable_image(target_source, "target")
    _check_control_sources(target_source, control_sources)
    stem = target_source.stem
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / target_source.name
    occupied = stem_files(dest_dir, stem)
    if occupied:
        raise FileExistsError(f"{dest_dir} already has files for stem {stem!r}")
    try:
        controls = _install_controls(dest_dir, stem, control_sources)
        if instruction is not None and instruction.strip():
            write_instruction(target, instruction)
            # The instruction came with the user's own files. Record that
            # before the target lands, so sorting never labels it a scraped
            # prompt (which a re-caption run would then replace).
            import caption_provenance
            caption_provenance.write_provenance(
                target, caption_provenance.CaptionProvenance(source="sidecar"))
        _copy_atomic(target_source, target)
    except BaseException:
        for leftover in stem_files(dest_dir, stem):
            leftover.unlink(missing_ok=True)
        raise
    return EditPair(target=target, controls=controls)


# ── Companions (keep a pair together) ────────────────────────────────────────


def stem_files(folder: Path, stem: str) -> tuple[Path, ...]:
    """Every file in ``folder`` named ``<stem>.<anything>`` (sorted)."""
    if not folder.is_dir():
        return ()
    prefix = f"{stem}."
    return tuple(sorted(
        (p for p in folder.iterdir() if p.name.startswith(prefix) and p.is_file()),
        key=lambda p: p.name,
    ))


def companions_for(folder: Path, stem: str) -> tuple[Path, ...]:
    """Pair sidecar + stored controls of the target ``stem`` in ``folder``.

    Found by NAME inside ``folder`` only — never by following what a sidecar
    says — so the result cannot leave the folder even for a hostile sidecar.
    Empty when the item is not a pair.
    """
    sidecar_name = f"{stem}{PAIR_SUFFIX}"
    return tuple(
        p for p in stem_files(folder, stem)
        if p.name == sidecar_name or _parse_control_name(stem, p.name) is not None
    )


def companion_paths(target: Path) -> tuple[Path, ...]:
    """Every file that must move or be deleted with ``target``: the pair
    sidecar and its controls. Safe (empty) when ``target`` is not a pair."""
    return companions_for(target.parent, target.stem)


def _companion_dest_name(src_stem: str, dest_stem: str, name: str) -> str:
    parsed = _parse_control_name(src_stem, name)
    if parsed is None:
        return f"{dest_stem}{PAIR_SUFFIX}"
    return control_file_name(dest_stem, parsed[0], parsed[1])


def _renamed_sidecar_text(sidecar: Path, src_stem: str, dest_stem: str) -> str | None:
    """Sidecar text with control names re-keyed to ``dest_stem``; ``None`` when
    the sidecar is invalid (it is then moved verbatim and stays invalid)."""
    try:
        names = _load_sidecar(sidecar)
        parsed = [_parse_control_name(src_stem, n) if isinstance(n, str) else None for n in names]
    except EditPairError:
        return None
    if any(p is None for p in parsed):
        return None
    return _sidecar_text([control_file_name(dest_stem, p[0], p[1]) for p in parsed if p])


def move_companions(
    src_dir: Path, src_stem: str, dest_dir: Path, dest_stem: str | None = None,
) -> tuple[Path, ...]:
    """Move the pair sidecar + controls of ``src_stem`` to ``dest_dir``.

    With ``dest_stem`` the companions are re-keyed to the target's new name
    (the vision worker renames on sort; requeue renames back). Use this when
    the caller moves the target itself. No-op (``()``) when not a pair.

    Raises:
        FileExistsError: a destination name is taken; nothing is moved.
    """
    new_stem = dest_stem or src_stem
    companions = companions_for(src_dir, src_stem)
    if not companions:
        return ()
    plan = [(p, dest_dir / _companion_dest_name(src_stem, new_stem, p.name)) for p in companions]
    taken = [dest for _, dest in plan if dest.exists()]
    if taken:
        raise FileExistsError(f"refusing to overwrite {taken[0]}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    sidecar_name = f"{src_stem}{PAIR_SUFFIX}"
    for source, dest in plan:
        rewritten = (
            _renamed_sidecar_text(source, src_stem, new_stem)
            if source.name == sidecar_name and new_stem != src_stem else None
        )
        if rewritten is None:
            shutil.move(str(source), str(dest))
        else:
            _write_text_atomic(dest, rewritten)
            source.unlink()
    return tuple(dest for _, dest in plan)


def move_with_companions(
    target: Path, dest_dir: Path, *, new_stem: str | None = None,
) -> Path:
    """Move ``target`` and its pair companions to ``dest_dir``; return the new
    target path. Safe for a plain image (only the image moves). The caption
    sidecars (``.txt``, ``.caption.json``, ``.vision.json``) are the caller's.

    Raises:
        FileExistsError: the target or a companion would be overwritten;
            nothing is moved.
    """
    stem = new_stem or target.stem
    final = dest_dir / f"{stem}{target.suffix}"
    if final.exists():
        raise FileExistsError(f"refusing to overwrite {final}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    move_companions(target.parent, target.stem, dest_dir, stem)
    shutil.move(str(target), str(final))
    return final


def delete_with_companions(target: Path) -> tuple[Path, ...]:
    """Delete ``target`` and its pair companions; return what was removed.
    Safe for a plain image. Other sidecars are left to the caller."""
    doomed = (*companion_paths(target), target)
    for path in doomed:
        path.unlink(missing_ok=True)
    return doomed


# ── Matching by folder / name (never guesses) ────────────────────────────────


def _by_stem(paths: Sequence[Path]) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(paths, key=lambda p: p.name):
        grouped[path.stem].append(path)
    return grouped


def _role(index: int) -> str:
    return _TARGET_ROLE if index == 0 else f"control_{index}"


def _classify_stem(
    stem: str, groups: Sequence[dict[str, list[Path]]],
) -> tuple[MatchedPair | None, list[MatchProblem], list[MatchProblem]]:
    """Decide one stem: ``(match, unmatched, ambiguous)``."""
    found = [group.get(stem, []) for group in groups]
    ambiguous = [
        MatchProblem(
            stem, _role(index), tuple(paths),
            f"{len(paths)} candidates share this stem in the {_role(index)} folder",
        )
        for index, paths in enumerate(found) if len(paths) > 1
    ]
    if ambiguous:
        return None, [], ambiguous
    if not found[0]:
        unmatched = [
            MatchProblem(stem, _role(index), tuple(paths), "no target with this stem")
            for index, paths in enumerate(found) if paths
        ]
        return None, unmatched, []
    absent = [_role(index) for index, paths in enumerate(found) if not paths]
    if absent:
        reason = f"no file with this stem in {', '.join(absent)}"
        return None, [MatchProblem(stem, _TARGET_ROLE, tuple(found[0]), reason)], []
    return MatchedPair(stem, found[0][0], tuple(paths[0] for paths in found[1:])), [], []


def match_names(
    targets: Sequence[Path], control_sets: Sequence[Sequence[Path]],
) -> MatchResult:
    """Pair files by IDENTICAL stem (extensions may differ). Pure: no I/O.

    ``control_sets[0]`` holds the control_1 candidates, and so on. A stem is
    matched only when exactly one target and exactly one file in EVERY control
    set carry it. Anything else is reported, never resolved:

      * ``unmatched`` — a target missing a control, or a control with no target;
      * ``ambiguous`` — more than one candidate for a stem in one folder.
    """
    if not MIN_CONTROLS <= len(control_sets) <= MAX_CONTROLS:
        raise EditPairError(
            f"matching needs {MIN_CONTROLS}..{MAX_CONTROLS} control folders, "
            f"got {len(control_sets)}"
        )
    groups = [_by_stem(targets), *(_by_stem(paths) for paths in control_sets)]
    matched: list[MatchedPair] = []
    unmatched: list[MatchProblem] = []
    ambiguous: list[MatchProblem] = []
    for stem in sorted({stem for group in groups for stem in group}):
        match, missing, clashes = _classify_stem(stem, groups)
        if match is not None:
            matched.append(match)
        unmatched.extend(missing)
        ambiguous.extend(clashes)
    return MatchResult(tuple(matched), tuple(unmatched), tuple(ambiguous))


def list_images(folder: Path) -> tuple[Path, ...]:
    """Image files directly inside ``folder`` (not recursive; hidden files and
    symlinks skipped - a link could pull a file from outside the folder into
    the dataset)."""
    if not folder.is_dir():
        raise EditPairError(f"not a directory: {folder}")
    return tuple(sorted(
        (
            p for p in folder.iterdir()
            if p.is_file() and not p.is_symlink() and not p.name.startswith(".")
            and p.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda p: p.name,
    ))


def match_folders(targets_dir: Path, control_dirs: Sequence[Path]) -> MatchResult:
    """:func:`match_names` over a targets folder and ordered control folders
    (``control_dirs[0]`` = control_1 = the source images). Read-only.

    Raises:
        EditPairError: a folder is missing, no / too many control folders, or
            a folder is used twice (a target can never be its own "before").
    """
    if not MIN_CONTROLS <= len(control_dirs) <= MAX_CONTROLS:
        raise EditPairError(
            f"matching needs {MIN_CONTROLS}..{MAX_CONTROLS} control folders, "
            f"got {len(control_dirs)}"
        )
    folders = [targets_dir, *control_dirs]
    listings = [list_images(folder) for folder in folders]
    resolved = [folder.resolve() for folder in folders]
    if len(set(resolved)) != len(resolved):
        raise EditPairError("targets and control folders must differ; the same folder was given twice")
    return match_names(listings[0], listings[1:])


__all__ = [
    "PAIR_FORMAT", "PAIR_VERSION", "PAIR_SUFFIX", "CONTROL_SUFFIX", "MAX_CONTROLS",
    "IMAGE_SUFFIXES", "EditPairError", "EditPair", "MatchedPair", "MatchProblem",
    "MatchResult", "pair_sidecar_path", "instruction_path", "control_file_name",
    "control_source_ext", "read_pair", "is_pair", "read_instruction",
    "write_instruction", "write_pair", "stage_pair", "stem_files", "companions_for",
    "companion_paths", "move_companions", "move_with_companions",
    "delete_with_companions", "match_names", "list_images", "match_folders",
]
