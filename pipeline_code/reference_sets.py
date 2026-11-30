"""Reference sets — ordered image / video / audio references for a video target.

Some video models (MiniMax-H3 Ref2VA) train on a target clip plus an ORDERED
list of references. This module is the single place that knows how a
reference set is stored beside its target in the queue / sorted trees::

    clip.mp4                   target (the only media-suffixed file)
    clip.txt                   caption
    clip.refs.json             {"format":"cull-ref-set","version":1,"references":[
                                 {"type":"image","file":"clip.ref_1.png.ref"},
                                 {"type":"video","file":"clip.ref_2.mp4.ref","visual_only":true},
                                 {"type":"audio","file":"clip.ref_3.wav.ref"}]}
    clip.ref_1.png.ref         reference 1, original bytes
    clip.ref_2.mp4.ref         reference 2 …

References carry a ``.ref`` suffix so no media enumerator (queue, exporters,
indexer) ever treats one as a standalone sample. Order is exactly what the
caller gave; nothing is matched or guessed. ``visual_only`` marks a video
reference whose sound must not be used.

Lookups go by NAME inside the target's folder and never follow what a sidecar
says, so a hostile sidecar cannot cause a read or move outside that folder.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from pipeline_logging import get_logger

logger = get_logger(__name__)

FORMAT: str = "cull-ref-set"
VERSION: int = 1
SIDECAR_SUFFIX: str = ".refs.json"
REF_SUFFIX: str = ".ref"
# musubi's H3 loader accepts at most this many references per item.
MAX_REFERENCES: int = 12

TYPE_BY_EXT: dict[str, str] = {
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
    ".mp4": "video", ".mov": "video", ".webm": "video", ".mkv": "video",
    ".wav": "audio", ".flac": "audio", ".mp3": "audio", ".m4a": "audio",
}
_EXT_ALTERNATION: str = "|".join(re.escape(ext[1:]) for ext in TYPE_BY_EXT)
_REF_TAIL_RE = re.compile(
    rf"\.ref_(?P<index>[1-9]\d?)\.(?P<ext>{_EXT_ALTERNATION})\.ref", re.IGNORECASE)


class ReferenceSetError(ValueError):
    """A reference set is invalid or cannot be written as requested."""


@dataclass(frozen=True)
class Reference:
    """One stored reference. ``visual_only`` is meaningful for videos only."""

    type: str
    path: Path
    visual_only: bool = False

    @property
    def source_ext(self) -> str:
        """The original media extension (``clip.ref_2.mp4.ref`` -> ``.mp4``)."""
        return Path(self.path.name[: -len(REF_SUFFIX)]).suffix.lower()


@dataclass(frozen=True)
class ReferenceSet:
    """A target with its ordered references (``references[0]`` is reference 1)."""

    target: Path
    references: tuple[Reference, ...]

    @property
    def missing(self) -> tuple[Path, ...]:
        return tuple(ref.path for ref in self.references if not ref.path.is_file())


@dataclass(frozen=True)
class ReferenceSource:
    """A file to store as a reference (read only, never moved)."""

    path: Path
    visual_only: bool = False


# ── Names ────────────────────────────────────────────────────────────────────


def sidecar_path(target: Path) -> Path:
    return target.with_name(f"{target.stem}{SIDECAR_SUFFIX}")


def ref_file_name(stem: str, index: int, ext: str) -> str:
    return f"{stem}.ref_{index}{ext.lower()}{REF_SUFFIX}"


def _parse_ref_name(stem: str, name: str) -> tuple[int, str] | None:
    """``(index, ext)`` when ``name`` is a reference of ``stem``, else ``None``."""
    if name[: len(stem)] != stem:
        return None
    match = _REF_TAIL_RE.fullmatch(name[len(stem):])
    if match is None:
        return None
    return int(match.group("index")), f".{match.group('ext').lower()}"


def reference_type(path: Path) -> str:
    """``image`` / ``video`` / ``audio`` from the file extension.

    Raises:
        ReferenceSetError: the extension is not a supported reference type.
    """
    kind = TYPE_BY_EXT.get(path.suffix.lower())
    if kind is None:
        raise ReferenceSetError(
            f"{path.name}: unsupported reference type (use {sorted(TYPE_BY_EXT)})")
    return kind


# ── Reading ──────────────────────────────────────────────────────────────────


def is_ref_set(target: Path) -> bool:
    """True when a reference sidecar sits beside ``target`` (valid or not)."""
    return sidecar_path(target).is_file()


def _entries(sidecar: Path) -> list[Any]:
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReferenceSetError(f"{sidecar.name} is not readable JSON: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != FORMAT \
            or payload.get("version") != VERSION:
        raise ReferenceSetError(f"{sidecar.name} is not a {FORMAT} v{VERSION} sidecar")
    entries = payload.get("references")
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_REFERENCES:
        raise ReferenceSetError(
            f"{sidecar.name} must list 1-{MAX_REFERENCES} references")
    return entries


def _checked(folder: Path, stem: str, index: int, entry: Any) -> Reference:
    """One sidecar entry, accepted only as the bare sibling name it must be."""
    name = entry.get("file") if isinstance(entry, dict) else None
    parsed = _parse_ref_name(stem, name) if isinstance(name, str) else None
    if parsed is None or parsed[0] != index:
        raise ReferenceSetError(
            f"reference {index} of {stem!r} must be named {stem}.ref_{index}.<ext>{REF_SUFFIX}")
    kind = TYPE_BY_EXT[parsed[1]]
    if entry.get("type") != kind:
        raise ReferenceSetError(f"reference {index} of {stem!r}: type does not match {name!r}")
    visual_only = entry.get("visual_only") is True
    if visual_only and kind != "video":
        raise ReferenceSetError(f"reference {index} of {stem!r}: only a video can be visual_only")
    path = folder / name
    if path.is_symlink() or path.resolve().parent != folder.resolve():
        raise ReferenceSetError(f"reference {index} of {stem!r} resolves outside its folder")
    return Reference(type=kind, path=path, visual_only=visual_only)


def read_refs(target: Path) -> ReferenceSet | None:
    """The reference set of ``target``, or ``None`` when it has none.

    Missing reference files do not raise (see :attr:`ReferenceSet.missing`).

    Raises:
        ReferenceSetError: the sidecar is unreadable or names anything but the
            expected sibling files.
    """
    sidecar = sidecar_path(target)
    if not sidecar.is_file():
        return None
    entries = _entries(sidecar)
    references = tuple(
        _checked(target.parent, target.stem, index, entry)
        for index, entry in enumerate(entries, start=1)
    )
    return ReferenceSet(target=target, references=references)


# ── Writing ──────────────────────────────────────────────────────────────────


def _copy_atomic(source: Path, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _sidecar_text(stem: str, sources: Sequence[ReferenceSource]) -> str:
    references = []
    for index, source in enumerate(sources, start=1):
        entry: dict[str, Any] = {
            "type": reference_type(source.path),
            "file": ref_file_name(stem, index, source.path.suffix),
        }
        if source.visual_only:
            entry["visual_only"] = True
        references.append(entry)
    payload = {"format": FORMAT, "version": VERSION, "references": references}
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def check_sources(target_source: Path, sources: Sequence[ReferenceSource]) -> None:
    """Validate an ordered reference list before anything is written.

    Raises:
        ReferenceSetError: wrong count, missing file, unsupported type,
            ``visual_only`` on a non-video, or the target used as a reference.
    """
    if not 1 <= len(sources) <= MAX_REFERENCES:
        raise ReferenceSetError(
            f"an item takes 1-{MAX_REFERENCES} references, got {len(sources)}")
    for index, source in enumerate(sources, start=1):
        if not source.path.is_file():
            raise ReferenceSetError(f"reference {index} not found: {source.path.name}")
        if source.path.is_symlink():
            raise ReferenceSetError(
                f"reference {index} is a symlink; references must be real files")
        if reference_type(source.path) != "video" and source.visual_only:
            raise ReferenceSetError(f"reference {index}: only a video can be visual_only")
        if source.path.resolve() == target_source.resolve():
            raise ReferenceSetError(f"reference {index} is the target itself")


def install_refs(folder: Path, stem: str, sources: Sequence[ReferenceSource]) -> None:
    """Copy ``sources`` into ``folder`` as the references of ``stem`` + sidecar."""
    folder.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(sources, start=1):
        _copy_atomic(source.path, folder / ref_file_name(stem, index, source.path.suffix))
    sidecar = folder / f"{stem}{SIDECAR_SUFFIX}"
    tmp = sidecar.with_name(sidecar.name + ".tmp")
    tmp.write_text(_sidecar_text(stem, sources), encoding="utf-8", newline="\n")
    os.replace(tmp, sidecar)


def write_refs(
    target: Path, sources: Sequence[ReferenceSource], *, replace: bool = False,
) -> ReferenceSet:
    """Give the existing ``target`` an ordered reference set (sources are copied).

    Raises:
        ReferenceSetError: invalid sources, or a set exists and ``replace`` is False.
    """
    if not target.is_file():
        raise ReferenceSetError(f"target not found: {target.name}")
    check_sources(target, sources)
    stale = companions_for(target.parent, target.stem)
    if stale and not replace:
        raise ReferenceSetError(
            f"{target.name} already has references; pass replace=True to replace them")
    for leftover in stale:
        leftover.unlink(missing_ok=True)
    install_refs(target.parent, target.stem, sources)
    result = read_refs(target)
    assert result is not None
    return result


# ── Companions (keep a set together) ─────────────────────────────────────────


def companions_for(folder: Path, stem: str) -> tuple[Path, ...]:
    """Sidecar + stored references of ``stem`` in ``folder`` (empty if none)."""
    if not folder.is_dir():
        return ()
    sidecar_name = f"{stem}{SIDECAR_SUFFIX}"
    return tuple(sorted(
        (p for p in folder.iterdir() if p.is_file()
         and (p.name == sidecar_name or _parse_ref_name(stem, p.name) is not None)),
        key=lambda p: p.name,
    ))


def _renamed_sidecar(sidecar: Path, src_stem: str, dest_stem: str) -> str | None:
    """Sidecar text re-keyed to ``dest_stem``; ``None`` if it cannot be parsed."""
    try:
        entries = _entries(sidecar)
    except ReferenceSetError:
        return None
    renamed = []
    for entry in entries:
        name = entry.get("file") if isinstance(entry, dict) else None
        parsed = _parse_ref_name(src_stem, name) if isinstance(name, str) else None
        if parsed is None:
            return None
        renamed.append({**entry, "file": ref_file_name(dest_stem, parsed[0], parsed[1])})
    payload = {"format": FORMAT, "version": VERSION, "references": renamed}
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def move_companions(
    src_dir: Path, src_stem: str, dest_dir: Path, dest_stem: str | None = None,
) -> tuple[Path, ...]:
    """Move the reference sidecar + files of ``src_stem`` to ``dest_dir``,
    re-keyed to ``dest_stem``. No-op (``()``) when the item has no references.

    Raises:
        FileExistsError: a destination name is taken; nothing is moved.
    """
    new_stem = dest_stem or src_stem
    companions = companions_for(src_dir, src_stem)
    if not companions:
        return ()
    sidecar_name = f"{src_stem}{SIDECAR_SUFFIX}"
    plan = []
    for source in companions:
        parsed = _parse_ref_name(src_stem, source.name)
        name = f"{new_stem}{SIDECAR_SUFFIX}" if parsed is None \
            else ref_file_name(new_stem, parsed[0], parsed[1])
        plan.append((source, dest_dir / name))
    taken = [dest for _, dest in plan if dest.exists()]
    if taken:
        raise FileExistsError(f"refusing to overwrite {taken[0]}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    for source, dest in plan:
        text = _renamed_sidecar(source, src_stem, new_stem) \
            if source.name == sidecar_name and new_stem != src_stem else None
        if text is None:
            shutil.move(str(source), str(dest))
        else:
            dest.write_text(text, encoding="utf-8", newline="\n")
            source.unlink()
    return tuple(dest for _, dest in plan)


__all__ = [
    "FORMAT", "VERSION", "SIDECAR_SUFFIX", "REF_SUFFIX", "MAX_REFERENCES", "TYPE_BY_EXT",
    "ReferenceSetError", "Reference", "ReferenceSet", "ReferenceSource", "sidecar_path",
    "ref_file_name", "reference_type", "is_ref_set", "read_refs", "check_sources",
    "install_refs", "write_refs", "companions_for", "move_companions",
]
