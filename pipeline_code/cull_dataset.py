"""``cull-dataset`` v1 — the export contract shared with Bracket.

cull writes media, caption sidecars and the manifest; the training
orchestrator (Bracket) renders every trainer config and never edits the export.
This module is the single source of truth for the contract on the cull side:
the constants, the path rules and :func:`validate_export`.

Layout::

    <export>/
      cull-dataset.json          # manifest, UTF-8
      data/<id>.<media-ext>      # targets only
      data/<id>.txt              # final caption/transcript sidecar, UTF-8
      control_1/<id>.<ext>       # image_edit / video_ref; control_2/, ... same <id>
      refs/...                   # optional extra references (video_ref)
      val/data, val/control_N    # only if a split was requested

The contract text lives in both repos' briefs. Do NOT change the rules here
alone — a change must land in cull and Bracket together.

This module has no dependency on the rest of cull (stdlib only) so the
validator can be vendored or run standalone against any export directory.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

FORMAT: str = "cull-dataset"
VERSION: int = 1
MANIFEST_NAME: str = "cull-dataset.json"

KINDS: tuple[str, ...] = (
    "image", "image_edit", "video", "video_ref", "music", "speech",
)
SPLITS: tuple[str, ...] = ("train", "val")
CAPTION_SOURCES: tuple[str, ...] = (
    "vlm", "source_prompt", "human", "asr", "sidecar",
)
REFERENCE_TYPES: tuple[str, ...] = ("image", "video", "audio")

ID_RE = re.compile(r"[A-Za-z0-9_-]+\Z")
CAPTION_PROFILE_RE = re.compile(r"[a-z0-9_]+\Z")

DATA_DIR: str = "data"
VAL_DIR: str = "val"
REFS_DIR: str = "refs"
CAPTION_EXT: str = ".txt"

AUDIO_TARGET_EXT: tuple[str, ...] = (".wav", ".flac")
AUDIO_SIDECAR_EXT: tuple[str, ...] = (
    ".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus",
)
AUDIO_KINDS: tuple[str, ...] = ("music", "speech")
VIDEO_KINDS: tuple[str, ...] = ("video", "video_ref")
CONTROL_REQUIRED_KINDS: tuple[str, ...] = ("image_edit",)
# control_N/ exists for these kinds only; refs/ for video_ref only.
CONTROL_KINDS: tuple[str, ...] = ("image_edit", "video_ref")
REFERENCE_KINDS: tuple[str, ...] = ("video_ref",)
_BOM: str = "\ufeff"
# musubi's H3 Ref2VA loader accepts at most this many references per item.
MAX_REFERENCES: int = 12

# Measured-never-guessed fields: name -> accepted JSON types. Omitted when
# unknown; a present value of the wrong type is an error.
_NUMBER = (int, float)
MEASURED_FIELDS: dict[str, tuple[type, ...]] = {
    "width": (int,),
    "height": (int,),
    "fps": _NUMBER,
    "frame_count": (int,),
    "duration_s": _NUMBER,
    "has_audio": (bool,),
    "sample_rate": (int,),
    "channels": (int,),
    "language": (str,),
    "bpm": _NUMBER,
    "keyscale": (str,),
}

_HASH_CHUNK: int = 1 << 20
_DRIVE_RE = re.compile(r"[A-Za-z]:")


# ── Report model ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Issue:
    """One validation finding. ``item_id`` is ``None`` for manifest-level issues."""

    severity: str  # "error" | "warning"
    code: str
    message: str
    item_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "item_id": self.item_id,
            "message": self.message,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Result of :func:`validate_export`. ``ok`` means zero errors."""

    root: str
    kind: str | None
    item_count: int
    issues: tuple[Issue, ...]

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == "warning")

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "root": self.root,
            "kind": self.kind,
            "item_count": self.item_count,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [i.to_dict() for i in self.errors],
            "warnings": [i.to_dict() for i in self.warnings],
        }


class DatasetContractError(ValueError):
    """An export (or export request) violates the ``cull-dataset`` contract.

    ``item_ids`` names every offending item so callers can surface them.
    """

    def __init__(self, message: str, item_ids: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.item_ids: tuple[str, ...] = tuple(item_ids)


# ── Helpers shared by exporter and validator ─────────────────────────────────


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_dir_for(split: str) -> str:
    """Manifest-relative directory holding targets + sidecars for ``split``."""
    return DATA_DIR if split == "train" else f"{VAL_DIR}/{DATA_DIR}"


def control_dir_for(split: str, index: int) -> str:
    """Manifest-relative directory for control ``index`` (1-based) of ``split``."""
    name = f"control_{index}"
    return name if split == "train" else f"{VAL_DIR}/{name}"


def check_relative_path(raw: Any) -> str | None:
    """Return why ``raw`` is not a safe manifest path, or ``None`` if it is.

    Safe = non-empty string, POSIX separators, relative, no ``.``/``..``
    segments, no drive letter, no NUL. Symlink escapes are caught separately
    by resolving against the export root.
    """
    if not isinstance(raw, str) or not raw:
        return "path must be a non-empty string"
    if "\x00" in raw:
        return "path contains a NUL byte"
    if "\\" in raw:
        return "path must use POSIX separators"
    if raw.startswith("/") or _DRIVE_RE.match(raw):
        return "path must be relative to the manifest"
    parts = raw.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return "path must not contain empty, '.' or '..' segments"
    # Windows silently drops a trailing dot/space, aliasing another file.
    if any(part != part.rstrip(". ") for part in parts):
        return "path segments must not end with a dot or a space"
    return None


def build_manifest(
    *, kind: str, caption_profile: str, trigger_word: str, items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble a manifest dict with the contract's top-level fields.

    Items are ordered by id so the same input always yields the same bytes.
    """
    if kind not in KINDS:
        raise DatasetContractError(f"kind must be one of {list(KINDS)}, got {kind!r}")
    if not CAPTION_PROFILE_RE.match(caption_profile or ""):
        raise DatasetContractError(
            f"caption_profile must match [a-z0-9_]+, got {caption_profile!r}"
        )
    return {
        "format": FORMAT,
        "version": VERSION,
        "kind": kind,
        "caption_profile": caption_profile,
        "trigger_word": trigger_word,
        "items": sorted(items, key=lambda item: item["id"]),
    }


def write_manifest(export_dir: Path, manifest: dict[str, Any]) -> Path:
    """Write the manifest atomically (temp file + replace) and return its path.

    The manifest is written LAST by exporters, so an interrupted export has no
    manifest and can never be mistaken for a complete dataset.
    """
    path = export_dir / MANIFEST_NAME
    tmp = export_dir / f"{MANIFEST_NAME}.tmp"
    payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    tmp.write_text(payload, encoding="utf-8", newline="\n")
    tmp.replace(path)
    return path


def _resolve_inside(root: Path, rel: str) -> Path | None:
    """Resolve ``rel`` under ``root``; ``None`` if it escapes (e.g. via symlink)."""
    resolved = (root / PurePosixPath(rel)).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        return None
    return resolved


# ── Validator ────────────────────────────────────────────────────────────────


class _Collector:
    """Accumulates issues for one validation run."""

    def __init__(self) -> None:
        self.issues: list[Issue] = []

    def error(self, code: str, message: str, item_id: str | None = None) -> None:
        self.issues.append(Issue("error", code, message, item_id))

    def warning(self, code: str, message: str, item_id: str | None = None) -> None:
        self.issues.append(Issue("warning", code, message, item_id))


def _check_file(
    out: _Collector, root: Path, rel: Any, *, what: str, item_id: str | None,
) -> Path | None:
    """Validate one manifest path and return its resolved file, or ``None``."""
    reason = check_relative_path(rel)
    if reason:
        out.error("bad_path", f"{what}: {reason} ({rel!r})", item_id)
        return None
    resolved = _resolve_inside(root, rel)
    if resolved is None:
        out.error("path_escape", f"{what} escapes the export root ({rel!r})", item_id)
        return None
    if not resolved.is_file():
        out.error("missing_file", f"{what} does not exist ({rel!r})", item_id)
        return None
    return resolved


def _check_header(out: _Collector, manifest: dict[str, Any]) -> str | None:
    """Validate top-level fields; return the kind when it is usable."""
    if manifest.get("format") != FORMAT:
        out.error("bad_format", f"format must be {FORMAT!r}, got {manifest.get('format')!r}")
    version = manifest.get("version")
    if type(version) is not int or version != VERSION:
        out.error("unknown_version", f"unsupported version {version!r}; expected {VERSION}")
    kind = manifest.get("kind")
    if kind not in KINDS:
        out.error("bad_kind", f"kind must be one of {list(KINDS)}, got {kind!r}")
        kind = None
    profile = manifest.get("caption_profile")
    if not isinstance(profile, str) or not CAPTION_PROFILE_RE.match(profile):
        out.error("bad_caption_profile", f"caption_profile must match [a-z0-9_]+, got {profile!r}")
    trigger = manifest.get("trigger_word")
    if not isinstance(trigger, str):
        out.error("bad_trigger_word", "trigger_word must be a string (may be empty)")
    elif trigger and kind == "speech":
        out.error("speech_trigger", "speech exports never carry a trigger word")
    if not isinstance(manifest.get("items"), list):
        out.error("bad_items", "items must be a list")
    return kind


def _check_caption(
    out: _Collector, root: Path, item: dict[str, Any], item_id: str,
    split: str, kind: str | None, trigger: str,
) -> None:
    rel = item.get("caption_file")
    expected = f"{data_dir_for(split)}/{item_id}{CAPTION_EXT}"
    path = _check_file(out, root, rel, what="caption_file", item_id=item_id)
    if path is None:
        return
    if rel != expected:
        out.error("caption_location", f"caption_file must be {expected!r}, got {rel!r}", item_id)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        out.error("caption_encoding", "caption sidecar is not valid UTF-8", item_id)
        return
    if not text.replace(_BOM, "").strip():
        out.error("empty_caption", "caption sidecar is empty", item_id)
        return
    if trigger and kind != "speech" and trigger not in text:
        out.warning("missing_trigger", f"trigger word {trigger!r} not found in sidecar", item_id)


def _check_target(
    out: _Collector, root: Path, item: dict[str, Any], item_id: str,
    split: str, kind: str | None, check_hashes: bool,
) -> None:
    rel = item.get("target")
    path = _check_file(out, root, rel, what="target", item_id=item_id)
    if path is None:
        return
    pure = PurePosixPath(rel)
    if str(pure.parent) != data_dir_for(split) or pure.stem != item_id:
        out.error(
            "target_location",
            f"target must be {data_dir_for(split)}/{item_id}.<ext>, got {rel!r}", item_id,
        )
    suffix = pure.suffix.lower()
    if kind in AUDIO_KINDS and suffix not in AUDIO_TARGET_EXT:
        out.error("audio_target_ext", f"{kind} target must be .wav or .flac, got {suffix!r}", item_id)
    if kind in VIDEO_KINDS:
        for ext in AUDIO_SIDECAR_EXT:
            if path.with_suffix(ext).is_file():
                out.error(
                    "audio_sidecar",
                    f"video audio must be muxed, found same-stem sidecar {item_id}{ext}", item_id,
                )
    digest = item.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        out.error("bad_sha256", "sha256 must be 64 lowercase hex characters", item_id)
    elif check_hashes and sha256_file(path) != digest:
        out.error("sha256_mismatch", "target bytes do not match the manifest sha256", item_id)


def _check_controls(
    out: _Collector, root: Path, item: dict[str, Any], item_id: str,
    split: str, kind: str | None,
) -> None:
    controls = item.get("controls")
    if not isinstance(controls, list):
        out.error("bad_controls", "controls must be a list (ordered, control_1 first)", item_id)
        return
    if kind in CONTROL_REQUIRED_KINDS and not controls:
        out.error("missing_control", f"{kind} item has no control_1", item_id)
    if controls and kind is not None and kind not in CONTROL_KINDS:
        out.error("unexpected_controls", f"kind {kind!r} items must not list controls", item_id)
    for index, rel in enumerate(controls, start=1):
        what = f"controls[{index - 1}]"
        if _check_file(out, root, rel, what=what, item_id=item_id) is None:
            if kind in CONTROL_REQUIRED_KINDS:
                out.error("missing_control", f"control_{index} is missing or invalid", item_id)
            continue
        pure = PurePosixPath(rel)
        if str(pure.parent) != control_dir_for(split, index) or pure.stem != item_id:
            out.error(
                "control_location",
                f"{what} must be {control_dir_for(split, index)}/{item_id}.<ext>, got {rel!r}",
                item_id,
            )


def _check_references(
    out: _Collector, root: Path, item: dict[str, Any], item_id: str, kind: str | None,
) -> None:
    references = item.get("references")
    if not isinstance(references, list):
        out.error("bad_references", "references must be a list", item_id)
        return
    if references and kind is not None and kind not in REFERENCE_KINDS:
        out.error(
            "unexpected_references", f"kind {kind!r} items must not list references", item_id)
    if len(references) > MAX_REFERENCES:
        out.error(
            "too_many_references",
            f"{len(references)} references; at most {MAX_REFERENCES} per item", item_id,
        )
    for index, ref in enumerate(references):
        what = f"references[{index}]"
        if not isinstance(ref, dict):
            out.error("bad_reference", f"{what} must be an object", item_id)
            continue
        if ref.get("type") not in REFERENCE_TYPES:
            out.error(
                "bad_reference",
                f"{what}.type must be one of {list(REFERENCE_TYPES)}, got {ref.get('type')!r}",
                item_id,
            )
        _check_file(out, root, ref.get("path"), what=f"{what}.path", item_id=item_id)
        if ref.get("audio_path") is not None:
            _check_file(
                out, root, ref.get("audio_path"), what=f"{what}.audio_path", item_id=item_id,
            )


def _check_measured(out: _Collector, item: dict[str, Any], item_id: str) -> None:
    for name, types in MEASURED_FIELDS.items():
        if name not in item:
            continue
        value = item[name]
        # bool is an int subclass: only has_audio may be a bool.
        wrong = not isinstance(value, types) or (isinstance(value, bool) and bool not in types)
        if wrong:
            out.error("bad_measured_field", f"{name} has an invalid value {value!r}", item_id)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) \
                and not (math.isfinite(value) and value > 0):
            out.error(
                "bad_measured_field", f"{name} must be a positive finite number, got {value!r}",
                item_id)


def _check_item(
    out: _Collector, root: Path, item: Any, index: int,
    kind: str | None, trigger: str, check_hashes: bool,
) -> str | None:
    if not isinstance(item, dict):
        out.error("bad_item", f"items[{index}] must be an object")
        return None
    item_id = item.get("id")
    if not isinstance(item_id, str) or not ID_RE.match(item_id):
        out.error("bad_id", f"items[{index}].id must match [A-Za-z0-9_-]+, got {item_id!r}")
        return None
    split = item.get("split")
    if split not in SPLITS:
        out.error("bad_split", f"split must be one of {list(SPLITS)}, got {split!r}", item_id)
        split = "train"
    if item.get("caption_source") not in CAPTION_SOURCES:
        out.error(
            "bad_caption_source",
            f"caption_source must be one of {list(CAPTION_SOURCES)}, "
            f"got {item.get('caption_source')!r}", item_id,
        )
    if not isinstance(item.get("reviewed"), bool):
        out.error("bad_reviewed", "reviewed must be a boolean", item_id)
    _check_target(out, root, item, item_id, split, kind, check_hashes)
    _check_caption(out, root, item, item_id, split, kind, trigger)
    _check_controls(out, root, item, item_id, split, kind)
    _check_references(out, root, item, item_id, kind)
    _check_measured(out, item, item_id)
    return item_id


def load_manifest(export_dir: str | Path) -> dict[str, Any]:
    """Read and JSON-decode ``<export_dir>/cull-dataset.json``.

    Raises:
        DatasetContractError: manifest missing, unreadable or not a JSON object.
    """
    path = Path(export_dir) / MANIFEST_NAME
    if not path.is_file():
        raise DatasetContractError(f"manifest not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetContractError(f"manifest is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetContractError("manifest must be a JSON object")
    return payload


def validate_export(
    export_dir: str | Path, *, check_hashes: bool = True,
) -> ValidationReport:
    """Validate an export directory against the ``cull-dataset`` v1 contract.

    Never raises for a bad export — every problem is reported as an
    :class:`Issue` naming the item id. ``check_hashes=False`` skips re-hashing
    targets (faster on large exports; structure is still checked).
    """
    root = Path(export_dir).resolve()
    out = _Collector()
    try:
        manifest = load_manifest(root)
    except DatasetContractError as exc:
        out.error("bad_manifest", str(exc))
        return ValidationReport(str(root), None, 0, tuple(out.issues))

    kind = _check_header(out, manifest)
    trigger = manifest.get("trigger_word")
    trigger = trigger if isinstance(trigger, str) else ""
    items = manifest.get("items")
    items = items if isinstance(items, list) else []
    if isinstance(manifest.get("items"), list) and not items:
        out.error("empty_dataset", "manifest has no items")

    seen: set[str] = set()
    folded: set[str] = set()
    for index, item in enumerate(items):
        item_id = _check_item(out, root, item, index, kind, trigger, check_hashes)
        if item_id is None:
            continue
        if item_id in seen:
            out.error("duplicate_id", "id is not unique", item_id)
        elif item_id.casefold() in folded:
            out.error(
                "id_case_collision",
                "id differs from another only by letter case (one file on a "
                "case-insensitive filesystem)", item_id)
        seen.add(item_id)
        folded.add(item_id.casefold())
    _check_unlisted_files(out, root, items)
    return ValidationReport(str(root), kind, len(items), tuple(out.issues))


def _listed_paths(items: list[Any]) -> set[str]:
    """Every target / caption / control path the manifest names."""
    listed: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        candidates = [item.get("target"), item.get("caption_file")]
        controls = item.get("controls")
        candidates += controls if isinstance(controls, list) else []
        listed.update(path for path in candidates if isinstance(path, str))
    return listed


def _check_unlisted_files(out: _Collector, root: Path, items: list[Any]) -> None:
    """A trainer reads ``data/`` and ``control_N/`` as folders, so a file the
    manifest does not list (a stray image, a validation item) would be trained
    on. Flag every such file."""
    listed = _listed_paths(items)
    folders: list[Path] = []
    for base in (root, root / VAL_DIR):
        if not base.is_dir():
            continue
        folders += [p for p in sorted(base.iterdir())
                    if p.is_dir() and (p.name == DATA_DIR or p.name.startswith("control_"))]
    for folder in folders:
        for path in sorted(folder.iterdir()):
            rel = path.relative_to(root).as_posix()
            if rel not in listed:
                out.error("unlisted_file", f"{rel} is not listed in the manifest")


def finalize_export(export_dir: Path, manifest: dict[str, Any]) -> ValidationReport:
    """Write the manifest and validate the export; never leave a manifest
    behind for an export that failed validation.

    Raises:
        DatasetContractError: the export is invalid (the manifest is removed).
    """
    path = write_manifest(export_dir, manifest)
    try:
        return require_valid(export_dir)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def require_valid(export_dir: str | Path, *, check_hashes: bool = True) -> ValidationReport:
    """:func:`validate_export`, raising :class:`DatasetContractError` on errors."""
    report = validate_export(export_dir, check_hashes=check_hashes)
    if report.ok:
        return report
    item_ids = tuple(sorted({i.item_id for i in report.errors if i.item_id}))
    lines = [
        f"[{i.code}] {i.item_id or '<manifest>'}: {i.message}" for i in report.errors
    ]
    raise DatasetContractError(
        f"{len(lines)} contract error(s) in {report.root}:\n" + "\n".join(lines),
        item_ids,
    )


__all__ = [
    "FORMAT", "VERSION", "MANIFEST_NAME", "KINDS", "SPLITS", "CAPTION_SOURCES",
    "REFERENCE_TYPES", "ID_RE", "CAPTION_PROFILE_RE", "MAX_REFERENCES",
    "MEASURED_FIELDS", "Issue", "ValidationReport", "DatasetContractError",
    "sha256_file", "data_dir_for", "control_dir_for", "check_relative_path",
    "build_manifest", "write_manifest", "finalize_export",
    "load_manifest", "validate_export", "require_valid",
]
