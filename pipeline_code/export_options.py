"""Shared option handling for every dataset-export surface.

``export_profiles.export_dataset`` takes its options as keyword arguments. The
CLI, the MCP tools and the dashboard API each used to forward their own subset
(or none), so options such as ``concept`` were unreachable from some surfaces.
This module is the one allow-list and shape check they all share:

  * :data:`OPTION_SPECS` — every option, its type and a one-line description.
  * :func:`clean_options` — validate an untrusted mapping (JSON body / MCP
    arguments) into ``export_dataset`` kwargs. Error messages are fixed,
    client-safe strings.
  * :func:`add_cli_flags` / :func:`options_from_namespace` — the argparse side.
  * :func:`json_schema_properties` — the MCP input-schema fragment.

Value *ranges* stay owned by ``export_profiles._parse_options``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Mapping


class ExportOptionError(ValueError):
    """An export option has the wrong shape. The message is client-safe."""


@dataclass(frozen=True)
class OptionSpec:
    """One export option: ``kind`` is ``str`` / ``float`` / ``int`` / ``bool`` / ``list``."""

    name: str
    kind: str
    help: str


OPTION_SPECS: tuple[OptionSpec, ...] = (
    OptionSpec("categories", "list", "Restrict to these KEPT categories (default: all KEPT)."),
    OptionSpec("trigger_word", "str", "Token written into every caption."),
    OptionSpec("train_val_split", "float", "Validation fraction in [0, 1); 0 = no split."),
    OptionSpec("resolution_bucketing", "bool", "Group samples into <w>x<h> folders (classic profiles)."),
    OptionSpec("repeats", "int", "kohya: repeat count for the '<repeats>_<concept>' folder."),
    OptionSpec("concept", "str", "kohya: concept folder name."),
    OptionSpec("max_samples_per_shard", "int", "webdataset: samples per .tar shard."),
    OptionSpec("video_bucketing", "str", "clip_caption: duration | fps | resolution."),
    OptionSpec("kind", "str", "cull-dataset: dataset kind (image, image_edit, video, video_ref, music, speech)."),
    OptionSpec("caption_profile", "str",
               "cull-dataset: caption profile id (see caption_profiles), e.g. plain, z_image."),
    OptionSpec("allow_source_prompts", "bool",
               "cull-dataset: export scraped generation prompts as captions on purpose."),
    OptionSpec("clip_rule", "str",
               "cull-dataset video: frame-grid rule (minimax_h3, ltx2, wan21, wan22, "
               "hunyuan_video, framepack, or none); default follows the caption profile."),
    OptionSpec("max_frames", "int", "cull-dataset video: longest clip to keep, in frames."),
    OptionSpec("min_frames", "int", "cull-dataset video: shortest clip accepted, in frames."),
)

OPTION_NAMES: tuple[str, ...] = tuple(spec.name for spec in OPTION_SPECS)

_JSON_TYPES: dict[str, dict[str, Any]] = {
    "str": {"type": "string"},
    "float": {"type": "number"},
    "int": {"type": "integer"},
    "bool": {"type": "boolean"},
    "list": {"type": "array", "items": {"type": "string"}},
}


def _check(spec: OptionSpec, value: Any) -> Any:
    """Return ``value`` if it has the shape ``spec`` wants, else raise."""
    is_bool = isinstance(value, bool)
    if spec.kind == "bool":
        if not is_bool:
            raise ExportOptionError(f"{spec.name} must be a boolean")
    elif spec.kind == "str":
        if not isinstance(value, str):
            raise ExportOptionError(f"{spec.name} must be a string")
    elif spec.kind == "int":
        # bool is an int subclass; a float is accepted only when integral.
        integral = isinstance(value, int) or (isinstance(value, float) and value.is_integer())
        if is_bool or not integral:
            raise ExportOptionError(f"{spec.name} must be an integer")
        return int(value)
    elif spec.kind == "float":
        if is_bool or not isinstance(value, (int, float)):
            raise ExportOptionError(f"{spec.name} must be a number")
    elif spec.kind == "list":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ExportOptionError(f"{spec.name} must be a list of strings")
        return list(value)
    return value


def clean_options(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an untrusted mapping into ``export_dataset`` keyword options.

    Keys outside :data:`OPTION_NAMES` are ignored; ``None`` / ``""`` mean
    "not set". Raises :class:`ExportOptionError` on a wrongly shaped value.
    """
    cleaned: dict[str, Any] = {}
    for spec in OPTION_SPECS:
        value = raw.get(spec.name)
        if value is None or value == "":
            continue
        cleaned[spec.name] = _check(spec, value)
    return cleaned


def json_schema_properties() -> dict[str, dict[str, Any]]:
    """JSON-schema ``properties`` for every option (MCP tool input schemas)."""
    return {
        spec.name: {**_JSON_TYPES[spec.kind], "description": spec.help}
        for spec in OPTION_SPECS
    }


def add_cli_flags(parser: argparse.ArgumentParser) -> None:
    """Add one ``--kebab-case`` flag per export option to ``parser``."""
    for spec in OPTION_SPECS:
        flag = "--" + spec.name.replace("_", "-")
        if spec.kind == "bool":
            parser.add_argument(flag, action="store_true", default=None, help=spec.help)
        elif spec.kind == "list":
            parser.add_argument(flag, nargs="+", default=None, metavar="NAME", help=spec.help)
        else:
            caster = {"int": int, "float": float, "str": str}[spec.kind]
            parser.add_argument(flag, type=caster, default=None, help=spec.help)


def options_from_namespace(args: argparse.Namespace) -> dict[str, Any]:
    """Collect the export options a user actually set on the command line."""
    raw = {name: getattr(args, name, None) for name in OPTION_NAMES}
    return clean_options(raw)


__all__ = [
    "ExportOptionError", "OptionSpec", "OPTION_SPECS", "OPTION_NAMES",
    "clean_options", "json_schema_properties", "add_cli_flags",
    "options_from_namespace",
]
