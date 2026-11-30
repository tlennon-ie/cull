"""Tests for ``export_options`` — the one option allow-list every export
surface (CLI, MCP, dashboard API) shares.

Runnable:
    pytest tests/test_export_options.py -q
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pytest

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import export_options as eo  # noqa: E402

ALL_OPTIONS: dict[str, Any] = {
    "categories": ["Keep"],
    "trigger_word": "tok",
    "train_val_split": 0.1,
    "resolution_bucketing": True,
    "repeats": 5,
    "concept": "thing",
    "max_samples_per_shard": 50,
    "video_bucketing": "fps",
    "kind": "image",
    "caption_profile": "plain",
    "allow_source_prompts": True,
    "clip_rule": "ltx2",
    "max_frames": 49,
    "min_frames": 9,
}


def test_every_export_dataset_option_is_in_the_allow_list() -> None:
    import dataclasses

    import export_profiles

    fields = {f.name for f in dataclasses.fields(export_profiles._Options)}

    assert set(eo.OPTION_NAMES) == fields == set(ALL_OPTIONS)


def test_clean_options_passes_every_valid_option_through() -> None:
    assert eo.clean_options(ALL_OPTIONS) == ALL_OPTIONS


def test_clean_options_ignores_unknown_keys_and_blank_values() -> None:
    raw = {"profile": "kohya", "slug": "x", "trigger_word": "", "repeats": None, "concept": "c"}

    assert eo.clean_options(raw) == {"concept": "c"}


def test_integral_float_is_accepted_as_int() -> None:
    assert eo.clean_options({"repeats": 5.0}) == {"repeats": 5}


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("trigger_word", 5, "trigger_word must be a string"),
        ("kind", ["image"], "kind must be a string"),
        ("train_val_split", "0.1", "train_val_split must be a number"),
        ("train_val_split", True, "train_val_split must be a number"),
        ("repeats", {"a": 1}, "repeats must be an integer"),
        ("repeats", 2.5, "repeats must be an integer"),
        ("max_samples_per_shard", True, "max_samples_per_shard must be an integer"),
        ("resolution_bucketing", "yes", "resolution_bucketing must be a boolean"),
        ("resolution_bucketing", 1, "resolution_bucketing must be a boolean"),
        ("categories", "Keep", "categories must be a list of strings"),
        ("categories", [1, 2], "categories must be a list of strings"),
    ],
)
def test_wrong_shapes_raise_fixed_messages(name: str, value: Any, message: str) -> None:
    with pytest.raises(eo.ExportOptionError) as excinfo:
        eo.clean_options({name: value})

    assert str(excinfo.value) == message


def test_cli_flags_round_trip_every_option() -> None:
    parser = argparse.ArgumentParser()
    eo.add_cli_flags(parser)

    args = parser.parse_args([
        "--categories", "Keep", "--trigger-word", "tok", "--train-val-split", "0.1",
        "--resolution-bucketing", "--repeats", "5", "--concept", "thing",
        "--max-samples-per-shard", "50", "--video-bucketing", "fps",
        "--kind", "image", "--caption-profile", "plain", "--allow-source-prompts",
        "--clip-rule", "ltx2", "--max-frames", "49", "--min-frames", "9",
    ])

    assert eo.options_from_namespace(args) == ALL_OPTIONS


def test_cli_with_no_flags_yields_no_options() -> None:
    parser = argparse.ArgumentParser()
    eo.add_cli_flags(parser)

    assert eo.options_from_namespace(parser.parse_args([])) == {}


def test_json_schema_properties_cover_every_option() -> None:
    props = eo.json_schema_properties()

    assert set(props) == set(eo.OPTION_NAMES)
    assert props["categories"]["type"] == "array"
    assert props["repeats"]["type"] == "integer"
    assert all(p["description"] for p in props.values())
