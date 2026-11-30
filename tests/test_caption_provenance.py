"""Tests for ``caption_provenance`` — the ``<stem>.caption.json`` record of
who wrote a caption sidecar.

Runnable:
    pytest tests/test_caption_provenance.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import caption_provenance as prov  # noqa: E402


def test_round_trip(tmp_path: Path) -> None:
    media = tmp_path / "img.png"
    record = prov.CaptionProvenance(source="vlm", profile="flux1", model="qwen-vl", reviewed=False)

    prov.write_provenance(media, record)

    assert prov.read_provenance(media) == record
    assert sorted(p.name for p in tmp_path.iterdir()) == ["img.caption.json"]
    assert b"\r\n" not in (tmp_path / "img.caption.json").read_bytes()


def test_sidecar_is_keyed_by_stem_not_full_name(tmp_path: Path) -> None:
    assert prov.provenance_path(tmp_path / "a.b.png").name == "a.b.caption.json"


def test_invalid_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="caption source"):
        prov.CaptionProvenance(source="guess")


def test_missing_record_reads_as_none(tmp_path: Path) -> None:
    assert prov.read_provenance(tmp_path / "img.png") is None


@pytest.mark.parametrize(
    "payload", ["{not json", "[]", '{"profile": "x"}', '{"source": "guess"}'])
def test_unreadable_record_reads_as_none(tmp_path: Path, payload: str) -> None:
    (tmp_path / "img.caption.json").write_text(payload, encoding="utf-8")

    assert prov.read_provenance(tmp_path / "img.png") is None


def test_reviewed_must_be_literally_true(tmp_path: Path) -> None:
    (tmp_path / "img.caption.json").write_text(
        json.dumps({"source": "vlm", "reviewed": "yes"}), encoding="utf-8")

    assert prov.read_provenance(tmp_path / "img.png").reviewed is False


def test_resolve_prefers_the_recorded_provenance(tmp_path: Path) -> None:
    media = tmp_path / "img.png"
    prov.write_provenance(media, prov.CaptionProvenance(source="source_prompt"))

    resolved = prov.resolve(media, "same text", {"caption": "same text"})

    assert resolved.source == "source_prompt"


def test_resolve_infers_vlm_only_on_an_exact_match(tmp_path: Path) -> None:
    media = tmp_path / "img.png"

    assert prov.resolve(media, " model text\n", {"caption": "model text"}).source == "vlm"
    assert prov.resolve(media, "other text", {"caption": "model text"}).source == "sidecar"
    assert prov.resolve(media, "text", {"caption": ""}).source == "sidecar"
    assert prov.resolve(media, "text", None).source == "sidecar"
    assert prov.resolve(media, "text", None).reviewed is False


def test_mark_reviewed_keeps_source_when_approved_unchanged(tmp_path: Path) -> None:
    media = tmp_path / "img.png"
    prov.write_provenance(media, prov.CaptionProvenance(source="vlm", profile="flux1", model="m"))

    updated = prov.mark_reviewed(media, edited=False)

    assert updated == prov.CaptionProvenance(
        source="vlm", profile="flux1", model="m", reviewed=True)
    assert prov.read_provenance(media) == updated


def test_mark_reviewed_becomes_human_when_edited(tmp_path: Path) -> None:
    media = tmp_path / "img.png"
    prov.write_provenance(media, prov.CaptionProvenance(source="source_prompt"))

    assert prov.mark_reviewed(media, edited=True).source == "human"


def test_mark_reviewed_without_a_record_starts_from_unknown(tmp_path: Path) -> None:
    updated = prov.mark_reviewed(tmp_path / "img.png", edited=False)

    assert (updated.source, updated.reviewed) == ("sidecar", True)
