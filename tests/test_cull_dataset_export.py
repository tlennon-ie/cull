"""Tests for the ``cull-dataset`` export profile (``kind=image``).

Builds a tiny fake sorted tree under a temp ``PIPELINE_BASE_DIR`` (hermetic:
no network, no real ``.env``) and exports it through
``export_profiles.export_dataset(slug, "cull-dataset", out_dir, **opts)``.

Runnable:
    pytest tests/test_cull_dataset_export.py -q
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import cull_dataset as cd  # noqa: E402
import cull_dataset_export as cde  # noqa: E402

SLUG = "cdx"
PROFILE = "cull-dataset"


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)


@pytest.fixture
def sorted_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated ``data/sorted/<slug>`` with a Keep/Borderline taxonomy."""
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    import categories
    monkeypatch.setattr(categories, "get_categories", lambda: ["Keep", "Borderline"])
    import export_profiles
    monkeypatch.setattr(export_profiles, "get_categories", lambda: ["Keep", "Borderline"])
    import paths
    root = paths.sorted_dir(SLUG)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _add(
    root: Path, name: str, *, category: str = "Keep", source: str = "civitai",
    caption: str | None = "a caption", vision_caption: str | None = None,
    size: tuple[int, int] = (48, 32), colour: str = "red", record: str | None = "sidecar",
) -> Path:
    folder = root / category / source
    folder.mkdir(parents=True, exist_ok=True)
    image = folder / name
    Image.new("RGB", size, colour).save(image, format="PNG")
    stem = image.stem
    if caption is not None:
        (folder / f"{stem}.txt").write_text(caption, encoding="utf-8")
        # Default: a caption of recorded origin (the user's own file). Pass
        # ``record=None`` for a legacy item with no provenance record.
        if record is not None:
            import caption_provenance
            caption_provenance.write_provenance(
                image, caption_provenance.CaptionProvenance(source=record))
    if vision_caption is not None:
        (folder / f"{stem}.vision.json").write_text(
            json.dumps({"category": category, "caption": vision_caption}), encoding="utf-8",
        )
    return image


def _export(out: Path, **opts: Any) -> dict[str, Any]:
    import export_profiles
    return export_profiles.export_dataset(SLUG, PROFILE, out, **opts)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


# ── Happy path ───────────────────────────────────────────────────────────────


def test_export_writes_contract_layout_and_validates(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "one.png", caption="a red square")
    _add(sorted_root, "two.png", caption="a blue square", colour="blue", source="reddit")
    out = tmp_path / "out"

    summary = _export(out, trigger_word="trg")

    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "cull-dataset.json", "data/one.png", "data/one.txt", "data/two.png", "data/two.txt",
    ]
    assert cd.validate_export(out).issues == ()
    manifest = cd.load_manifest(out)
    assert (manifest["kind"], manifest["caption_profile"], manifest["trigger_word"]) == (
        "image", "plain", "trg",
    )
    item = manifest["items"][0]
    assert item == {
        "id": "one", "split": "train", "target": "data/one.png",
        "caption_file": "data/one.txt", "controls": [], "references": [],
        "sha256": hashlib.sha256(
            (sorted_root / "Keep" / "civitai" / "one.png").read_bytes()).hexdigest(),
        "caption_source": "sidecar", "reviewed": False, "width": 48, "height": 32,
    }
    assert (out / "data" / "one.txt").read_bytes() == b"trg, a red square"
    assert summary["sample_count"] == 2
    assert summary["profile"] == PROFILE
    assert summary["splits"] == {"train": 2}


def test_source_library_is_untouched(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "one.png", vision_caption="x")
    _add(sorted_root, "two.png", category="Borderline")
    before = _tree_hashes(sorted_root)

    _export(tmp_path / "out", trigger_word="trg", train_val_split=0.5)

    assert _tree_hashes(sorted_root) == before


def test_export_is_deterministic(sorted_root: Path, tmp_path: Path) -> None:
    for index in range(8):
        _add(sorted_root, f"img{index}.png", caption=f"caption {index}")

    _export(tmp_path / "a", trigger_word="t", train_val_split=0.4)
    _export(tmp_path / "b", trigger_word="t", train_val_split=0.4)

    assert _tree_hashes(tmp_path / "a") == _tree_hashes(tmp_path / "b")


def test_only_kept_categories_are_exported(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "keep.png")
    _add(sorted_root, "junk.png", category="DISCARD")
    _add(sorted_root, "bad.png", category="CORRUPT")

    _export(tmp_path / "out", categories=["Keep", "DISCARD", "CORRUPT"])

    assert [i["id"] for i in cd.load_manifest(tmp_path / "out")["items"]] == ["keep"]


def test_split_puts_validation_items_under_val_only(sorted_root: Path, tmp_path: Path) -> None:
    for index in range(20):
        _add(sorted_root, f"img{index}.png")
    out = tmp_path / "out"

    summary = _export(out, train_val_split=0.3)

    items = cd.load_manifest(out)["items"]
    val_ids = {i["id"] for i in items if i["split"] == "val"}
    assert val_ids and len(val_ids) < len(items)
    assert {p.stem for p in (out / "val" / "data").glob("*.png")} == val_ids
    assert not val_ids & {p.stem for p in (out / "data").glob("*.png")}
    assert summary["splits"] == {"train": len(items) - len(val_ids), "val": len(val_ids)}
    assert cd.validate_export(out).ok


# ── Captions ─────────────────────────────────────────────────────────────────


def test_caption_source_is_vlm_only_when_it_matches_the_vision_record(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _add(sorted_root, "auto.png", caption="model text", vision_caption="model text", record=None)
    _add(sorted_root, "scraped.png", caption="scraped prompt", vision_caption="model text",
         record=None)
    _add(sorted_root, "bare.png", caption="no record", record=None)

    summary = _export(tmp_path / "out", allow_source_prompts=True)

    sources = {i["id"]: i["caption_source"] for i in cd.load_manifest(tmp_path / "out")["items"]}
    assert sources == {"auto": "vlm", "scraped": "sidecar", "bare": "sidecar"}
    assert summary["caption_sources"] == {"sidecar": 2, "vlm": 1}


def test_unicode_and_multiline_captions(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "u.png", caption="赤い四角 🟥,\r\n  naïve  café\n")

    _export(tmp_path / "out", trigger_word="trg")

    raw = (tmp_path / "out" / "data" / "u.txt").read_bytes()
    assert raw.decode("utf-8") == "trg, 赤い四角 🟥, naïve café"


@pytest.mark.parametrize(
    ("caption", "expected"),
    [
        ("a cat", "trg, a cat"),
        ("trg, a cat", "trg, a cat"),
        ("trg a cat", "trg a cat"),
        ("trg", "trg"),
        ("trgx a cat", "trg, trgx a cat"),
    ],
)
def test_trigger_word_is_prefixed_once(caption: str, expected: str) -> None:
    assert cde.render_plain_caption(caption, "trg") == expected


def test_no_trigger_word_leaves_caption_alone(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "one.png", caption="a cat")

    _export(tmp_path / "out")

    assert cd.load_manifest(tmp_path / "out")["trigger_word"] == ""
    assert (tmp_path / "out" / "data" / "one.txt").read_text(encoding="utf-8") == "a cat"


# ── Loud failures ────────────────────────────────────────────────────────────


def test_missing_captions_fail_naming_item_ids_and_write_nothing(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _add(sorted_root, "good.png")
    _add(sorted_root, "nocap.png", caption=None)
    _add(sorted_root, "blank.png", caption="   \n")
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError) as excinfo:
        _export(out, trigger_word="trg")

    assert excinfo.value.item_ids == ("blank", "nocap")
    assert "nocap (Keep/civitai/nocap.png)" in str(excinfo.value)
    assert list(out.iterdir()) == []


def test_unreadable_image_fails_naming_the_item(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "good.png")
    broken = _add(sorted_root, "broken.png")
    broken.write_bytes(b"not an image")

    with pytest.raises(cd.DatasetContractError) as excinfo:
        _export(tmp_path / "out")

    assert excinfo.value.item_ids == ("broken",)


def test_empty_library_fails_instead_of_writing_an_empty_dataset(
    sorted_root: Path, tmp_path: Path,
) -> None:
    with pytest.raises(cd.DatasetContractError, match="nothing to export"):
        _export(tmp_path / "out")

    assert not (tmp_path / "out" / cd.MANIFEST_NAME).exists()


def test_non_empty_out_dir_is_refused(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "one.png")
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale.txt").write_text("old", encoding="utf-8")

    with pytest.raises(cd.DatasetContractError, match="not empty"):
        _export(out)

    assert sorted(p.name for p in out.iterdir()) == ["stale.txt"]


@pytest.mark.parametrize(
    ("opts", "match"),
    [
        ({"kind": "music"}, "not implemented"),
        ({"kind": "bogus"}, "kind must be one of"),
        ({"caption_profile": "Bad Profile"}, "caption_profile"),
    ],
)
def test_bad_request_options_fail(
    sorted_root: Path, tmp_path: Path, opts: dict[str, Any], match: str,
) -> None:
    _add(sorted_root, "one.png")

    with pytest.raises(ValueError, match=match):
        _export(tmp_path / "out", **opts)


def test_interrupted_export_leaves_no_manifest(
    sorted_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for index in range(3):
        _add(sorted_root, f"img{index}.png")
    calls = {"n": 0}
    real_copy = shutil.copyfile

    def flaky_copy(src: Any, dst: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real_copy(src, dst, **kwargs)

    monkeypatch.setattr(cde.shutil, "copyfile", flaky_copy)
    out = tmp_path / "out"

    with pytest.raises(OSError, match="disk full"):
        _export(out)

    assert not (out / cd.MANIFEST_NAME).exists()
    assert not cd.validate_export(out).ok


# ── Ids ──────────────────────────────────────────────────────────────────────


def test_ids_are_sanitised_and_collisions_resolved(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "my image (1).png", source="a")
    _add(sorted_root, "same.png", source="a")
    _add(sorted_root, "same.png", source="b")
    _add(sorted_root, "SAME.png", source="c")
    _add(sorted_root, "日本.png", source="d")
    out = tmp_path / "out"

    _export(out)

    ids = [i["id"] for i in cd.load_manifest(out)["items"]]
    assert sorted(ids) == sorted(["my_image_1", "same", "same_1", "SAME_2", "item"])
    assert len({i.casefold() for i in ids}) == len(ids)
    assert all(cd.ID_RE.match(i) for i in ids)
    assert cd.validate_export(out).ok


def test_video_samples_are_counted_not_exported_for_kind_image(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _add(sorted_root, "one.png")
    clip = sorted_root / "Keep" / "civitai" / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (clip.with_suffix(".txt")).write_text("a clip", encoding="utf-8")

    summary = _export(tmp_path / "out")

    assert summary["sample_count"] == 1
    assert summary["skipped_other_media"] == 1


# ── The four classic profiles are unchanged ──────────────────────────────────


def test_classic_profiles_still_registered_and_ignore_new_options(
    sorted_root: Path, tmp_path: Path,
) -> None:
    import export_profiles
    _add(sorted_root, "one.png", caption="a cat")

    assert export_profiles.PROFILES[:4] == ("kohya", "webdataset", "folders", "clip_caption")
    summary = export_profiles.export_dataset(SLUG, "kohya", tmp_path / "k", trigger_word="t")

    assert summary["sample_count"] == 1
    assert (tmp_path / "k" / "one.txt").read_text(encoding="utf-8") == "t, a cat"
    assert not (tmp_path / "k" / cd.MANIFEST_NAME).exists()


# ── Caption profiles + provenance (P0-2) ─────────────────────────────────────


def _record(image: Path, **fields: Any) -> None:
    import caption_provenance
    caption_provenance.write_provenance(image, caption_provenance.CaptionProvenance(**fields))


def test_recorded_provenance_reaches_the_manifest(sorted_root: Path, tmp_path: Path) -> None:
    _record(_add(sorted_root, "vlm.png"), source="vlm", profile="flux1", model="m")
    _record(_add(sorted_root, "human.png"), source="human", reviewed=True)
    _add(sorted_root, "legacy.png", record=None)

    summary = _export(tmp_path / "out", allow_source_prompts=True)

    items = {i["id"]: i for i in cd.load_manifest(tmp_path / "out")["items"]}
    assert (items["vlm"]["caption_source"], items["vlm"]["reviewed"]) == ("vlm", False)
    assert (items["human"]["caption_source"], items["human"]["reviewed"]) == ("human", True)
    assert (items["legacy"]["caption_source"], items["legacy"]["reviewed"]) == ("sidecar", False)
    assert summary["reviewed_count"] == 1
    assert summary["unknown_provenance_count"] == 1


def test_scraped_prompts_are_refused_naming_item_ids(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "good.png")
    _record(_add(sorted_root, "scraped.png", caption="masterpiece, best quality, 8k"),
            source="source_prompt")
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError, match="scraped generation prompt") as excinfo:
        _export(out)

    assert excinfo.value.item_ids == ("scraped",)
    assert list(out.iterdir()) == []


def test_scraped_prompts_export_only_when_the_user_chooses(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _record(_add(sorted_root, "scraped.png", caption="masterpiece, 8k"), source="source_prompt")

    summary = _export(tmp_path / "out", allow_source_prompts=True)

    assert summary["caption_sources"] == {"source_prompt": 1}
    assert cd.load_manifest(tmp_path / "out")["items"][0]["caption_source"] == "source_prompt"


def test_profile_is_recorded_and_defaults_to_plain(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "one.png")

    assert _export(tmp_path / "a")["caption_profile"] == "plain"
    assert _export(tmp_path / "b", caption_profile="z_image")["caption_profile"] == "z_image"
    assert cd.load_manifest(tmp_path / "b")["caption_profile"] == "z_image"


@pytest.mark.parametrize(
    ("profile", "match"),
    [("nope", "unknown caption profile"), ("ace_step_15", "not for kind 'image'"),
     ("transcript", "not for kind 'image'"), ("wan", "not for kind 'image'")],
)
def test_unknown_or_mismatched_profile_is_refused(
    sorted_root: Path, tmp_path: Path, profile: str, match: str,
) -> None:
    _add(sorted_root, "one.png")

    with pytest.raises(cd.DatasetContractError, match=match):
        _export(tmp_path / "out", caption_profile=profile)


def test_over_limit_caption_is_exported_with_a_warning(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "long.png", caption=", ".join(f"tag{n}" for n in range(150)))

    summary = _export(tmp_path / "out", caption_profile="sdxl", trigger_word="trg")

    assert [(w["code"], w["item_id"]) for w in summary["warnings"]] == [("too_long", "long")]
    assert "estimate" in summary["warnings"][0]["message"]


def test_ideogram_json_caption_keeps_valid_json_with_trigger_inside(
    sorted_root: Path, tmp_path: Path,
) -> None:
    payload = {"high_level_description": "a poster", "style_description": "flat",
               "compositional_deconstruction": "centred text"}
    _add(sorted_root, "ideo.png", caption=json.dumps(payload))

    _export(tmp_path / "out", caption_profile="ideogram4", trigger_word="trg")

    written = json.loads((tmp_path / "out" / "data" / "ideo.txt").read_text(encoding="utf-8"))
    assert written == {**payload, "high_level_description": "trg, a poster"}
    assert cd.validate_export(tmp_path / "out").issues == ()


def test_plain_caption_under_a_json_profile_fails_naming_the_item(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _add(sorted_root, "plainy.png", caption="just a sentence")

    with pytest.raises(cd.DatasetContractError, match="does not fit the 'ideogram4' profile") as exc:
        _export(tmp_path / "out", caption_profile="ideogram4", trigger_word="trg")

    assert exc.value.item_ids == ("plainy",)


# ── Review regressions ───────────────────────────────────────────────────────


def test_unknown_origin_captions_are_refused_like_scraped_prompts(
    sorted_root: Path, tmp_path: Path,
) -> None:
    """A library sorted before provenance existed has no records: its .txt may
    be a scraped prompt, so it is refused unless the user opts in."""
    _add(sorted_root, "legacy.png", caption="masterpiece, 1girl, Steps: 20", record=None)
    _add(sorted_root, "inferred.png", caption="model text", vision_caption="model text",
         record=None)
    _add(sorted_root, "known.png")
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError, match="unknown origin") as excinfo:
        _export(out)

    assert excinfo.value.item_ids == ("legacy",)
    assert list(out.iterdir()) == []


def test_manifest_hash_is_of_the_exported_copy(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "one.png")

    _export(tmp_path / "out")

    item = cd.load_manifest(tmp_path / "out")["items"][0]
    assert item["sha256"] == hashlib.sha256(
        (tmp_path / "out" / "data" / "one.png").read_bytes()).hexdigest()


def test_failed_validation_leaves_no_manifest_behind(
    sorted_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _add(sorted_root, "one.png")

    def refuse(export_dir: Any, **kwargs: Any) -> None:
        raise cd.DatasetContractError("forced failure")

    monkeypatch.setattr(cd, "require_valid", refuse)
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError, match="forced failure"):
        _export(out)

    assert not (out / cd.MANIFEST_NAME).exists()


def test_export_into_the_library_tree_is_refused(sorted_root: Path) -> None:
    _add(sorted_root, "one.png")

    with pytest.raises(cd.DatasetContractError, match="queue/sorted tree"):
        _export(sorted_root / "Keep" / "export_here")


def test_caption_written_for_another_style_warns(sorted_root: Path, tmp_path: Path) -> None:
    _record(_add(sorted_root, "tags.png", caption="1girl, solo"), source="vlm", profile="sdxl")

    summary = _export(tmp_path / "out", caption_profile="flux1")

    assert [(w["code"], w["item_id"]) for w in summary["warnings"]] == [
        ("caption_profile_mismatch", "tags")]


def test_json_caption_under_a_plain_profile_is_refused(sorted_root: Path, tmp_path: Path) -> None:
    payload = {"high_level_description": "a", "style_description": "b",
               "compositional_deconstruction": "c"}
    _add(sorted_root, "ideo.png", caption=json.dumps(payload))

    with pytest.raises(cd.DatasetContractError, match="JSON caption") as excinfo:
        _export(tmp_path / "out", caption_profile="flux1")

    assert excinfo.value.item_ids == ("ideo",)


def test_trigger_word_whitespace_is_normalised(sorted_root: Path, tmp_path: Path) -> None:
    _add(sorted_root, "one.png", caption="a cat")

    _export(tmp_path / "out", trigger_word=" my\ntoken ")

    assert (tmp_path / "out" / "data" / "one.txt").read_text(
        encoding="utf-8") == "my token, a cat"
