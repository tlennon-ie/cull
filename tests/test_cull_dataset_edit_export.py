"""Tests for the ``cull-dataset`` ``kind=image_edit`` writer.

Builds a tiny sorted tree of edit pairs under a temp ``PIPELINE_BASE_DIR``
(hermetic: no network, no real ``.env``), enumerates it with the real
``export_profiles.iter_samples`` and exports through
``cull_dataset_edit_export.write_edit_export``.

Runnable:
    pytest tests/test_cull_dataset_edit_export.py -q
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

import caption_provenance as cp  # noqa: E402
import cull_dataset as cd  # noqa: E402
import cull_dataset_edit_export as cdee  # noqa: E402
import edit_pairs as ep  # noqa: E402

SLUG = "edx"


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)


@pytest.fixture
def sorted_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    import export_profiles
    monkeypatch.setattr(export_profiles, "get_categories", lambda: ["Keep", "Borderline"])
    import paths
    root = paths.sorted_dir(SLUG)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _img(path: Path, colour: str, size: tuple[int, int] = (48, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path)
    return path


def _add_pair(
    root: Path, name: str, *, source: str = "local", category: str = "Keep",
    instruction: str | None = "make the square blue", controls: tuple[str, ...] = ("red",),
    control_ext: str = ".png", provenance: cp.CaptionProvenance | None = None,
    recorded: bool = True,
) -> ep.EditPair:
    target = _img(root / category / source / name, "blue")
    scratch = root.parent / "_scratch" / source
    sources = [
        _img(scratch / f"{target.stem}_{index}{control_ext}", colour, size=(40 + index, 30))
        for index, colour in enumerate(controls)
    ]
    pair = ep.write_pair(target, sources, instruction=instruction)
    # Default: the instruction came with the user's files (recorded origin).
    # Pass ``recorded=False`` for a legacy pair with no provenance record.
    if provenance is not None:
        cp.write_provenance(target, provenance)
    elif recorded:
        cp.write_provenance(target, cp.CaptionProvenance("sidecar"))
    return pair


def _samples() -> list[Any]:
    import export_profiles
    return list(export_profiles.iter_samples(SLUG))


def _export(out: Path, **opts: Any) -> dict[str, Any]:
    return cdee.write_edit_export(_samples(), out, **opts)


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


# ── Happy path ───────────────────────────────────────────────────────────────


def test_export_writes_image_edit_layout_and_validates(sorted_root: Path, tmp_path: Path) -> None:
    pair = _add_pair(sorted_root, "one.png")
    out = tmp_path / "out"

    summary = _export(out, trigger_word="trg")

    assert _files(out) == [
        "control_1/one.png", "cull-dataset.json", "data/one.png", "data/one.txt",
    ]
    assert cd.validate_export(out).issues == ()
    manifest = cd.load_manifest(out)
    assert (manifest["kind"], manifest["caption_profile"], manifest["trigger_word"]) == (
        "image_edit", "plain", "trg",
    )
    assert manifest["items"] == [{
        "id": "one", "split": "train", "target": "data/one.png",
        "caption_file": "data/one.txt", "controls": ["control_1/one.png"], "references": [],
        "sha256": hashlib.sha256(pair.target.read_bytes()).hexdigest(),
        "caption_source": "sidecar", "reviewed": False, "width": 48, "height": 32,
    }]
    assert (out / "control_1" / "one.png").read_bytes() == pair.controls[0].read_bytes()
    assert (out / "data" / "one.png").read_bytes() == pair.target.read_bytes()
    assert (out / "data" / "one.txt").read_bytes() == b"trg, make the square blue"
    assert summary["sample_count"] == 1
    assert summary["kind"] == "image_edit"
    assert summary["splits"] == {"train": 1}
    assert summary["control_counts"] == {"1": 1}


def test_controls_keep_their_order_and_extensions(sorted_root: Path, tmp_path: Path) -> None:
    pair = _add_pair(
        sorted_root, "multi.png", controls=("red", "green", "white"), control_ext=".JPG",
    )
    out = tmp_path / "out"

    _export(out)

    item = cd.load_manifest(out)["items"][0]
    assert item["controls"] == ["control_1/multi.jpg", "control_2/multi.jpg", "control_3/multi.jpg"]
    for index, control in enumerate(pair.controls, start=1):
        assert (out / f"control_{index}" / "multi.jpg").read_bytes() == control.read_bytes()
    assert len({c.read_bytes() for c in pair.controls}) == 3
    assert cd.validate_export(out).issues == ()


def test_source_library_is_untouched(sorted_root: Path, tmp_path: Path) -> None:
    _add_pair(sorted_root, "one.png", controls=("red", "green"))
    _add_pair(sorted_root, "two.png", category="Borderline")
    before = _tree_hashes(sorted_root)

    _export(tmp_path / "out", trigger_word="trg", train_val_split=0.5)

    assert _tree_hashes(sorted_root) == before


def test_export_is_deterministic(sorted_root: Path, tmp_path: Path) -> None:
    for index in range(8):
        _add_pair(sorted_root, f"img{index}.png", instruction=f"edit number {index}")

    _export(tmp_path / "a", trigger_word="t", train_val_split=0.4)
    _export(tmp_path / "b", trigger_word="t", train_val_split=0.4)

    assert _tree_hashes(tmp_path / "a") == _tree_hashes(tmp_path / "b")


def test_split_puts_val_controls_under_val_control_n(sorted_root: Path, tmp_path: Path) -> None:
    for index in range(20):
        _add_pair(sorted_root, f"img{index}.png", controls=("red", "green"))
    out = tmp_path / "out"

    summary = _export(out, train_val_split=0.3)

    items = cd.load_manifest(out)["items"]
    val_ids = {i["id"] for i in items if i["split"] == "val"}
    train_ids = {i["id"] for i in items} - val_ids
    assert val_ids and train_ids
    for folder in ("data", "control_1", "control_2"):
        assert {p.stem for p in (out / "val" / folder).glob("*.png")} == val_ids
        assert {p.stem for p in (out / folder).glob("*.png")} == train_ids
    val_item = next(i for i in items if i["split"] == "val")
    assert val_item["controls"] == [
        f"val/control_1/{val_item['id']}.png", f"val/control_2/{val_item['id']}.png",
    ]
    assert summary["splits"] == {"train": len(train_ids), "val": len(val_ids)}
    assert cd.validate_export(out).issues == ()


def test_unicode_instruction_is_exported_as_utf8(sorted_root: Path, tmp_path: Path) -> None:
    _add_pair(sorted_root, "u.png", instruction="空を夕焼けに変える 🌇,\r\n  naïve  café\n")

    _export(tmp_path / "out", trigger_word="trg")

    raw = (tmp_path / "out" / "data" / "u.txt").read_bytes()
    assert raw.decode("utf-8") == "trg, 空を夕焼けに変える 🌇, naïve café"


def test_name_collisions_get_unique_ids_for_target_and_controls(
    sorted_root: Path, tmp_path: Path,
) -> None:
    pairs = {
        source: _add_pair(sorted_root, name, source=source, controls=(colour,))
        for source, name, colour in (
            ("a", "same.png", "red"), ("b", "same.png", "green"),
            ("c", "SAME.png", "white"), ("d", "my edit (1).png", "black"),
        )
    }
    out = tmp_path / "out"

    _export(out)

    items = {i["id"]: i for i in cd.load_manifest(out)["items"]}
    assert sorted(items) == sorted(["same", "same_1", "SAME_2", "my_edit_1"])
    for item_id, source in (("same", "a"), ("same_1", "b"), ("SAME_2", "c"), ("my_edit_1", "d")):
        assert items[item_id]["controls"] == [f"control_1/{item_id}.png"]
        exported = (out / "control_1" / f"{item_id}.png").read_bytes()
        assert exported == pairs[source].controls[0].read_bytes()
    assert cd.validate_export(out).issues == ()


# ── Provenance ───────────────────────────────────────────────────────────────


def test_manifest_takes_caption_source_and_reviewed_from_provenance(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _add_pair(sorted_root, "typed.png", provenance=cp.CaptionProvenance("human", reviewed=True))
    _add_pair(
        sorted_root, "drafted.png",
        provenance=cp.CaptionProvenance("vlm", model="qwen3-vl", reviewed=True),
    )
    _add_pair(sorted_root, "bare.png")

    summary = _export(tmp_path / "out")

    got = {
        i["id"]: (i["caption_source"], i["reviewed"])
        for i in cd.load_manifest(tmp_path / "out")["items"]
    }
    assert got == {
        "typed": ("human", True), "drafted": ("vlm", True), "bare": ("sidecar", False),
    }
    assert summary["caption_sources"] == {"human": 1, "sidecar": 1, "vlm": 1}


def test_unreviewed_vlm_draft_is_refused(sorted_root: Path, tmp_path: Path) -> None:
    _add_pair(sorted_root, "good.png", provenance=cp.CaptionProvenance("human", reviewed=True))
    _add_pair(sorted_root, "draft.png", provenance=cp.CaptionProvenance("vlm", model="m"))
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError, match="unreviewed VLM draft") as excinfo:
        _export(out)

    assert excinfo.value.item_ids == ("draft",)
    assert "draft (Keep/local/draft.png)" in str(excinfo.value)
    assert not out.exists() or list(out.iterdir()) == []


# ── Loud failures ────────────────────────────────────────────────────────────


def test_missing_control_fails_naming_the_item_and_writes_nothing(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _add_pair(sorted_root, "good.png")
    broken = _add_pair(sorted_root, "lost.png", controls=("red", "green"))
    broken.controls[1].unlink()
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError, match="missing control") as excinfo:
        _export(out)

    assert excinfo.value.item_ids == ("lost",)
    assert "control_2" in str(excinfo.value)
    assert not out.exists() or list(out.iterdir()) == []


def test_unreadable_control_fails_naming_the_item(sorted_root: Path, tmp_path: Path) -> None:
    _add_pair(sorted_root, "good.png")
    broken = _add_pair(sorted_root, "bad.png")
    broken.controls[0].write_bytes(b"not an image")

    with pytest.raises(cd.DatasetContractError, match="unreadable control") as excinfo:
        _export(tmp_path / "out")

    assert excinfo.value.item_ids == ("bad",)


def test_item_that_is_not_a_pair_fails(sorted_root: Path, tmp_path: Path) -> None:
    _add_pair(sorted_root, "good.png")
    plain = _img(sorted_root / "Keep" / "local" / "plain.png", "red")
    plain.with_suffix(".txt").write_text("a caption", encoding="utf-8")

    with pytest.raises(cd.DatasetContractError, match="not an edit pair") as excinfo:
        _export(tmp_path / "out")

    assert excinfo.value.item_ids == ("plain",)


@pytest.mark.parametrize("instruction", [None, "   \n"])
def test_empty_instruction_fails(
    sorted_root: Path, tmp_path: Path, instruction: str | None,
) -> None:
    _add_pair(sorted_root, "good.png")
    _add_pair(sorted_root, "mute.png", instruction=instruction)

    with pytest.raises(cd.DatasetContractError, match="no edit instruction") as excinfo:
        _export(tmp_path / "out", trigger_word="trg")

    assert excinfo.value.item_ids == ("mute",)


def test_traversal_in_pair_sidecar_fails_and_copies_nothing(
    sorted_root: Path, tmp_path: Path,
) -> None:
    pair = _add_pair(sorted_root, "evil.png")
    secret = _img(sorted_root.parent / "secret.png", "white")
    ep.pair_sidecar_path(pair.target).write_text(
        json.dumps({
            "format": "cull-edit-pair", "version": 1,
            "controls": ["../../../secret.png"],
        }),
        encoding="utf-8",
    )
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError, match="invalid pair sidecar") as excinfo:
        _export(out)

    assert excinfo.value.item_ids == ("evil",)
    assert secret.exists()
    assert not out.exists() or list(out.iterdir()) == []


def test_unreadable_target_fails_naming_the_item(sorted_root: Path, tmp_path: Path) -> None:
    pair = _add_pair(sorted_root, "broken.png")
    pair.target.write_bytes(b"not an image")

    with pytest.raises(cd.DatasetContractError, match="could not be read") as excinfo:
        _export(tmp_path / "out")

    assert excinfo.value.item_ids == ("broken",)


def test_empty_library_fails_instead_of_writing_an_empty_dataset(
    sorted_root: Path, tmp_path: Path,
) -> None:
    with pytest.raises(cd.DatasetContractError, match="nothing to export"):
        _export(tmp_path / "out")

    assert not (tmp_path / "out" / cd.MANIFEST_NAME).exists()


def test_non_empty_out_dir_is_refused(sorted_root: Path, tmp_path: Path) -> None:
    _add_pair(sorted_root, "one.png")
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale.txt").write_text("old", encoding="utf-8")

    with pytest.raises(cd.DatasetContractError, match="not empty"):
        _export(out)

    assert sorted(p.name for p in out.iterdir()) == ["stale.txt"]


def test_bad_caption_profile_fails(sorted_root: Path, tmp_path: Path) -> None:
    _add_pair(sorted_root, "one.png")

    with pytest.raises(cd.DatasetContractError, match="caption_profile"):
        _export(tmp_path / "out", caption_profile="Bad Profile")


def test_interrupted_export_leaves_no_manifest(
    sorted_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for index in range(3):
        _add_pair(sorted_root, f"img{index}.png")
    calls = {"n": 0}
    real_copy = shutil.copyfile

    def flaky_copy(src: Any, dst: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 4:
            raise OSError("disk full")
        return real_copy(src, dst, **kwargs)

    monkeypatch.setattr(cdee.shutil, "copyfile", flaky_copy)
    out = tmp_path / "out"

    with pytest.raises(OSError, match="disk full"):
        _export(out)

    assert not (out / cd.MANIFEST_NAME).exists()
    assert not cd.validate_export(out).ok


def test_video_samples_are_counted_not_exported(sorted_root: Path, tmp_path: Path) -> None:
    _add_pair(sorted_root, "one.png")
    clip = sorted_root / "Keep" / "local" / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    clip.with_suffix(".txt").write_text("a clip", encoding="utf-8")

    summary = _export(tmp_path / "out")

    assert summary["sample_count"] == 1
    assert summary["skipped_other_media"] == 1


def test_export_matches_the_shared_fixture_layout(sorted_root: Path, tmp_path: Path) -> None:
    """The writer's output has the same shape as the committed contract fixture."""
    fixture = Path(__file__).parent / "fixtures" / "cull_dataset" / "image_edit"
    _add_pair(
        sorted_root, "edit_a.png", provenance=cp.CaptionProvenance("human", reviewed=True),
    )
    out = tmp_path / "out"

    _export(out, trigger_word="cullfx")

    assert _files(out) == _files(fixture)
    ours, theirs = cd.load_manifest(out), cd.load_manifest(fixture)
    assert {k: v for k, v in ours.items() if k != "items"} == {
        k: v for k, v in theirs.items() if k != "items"
    }
    assert ours["items"][0].keys() == theirs["items"][0].keys()
    for key in ("id", "split", "target", "caption_file", "controls", "caption_source", "reviewed"):
        assert ours["items"][0][key] == theirs["items"][0][key]
