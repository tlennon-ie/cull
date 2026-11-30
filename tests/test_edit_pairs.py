"""Tests for the edit-pair data model, matcher and folder ingest.

An edit item is one target image (the edited result), 1..3 ordered controls
(control_1 = the source image) and an instruction. Everything here runs on tiny
Pillow-generated images in a temp directory: no network, GPU or VLM.

Runnable:
    pytest tests/test_edit_pairs.py -q
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import edit_pairs as ep  # noqa: E402
import feed_edit_pairs as fep  # noqa: E402


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)


def _img(path: Path, colour: str = "red", fmt: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 16), colour).save(path, format=fmt)
    return path


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


def _pair(
    folder: Path, stem: str = "after", controls: int = 1,
    instruction: str | None = "make it blue", scratch: Path | None = None,
) -> ep.EditPair:
    """Create a pair in ``folder``; control originals live in ``scratch``."""
    target = _img(folder / f"{stem}.png", "blue")
    scratch = scratch or folder.parent / "src"
    sources = [_img(scratch / f"{stem}_c{i}.png", "red") for i in range(controls)]
    return ep.write_pair(target, sources, instruction=instruction)


# ── On-disk representation ───────────────────────────────────────────────────


def test_write_pair_stores_ordered_controls_beside_the_target(tmp_path: Path) -> None:
    target = _img(tmp_path / "lib" / "after.png", "blue")
    first = _img(tmp_path / "src" / "before.png", "red")
    second = _img(tmp_path / "src" / "mask.jpg", "green")

    pair = ep.write_pair(target, [first, second], instruction="replace the sky")

    folder = tmp_path / "lib"
    assert sorted(p.name for p in folder.iterdir()) == [
        "after.control_1.png.ctrl", "after.control_2.jpg.ctrl",
        "after.pair.json", "after.png", "after.txt",
    ]
    assert [p.name for p in pair.controls] == [
        "after.control_1.png.ctrl", "after.control_2.jpg.ctrl",
    ]
    assert pair.controls[0].read_bytes() == first.read_bytes()
    assert pair.controls[1].read_bytes() == second.read_bytes()
    assert json.loads((folder / "after.pair.json").read_text(encoding="utf-8")) == {
        "format": "cull-edit-pair", "version": 1,
        "controls": ["after.control_1.png.ctrl", "after.control_2.jpg.ctrl"],
    }
    assert ep.read_instruction(target) == "replace the sky"
    assert not list(folder.glob("*.tmp"))


def test_read_pair_round_trips_and_keeps_order(tmp_path: Path) -> None:
    written = _pair(tmp_path / "lib", controls=3)

    loaded = ep.read_pair(written.target)

    assert loaded == written
    assert loaded.instruction == "make it blue"
    assert [ep.control_source_ext(p) for p in loaded.controls] == [".png", ".png", ".png"]
    assert loaded.missing_controls == ()


def test_plain_image_is_not_a_pair(tmp_path: Path) -> None:
    plain = _img(tmp_path / "plain.png")

    assert ep.read_pair(plain) is None
    assert ep.is_pair(plain) is False
    assert ep.companion_paths(plain) == ()


def test_unicode_instruction_round_trips(tmp_path: Path) -> None:
    pair = _pair(tmp_path / "lib", instruction="空を夕焼けに変える 🌇 — naïve café")

    raw = (tmp_path / "lib" / "after.txt").read_bytes()

    assert raw.decode("utf-8") == "空を夕焼けに変える 🌇 — naïve café"
    assert ep.read_instruction(pair.target) == "空を夕焼けに変える 🌇 — naïve café"


def test_missing_control_file_is_reported_not_hidden(tmp_path: Path) -> None:
    pair = _pair(tmp_path / "lib", controls=2)
    pair.controls[1].unlink()

    loaded = ep.read_pair(pair.target)

    assert loaded is not None
    assert [p.name for p in loaded.missing_controls] == ["after.control_2.png.ctrl"]


@pytest.mark.parametrize("count", [0, 4])
def test_control_count_must_be_one_to_three(tmp_path: Path, count: int) -> None:
    target = _img(tmp_path / "lib" / "after.png")
    sources = [_img(tmp_path / "src" / f"c{i}.png") for i in range(count)]

    with pytest.raises(ep.EditPairError, match="1..3"):
        ep.write_pair(target, sources)

    assert ep.companion_paths(target) == ()


def test_target_cannot_be_its_own_control(tmp_path: Path) -> None:
    target = _img(tmp_path / "lib" / "after.png")

    with pytest.raises(ep.EditPairError, match="its own control"):
        ep.write_pair(target, [target])


def test_unreadable_control_is_rejected_and_nothing_is_written(tmp_path: Path) -> None:
    target = _img(tmp_path / "lib" / "after.png")
    broken = tmp_path / "src" / "broken.png"
    broken.parent.mkdir()
    broken.write_bytes(b"not an image")

    with pytest.raises(ep.EditPairError, match="not a readable image"):
        ep.write_pair(target, [broken])

    assert [p.name for p in (tmp_path / "lib").iterdir()] == ["after.png"]


def test_existing_pair_is_not_overwritten_unless_asked(tmp_path: Path) -> None:
    pair = _pair(tmp_path / "lib", controls=2)
    replacement = _img(tmp_path / "src" / "new.webp", "green")

    with pytest.raises(ep.EditPairError, match="already a pair"):
        ep.write_pair(pair.target, [replacement])
    replaced = ep.write_pair(pair.target, [replacement], replace=True)

    assert [p.name for p in replaced.controls] == ["after.control_1.webp.ctrl"]
    assert sorted(p.name for p in ep.companion_paths(pair.target)) == [
        "after.control_1.webp.ctrl", "after.pair.json",
    ]


# ── Traversal / hostile sidecars ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    [
        "../outside.png",
        "..\\outside.png",
        "/etc/passwd",
        "C:/Windows/win.ini",
        "sub/after.control_1.png.ctrl",
        "other.control_1.png.ctrl",
        "after.control_2.png.ctrl",
        "after.control_1.exe.ctrl",
        "after.png",
        "",
    ],
)
def test_sidecar_pointing_anywhere_but_its_own_control_is_rejected(
    tmp_path: Path, name: str,
) -> None:
    pair = _pair(tmp_path / "lib")
    _img(tmp_path / "outside.png")
    ep.pair_sidecar_path(pair.target).write_text(
        json.dumps({"format": "cull-edit-pair", "version": 1, "controls": [name]}),
        encoding="utf-8",
    )

    with pytest.raises(ep.EditPairError):
        ep.read_pair(pair.target)


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[]",
        json.dumps({"format": "other", "version": 1, "controls": ["after.control_1.png.ctrl"]}),
        json.dumps({"format": "cull-edit-pair", "version": 2, "controls": ["after.control_1.png.ctrl"]}),
        json.dumps({"format": "cull-edit-pair", "version": 1, "controls": []}),
        json.dumps({"format": "cull-edit-pair", "version": 1, "controls": "after.control_1.png.ctrl"}),
        json.dumps({"format": "cull-edit-pair", "version": 1, "controls": [1]}),
    ],
)
def test_malformed_sidecar_is_rejected(tmp_path: Path, payload: str) -> None:
    pair = _pair(tmp_path / "lib")
    ep.pair_sidecar_path(pair.target).write_text(payload, encoding="utf-8")

    with pytest.raises(ep.EditPairError):
        ep.read_pair(pair.target)


def test_companions_of_a_hostile_sidecar_never_leave_the_folder(tmp_path: Path) -> None:
    pair = _pair(tmp_path / "lib")
    outside = _img(tmp_path / "outside.png")
    ep.pair_sidecar_path(pair.target).write_text(
        json.dumps({"format": "cull-edit-pair", "version": 1, "controls": ["../outside.png"]}),
        encoding="utf-8",
    )

    removed = ep.delete_with_companions(pair.target)

    assert outside.exists()
    assert all(p.parent == tmp_path / "lib" for p in removed)
    assert [p.name for p in (tmp_path / "lib").iterdir()] == ["after.txt"]


# ── Companions stay together ─────────────────────────────────────────────────


def test_companion_paths_lists_sidecar_and_controls_only(tmp_path: Path) -> None:
    pair = _pair(tmp_path / "lib", controls=2)
    _img(tmp_path / "lib" / "after2.png")
    _img(tmp_path / "lib" / "after.control_1.png")  # a real image, not a control

    names = sorted(p.name for p in ep.companion_paths(pair.target))

    assert names == ["after.control_1.png.ctrl", "after.control_2.png.ctrl", "after.pair.json"]


def test_move_with_companions_keeps_the_pair_together(tmp_path: Path) -> None:
    pair = _pair(tmp_path / "queue", controls=2)
    control_bytes = [p.read_bytes() for p in pair.controls]
    dest = tmp_path / "sorted" / "Keep" / "local"

    moved = ep.move_with_companions(pair.target, dest)

    assert moved == dest / "after.png"
    assert sorted(p.name for p in (tmp_path / "queue").iterdir()) == ["after.txt"]
    loaded = ep.read_pair(moved)
    assert loaded is not None and loaded.missing_controls == ()
    assert [p.read_bytes() for p in loaded.controls] == control_bytes


def test_move_with_rename_rewrites_control_names(tmp_path: Path) -> None:
    pair = _pair(tmp_path / "queue", controls=2)
    dest = tmp_path / "sorted"

    moved = ep.move_with_companions(pair.target, dest, new_stem="keep_after_1700000000_123")

    assert sorted(p.name for p in dest.iterdir()) == [
        "keep_after_1700000000_123.control_1.png.ctrl",
        "keep_after_1700000000_123.control_2.png.ctrl",
        "keep_after_1700000000_123.pair.json",
        "keep_after_1700000000_123.png",
    ]
    loaded = ep.read_pair(moved)
    assert loaded is not None and len(loaded.controls) == 2 and loaded.missing_controls == ()


def test_move_companions_alone_serves_the_worker_rename_path(tmp_path: Path) -> None:
    """``_finalise`` moves the claimed ``.processing`` file itself; only the
    companions (keyed by the original stem) are left to carry over."""
    pair = _pair(tmp_path / "queue")
    dest = tmp_path / "sorted"
    dest.mkdir()
    final = dest / "keep_x_1.png"
    pair.target.rename(final)

    moved = ep.move_companions(tmp_path / "queue", "after", dest, "keep_x_1")

    assert sorted(p.name for p in moved) == ["keep_x_1.control_1.png.ctrl", "keep_x_1.pair.json"]
    assert ep.read_pair(final) is not None
    assert ep.companions_for(tmp_path / "queue", "after") == ()


def test_move_is_a_noop_for_companions_of_a_plain_image(tmp_path: Path) -> None:
    plain = _img(tmp_path / "queue" / "plain.png")

    moved = ep.move_with_companions(plain, tmp_path / "sorted")

    assert moved == tmp_path / "sorted" / "plain.png"
    assert [p.name for p in (tmp_path / "sorted").iterdir()] == ["plain.png"]
    assert ep.move_companions(tmp_path / "queue", "plain", tmp_path / "sorted") == ()


def test_move_refuses_to_clobber_and_moves_nothing(tmp_path: Path) -> None:
    pair = _pair(tmp_path / "queue")
    dest = tmp_path / "sorted"
    _img(dest / "after.png", "green")
    before = _tree_hashes(tmp_path)

    with pytest.raises(FileExistsError):
        ep.move_with_companions(pair.target, dest)

    assert _tree_hashes(tmp_path) == before


def test_delete_with_companions_removes_the_whole_pair(tmp_path: Path) -> None:
    pair = _pair(tmp_path / "lib", controls=3)
    other = _pair(tmp_path / "lib", stem="other")

    ep.delete_with_companions(pair.target)

    assert sorted(p.name for p in (tmp_path / "lib").iterdir()) == [
        "after.txt", "other.control_1.png.ctrl", "other.pair.json", "other.png", "other.txt",
    ]
    assert ep.read_pair(other.target) is not None


# ── Enumerators never see a control as a standalone sample ───────────────────


def test_existing_enumerators_ignore_controls_and_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    import export_profiles
    import hf_export
    import paths
    import queue_manager
    import requeue_sorted
    monkeypatch.setattr(export_profiles, "get_categories", lambda: ["Keep"])
    sorted_root = paths.sorted_dir("epx")
    pair = _pair(sorted_root / "Keep" / "local", controls=3, scratch=tmp_path / "originals")
    queue_root = tmp_path / "queue"
    queued = _pair(queue_root / "local", controls=2, scratch=tmp_path / "originals")
    monkeypatch.setattr(requeue_sorted, "SORTED_ROOT", sorted_root)

    samples = list(export_profiles.iter_samples("epx"))
    popped = queue_manager.FSQueue(queue_root)._build_round_robin_order()
    hf_rows = list(hf_export._iter_samples(sorted_root, ["Keep"], True))
    buckets = requeue_sorted.collect_buckets()

    assert [s.image_path for s in samples] == [pair.target]
    assert popped == [("local", queued.target)]
    assert hf_rows == [(pair.target, "Keep")]
    assert list(buckets[("Keep", "local")]) == ["after"]


# ── Matching by folder / name ────────────────────────────────────────────────


def _names(paths: tuple[Path, ...]) -> list[str]:
    return [p.name for p in paths]


def test_match_pairs_identical_stems_across_ordered_control_folders(tmp_path: Path) -> None:
    _img(tmp_path / "after" / "a.png")
    _img(tmp_path / "after" / "b.jpg")
    _img(tmp_path / "before" / "a.jpg")
    _img(tmp_path / "before" / "b.png")
    _img(tmp_path / "mask" / "a.webp")
    _img(tmp_path / "mask" / "b.png")

    result = ep.match_folders(tmp_path / "after", [tmp_path / "before", tmp_path / "mask"])

    assert [(m.stem, m.target.name, _names(m.controls)) for m in result.matched] == [
        ("a", "a.png", ["a.jpg", "a.webp"]),
        ("b", "b.jpg", ["b.png", "b.png"]),
    ]
    assert [m.controls[0].parent.name for m in result.matched] == ["before", "before"]
    assert result.unmatched == () and result.ambiguous == ()


def test_match_reports_unmatched_targets_and_controls_with_reasons(tmp_path: Path) -> None:
    _img(tmp_path / "after" / "ok.png")
    _img(tmp_path / "after" / "lonely_target.png")
    _img(tmp_path / "after" / "half.png")
    _img(tmp_path / "before" / "ok.png")
    _img(tmp_path / "before" / "lonely_control.png")
    _img(tmp_path / "before" / "half.png")
    _img(tmp_path / "mask" / "ok.png")

    result = ep.match_folders(tmp_path / "after", [tmp_path / "before", tmp_path / "mask"])

    assert [m.stem for m in result.matched] == ["ok"]
    assert [(p.stem, p.role, p.reason) for p in result.unmatched] == [
        ("half", "target", "no file with this stem in control_2"),
        ("lonely_control", "control_1", "no target with this stem"),
        ("lonely_target", "target", "no file with this stem in control_1, control_2"),
    ]
    assert result.ambiguous == ()


def test_match_never_resolves_an_ambiguous_stem(tmp_path: Path) -> None:
    _img(tmp_path / "after" / "a.png")
    _img(tmp_path / "before" / "a.png")
    _img(tmp_path / "before" / "a.jpg")
    _img(tmp_path / "after" / "b.png")
    _img(tmp_path / "after" / "b.webp")
    _img(tmp_path / "before" / "b.png")

    result = ep.match_folders(tmp_path / "after", [tmp_path / "before"])

    assert result.matched == ()
    assert result.unmatched == ()
    assert [(p.stem, p.role, _names(p.paths)) for p in result.ambiguous] == [
        ("a", "control_1", ["a.jpg", "a.png"]),
        ("b", "target", ["b.png", "b.webp"]),
    ]
    assert all("2 candidates" in p.reason for p in result.ambiguous)


def test_match_is_exact_on_stem_and_ignores_non_images(tmp_path: Path) -> None:
    _img(tmp_path / "after" / "a.png")
    _img(tmp_path / "before" / "a_before.png")
    (tmp_path / "after" / "a.txt").write_text("instruction", encoding="utf-8")
    (tmp_path / "before" / "a.txt").write_text("not an image", encoding="utf-8")
    (tmp_path / "before" / "nested").mkdir()

    result = ep.match_folders(tmp_path / "after", [tmp_path / "before"])

    assert result.matched == ()
    assert [(p.stem, p.role) for p in result.unmatched] == [
        ("a", "target"), ("a_before", "control_1"),
    ]


def test_match_rejects_bad_folder_requests(tmp_path: Path) -> None:
    _img(tmp_path / "after" / "a.png")
    (tmp_path / "before").mkdir()

    with pytest.raises(ep.EditPairError, match="1..3"):
        ep.match_folders(tmp_path / "after", [])
    with pytest.raises(ep.EditPairError, match="same folder"):
        ep.match_folders(tmp_path / "after", [tmp_path / "after"])
    with pytest.raises(ep.EditPairError, match="not a directory"):
        ep.match_folders(tmp_path / "after", [tmp_path / "nope"])


# ── Folder ingest ────────────────────────────────────────────────────────────


def _user_folders(tmp_path: Path) -> tuple[Path, Path]:
    after, before = tmp_path / "user" / "after", tmp_path / "user" / "before"
    _img(after / "a.png", "blue")
    _img(before / "a.jpg", "red")
    (after / "a.txt").write_text("make the square blue\n", encoding="utf-8")
    _img(after / "b.png", "blue")
    _img(before / "b.png", "red")
    _img(after / "orphan.png")
    _img(before / "dup.png")
    _img(before / "dup.jpg")
    _img(after / "dup.png")
    return after, before


def test_ingest_copies_matched_pairs_and_reports_the_rest(tmp_path: Path) -> None:
    after, before = _user_folders(tmp_path)
    dest = tmp_path / "queue" / "edits"
    before_hashes = _tree_hashes(tmp_path / "user")

    report = fep.ingest_folders(after, [before], dest)

    assert _tree_hashes(tmp_path / "user") == before_hashes
    assert sorted(p.name for p in dest.iterdir()) == [
        "a.caption.json", "a.control_1.jpg.ctrl", "a.pair.json", "a.png", "a.txt",
        "b.control_1.png.ctrl", "b.pair.json", "b.png",
    ]
    # The user's own instruction is recorded as theirs, never as a scraped prompt.
    import caption_provenance
    assert caption_provenance.read_provenance(dest / "a.png").source == "sidecar"
    assert [(i.stem, i.has_instruction) for i in report.ingested] == [("a", True), ("b", False)]
    assert [p.stem for p in report.unmatched] == ["orphan"]
    assert [p.stem for p in report.ambiguous] == ["dup"]
    assert report.skipped == ()
    pair = ep.read_pair(dest / "a.png")
    assert pair is not None
    assert pair.controls[0].read_bytes() == (before / "a.jpg").read_bytes()
    assert ep.read_instruction(dest / "a.png") == "make the square blue"
    summary = report.to_dict()
    assert (summary["ingested_count"], summary["unmatched_count"],
            summary["ambiguous_count"], summary["skipped_count"]) == (2, 1, 1, 0)


def test_ingest_never_overwrites_an_existing_item(tmp_path: Path) -> None:
    after, before = _user_folders(tmp_path)
    dest = tmp_path / "queue" / "edits"
    existing = _img(dest / "a.webp", "green")
    kept = existing.read_bytes()

    report = fep.ingest_folders(after, [before], dest)

    assert [i.stem for i in report.ingested] == ["b"]
    assert [(s.stem, s.reason) for s in report.skipped] == [
        ("a", "destination already has files for this stem"),
    ]
    assert existing.read_bytes() == kept
    assert not (dest / "a.png").exists()
    assert ep.companion_paths(dest / "a.png") == ()


def test_second_ingest_is_idempotent(tmp_path: Path) -> None:
    after, before = _user_folders(tmp_path)
    dest = tmp_path / "queue" / "edits"
    fep.ingest_folders(after, [before], dest)
    snapshot = _tree_hashes(dest)

    report = fep.ingest_folders(after, [before], dest)

    assert report.ingested == ()
    assert [s.stem for s in report.skipped] == ["a", "b"]
    assert _tree_hashes(dest) == snapshot


def test_failed_ingest_of_one_pair_leaves_no_partial_files(tmp_path: Path) -> None:
    after, before = _user_folders(tmp_path)
    (before / "b.png").write_bytes(b"not an image")
    dest = tmp_path / "queue" / "edits"

    report = fep.ingest_folders(after, [before], dest)

    assert [i.stem for i in report.ingested] == ["a"]
    assert [s.stem for s in report.skipped] == ["b"]
    assert "not a readable image" in report.skipped[0].reason
    assert not list(dest.glob("b.*"))


def test_symlinked_images_are_not_listed_for_ingest(tmp_path: Path) -> None:
    """A link in a user folder must not pull an outside file into the dataset."""
    import os
    folder = tmp_path / "after"
    folder.mkdir()
    Image.new("RGB", (16, 16), "red").save(folder / "real.png")
    outside = tmp_path / "elsewhere" / "private.png"
    outside.parent.mkdir()
    Image.new("RGB", (16, 16), "blue").save(outside)
    try:
        os.symlink(outside, folder / "link.png")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")

    assert [p.name for p in ep.list_images(folder)] == ["real.png"]
