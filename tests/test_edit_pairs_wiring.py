"""Edit pairs stay together through the pipeline and reach the export:

  * ``export_dataset(..., "cull-dataset", kind="image_edit")`` exports the
    library's pairs; ``kind="image"`` never exports a pair target.
  * ``vision_worker_base._finalise`` moves the pair sidecar + controls with the
    target and never overwrites the instruction with a single-image caption.
  * ``requeue_sorted.requeue_triples`` moves them (and caption provenance) back.

Runnable:
    pytest tests/test_edit_pairs_wiring.py -q
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import caption_provenance as prov  # noqa: E402
import cull_dataset as cd  # noqa: E402
import edit_pairs  # noqa: E402

SLUG = "epw"


@pytest.fixture(autouse=True)
def _restore_environ(monkeypatch: pytest.MonkeyPatch):
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    snapshot = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def _png(path: Path, colour: str = "red") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 24), colour).save(path, format="PNG")
    return path


def _make_pair(
    folder: Path, name: str, tmp_path: Path, *, instruction: str = "make it blue",
    reviewed: bool = True,
) -> Path:
    """A target + one control + instruction (+ human provenance) in ``folder``."""
    target = _png(folder / name, "blue")
    source = _png(tmp_path / "user_files" / f"before_{name}", "red")
    edit_pairs.write_pair(target, [source], instruction=instruction)
    prov.write_provenance(target, prov.CaptionProvenance(source="human", reviewed=reviewed))
    return target


# ── Export dispatch ──────────────────────────────────────────────────────────


@pytest.fixture
def sorted_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    import export_profiles
    monkeypatch.setattr(export_profiles, "get_categories", lambda: ["Keep"])
    import paths
    root = paths.sorted_dir(SLUG)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _export(out: Path, **opts: Any) -> dict[str, Any]:
    import export_profiles
    return export_profiles.export_dataset(SLUG, "cull-dataset", out, **opts)


def test_image_edit_kind_exports_pairs_through_export_dataset(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _make_pair(sorted_root / "Keep" / "civitai", "edit.png", tmp_path)
    plain = _png(sorted_root / "Keep" / "civitai" / "plain.png")
    plain.with_suffix(".txt").write_text("a plain image", encoding="utf-8")
    out = tmp_path / "out"

    summary = _export(out, kind="image_edit", trigger_word="trg",
                      caption_profile="qwen_image_edit")

    manifest = cd.load_manifest(out)
    assert (manifest["kind"], manifest["caption_profile"]) == ("image_edit", "qwen_image_edit")
    (item,) = manifest["items"]
    assert item["id"] == "edit" and item["controls"] == ["control_1/edit.png"]
    assert (item["caption_source"], item["reviewed"]) == ("human", True)
    assert (out / "data" / "edit.txt").read_text(encoding="utf-8") == "trg, make it blue"
    assert summary["sample_count"] == 1 and summary["skipped_other_media"] == 1
    assert cd.validate_export(out).issues == ()


def test_image_kind_never_exports_a_pair_target(sorted_root: Path, tmp_path: Path) -> None:
    _make_pair(sorted_root / "Keep" / "civitai", "edit.png", tmp_path)
    plain = _png(sorted_root / "Keep" / "civitai" / "plain.png")
    plain.with_suffix(".txt").write_text("a plain image", encoding="utf-8")
    prov.write_provenance(plain, prov.CaptionProvenance(source="sidecar"))

    summary = _export(tmp_path / "out", kind="image")

    assert [i["id"] for i in cd.load_manifest(tmp_path / "out")["items"]] == ["plain"]
    assert summary["skipped_other_media"] == 1


def test_pair_with_missing_control_is_an_export_error(sorted_root: Path, tmp_path: Path) -> None:
    target = _make_pair(sorted_root / "Keep" / "civitai", "edit.png", tmp_path)
    for companion in edit_pairs.companion_paths(target):
        if companion.name.endswith(edit_pairs.CONTROL_SUFFIX):
            companion.unlink()

    with pytest.raises(cd.DatasetContractError) as excinfo:
        _export(tmp_path / "out", kind="image_edit")

    assert excinfo.value.item_ids == ("edit",)
    assert not (tmp_path / "out" / cd.MANIFEST_NAME).exists()


def test_unreviewed_vlm_draft_instruction_is_refused(sorted_root: Path, tmp_path: Path) -> None:
    target = _make_pair(sorted_root / "Keep" / "civitai", "edit.png", tmp_path)
    prov.write_provenance(target, prov.CaptionProvenance(source="vlm", reviewed=False))

    with pytest.raises(cd.DatasetContractError) as excinfo:
        _export(tmp_path / "out", kind="image_edit")

    assert excinfo.value.item_ids == ("edit",)


def test_library_without_pairs_has_nothing_to_export_as_image_edit(
    sorted_root: Path, tmp_path: Path,
) -> None:
    plain = _png(sorted_root / "Keep" / "civitai" / "plain.png")
    plain.with_suffix(".txt").write_text("a plain image", encoding="utf-8")

    with pytest.raises(cd.DatasetContractError, match="nothing to export"):
        _export(tmp_path / "out", kind="image_edit")


def test_non_edit_profile_is_refused_for_image_edit(sorted_root: Path, tmp_path: Path) -> None:
    _make_pair(sorted_root / "Keep" / "civitai", "edit.png", tmp_path)

    with pytest.raises(cd.DatasetContractError, match="not for kind 'image_edit'"):
        _export(tmp_path / "out", kind="image_edit", caption_profile="sdxl")


# ── Sort keeps pairs together ────────────────────────────────────────────────


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PIPELINE_SORTED", str(tmp_path / "sorted"))
    monkeypatch.delenv("PIPELINE_ACTIVE_SLUGS_JSON", raising=False)
    import paths
    importlib.reload(paths)
    import vision_worker_base
    importlib.reload(vision_worker_base)

    class _Worker(vision_worker_base.BaseVisionWorker):
        name = "test-worker"

        def classify_image_bytes(self, b64_jpeg, prompt_instruction):  # pragma: no cover
            return None

    instance = _Worker()
    monkeypatch.setattr(instance, "_store_phash", lambda final_img: None)
    return vision_worker_base, instance


def _claim(vwb: Any, target: Path, prompt: str) -> Any:
    processing = Path(str(target) + ".processing")
    target.rename(processing)
    # metadata is empty on purpose: pair ingest writes no .meta.json, so the
    # worker must not need ``prompt_origin`` to label a pair's instruction.
    return vwb.ClassifyContext(
        image_path=target, processing_path=processing, source_name="pairs",
        prompt_text=prompt, metadata={},
    )


def test_finalise_moves_pair_companions_and_keeps_the_instruction(
    worker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vwb, instance = worker
    monkeypatch.setenv("AUTO_CAPTION_ENABLED", "true")
    monkeypatch.setenv("AUTO_CAPTION_OVERWRITE", "true")
    queue = tmp_path / "queue" / "pairs"
    target = _make_pair(queue, "edit.png", tmp_path)

    instance._finalise(_claim(vwb, target, "make it blue"),
                       {"category": "DISCARD", "caption": "a single-image caption"})

    (sorted_target,) = list((tmp_path / "sorted").rglob("*.png"))
    pair = edit_pairs.read_pair(sorted_target)
    assert pair is not None and len(pair.controls) == 1 and not pair.missing_controls
    assert pair.controls[0].parent == sorted_target.parent
    assert edit_pairs.read_instruction(sorted_target) == "make it blue"
    record = prov.read_provenance(sorted_target)
    assert (record.source, record.reviewed) == ("human", True)
    assert [p.name for p in queue.iterdir()] == []


def test_finalise_of_a_plain_image_is_unaffected(
    worker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vwb, instance = worker
    monkeypatch.setenv("AUTO_CAPTION_ENABLED", "true")
    target = _png(tmp_path / "queue" / "pairs" / "plain.png")

    instance._finalise(_claim(vwb, target, ""), {"category": "DISCARD", "caption": "auto"})

    (sorted_target,) = list((tmp_path / "sorted").rglob("*.png"))
    assert not edit_pairs.is_pair(sorted_target)
    assert sorted_target.with_suffix(".txt").read_text(encoding="utf-8") == "auto"


# ── Requeue keeps pairs together ─────────────────────────────────────────────


def test_requeue_moves_pair_companions_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path))
    import requeue_sorted
    sorted_dir, queue_dir = tmp_path / "sorted", tmp_path / "queue"
    monkeypatch.setattr(requeue_sorted, "SORTED_ROOT", sorted_dir)
    monkeypatch.setattr(requeue_sorted, "QUEUE_ROOT", queue_dir)
    monkeypatch.setattr(requeue_sorted, "ARCHIVE_DIR", sorted_dir / ".requeue_archive")
    target = _make_pair(sorted_dir / "Keep" / "pairs", "keep_abc_1700000000_123.png", tmp_path)
    target.with_name(f"{target.stem}.vision.json").write_text("{}", encoding="utf-8")

    moved = requeue_sorted.requeue_triples(
        requeue_sorted.collect_buckets(), dry_run=False, limit=None)

    assert moved == 1
    (queued,) = list(queue_dir.rglob("*.png"))
    pair = edit_pairs.read_pair(queued)
    assert pair is not None and len(pair.controls) == 1 and not pair.missing_controls
    assert edit_pairs.read_instruction(queued) == "make it blue"
    assert prov.read_provenance(queued).source == "human"
    leftovers = [p.name for p in (sorted_dir / "Keep" / "pairs").iterdir()]
    assert leftovers == []


# ── Review regressions ───────────────────────────────────────────────────────


def test_ingested_instruction_survives_sort_and_a_default_recaption_run(
    worker, tmp_path: Path,
) -> None:
    """Real ingest -> sort -> re-caption: the user's instruction keeps its
    ``sidecar`` label and is never replaced by a model draft."""
    import feed_edit_pairs
    import recaption
    vwb, instance = worker
    after, before = tmp_path / "after", tmp_path / "before"
    _png(after / "e1.png", "blue")
    _png(before / "e1.png", "red")
    (after / "e1.txt").write_text("make the car blue", encoding="utf-8")
    queue = tmp_path / "queue" / "pairs"
    feed_edit_pairs.ingest_folders(after, [before], queue)

    instance._finalise(_claim(vwb, queue / "e1.png", "make the car blue"),
                       {"category": "DISCARD", "caption": ""})

    (sorted_target,) = list((tmp_path / "sorted").rglob("*.png"))
    assert prov.read_provenance(sorted_target).source == "sidecar"

    class _Sample:
        image_path = sorted_target
        caption = "make the car blue"
        meta = None
        category, source, is_video = "DISCARD", "pairs", False

    class _Captioner:
        model = "m"
        calls = 0

        def complete(self, images, instruction, schema):
            self.calls += 1
            return {"caption": "Change the colour."}

    captioner = _Captioner()
    report = recaption.recaption_samples(
        [_Sample()], recaption.resolve_image_profile("qwen_image_edit"), captioner)

    assert captioner.calls == 0 and report.skipped == {"user_caption": 1}
    assert edit_pairs.read_instruction(sorted_target) == "make the car blue"


def test_unknown_origin_instruction_is_refused_unless_allowed(
    sorted_root: Path, tmp_path: Path,
) -> None:
    target = _make_pair(sorted_root / "Keep" / "civitai", "edit.png", tmp_path)
    prov.provenance_path(target).unlink()

    with pytest.raises(cd.DatasetContractError, match="unknown origin") as excinfo:
        _export(tmp_path / "a", kind="image_edit")
    assert excinfo.value.item_ids == ("edit",)

    _export(tmp_path / "b", kind="image_edit", allow_source_prompts=True)
    assert cd.validate_export(tmp_path / "b").ok


def test_finalise_overwrite_never_replaces_a_reviewed_caption(
    worker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vwb, instance = worker
    monkeypatch.setenv("AUTO_CAPTION_ENABLED", "true")
    monkeypatch.setenv("AUTO_CAPTION_OVERWRITE", "true")
    target = _png(tmp_path / "queue" / "civitai" / "pic.png")
    target.with_suffix(".txt").write_text("HAND WRITTEN", encoding="utf-8")
    prov.write_provenance(target, prov.CaptionProvenance(source="human", reviewed=True))

    instance._finalise(_claim(vwb, target, "HAND WRITTEN"),
                       {"category": "DISCARD", "caption": "model words"})

    (sorted_target,) = list((tmp_path / "sorted").rglob("*.png"))
    assert sorted_target.with_suffix(".txt").read_text(encoding="utf-8") == "HAND WRITTEN"
    record = prov.read_provenance(sorted_target)
    assert (record.source, record.reviewed) == ("human", True)


def test_finalise_overwrite_of_a_scraped_prompt_keeps_the_replaced_text(
    worker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vwb, instance = worker
    monkeypatch.setenv("AUTO_CAPTION_ENABLED", "true")
    monkeypatch.setenv("AUTO_CAPTION_OVERWRITE", "true")
    target = _png(tmp_path / "queue" / "civitai" / "pic.png")
    target.with_suffix(".txt").write_text("masterpiece, 8k", encoding="utf-8")

    instance._finalise(_claim(vwb, target, "masterpiece, 8k"),
                       {"category": "DISCARD", "caption": "model words"})

    (sorted_target,) = list((tmp_path / "sorted").rglob("*.png"))
    record = prov.read_provenance(sorted_target)
    assert (record.source, record.replaced_text) == ("vlm", "masterpiece, 8k")


def _requeue_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path))
    import requeue_sorted
    sorted_dir, queue_dir = tmp_path / "sorted", tmp_path / "queue"
    monkeypatch.setattr(requeue_sorted, "SORTED_ROOT", sorted_dir)
    monkeypatch.setattr(requeue_sorted, "QUEUE_ROOT", queue_dir)
    monkeypatch.setattr(requeue_sorted, "ARCHIVE_DIR", sorted_dir / ".requeue_archive")
    monkeypatch.setattr(requeue_sorted, "QUARANTINE_DIR", sorted_dir / ".quarantine")
    return requeue_sorted, sorted_dir, queue_dir


def test_quarantine_moves_a_pair_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requeue_sorted, sorted_dir, _queue = _requeue_env(tmp_path, monkeypatch)
    target = _make_pair(sorted_dir / "Keep" / "pairs", "p.png", tmp_path)
    target.with_suffix(".txt").unlink()  # a pair with no instruction is an "orphan"

    moved = requeue_sorted.quarantine_orphans(
        requeue_sorted.collect_buckets(), dry_run=False, limit=None)

    quarantined = sorted_dir / ".quarantine" / "Keep" / "pairs" / "p.png"
    assert moved == 1 and quarantined.is_file()
    pair = edit_pairs.read_pair(quarantined)
    assert pair is not None and not pair.missing_controls
    assert prov.read_provenance(quarantined) is not None
    assert list((sorted_dir / "Keep" / "pairs").iterdir()) == []


def test_requeue_skips_an_item_whose_companions_would_collide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    requeue_sorted, sorted_dir, queue_dir = _requeue_env(tmp_path, monkeypatch)
    target = _make_pair(sorted_dir / "Keep" / "pairs", "keep_abc_1700000000_123.png", tmp_path)
    (queue_dir / "pairs").mkdir(parents=True)
    (queue_dir / "pairs" / "abc.caption.json").write_text("{}", encoding="utf-8")

    moved = requeue_sorted.requeue_triples(
        requeue_sorted.collect_buckets(), dry_run=False, limit=None)

    assert moved == 0 and "SKIP" in capsys.readouterr().out
    assert target.is_file() and edit_pairs.read_pair(target) is not None
    assert not list(queue_dir.rglob("*.png"))
