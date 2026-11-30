"""Tests for video reference sets (MiniMax-H3 Ref2VA style datasets):

  * ``reference_sets`` — ordered references stored beside a video target.
  * ``dataset_ops.ingest_reference_sets`` — queueing targets + references.
  * the ``kind="video_ref"`` export, and references kept with their target
    when the worker sorts it.

Media-touching tests need ffmpeg + ffprobe and are skipped without them.

Runnable:
    pytest tests/test_video_references.py -q
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import caption_provenance as prov  # noqa: E402
import cull_dataset as cd  # noqa: E402
import media_probe as mp  # noqa: E402
import reference_sets as rs  # noqa: E402

SLUG = "vref"
HAVE_FFMPEG = bool(mp.ffmpeg_path() and mp.ffprobe_path())
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg + ffprobe not available")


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


def _png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), "red").save(path, format="PNG")
    return path


def _wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(b"\x00\x00" * 800)
    return path


def _mp4(path: Path, *, frames: int = 49, audio: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [mp.ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i",
               "testsrc=size=64x64:rate=24"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={frames / 24:.6f}"]
    command += ["-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "ultrafast"]
    command += ["-c:a", "aac", "-shortest"] if audio else ["-an"]
    subprocess.run([*command, str(path)], check=True, capture_output=True)
    return path


def _fake_video(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    return path


def _sources(tmp_path: Path) -> list[rs.ReferenceSource]:
    return [
        rs.ReferenceSource(_png(tmp_path / "user" / "face.png")),
        rs.ReferenceSource(_fake_video(tmp_path / "user" / "motion.mp4"), visual_only=True),
        rs.ReferenceSource(_wav(tmp_path / "user" / "voice.wav")),
    ]


# ── reference_sets ───────────────────────────────────────────────────────────


def test_write_and_read_keep_order_types_and_visual_only(tmp_path: Path) -> None:
    target = _fake_video(tmp_path / "lib" / "clip.mp4")
    before = {s.path: hashlib.sha256(s.path.read_bytes()).hexdigest() for s in _sources(tmp_path)}

    rs.write_refs(target, _sources(tmp_path))

    found = rs.read_refs(target)
    assert [(r.type, r.path.name, r.visual_only) for r in found.references] == [
        ("image", "clip.ref_1.png.ref", False),
        ("video", "clip.ref_2.mp4.ref", True),
        ("audio", "clip.ref_3.wav.ref", False),
    ]
    assert [r.source_ext for r in found.references] == [".png", ".mp4", ".wav"]
    assert found.missing == ()
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before} == before


def test_plain_video_has_no_reference_set(tmp_path: Path) -> None:
    target = _fake_video(tmp_path / "clip.mp4")

    assert rs.read_refs(target) is None and rs.is_ref_set(target) is False
    assert rs.companions_for(tmp_path, "clip") == ()


def test_references_are_invisible_to_sample_enumeration(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    import export_profiles
    import paths
    monkeypatch.setattr(export_profiles, "get_categories", lambda: ["Keep"])
    target = _fake_video(paths.sorted_dir(SLUG) / "Keep" / "yt" / "clip.mp4")
    rs.write_refs(target, _sources(tmp_path))

    samples = list(export_profiles.iter_samples(SLUG))

    assert [s.image_path.name for s in samples] == ["clip.mp4"]


@pytest.mark.parametrize("count", [0, 13])
def test_reference_count_is_bounded(tmp_path: Path, count: int) -> None:
    target = _fake_video(tmp_path / "clip.mp4")
    sources = [rs.ReferenceSource(_png(tmp_path / "u" / f"r{n}.png")) for n in range(count)]

    with pytest.raises(rs.ReferenceSetError, match="1-12"):
        rs.write_refs(target, sources)


def test_invalid_sources_are_refused(tmp_path: Path) -> None:
    target = _fake_video(tmp_path / "clip.mp4")
    text = tmp_path / "notes.txt"
    text.write_text("x", encoding="utf-8")

    with pytest.raises(rs.ReferenceSetError, match="unsupported reference type"):
        rs.write_refs(target, [rs.ReferenceSource(text)])
    with pytest.raises(rs.ReferenceSetError, match="visual_only"):
        rs.write_refs(target, [rs.ReferenceSource(_png(tmp_path / "a.png"), visual_only=True)])
    with pytest.raises(rs.ReferenceSetError, match="target itself"):
        rs.write_refs(target, [rs.ReferenceSource(target)])
    with pytest.raises(rs.ReferenceSetError, match="not found"):
        rs.write_refs(target, [rs.ReferenceSource(tmp_path / "gone.png")])
    assert rs.companions_for(tmp_path, "clip") == ()


def test_existing_set_is_not_replaced_silently(tmp_path: Path) -> None:
    target = _fake_video(tmp_path / "lib" / "clip.mp4")
    rs.write_refs(target, _sources(tmp_path))

    with pytest.raises(rs.ReferenceSetError, match="already has references"):
        rs.write_refs(target, _sources(tmp_path)[:1])

    replaced = rs.write_refs(target, _sources(tmp_path)[:1], replace=True)
    assert len(replaced.references) == 1
    assert sorted(p.name for p in rs.companions_for(target.parent, "clip")) == [
        "clip.ref_1.png.ref", "clip.refs.json"]


@pytest.mark.parametrize(
    "entry",
    [{"type": "image", "file": "../outside.ref_1.png.ref"},
     {"type": "image", "file": "other.ref_1.png.ref"},
     {"type": "image", "file": "clip.ref_2.png.ref"},
     {"type": "video", "file": "clip.ref_1.png.ref"},
     {"type": "image", "file": "clip.ref_1.png.ref", "visual_only": True},
     {"type": "image", "file": "C:/x/clip.ref_1.png.ref"}],
)
def test_hostile_or_inconsistent_sidecar_is_rejected(tmp_path: Path, entry: dict[str, Any]) -> None:
    target = _fake_video(tmp_path / "clip.mp4")
    rs.sidecar_path(target).write_text(json.dumps(
        {"format": rs.FORMAT, "version": rs.VERSION, "references": [entry]}), encoding="utf-8")

    with pytest.raises(rs.ReferenceSetError):
        rs.read_refs(target)


def test_move_companions_rekeys_names_and_sidecar(tmp_path: Path) -> None:
    target = _fake_video(tmp_path / "queue" / "clip.mp4")
    rs.write_refs(target, _sources(tmp_path))
    dest = tmp_path / "sorted"

    rs.move_companions(target.parent, "clip", dest, "keep_abc_1")
    moved_target = dest / "keep_abc_1.mp4"
    target.rename(moved_target)

    found = rs.read_refs(moved_target)
    assert [r.path.name for r in found.references] == [
        "keep_abc_1.ref_1.png.ref", "keep_abc_1.ref_2.mp4.ref", "keep_abc_1.ref_3.wav.ref"]
    assert found.missing == () and found.references[1].visual_only is True
    assert list((tmp_path / "queue").iterdir()) == []


def test_move_companions_refuses_to_overwrite(tmp_path: Path) -> None:
    target = _fake_video(tmp_path / "queue" / "clip.mp4")
    rs.write_refs(target, _sources(tmp_path)[:1])
    (tmp_path / "sorted").mkdir()
    (tmp_path / "sorted" / "clip.refs.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError):
        rs.move_companions(target.parent, "clip", tmp_path / "sorted")

    assert rs.read_refs(target).missing == ()


# ── worker keeps references with the target ──────────────────────────────────


def test_finalise_moves_references_with_the_sorted_clip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PIPELINE_SORTED", str(tmp_path / "sorted"))
    monkeypatch.delenv("PIPELINE_ACTIVE_SLUGS_JSON", raising=False)
    import paths
    importlib.reload(paths)
    import vision_worker_base
    importlib.reload(vision_worker_base)

    class _Worker(vision_worker_base.BaseVisionWorker):
        name = "t"

        def classify_image_bytes(self, b64_jpeg, prompt_instruction):  # pragma: no cover
            return None

    worker = _Worker()
    monkeypatch.setattr(worker, "_store_phash", lambda final_img: None)
    target = _fake_video(tmp_path / "queue" / "video_refs" / "clip.mp4")
    rs.write_refs(target, _sources(tmp_path))
    processing = Path(str(target) + ".processing")
    target.rename(processing)
    ctx = vision_worker_base.ClassifyContext(
        image_path=target, processing_path=processing, source_name="video_refs",
        prompt_text="", metadata={})

    worker._finalise(ctx, {"category": "DISCARD"})

    (sorted_target,) = list((tmp_path / "sorted").rglob("*.mp4"))
    found = rs.read_refs(sorted_target)
    assert found is not None and len(found.references) == 3 and found.missing == ()
    assert list((tmp_path / "queue" / "video_refs").iterdir()) == []


# ── ingest ───────────────────────────────────────────────────────────────────


@pytest.fixture()
def ops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    monkeypatch.delenv("PIPELINE_QUEUE", raising=False)
    monkeypatch.delenv("PIPELINE_SORTED", raising=False)
    monkeypatch.delenv("PIPELINE_SLUG", raising=False)
    import categories
    monkeypatch.setattr(categories, "ACTIVE_PATH", tmp_path / "cull_categories.json")
    monkeypatch.setattr(categories, "_cache", None, raising=False)
    monkeypatch.setattr(categories, "_cache_mtime", 0.0, raising=False)
    import job_config
    importlib.reload(job_config)
    import dataset_ops
    job_config.create_job(SLUG)
    return dataset_ops


def _user_tree(tmp_path: Path) -> tuple[Path, Path]:
    targets, refs = tmp_path / "targets", tmp_path / "refs"
    _fake_video(targets / "a.mp4")
    (targets / "a.txt").write_text("a person waves", encoding="utf-8")
    _png(refs / "a" / "01_face.png")
    _fake_video(refs / "a" / "02_motion.visual.mp4")
    _wav(refs / "a" / "03_voice.wav")
    _fake_video(targets / "lonely.mp4")
    _png(refs / "orphan" / "x.png")
    return targets, refs


def test_ingest_queues_matched_targets_in_file_name_order(ops, tmp_path: Path) -> None:
    import paths
    targets, refs = _user_tree(tmp_path)

    report = ops.ingest_reference_sets(SLUG, targets, refs)

    queue = paths.queue_dir(SLUG) / "video_refs"
    assert report["ingested"] == [{"stem": "a", "references": 3}]
    assert sorted(u["stem"] for u in report["unmatched"]) == ["lonely", "orphan"]
    found = rs.read_refs(queue / "a.mp4")
    assert [(r.type, r.visual_only) for r in found.references] == [
        ("image", False), ("video", True), ("audio", False)]
    assert (queue / "a.txt").read_text(encoding="utf-8") == "a person waves"
    assert prov.read_provenance(queue / "a.mp4").source == "sidecar"
    assert not (queue / "lonely.mp4").exists()
    assert (targets / "a.mp4").is_file() and (refs / "a" / "01_face.png").is_file()


def test_ingest_skips_what_is_already_queued_and_bad_reference_folders(
    ops, tmp_path: Path,
) -> None:
    targets, refs = _user_tree(tmp_path)
    _fake_video(targets / "b.mp4")
    (refs / "b").mkdir()
    (refs / "b" / "notes.txt").write_text("x", encoding="utf-8")
    ops.ingest_reference_sets(SLUG, targets, refs)

    again = ops.ingest_reference_sets(SLUG, targets, refs)

    reasons = {s["stem"]: s["reason"] for s in again["skipped"]}
    assert reasons["a"] == "already in the queue"
    assert "unsupported reference type" in reasons["b"]
    assert again["ingested"] == []


def test_ingest_rejects_bad_requests(ops, tmp_path: Path) -> None:
    targets, refs = _user_tree(tmp_path)

    with pytest.raises(ops.DatasetOpError, match="source must match"):
        ops.ingest_reference_sets(SLUG, targets, refs, source="../x")
    with pytest.raises(ops.DatasetOpError, match="existing folders"):
        ops.ingest_reference_sets(SLUG, tmp_path / "nope", refs)
    with pytest.raises(ops.DatasetOpError, match="unknown job"):
        ops.ingest_reference_sets("missing", targets, refs)


# ── export kind=video_ref ────────────────────────────────────────────────────


@pytest.fixture
def sorted_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    import export_profiles
    monkeypatch.setattr(export_profiles, "get_categories", lambda: ["Keep"])
    import paths
    root = paths.sorted_dir(SLUG)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _captioned_clip(root: Path, name: str) -> Path:
    clip = _mp4(root / "Keep" / "video_refs" / name)
    clip.with_suffix(".txt").write_text("a person waves at the camera", encoding="utf-8")
    prov.write_provenance(clip, prov.CaptionProvenance(source="human", reviewed=True))
    return clip


def _export(out: Path, **opts: Any) -> dict[str, Any]:
    import export_profiles
    return export_profiles.export_dataset(SLUG, "cull-dataset", out, kind="video_ref", **opts)


@needs_ffmpeg
def test_video_ref_export_lists_ordered_references(sorted_root: Path, tmp_path: Path) -> None:
    clip = _captioned_clip(sorted_root, "one.mp4")
    rs.write_refs(clip, [
        rs.ReferenceSource(_png(tmp_path / "u" / "face.png")),
        rs.ReferenceSource(_mp4(tmp_path / "u" / "sound.mp4", frames=24)),
        rs.ReferenceSource(_mp4(tmp_path / "u" / "silent.mp4", frames=24, audio=False)),
        rs.ReferenceSource(_mp4(tmp_path / "u" / "muted.mp4", frames=24), visual_only=True),
        rs.ReferenceSource(_wav(tmp_path / "u" / "voice.wav")),
    ])
    _captioned_clip(sorted_root, "plain.mp4")  # no references: not a video_ref item
    out = tmp_path / "out"

    summary = _export(out, caption_profile="minimax_h3", trigger_word="trg")

    manifest = cd.load_manifest(out)
    assert manifest["kind"] == "video_ref"
    (item,) = manifest["items"]
    assert item["references"] == [
        {"type": "image", "path": "refs/one_1.png"},
        {"type": "video", "path": "refs/one_2.mp4"},
        {"type": "video", "path": "refs/one_3.mp4", "audio_path": None},
        {"type": "video", "path": "refs/one_4.mp4", "audio_path": None},
        {"type": "audio", "path": "refs/one_5.wav"},
    ]
    assert item["frame_count"] == 39 and item["has_audio"] is True
    assert summary["sample_count"] == 1 and summary["reference_count"] == 5
    assert cd.validate_export(out).issues == ()


@needs_ffmpeg
def test_missing_reference_file_is_an_export_error(sorted_root: Path, tmp_path: Path) -> None:
    clip = _captioned_clip(sorted_root, "one.mp4")
    rs.write_refs(clip, [rs.ReferenceSource(_png(tmp_path / "u" / "face.png"))])
    rs.read_refs(clip).references[0].path.unlink()
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError, match="reference set") as excinfo:
        _export(out, caption_profile="minimax_h3")

    assert excinfo.value.item_ids == ("one",)
    assert "clip" not in str(excinfo.value) and "one.ref_1.png.ref" in str(excinfo.value)
    assert not (out / cd.MANIFEST_NAME).exists()


@needs_ffmpeg
def test_library_without_reference_sets_has_nothing_to_export(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _captioned_clip(sorted_root, "plain.mp4")

    with pytest.raises(cd.DatasetContractError, match="nothing to export"):
        _export(tmp_path / "out", caption_profile="minimax_h3")


@needs_ffmpeg
def test_plain_video_export_still_includes_clips_that_have_references(
    sorted_root: Path, tmp_path: Path,
) -> None:
    import export_profiles
    clip = _captioned_clip(sorted_root, "one.mp4")
    rs.write_refs(clip, [rs.ReferenceSource(_png(tmp_path / "u" / "face.png"))])

    export_profiles.export_dataset(
        SLUG, "cull-dataset", tmp_path / "out", kind="video", caption_profile="minimax_h3")

    (item,) = cd.load_manifest(tmp_path / "out")["items"]
    assert item["references"] == [] and not (tmp_path / "out" / "refs").exists()


# ── symlinks are never followed ──────────────────────────────────────────────


def _symlink_or_skip(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")


def test_symlinked_reference_source_is_refused(tmp_path: Path) -> None:
    target = _fake_video(tmp_path / "lib" / "clip.mp4")
    secret = _png(tmp_path / "elsewhere" / "private.png")
    _symlink_or_skip(secret, tmp_path / "user" / "link.png")

    with pytest.raises(rs.ReferenceSetError, match="symlink"):
        rs.write_refs(target, [rs.ReferenceSource(tmp_path / "user" / "link.png")])

    assert rs.companions_for(target.parent, "clip") == ()


def test_ingest_ignores_symlinked_references_and_targets(ops, tmp_path: Path) -> None:
    import paths
    targets, refs = tmp_path / "targets", tmp_path / "refs"
    _fake_video(targets / "a.mp4")
    _png(refs / "a" / "01_real.png")
    secret = _png(tmp_path / "elsewhere" / "private.png")
    _symlink_or_skip(secret, refs / "a" / "02_link.png")
    _symlink_or_skip(_fake_video(tmp_path / "elsewhere" / "private.mp4"), targets / "b.mp4")
    (refs / "b").mkdir()
    _png(refs / "b" / "x.png")

    report = ops.ingest_reference_sets(SLUG, targets, refs)

    assert report["ingested"] == [{"stem": "a", "references": 1}]
    assert [u["stem"] for u in report["unmatched"]] == ["b"]
    assert not (paths.queue_dir(SLUG) / "video_refs" / "b.mp4").exists()
