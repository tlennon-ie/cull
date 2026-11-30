"""Tests for the ``kind="video"`` ``cull-dataset`` export: clips are measured,
conformed to the model's frame grid with audio muxed, and traced back to
their source. Needs ffmpeg + ffprobe (tiny synthetic clips); skipped without.

Runnable:
    pytest tests/test_cull_dataset_video_export.py -q
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import caption_provenance as prov  # noqa: E402
import clip_rules  # noqa: E402
import cull_dataset as cd  # noqa: E402
import media_probe as mp  # noqa: E402

SLUG = "vdx"
HAVE_FFMPEG = bool(mp.ffmpeg_path() and mp.ffprobe_path())
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg + ffprobe not available")


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)


@pytest.fixture
def sorted_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    import export_profiles
    monkeypatch.setattr(export_profiles, "get_categories", lambda: ["Keep"])
    import paths
    root = paths.sorted_dir(SLUG)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _clip(
    root: Path, name: str, *, fps: int = 30, frames: int = 150, audio: bool = True,
    caption: str | None = "a test pattern holds still while a tone plays",
    source: str | None = "vlm",
) -> Path:
    path = root / "Keep" / "yt" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [mp.ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i",
               f"testsrc=size=64x64:rate={fps}"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={frames / fps:.6f}"]
    command += ["-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "ultrafast"]
    command += ["-c:a", "aac", "-shortest"] if audio else ["-an"]
    subprocess.run([*command, str(path)], check=True, capture_output=True)
    if caption is not None:
        path.with_suffix(".txt").write_text(caption, encoding="utf-8")
        if source is not None:
            prov.write_provenance(path, prov.CaptionProvenance(source=source))
    return path


def _export(out: Path, **opts: Any) -> dict[str, Any]:
    import export_profiles
    return export_profiles.export_dataset(SLUG, "cull-dataset", out, kind="video", **opts)


def _tree_hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@needs_ffmpeg
@pytest.mark.parametrize(
    ("profile", "rule_id", "expected_frames"),
    [("minimax_h3", "minimax_h3", 107), ("ltx2", "ltx2", 113), ("wan", "wan21", 77),
     ("hunyuan_video_15", "hunyuan_video", 117), ("framepack", "framepack", 149)],
)
def test_clips_are_conformed_to_the_profile_grid_with_audio_muxed(
    sorted_root: Path, tmp_path: Path, profile: str, rule_id: str, expected_frames: int,
) -> None:
    _clip(sorted_root, "one.mp4")
    before = _tree_hashes(sorted_root)
    out = tmp_path / "out"

    summary = _export(out, caption_profile=profile, trigger_word="trg")

    rule = clip_rules.get_rule(rule_id)
    (item,) = cd.load_manifest(out)["items"]
    measured = mp.probe(out / item["target"])
    assert item["frame_count"] == measured.frame_count == expected_frames
    assert rule.fits(item["frame_count"]) and item["fps"] == float(rule.fps)
    assert item["has_audio"] is True and measured.has_audio
    assert not list((out / "data").glob("*.wav")) and not list((out / "data").glob("*.m4a"))
    assert (out / "data" / "one.txt").read_text(encoding="utf-8").startswith("trg, ")
    assert summary["clip_rule"] == rule_id and summary["with_audio"] == 1
    assert cd.validate_export(out).issues == ()
    assert _tree_hashes(sorted_root) == before


@needs_ffmpeg
def test_derivation_record_names_source_and_cut_times(sorted_root: Path, tmp_path: Path) -> None:
    source = _clip(sorted_root, "one.mp4")
    out = tmp_path / "out"

    summary = _export(out, caption_profile="ltx2", max_frames=49)

    records = json.loads((out / "cull-derivations.json").read_text(encoding="utf-8"))
    assert records == {"one": {
        "source": "one.mp4",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "start_s": 0.0, "end_s": round(49 / 24, 6), "source_fps": 30.0,
        "source_frame_count": 150, "fps": 24.0, "frame_count": 49,
        "has_audio": True, "method": "reencode",
    }}
    assert summary["methods"] == {"reencode": 1}
    assert [(w["code"], w["item_id"]) for w in summary["warnings"]] == [
        ("caption_may_cover_cut_frames", "one")]


@needs_ffmpeg
def test_conforming_clip_is_copied_not_reencoded(sorted_root: Path, tmp_path: Path) -> None:
    source = _clip(sorted_root, "ok.mp4", fps=24, frames=49)

    summary = _export(tmp_path / "out", caption_profile="ltx2")

    assert summary["methods"] == {"copy": 1}
    assert (tmp_path / "out" / "data" / "ok.mp4").read_bytes() == source.read_bytes()


@needs_ffmpeg
def test_too_short_clips_are_rejected_with_reasons_and_the_rest_exported(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _clip(sorted_root, "long.mp4", fps=24, frames=60)
    _clip(sorted_root, "short.mp4", fps=24, frames=6)
    out = tmp_path / "out"

    summary = _export(out, caption_profile="ltx2")

    assert [i["id"] for i in cd.load_manifest(out)["items"]] == ["long"]
    (rejected,) = summary["rejected"]
    assert rejected["id"] == "short" and "too short" in rejected["reason"]
    assert "8n+1" in rejected["reason"]
    assert not (out / "data" / "short.mp4").exists()


@needs_ffmpeg
def test_when_every_clip_is_rejected_the_export_fails_naming_ids(
    sorted_root: Path, tmp_path: Path,
) -> None:
    _clip(sorted_root, "short.mp4", fps=24, frames=60)
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError, match="at least 124") as excinfo:
        _export(out, caption_profile="minimax_h3", min_frames=124)

    assert excinfo.value.item_ids == ("short",)
    assert not (out / cd.MANIFEST_NAME).exists()


@needs_ffmpeg
def test_no_rule_measures_and_copies_without_conforming(sorted_root: Path, tmp_path: Path) -> None:
    source = _clip(sorted_root, "raw.mp4", fps=30, frames=50, audio=False)
    out = tmp_path / "out"

    summary = _export(out)

    (item,) = cd.load_manifest(out)["items"]
    assert (item["frame_count"], item["fps"], item["has_audio"]) == (50, 30.0, False)
    assert summary["clip_rule"] == "none" and summary["caption_profile"] == "plain"
    assert (out / "data" / "raw.mp4").read_bytes() == source.read_bytes()
    assert cd.validate_export(out).issues == ()


@needs_ffmpeg
def test_caption_rules_apply_to_video_too(sorted_root: Path, tmp_path: Path) -> None:
    _clip(sorted_root, "nocap.mp4", frames=30, caption=None)
    with pytest.raises(cd.DatasetContractError, match="no caption"):
        _export(tmp_path / "a", caption_profile="ltx2")

    prov.write_provenance(
        _clip(sorted_root, "nocap.mp4", frames=30, caption="scraped", source=None),
        prov.CaptionProvenance(source="source_prompt"))
    with pytest.raises(cd.DatasetContractError, match="scraped generation prompt"):
        _export(tmp_path / "b", caption_profile="ltx2")


@needs_ffmpeg
def test_images_are_skipped_and_image_profiles_refused(sorted_root: Path, tmp_path: Path) -> None:
    from PIL import Image
    _clip(sorted_root, "one.mp4", fps=24, frames=49)
    Image.new("RGB", (16, 16), "red").save(sorted_root / "Keep" / "yt" / "still.png")

    summary = _export(tmp_path / "out", caption_profile="ltx2")

    assert summary["sample_count"] == 1 and summary["skipped_other_media"] == 1
    with pytest.raises(cd.DatasetContractError, match="not for kind 'video'"):
        _export(tmp_path / "bad", caption_profile="sdxl")


@needs_ffmpeg
def test_unknown_clip_rule_is_refused(sorted_root: Path, tmp_path: Path) -> None:
    _clip(sorted_root, "one.mp4", fps=24, frames=49)

    with pytest.raises(cd.DatasetContractError, match="unknown clip rule"):
        _export(tmp_path / "out", clip_rule="nope")


def test_without_ffprobe_the_export_says_what_to_install(
    sorted_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (sorted_root / "Keep" / "yt").mkdir(parents=True)
    (sorted_root / "Keep" / "yt" / "one.mp4").write_bytes(b"\x00")
    monkeypatch.setattr(mp, "ffprobe_path", lambda: None)

    with pytest.raises(cd.DatasetContractError, match="ffmpeg and ffprobe"):
        _export(tmp_path / "out")
