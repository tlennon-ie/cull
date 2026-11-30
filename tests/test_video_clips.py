"""Tests for the video lane's building blocks:

  * ``clip_rules``  — frame grids / planning maths (pure).
  * ``media_probe`` — measured fps / frame count / audio (real ffprobe).
  * ``clip_derive`` — trim, fps conversion, frame snap with audio kept in sync
                      and muxed; scene split; provenance records (real ffmpeg).

Tests that need ffmpeg + ffprobe generate tiny synthetic clips and are skipped
when the tools are absent. They prove the media maths, not trainer support.

Runnable:
    pytest tests/test_video_clips.py -q
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import clip_derive as cdv  # noqa: E402
import clip_rules as cr  # noqa: E402
import media_probe as mp  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cull_dataset"
HAVE_FFMPEG = bool(mp.ffmpeg_path() and mp.ffprobe_path())
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg + ffprobe not available")


def _make_clip(
    path: Path, *, fps: int = 30, frames: int = 150, audio: bool = True, size: str = "64x64",
    source: str = "testsrc",
) -> Path:
    """A synthetic clip: ``frames`` frames at ``fps`` (+ a tone when ``audio``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joiner = ":" if "=" in source else "="
    command = [mp.ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i",
               f"{source}{joiner}size={size}:rate={fps}"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={frames / fps:.6f}"]
    command += ["-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "ultrafast"]
    command += ["-c:a", "aac", "-shortest"] if audio else ["-an"]
    command.append(str(path))
    subprocess.run(command, check=True, capture_output=True)
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── clip_rules (pure) ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("rule_id", "valid", "invalid"),
    [
        ("minimax_h3", [5, 22, 39, 124, 345], [4, 6, 23, 40, 125]),
        ("ltx2", [9, 17, 49, 121], [1, 8, 10, 48, 50]),
        ("wan21", [5, 9, 81], [1, 4, 6, 80]),
        ("hunyuan_video", [5, 9, 129], [1, 6, 128]),
    ],
)
def test_frame_grids(rule_id: str, valid: list[int], invalid: list[int]) -> None:
    rule = cr.get_rule(rule_id)

    assert all(rule.fits(n) for n in valid)
    assert not any(rule.fits(n) for n in invalid)


@pytest.mark.parametrize(
    ("rule_id", "fps"),
    [("minimax_h3", 24), ("ltx2", 24), ("wan21", 16), ("wan22", 24),
     ("hunyuan_video", 24), ("framepack", 30)],
)
def test_rule_frame_rates_match_the_brief(rule_id: str, fps: int) -> None:
    assert cr.get_rule(rule_id).fps == Fraction(fps)


@pytest.mark.parametrize(
    ("rule_id", "available", "expected"),
    [("minimax_h3", 310, 294), ("minimax_h3", 39, 39), ("minimax_h3", 38, 22),
     ("ltx2", 100, 97), ("ltx2", 49, 49), ("wan21", 82, 81), ("framepack", 5, 5)],
)
def test_plan_snaps_down_to_the_grid_and_never_pads(
    rule_id: str, available: int, expected: int,
) -> None:
    plan = cr.plan_clip(available, cr.get_rule(rule_id))

    assert isinstance(plan, cr.ClipPlan)
    assert plan.frame_count == expected <= available
    assert plan.dropped_frames == available - expected
    assert cr.get_rule(rule_id).fits(plan.frame_count)


def test_plan_respects_max_and_min_frames() -> None:
    rule = cr.get_rule("minimax_h3")

    capped = cr.plan_clip(1000, rule, max_frames=345)
    off_grid_cap = cr.plan_clip(1000, rule, max_frames=50)
    too_short = cr.plan_clip(100, rule, min_frames=124)

    assert capped.frame_count == 345
    assert off_grid_cap.frame_count == 39
    assert isinstance(too_short, cr.ClipRejection)
    assert "at least 124" in too_short.reason and "17n+5" in too_short.reason


@pytest.mark.parametrize(("rule_id", "available"), [("minimax_h3", 4), ("ltx2", 8), ("wan21", 0)])
def test_too_short_clips_are_rejected_with_a_reason(rule_id: str, available: int) -> None:
    result = cr.plan_clip(available, cr.get_rule(rule_id))

    assert isinstance(result, cr.ClipRejection) and result.reason


def test_frames_at_fps_keeps_duration_not_frame_count() -> None:
    assert cr.frames_at_fps(150, Fraction(30), Fraction(24)) == 120
    assert cr.frames_at_fps(150, Fraction(30), Fraction(30)) == 150
    assert cr.frames_at_fps(100, Fraction(30000, 1001), Fraction(24)) == 80
    assert cr.frames_at_fps(48, Fraction(24), Fraction(16)) == 32


def test_size_warning_only_for_rules_with_a_multiple() -> None:
    assert "multiple of 32" in cr.size_warning(1280, 720, cr.get_rule("minimax_h3"))
    assert cr.size_warning(1280, 704, cr.get_rule("minimax_h3")) is None
    assert cr.size_warning(1280, 720, cr.get_rule("ltx2")) is None
    assert cr.size_warning(None, None, cr.get_rule("minimax_h3")) is None


def test_every_video_caption_profile_maps_to_a_rule() -> None:
    import caption_profiles
    video = {p.id for p in caption_profiles.profiles_for_kind("video")} - {"plain"}

    assert video == set(cr.PROFILE_RULES)
    assert all(rule in cr.RULES for rule in cr.PROFILE_RULES.values())


def test_unknown_rule_lists_choices() -> None:
    with pytest.raises(cr.UnknownClipRule, match="ltx2"):
        cr.get_rule("nope")


# ── media_probe ──────────────────────────────────────────────────────────────


def test_parse_ffprobe_prefers_counted_frames_and_handles_missing_fields(tmp_path: Path) -> None:
    payload = {
        "streams": [
            {"codec_type": "video", "codec_name": "h264", "width": 64, "height": 48,
             "avg_frame_rate": "30000/1001", "nb_frames": "99", "nb_read_frames": "100"},
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2},
        ],
        "format": {"duration": "3.336667"},
    }

    info = mp.parse_ffprobe(tmp_path / "a.mp4", payload)

    assert (info.width, info.height, info.frame_count) == (64, 48, 100)
    assert info.fps == Fraction(30000, 1001)
    assert (info.has_audio, info.sample_rate, info.channels) == (True, 48000, 2)
    assert info.manifest_fields()["fps"] == 29.97003


def test_parse_ffprobe_never_invents_values(tmp_path: Path) -> None:
    payload = {"streams": [{"codec_type": "video", "avg_frame_rate": "0/0",
                            "r_frame_rate": "0/0", "nb_frames": "N/A"}], "format": {}}

    info = mp.parse_ffprobe(tmp_path / "a.mp4", payload)

    assert (info.fps, info.frame_count, info.duration_s, info.width) == (None, None, None, None)
    assert info.manifest_fields() == {"has_audio": False}


def test_parse_ffprobe_ignores_cover_art_as_video(tmp_path: Path) -> None:
    payload = {"streams": [
        {"codec_type": "video", "disposition": {"attached_pic": 1}, "width": 500, "height": 500},
        {"codec_type": "audio", "sample_rate": "44100", "channels": 2}],
        "format": {"duration": "10.0"}}

    info = mp.parse_ffprobe(tmp_path / "a.flac", payload)

    assert info.has_video is False and info.has_audio is True
    assert info.manifest_fields() == {"duration_s": 10.0, "sample_rate": 44100, "channels": 2}


def test_probe_without_ffprobe_returns_none(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(mp, "ffprobe_path", lambda: None)

    assert mp.probe(tmp_path / "a.mp4") is None


@needs_ffmpeg
def test_probe_measures_the_contract_fixture() -> None:
    item = json.loads((FIXTURES / "video" / "cull-dataset.json").read_text(
        encoding="utf-8"))["items"][0]

    info = mp.probe(FIXTURES / "video" / item["target"])

    assert info.manifest_fields() == {
        key: item[key] for key in ("width", "height", "fps", "frame_count", "duration_s",
                                   "has_audio")} | {
        "sample_rate": info.sample_rate, "channels": info.channels}
    assert info.frame_count == 73 and info.has_audio is True


@needs_ffmpeg
def test_probe_of_a_non_media_file_is_none(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video at all")

    assert mp.probe(junk) is None


# ── clip_derive ──────────────────────────────────────────────────────────────


def test_build_command_is_explicit_about_frames_rate_and_audio(tmp_path: Path) -> None:
    spec = cdv.ClipSpec(source=tmp_path / "in.mov", frame_count=39, fps=Fraction(24), start_s=1.5)

    with_audio = cdv.build_command("ffmpeg", spec, tmp_path / "o.mp4", with_audio=True)
    silent = cdv.build_command("ffmpeg", spec, tmp_path / "o.mp4", with_audio=False)

    joined = " ".join(with_audio)
    assert "-ss 1.500000" in joined and "-vf fps=24" in joined and "-frames:v 39" in joined
    assert "-af atrim=duration=1.625000" in joined and "-map 0:a:0" in joined
    assert "-an" in silent and "0:a:0" not in " ".join(silent) and "atrim" not in " ".join(silent)
    assert "atempo" not in joined and "setpts" not in joined and "tpad" not in joined


@needs_ffmpeg
@pytest.mark.parametrize(
    ("rule_id", "max_frames", "expected_frames"),
    [("minimax_h3", None, 107), ("minimax_h3", 39, 39), ("ltx2", None, 113),
     ("ltx2", 49, 49), ("wan21", None, 77), ("hunyuan_video", 61, 61)],
)
def test_derived_clip_lands_on_the_grid_with_audio_intact(
    tmp_path: Path, rule_id: str, max_frames: int | None, expected_frames: int,
) -> None:
    source = _make_clip(tmp_path / "src" / "in.mp4", fps=30, frames=150)
    before = _sha(source)
    rule = cr.get_rule(rule_id)
    available = cr.frames_at_fps(150, Fraction(30), rule.fps)
    plan = cr.plan_clip(available, rule, max_frames=max_frames)
    spec = cdv.ClipSpec(source=source, frame_count=plan.frame_count, fps=plan.fps)

    clip = cdv.derive_clip(spec, tmp_path / "out" / "clip.mp4")

    assert clip.info.frame_count == expected_frames == plan.frame_count
    assert clip.info.fps == rule.fps and rule.fits(clip.info.frame_count)
    assert clip.info.has_audio is True
    assert abs(clip.info.duration_s - expected_frames / float(rule.fps)) < 0.1
    assert _sha(source) == before
    assert clip.record == {
        "source": "in.mp4", "source_sha256": before, "start_s": 0.0,
        "end_s": round(expected_frames / float(rule.fps), 6), "source_fps": 30.0,
        "source_frame_count": 150, "fps": float(rule.fps), "frame_count": expected_frames,
        "has_audio": True, "method": "reencode",
    }


@needs_ffmpeg
def test_trim_from_an_offset_records_cut_times(tmp_path: Path) -> None:
    source = _make_clip(tmp_path / "in.mp4", fps=24, frames=120)
    spec = cdv.ClipSpec(source=source, frame_count=49, fps=Fraction(24), start_s=1.0)

    clip = cdv.derive_clip(spec, tmp_path / "clip.mp4")

    assert clip.info.frame_count == 49 and clip.info.has_audio
    assert (clip.record["start_s"], clip.record["end_s"]) == (1.0, round(1 + 49 / 24, 6))


@needs_ffmpeg
def test_already_conforming_clip_is_copied_byte_for_byte(tmp_path: Path) -> None:
    source = _make_clip(tmp_path / "in.mp4", fps=24, frames=49)
    spec = cdv.ClipSpec(source=source, frame_count=49, fps=Fraction(24))

    clip = cdv.derive_clip(spec, tmp_path / "clip.mp4")

    assert clip.record["method"] == "copy"
    assert _sha(clip.path) == _sha(source)


@needs_ffmpeg
def test_silent_source_stays_silent(tmp_path: Path) -> None:
    source = _make_clip(tmp_path / "in.mp4", fps=30, frames=60, audio=False)

    clip = cdv.derive_clip(
        cdv.ClipSpec(source=source, frame_count=41, fps=Fraction(24)), tmp_path / "c.mp4")

    assert clip.info.has_audio is False and clip.record["has_audio"] is False


@needs_ffmpeg
def test_asking_for_more_frames_than_exist_fails_and_leaves_no_file(tmp_path: Path) -> None:
    source = _make_clip(tmp_path / "in.mp4", fps=24, frames=30)
    dest = tmp_path / "clip.mp4"

    with pytest.raises(cdv.ClipDeriveError, match="frame"):
        cdv.derive_clip(cdv.ClipSpec(source=source, frame_count=49, fps=Fraction(24)), dest)

    assert not dest.exists()


@needs_ffmpeg
def test_unmeasurable_source_fails_cleanly(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"nope")

    with pytest.raises(cdv.ClipDeriveError, match="could not be measured"):
        cdv.derive_clip(cdv.ClipSpec(source=junk, frame_count=9, fps=Fraction(24)),
                        tmp_path / "c.mp4")


def test_write_record_is_utf8_json_beside_the_clip(tmp_path: Path) -> None:
    path = cdv.write_record(tmp_path / "a_s01.mp4", {"source": "ä.mp4", "start_s": 0.0})

    assert path.name == "a_s01.clip.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"source": "ä.mp4", "start_s": 0.0}
    assert b"\r\n" not in path.read_bytes()


# ── Scene split ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("cuts", "duration", "expected"),
    [
        ([], 10.0, [(0.0, 10.0)]),
        ([4.0], 10.0, [(0.0, 4.0), (4.0, 10.0)]),
        ([0.2, 4.0, 9.7], 10.0, [(0.2, 4.0), (4.0, 9.7)]),
        ([12.0, -1.0], 10.0, [(0.0, 10.0)]),
        ([5.0], 0.5, []),
    ],
)
def test_scene_segments(cuts: list[float], duration: float,
                        expected: list[tuple[float, float]]) -> None:
    assert cdv.scene_segments(cuts, duration, min_seconds=1.0) == expected


@needs_ffmpeg
def test_split_scenes_cuts_at_a_hard_scene_change_and_records_each_clip(tmp_path: Path) -> None:
    red = _make_clip(tmp_path / "red.mp4", fps=24, frames=48, source="color=c=red")
    blue = _make_clip(tmp_path / "blue.mp4", fps=24, frames=72, source="color=c=blue")
    listing = tmp_path / "list.txt"
    listing.write_text(f"file '{red.as_posix()}'\nfile '{blue.as_posix()}'\n", encoding="utf-8")
    source = tmp_path / "two_scenes.mp4"
    subprocess.run([mp.ffmpeg_path(), "-v", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(source)], check=True, capture_output=True)
    before = _sha(source)

    clips = cdv.split_scenes(source, tmp_path / "scenes")

    assert [c.path.name for c in clips] == ["two_scenes_s01.mp4", "two_scenes_s02.mp4"]
    assert abs(clips[0].info.frame_count - 48) <= 2 and abs(clips[1].info.frame_count - 72) <= 2
    assert all(c.info.has_audio for c in clips)
    records = [json.loads((tmp_path / "scenes" / f"two_scenes_s0{n}.clip.json").read_text(
        encoding="utf-8")) for n in (1, 2)]
    assert records[0]["start_s"] == 0.0
    assert abs(records[1]["start_s"] - 2.0) < 0.1
    assert all(r["source"] == "two_scenes.mp4" and r["source_sha256"] == before for r in records)
    assert _sha(source) == before


@needs_ffmpeg
def test_split_scenes_refuses_to_overwrite(tmp_path: Path) -> None:
    source = _make_clip(tmp_path / "in.mp4", fps=24, frames=48)
    out = tmp_path / "scenes"
    out.mkdir()
    (out / "in_s01.mp4").write_bytes(b"existing")

    with pytest.raises(cdv.ClipDeriveError, match="overwrite"):
        cdv.split_scenes(source, out)

    assert (out / "in_s01.mp4").read_bytes() == b"existing"
