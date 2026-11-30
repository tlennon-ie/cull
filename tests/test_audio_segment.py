"""Tests for ``audio_segment`` — the model-free silence splitter.

Planning is pure; cutting needs ffmpeg + ffprobe and is skipped without them.

Runnable:
    pytest tests/test_audio_segment.py -q
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import wave
from pathlib import Path

import pytest

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import audio_segment as seg  # noqa: E402
import media_probe as mp  # noqa: E402

HAVE_FFMPEG = bool(mp.ffmpeg_path() and mp.ffprobe_path())
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg + ffprobe not available")
S = seg.SplitSettings(min_seconds=2.0, max_seconds=10.0, pad_s=0.0)


def _spans(segments: list[seg.Segment]) -> list[tuple[float, float, bool]]:
    return [(s.start_s, s.end_s, s.hard_cut) for s in segments]


def _recording(path: Path, parts: list[tuple[str, float]]) -> Path:
    """A mono 16 kHz wav made of ``("tone"|"silence", seconds)`` parts."""
    rate, frames = 16000, b""
    for kind, seconds in parts:
        amp = 9000 if kind == "tone" else 0
        frames += b"".join(
            struct.pack("<h", int(amp * math.sin(2 * math.pi * 330 * n / rate)))
            for n in range(int(rate * seconds)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(frames)
    return path


# ── planning ─────────────────────────────────────────────────────────────────


def test_no_silence_gives_one_segment() -> None:
    assert _spans(seg.plan_segments(8.0, [], S)) == [(0.0, 8.0, False)]


def test_segments_are_the_stretches_between_silences() -> None:
    silences = [(3.0, 4.0), (9.0, 10.0)]

    assert _spans(seg.plan_segments(15.0, silences, S)) == [
        (0.0, 3.0, False), (4.0, 9.0, False), (10.0, 15.0, False)]


def test_leading_and_trailing_silence_is_dropped() -> None:
    assert _spans(seg.plan_segments(10.0, [(0.0, 2.0), (8.0, 10.0)], S)) == [(2.0, 8.0, False)]


def test_short_stretch_merges_with_its_neighbour() -> None:
    silences = [(3.0, 3.5), (4.0, 4.5)]  # leaves a 0.5 s blip between two sounds

    assert _spans(seg.plan_segments(9.0, silences, S)) == [(0.0, 4.0, False), (4.5, 9.0, False)]


def test_isolated_short_stretch_is_dropped_when_it_cannot_merge() -> None:
    settings = seg.SplitSettings(min_seconds=2.0, max_seconds=5.0, pad_s=0.0)
    silences = [(5.0, 6.0), (6.5, 7.5)]  # 0.5 s blip between two 5 s sounds

    assert _spans(seg.plan_segments(12.5, silences, settings)) == [
        (0.0, 5.0, False), (7.5, 12.5, False)]


def test_overlong_stretch_is_hard_cut_and_flagged() -> None:
    assert _spans(seg.plan_segments(25.0, [], S)) == [
        (0.0, 10.0, True), (10.0, 20.0, True), (20.0, 25.0, True)]


def test_padding_keeps_a_little_silence_and_stays_inside_the_file() -> None:
    settings = seg.SplitSettings(min_seconds=1.0, max_seconds=10.0, pad_s=0.2)

    assert _spans(seg.plan_segments(10.0, [(4.0, 6.0)], settings)) == [
        (0.0, 4.2, False), (5.8, 10.0, False)]


def test_empty_or_all_silent_recording_has_no_segments() -> None:
    assert seg.plan_segments(0.0, [], S) == []
    assert seg.plan_segments(10.0, [(0.0, 10.0)], S) == []


@pytest.mark.parametrize(
    "kwargs",
    [{"noise_db": 5}, {"min_silence_s": 0}, {"min_seconds": 0},
     {"min_seconds": 9, "max_seconds": 3}, {"pad_s": -1}])
def test_invalid_settings_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        seg.SplitSettings(**kwargs)


# ── cutting ──────────────────────────────────────────────────────────────────


@needs_ffmpeg
def test_split_file_cuts_at_silences_and_records_each_segment(tmp_path: Path) -> None:
    source = _recording(tmp_path / "in" / "talk.wav", [
        ("tone", 3.0), ("silence", 1.0), ("tone", 4.0), ("silence", 1.0), ("tone", 2.5)])
    before = hashlib.sha256(source.read_bytes()).hexdigest()

    records = seg.split_file(source, tmp_path / "out", seg.SplitSettings(pad_s=0.05))

    assert [r["clip"] for r in records] == ["talk_001.flac", "talk_002.flac", "talk_003.flac"]
    assert [round(r["duration_s"], 1) for r in records] == pytest.approx([3.05, 4.1, 2.55], abs=0.15)
    assert abs(records[1]["start_s"] - 4.0) < 0.15 and abs(records[1]["end_s"] - 8.0) < 0.15
    assert all(r["source"] == "talk.wav" and r["source_sha256"] == before for r in records)
    assert all(r["hard_cut"] is False and r["method"] == "silence_split" for r in records)
    assert records[0]["settings"]["noise_db"] == -40.0
    for record in records:
        clip = tmp_path / "out" / record["clip"]
        info = mp.probe(clip)
        assert info.audio_codec == "flac" and abs(info.duration_s - record["duration_s"]) < 0.05
        on_disk = json.loads(clip.with_name(clip.stem + ".clip.json").read_text(encoding="utf-8"))
        assert on_disk == record
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


@needs_ffmpeg
def test_settings_change_where_it_splits(tmp_path: Path) -> None:
    source = _recording(tmp_path / "talk.wav", [
        ("tone", 3.0), ("silence", 0.3), ("tone", 3.0)])

    strict = seg.split_file(source, tmp_path / "a", seg.SplitSettings(min_silence_s=0.5))
    loose = seg.split_file(source, tmp_path / "b", seg.SplitSettings(min_silence_s=0.2, pad_s=0.0))

    assert len(strict) == 1 and len(loose) == 2


@needs_ffmpeg
def test_long_unbroken_audio_is_hard_cut_and_flagged(tmp_path: Path) -> None:
    source = _recording(tmp_path / "drone.wav", [("tone", 7.0)])

    records = seg.split_file(
        source, tmp_path / "out", seg.SplitSettings(min_seconds=1.0, max_seconds=3.0))

    assert [r["hard_cut"] for r in records] == [True, True, True]
    assert [r["duration_s"] for r in records] == [3.0, 3.0, 1.0]


@needs_ffmpeg
def test_split_never_overwrites_and_rejects_non_audio(tmp_path: Path) -> None:
    source = _recording(tmp_path / "talk.wav", [("tone", 3.0)])
    out = tmp_path / "out"
    out.mkdir()
    (out / "talk_001.flac").write_bytes(b"existing")

    with pytest.raises(seg.SegmentError, match="overwrite"):
        seg.split_file(source, out)
    assert (out / "talk_001.flac").read_bytes() == b"existing"

    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not audio")
    with pytest.raises(seg.SegmentError, match="could not be measured"):
        seg.split_file(junk, tmp_path / "x")


# ── CLI ──────────────────────────────────────────────────────────────────────


@needs_ffmpeg
def test_cli_audio_split(tmp_path: Path, monkeypatch, capsys) -> None:
    import importlib
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    import cull_cli
    importlib.reload(cull_cli)
    _recording(tmp_path / "in" / "talk.wav", [("tone", 3.0), ("silence", 1.0), ("tone", 3.0)])

    rc = cull_cli.main(["audio", "split", "--input", str(tmp_path / "in"),
                        "--out", str(tmp_path / "out"), "--pad", "0", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert rc == 0 and payload["segment_count"] == 2 and payload["hard_cut_count"] == 0
    rc = cull_cli.main(["audio", "split", "--input", str(tmp_path / "in"),
                        "--out", str(tmp_path / "base" / "audio" / "x"), "--json"])
    assert rc == 5 and "outside" in json.loads(capsys.readouterr().out)["error"]
    rc = cull_cli.main(["audio", "split", "--input", str(tmp_path / "in"),
                        "--out", str(tmp_path / "o2"), "--min-seconds", "9",
                        "--max-seconds", "3", "--json"])
    assert rc == 5 and "invalid split settings" in json.loads(capsys.readouterr().out)["error"]
