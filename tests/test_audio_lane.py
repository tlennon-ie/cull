"""Tests for the audio lane: ``audio_library`` (ingest, user sidecars, quality
checks) and the ``music`` / ``speech`` ``cull-dataset`` exports.

Nothing here uses an audio model: lyrics, BPM, key and transcripts come only
from files the test supplies, exactly as for a user. Tests that need ffmpeg /
ffprobe are skipped without them.

Runnable:
    pytest tests/test_audio_lane.py -q
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import audio_library as al  # noqa: E402
import caption_layouts as cl  # noqa: E402
import caption_provenance as prov  # noqa: E402
import cull_dataset as cd  # noqa: E402
import media_probe as mp  # noqa: E402

SLUG = "aud"
HAVE_FFMPEG = bool(mp.ffmpeg_path() and mp.ffprobe_path())
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg + ffprobe not available")


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    snapshot = dict(os.environ)
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    for key in ("PIPELINE_QUEUE", "PIPELINE_SORTED", "PIPELINE_SLUG"):
        monkeypatch.delenv(key, raising=False)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def _wav(path: Path, *, seconds: float = 1.0, freq: float = 440.0, amp: int = 9000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rate = 16000
    frames = b"".join(
        struct.pack("<h", int(amp * math.sin(2 * math.pi * freq * n / rate)))
        for n in range(int(rate * seconds)))
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(frames)
    return path


def _song(folder: Path, name: str = "song.wav", **kwargs: Any) -> Path:
    audio = _wav(folder / name, **kwargs)
    audio.with_suffix(".txt").write_text("warm lo-fi with soft electric piano", encoding="utf-8")
    return audio


def _export(out: Path, **opts: Any) -> dict[str, Any]:
    import export_profiles
    return export_profiles.export_dataset(SLUG, "cull-dataset", out, **opts)


# ── user sidecars ────────────────────────────────────────────────────────────


def test_parse_lrc_strips_timestamps_and_headers_but_keeps_sections() -> None:
    lrc = "[ar:Someone]\n[ti:Song]\n[00:01.20][Verse 1]\n[00:02.00]la la la\n\n[01:10.5]oh oh\n"

    assert al.parse_lrc(lrc) == "[Verse 1]\nla la la\n\noh oh"


def test_record_holds_only_what_the_user_supplied(tmp_path: Path) -> None:
    audio = _song(tmp_path / "in")
    audio.with_suffix(".lrc").write_text("[00:01.00][Verse]\n[00:02.00]la", encoding="utf-8")
    audio.with_name("song.meta.json").write_text(json.dumps(
        {"bpm": 92, "keyscale": "C major", "timesignature": "4/4", "language": "en",
         "instrumental": False, "mood": "ignored"}), encoding="utf-8")

    record = al.record_from_user_files(audio, "music")

    assert (record.bpm, record.keyscale, record.timesignature, record.language) == (
        92.0, "C major", "4/4", "en")
    assert record.lyrics == "[Verse]\nla" and record.instrumental is False
    assert record.sources == {"bpm": "user", "keyscale": "user", "timesignature": "user",
                              "language": "user", "lyrics": "user"}
    assert record.sha256 == hashlib.sha256(audio.read_bytes()).hexdigest()


def test_nothing_is_invented_without_sidecars(tmp_path: Path) -> None:
    record = al.record_from_user_files(_wav(tmp_path / "bare.wav"), "music")

    assert (record.bpm, record.keyscale, record.timesignature, record.language,
            record.lyrics, record.instrumental, record.sources) == (
        None, None, None, None, None, False, {})


@pytest.mark.parametrize(
    "payload", ["{not json", "[]", '{"bpm": "fast"}', '{"bpm": -3}', '{"bpm": true}',
                '{"keyscale": 7}', '{"instrumental": "yes"}'])
def test_malformed_metadata_is_ignored_not_guessed(tmp_path: Path, payload: str) -> None:
    audio = _wav(tmp_path / "a.wav")
    audio.with_name("a.meta.json").write_text(payload, encoding="utf-8")

    assert al.user_metadata(audio) == {}


def test_speech_role_never_reads_lyrics(tmp_path: Path) -> None:
    audio = _wav(tmp_path / "utt.wav")
    audio.with_suffix(".lrc").write_text("[00:01.00]la", encoding="utf-8")

    assert al.record_from_user_files(audio, "speech").lyrics is None


@pytest.mark.parametrize(
    ("mean", "peak", "ratio", "expected"),
    [(-20.0, -3.0, 0.0, ()), (-70.0, -65.0, 1.0, ("silent",)),
     (-30.0, -6.0, 0.7, ("mostly_silent",)), (-10.0, 0.0, 0.0, ("peaks_at_full_scale",)),
     (float("-inf"), float("-inf"), 1.0, ("silent",)), (None, None, None, ())],
)
def test_quality_flags(mean: Any, peak: Any, ratio: Any, expected: tuple[str, ...]) -> None:
    assert al.quality_flags(mean, peak, ratio) == expected


# ── ingest ───────────────────────────────────────────────────────────────────


def test_ingest_copies_audio_text_and_record_and_leaves_sources_alone(tmp_path: Path) -> None:
    audio = _song(tmp_path / "in")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "in").iterdir()}

    report = al.ingest_folder(SLUG, tmp_path / "in", source="mine")

    library = al.library_dir(SLUG) / "mine"
    assert report["ingested"] == ["song.wav"] and report["duplicate_count"] == 0
    assert (library / "song.wav").read_bytes() == audio.read_bytes()
    assert (library / "song.txt").read_text(encoding="utf-8").strip() == \
        "warm lo-fi with soft electric piano"
    assert prov.read_provenance(library / "song.wav").source == "sidecar"
    (track,) = list(al.iter_tracks(SLUG))
    assert track.record.role == "music" and track.record.origin == "song.wav"
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "in").iterdir()}
    assert after == before


def test_identical_audio_is_ingested_once_even_under_another_name(tmp_path: Path) -> None:
    _song(tmp_path / "in")
    (tmp_path / "in" / "copy.wav").write_bytes((tmp_path / "in" / "song.wav").read_bytes())
    _wav(tmp_path / "in" / "other.wav", freq=220.0)

    first = al.ingest_folder(SLUG, tmp_path / "in")
    second = al.ingest_folder(SLUG, tmp_path / "in", source="again")

    assert first["ingested"] == ["copy.wav", "other.wav"] and first["duplicates"] == ["song.wav"]
    assert second["ingested"] == [] and second["duplicate_count"] == 3
    assert len(list(al.iter_tracks(SLUG))) == 2


def test_videos_and_other_files_are_never_ingested(tmp_path: Path) -> None:
    folder = tmp_path / "in"
    _song(folder)
    (folder / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (folder / "notes.md").write_text("x", encoding="utf-8")

    report = al.ingest_folder(SLUG, folder)

    assert report["ingested"] == ["song.wav"]


def test_symlinked_audio_is_not_followed(tmp_path: Path) -> None:
    folder = tmp_path / "in"
    secret = _wav(tmp_path / "elsewhere" / "private.wav", freq=330.0)
    _song(folder)
    try:
        os.symlink(secret, folder / "link.wav")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")

    report = al.ingest_folder(SLUG, folder)

    assert report["ingested"] == ["song.wav"]
    assert not (al.library_dir(SLUG) / "local" / "link.wav").exists()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"role": "podcast"}, "role must be"), ({"source": "../x"}, "source must match")])
def test_ingest_rejects_bad_requests(tmp_path: Path, kwargs: dict[str, Any], match: str) -> None:
    _song(tmp_path / "in")

    with pytest.raises(al.AudioLibraryError, match=match):
        al.ingest_folder(SLUG, tmp_path / "in", **kwargs)
    with pytest.raises(al.AudioLibraryError, match="does not exist"):
        al.ingest_folder(SLUG, tmp_path / "nope")


@needs_ffmpeg
def test_ingest_records_measured_quality_flags(tmp_path: Path) -> None:
    _wav(tmp_path / "in" / "quiet.wav", amp=0)
    _wav(tmp_path / "in" / "loud.wav", amp=32767, freq=330.0)
    _wav(tmp_path / "in" / "fine.wav", amp=6000, freq=220.0)

    al.ingest_folder(SLUG, tmp_path / "in")

    flags = {t.path.name: t.record.quality_flags for t in al.iter_tracks(SLUG)}
    assert flags == {"fine.wav": (), "loud.wav": ("peaks_at_full_scale",),
                     "quiet.wav": ("silent",)}


# ── export: music ────────────────────────────────────────────────────────────


@needs_ffmpeg
def test_music_export_renders_ace_step_from_the_structured_record(tmp_path: Path) -> None:
    audio = _song(tmp_path / "in", seconds=1.5)
    audio.with_suffix(".lrc").write_text("[00:00.10][Verse 1]\n[00:00.50]la la", encoding="utf-8")
    audio.with_name("song.meta.json").write_text(
        json.dumps({"bpm": 92, "keyscale": "C major", "language": "en"}), encoding="utf-8")
    al.ingest_folder(SLUG, tmp_path / "in")
    out = tmp_path / "out"

    summary = _export(out, kind="music", trigger_word="trg")

    manifest = cd.load_manifest(out)
    assert (manifest["kind"], manifest["caption_profile"]) == ("music", "ace_step_15")
    (item,) = manifest["items"]
    assert item["target"] == "data/song.wav"
    assert (item["duration_s"], item["sample_rate"], item["channels"]) == (1.5, 16000, 1)
    assert (item["bpm"], item["keyscale"], item["language"]) == (92.0, "C major", "en")
    assert item["caption_source"] == "sidecar"
    fields = cl.parse_ace_step((out / "data" / "song.txt").read_text(encoding="utf-8"))
    assert fields == {
        "CAPTION": "trg, warm lo-fi with soft electric piano",
        "LYRICS": "[Verse 1]\nla la", "BPM": "92", "KEYSCALE": "C major",
        "TIMESIGNATURE": None, "DURATION": "1.5", "LANGUAGE": "en"}
    assert summary["warnings"] == [] and summary["total_duration_s"] == 1.5
    assert (out / "data" / "song.wav").read_bytes() == audio.read_bytes()
    assert cd.validate_export(out).issues == ()


@needs_ffmpeg
def test_same_library_renders_yue2_without_ace_only_metadata(tmp_path: Path) -> None:
    audio = _song(tmp_path / "in")
    audio.with_suffix(".lrc").write_text("[Verse 1]\nla la", encoding="utf-8")
    audio.with_name("song.meta.json").write_text(json.dumps({"bpm": 92}), encoding="utf-8")
    al.ingest_folder(SLUG, tmp_path / "in")

    _export(tmp_path / "out", kind="music", caption_profile="yue2", trigger_word="trg")

    text = (tmp_path / "out" / "data" / "song.txt").read_text(encoding="utf-8")
    assert text == ("[Tags]\ntrg, warm lo-fi with soft electric piano\n"
                    "[Lyrics]\n[Verse 1]\nla la\n")


@needs_ffmpeg
def test_missing_bpm_and_lyrics_are_warned_never_filled_in(tmp_path: Path) -> None:
    _song(tmp_path / "in")
    al.ingest_folder(SLUG, tmp_path / "in")

    summary = _export(tmp_path / "out", kind="music")

    text = (tmp_path / "out" / "data" / "song.txt").read_text(encoding="utf-8")
    assert "<BPM>" not in text and "<LYRICS>" not in text and "<KEYSCALE>" not in text
    assert {w["code"] for w in summary["warnings"]} == {"missing_bpm", "missing_lyrics"}
    item = cd.load_manifest(tmp_path / "out")["items"][0]
    assert "bpm" not in item and "keyscale" not in item and "language" not in item


@needs_ffmpeg
def test_instrumental_flag_from_the_user_writes_the_instrumental_marker(tmp_path: Path) -> None:
    audio = _song(tmp_path / "in")
    audio.with_name("song.meta.json").write_text(
        json.dumps({"instrumental": True, "bpm": 100}), encoding="utf-8")
    al.ingest_folder(SLUG, tmp_path / "in")

    summary = _export(tmp_path / "out", kind="music")

    assert "<LYRICS>[Instrumental]</LYRICS>" in (
        tmp_path / "out" / "data" / "song.txt").read_text(encoding="utf-8")
    assert summary["warnings"] == []


@needs_ffmpeg
def test_non_wav_flac_audio_is_converted_to_flac_in_the_export_only(tmp_path: Path) -> None:
    source = _wav(tmp_path / "tmp.wav")
    mp3 = tmp_path / "in" / "song.mp3"
    mp3.parent.mkdir()
    subprocess.run([mp.ffmpeg_path(), "-v", "error", "-y", "-i", str(source), str(mp3)],
                   check=True, capture_output=True)
    mp3.with_suffix(".txt").write_text("a steady tone", encoding="utf-8")
    al.ingest_folder(SLUG, tmp_path / "in")
    library_file = al.library_dir(SLUG) / "local" / "song.mp3"
    before = hashlib.sha256(library_file.read_bytes()).hexdigest()

    _export(tmp_path / "out", kind="music")

    item = cd.load_manifest(tmp_path / "out")["items"][0]
    assert item["target"] == "data/song.flac"
    assert mp.probe(tmp_path / "out" / "data" / "song.flac").audio_codec == "flac"
    assert hashlib.sha256(library_file.read_bytes()).hexdigest() == before
    assert cd.validate_export(tmp_path / "out").issues == ()


def test_track_without_a_description_fails_naming_the_item(tmp_path: Path) -> None:
    _song(tmp_path / "in")
    _wav(tmp_path / "in" / "nodesc.wav", freq=220.0)
    al.ingest_folder(SLUG, tmp_path / "in")
    out = tmp_path / "out"

    with pytest.raises(cd.DatasetContractError, match="no description") as excinfo:
        _export(out, kind="music")

    assert excinfo.value.item_ids == ("nodesc",)
    assert not (out / cd.MANIFEST_NAME).exists()


def test_empty_library_and_wrong_profile_are_refused(tmp_path: Path) -> None:
    with pytest.raises(cd.DatasetContractError, match="no music tracks"):
        _export(tmp_path / "a", kind="music")
    _song(tmp_path / "in")
    al.ingest_folder(SLUG, tmp_path / "in")
    with pytest.raises(cd.DatasetContractError, match="not for kind 'music'"):
        _export(tmp_path / "b", kind="music", caption_profile="flux1")


@needs_ffmpeg
def test_quality_flags_surface_as_export_warnings(tmp_path: Path) -> None:
    audio = _song(tmp_path / "in", amp=32767)
    audio.with_name("song.meta.json").write_text(
        json.dumps({"bpm": 90, "instrumental": True}), encoding="utf-8")
    al.ingest_folder(SLUG, tmp_path / "in")

    summary = _export(tmp_path / "out", kind="music")

    assert [(w["code"], w["item_id"]) for w in summary["warnings"]] == [
        ("audio_peaks_at_full_scale", "song")]


# ── export: speech ───────────────────────────────────────────────────────────


def _utterance(folder: Path, name: str, text: str | None) -> Path:
    audio = _wav(folder / name, freq=200.0 + len(name))
    if text is not None:
        audio.with_suffix(".txt").write_text(text, encoding="utf-8")
    return audio


@needs_ffmpeg
def test_speech_export_writes_the_exact_transcript_on_one_line(tmp_path: Path) -> None:
    audio = _utterance(tmp_path / "in", "utt.wav", "Hello there,\n  how are you?\n")
    audio.with_name("utt.meta.json").write_text(json.dumps({"language": "en", "bpm": 5}),
                                                encoding="utf-8")
    al.ingest_folder(SLUG, tmp_path / "in", role="speech")
    out = tmp_path / "out"

    _export(out, kind="speech")

    manifest = cd.load_manifest(out)
    assert (manifest["kind"], manifest["caption_profile"], manifest["trigger_word"]) == (
        "speech", "transcript", "")
    (item,) = manifest["items"]
    assert (out / "data" / "utt.txt").read_text(encoding="utf-8") == "Hello there, how are you?"
    assert item["language"] == "en" and "bpm" not in item
    assert cd.validate_export(out).issues == ()


def test_speech_never_takes_a_trigger_word(tmp_path: Path) -> None:
    _utterance(tmp_path / "in", "utt.wav", "Hello.")
    al.ingest_folder(SLUG, tmp_path / "in", role="speech")

    with pytest.raises(cd.DatasetContractError, match="never carry a trigger word"):
        _export(tmp_path / "out", kind="speech", trigger_word="trg")


def test_clip_without_a_transcript_fails_and_roles_do_not_mix(tmp_path: Path) -> None:
    _utterance(tmp_path / "in", "said.wav", "Hello.")
    _utterance(tmp_path / "in", "mute.wav", None)
    al.ingest_folder(SLUG, tmp_path / "in", role="speech")

    with pytest.raises(cd.DatasetContractError, match="no transcript") as excinfo:
        _export(tmp_path / "a", kind="speech")
    assert excinfo.value.item_ids == ("mute",)
    with pytest.raises(cd.DatasetContractError, match="no music tracks"):
        _export(tmp_path / "b", kind="music")


def test_unreviewed_asr_transcript_is_refused_until_reviewed(tmp_path: Path) -> None:
    _utterance(tmp_path / "in", "utt.wav", "Hello.")
    al.ingest_folder(SLUG, tmp_path / "in", role="speech")
    clip = al.library_dir(SLUG) / "local" / "utt.wav"
    prov.write_provenance(clip, prov.CaptionProvenance(source="asr", model="some-asr"))

    with pytest.raises(cd.DatasetContractError, match="unreviewed ASR") as excinfo:
        _export(tmp_path / "a", kind="speech")
    assert excinfo.value.item_ids == ("utt",)

    prov.mark_reviewed(clip, edited=False)
    _export(tmp_path / "b", kind="speech")
    item = cd.load_manifest(tmp_path / "b")["items"][0]
    assert (item["caption_source"], item["reviewed"]) == ("asr", True)


def test_unknown_origin_text_is_refused_unless_allowed(tmp_path: Path) -> None:
    _utterance(tmp_path / "in", "utt.wav", "Hello.")
    al.ingest_folder(SLUG, tmp_path / "in", role="speech")
    prov.provenance_path(al.library_dir(SLUG) / "local" / "utt.wav").unlink()

    with pytest.raises(cd.DatasetContractError, match="unknown origin"):
        _export(tmp_path / "a", kind="speech")
    _export(tmp_path / "b", kind="speech", allow_source_prompts=True)


# ── surfaces ─────────────────────────────────────────────────────────────────


def test_cli_audio_ingest_and_export(tmp_path: Path, monkeypatch, capsys) -> None:
    import categories
    monkeypatch.setattr(categories, "ACTIVE_PATH", tmp_path / "cull_categories.json")
    monkeypatch.setattr(categories, "_cache", None, raising=False)
    monkeypatch.setattr(categories, "_cache_mtime", 0.0, raising=False)
    import job_config
    importlib.reload(job_config)
    import cull_cli
    importlib.reload(cull_cli)
    job_config.create_job(SLUG)
    _utterance(tmp_path / "in", "utt.wav", "Hello.")

    rc = cull_cli.main(["audio", "ingest", "--job", SLUG, "--input", str(tmp_path / "in"),
                        "--role", "speech", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert rc == 0 and payload["ok"] is True and payload["ingested"] == ["utt.wav"]
    rc = cull_cli.main(["audio", "ingest", "--job", SLUG, "--input", str(tmp_path / "nope"),
                        "--json"])
    assert rc == 5 and "does not exist" in json.loads(capsys.readouterr().out)["error"]
