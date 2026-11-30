"""Tests for the audio-model layer: the separate-environment runtime, reviewable
proposals, and the speaker-outlier check.

No real model runs here (those need a GPU and local weights, and are exercised
manually). The runtime is tested against a fake tool script run by the test
interpreter; enrichment is tested with the tool call replaced.

Runnable:
    pytest tests/test_audio_models.py -q
"""
from __future__ import annotations

import json
import os
import struct
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import audio_enrich as en  # noqa: E402
import audio_library as al  # noqa: E402
import audio_runtime as ar  # noqa: E402
import audio_speaker as sp  # noqa: E402
import caption_provenance as prov  # noqa: E402
import cull_dataset as cd  # noqa: E402
import media_probe as mp  # noqa: E402

SLUG = "amod"
HAVE_FFMPEG = bool(mp.ffmpeg_path() and mp.ffprobe_path())
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg + ffprobe not available")


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snapshot = dict(os.environ)
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "base"))
    for key in (ar.ENV_PYTHON, *ar.MODEL_ENV.values(), "PIPELINE_QUEUE", "PIPELINE_SORTED",
                "PIPELINE_SLUG"):
        monkeypatch.delenv(key, raising=False)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def _wav(path: Path, seconds: float = 0.5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(struct.pack("<h", 3000) * int(16000 * seconds))
    return path


def _track(tmp_path: Path, name: str = "song.wav", role: str = "music",
           text: str | None = None) -> Path:
    source = _wav(tmp_path / "in" / role / name)
    if text is not None:
        source.with_suffix(".txt").write_text(text, encoding="utf-8")
    al.ingest_folder(SLUG, source.parent, role=role)
    return al.library_dir(SLUG) / "local" / name


# ── runtime ──────────────────────────────────────────────────────────────────

FAKE_CLI = '''
import json, os, sys
tool = sys.argv[1]
payload = json.loads(sys.stdin.read() or "{}")
print("library noise on stdout")
print("progress", file=sys.stderr)
if payload.get("crash"):
    raise SystemExit(3)
if payload.get("fail"):
    print("CULL_AUDIO_RESULT " + json.dumps({"ok": False, "error": "GPU is busy: 1.0 GB free"}))
else:
    print("CULL_AUDIO_RESULT " + json.dumps({"ok": True, "tool": tool, "echo": payload,
        "offline": [os.environ.get("HF_HUB_OFFLINE"), os.environ.get("TRANSFORMERS_OFFLINE")],
        "pythonpath": os.environ.get("PYTHONPATH")}))
'''


@pytest.fixture
def fake_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = tmp_path / "fake_tools"
    tools.mkdir()
    (tools / "cli.py").write_text(FAKE_CLI, encoding="utf-8")
    monkeypatch.setattr(ar, "TOOLS_DIR", tools)
    monkeypatch.setenv(ar.ENV_PYTHON, sys.executable)


def test_run_tool_returns_the_result_and_runs_offline(fake_runtime, monkeypatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "leaky")

    result = ar.run_tool("analyze", {"files": ["a.wav"], "unicode": "café ☕"})

    assert result["tool"] == "analyze"
    assert result["echo"] == {"files": ["a.wav"], "unicode": "café ☕"}
    assert result["offline"] == ["1", "1"]
    assert result["pythonpath"] is None


def test_tool_reported_error_becomes_a_user_message(fake_runtime) -> None:
    with pytest.raises(ar.AudioRuntimeError, match="GPU is busy"):
        ar.run_tool("transcribe", {"fail": True})


def test_crash_without_result_points_to_env_check(fake_runtime) -> None:
    with pytest.raises(ar.AudioRuntimeError, match="env check"):
        ar.run_tool("speaker", {"crash": True})


def test_unknown_tool_is_refused(fake_runtime) -> None:
    with pytest.raises(ar.AudioRuntimeError, match="unknown audio tool"):
        ar.run_tool("rm_rf", {})


def test_without_any_environment_the_error_says_how_to_get_one(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ar, "REPO_ROOT", tmp_path / "repo")
    assert ar.python_path() is None
    with pytest.raises(ar.AudioRuntimeError, match="setup_audio_env.py"):
        ar.run_tool("analyze", {"files": []})


def test_configured_interpreter_wins_and_missing_one_is_reported(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(ar.ENV_PYTHON, str(tmp_path / "nope" / "python.exe"))

    assert ar.python_path() == tmp_path / "nope" / "python.exe"
    with pytest.raises(ar.AudioRuntimeError, match="does not exist"):
        ar.run_tool("analyze", {"files": []})


def test_dedicated_environment_lives_beside_the_code_not_in_the_data_folder(
    monkeypatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path / "elsewhere"))

    assert ar.default_env_dir() == PIPELINE_CODE.parent / ".venv-audio"


def test_dedicated_environment_is_used_when_present(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ar, "REPO_ROOT", tmp_path / "repo")
    python = ar.default_env_dir() / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")

    assert ar.python_path() == python
    assert ar.describe()["python_source"] == "dedicated"


def test_model_paths_come_only_from_configuration(monkeypatch, tmp_path: Path) -> None:
    assert ar.model_path("music") is None
    with pytest.raises(ar.AudioRuntimeError, match="CULL_AUDIO_MODEL_MUSIC"):
        ar.require_model("music")
    monkeypatch.setenv("CULL_AUDIO_MODEL_ASR", str(tmp_path / "gone"))
    with pytest.raises(ar.AudioRuntimeError, match="does not exist"):
        ar.require_model("asr")
    (tmp_path / "asr").mkdir()
    monkeypatch.setenv("CULL_AUDIO_MODEL_ASR", str(tmp_path / "asr"))
    assert ar.require_model("asr") == tmp_path / "asr"
    assert ar.describe()["models"]["asr"]["exists"] is True


def test_real_env_check_tool_reports_what_an_interpreter_lacks(monkeypatch) -> None:
    """cull's own (CPU, transformers 5) interpreter is not an audio environment;
    the check must say why per tool instead of crashing."""
    monkeypatch.setenv(ar.ENV_PYTHON, sys.executable)

    info = ar.check()["environment"]

    assert info["ok"] is True and set(info["tools"]) == {
        "analyze", "transcribe", "music_caption", "separate", "speaker"}
    for state in info["tools"].values():
        assert state["usable"] is (not state["problems"])
    assert any(not state["usable"] for state in info["tools"].values())


def test_tool_scripts_do_not_import_cull_modules() -> None:
    cull_modules = {p.stem for p in PIPELINE_CODE.glob("*.py")}
    for script in (PIPELINE_CODE / "audio_tools").glob("*.py"):
        for line in script.read_text(encoding="utf-8").splitlines():
            words = line.split()
            if words[:1] in (["import"], ["from"]) and len(words) > 1:
                assert words[1].split(".")[0] not in cull_modules, (script.name, line)


# ── proposals ────────────────────────────────────────────────────────────────


def test_proposal_never_changes_the_track_until_accepted(tmp_path: Path) -> None:
    audio = _track(tmp_path)

    en.propose(audio, "bpm", 123.0, method="librosa beat tracking", note="estimate")
    en.propose(audio, "lyrics", "la la", method="Qwen3-ASR", model="Qwen3-ASR-0.6B")

    record = al.read_record(audio)
    assert (record.bpm, record.lyrics, record.sources) == (None, None, {})
    rows = en.open_proposals(SLUG)
    assert [(r["field"], r["method"], r["status"]) for r in rows] == [
        ("bpm", "librosa beat tracking", "proposed"), ("lyrics", "Qwen3-ASR", "proposed")]
    assert rows[0]["track"] == "local/song.wav" and rows[0]["note"] == "estimate"


def test_accept_writes_the_value_and_records_which_method_produced_it(tmp_path: Path) -> None:
    audio = _track(tmp_path)
    en.propose(audio, "bpm", 123.0, method="librosa beat tracking")
    en.propose(audio, "keyscale", "G major", method="librosa chroma key estimate")

    en.accept(audio, "bpm")
    record = en.accept(audio, "keyscale")

    assert (record.bpm, record.keyscale) == (123.0, "G major")
    assert record.sources == {"bpm": "librosa beat tracking",
                              "keyscale": "librosa chroma key estimate"}
    assert en.open_proposals(SLUG) == []


def test_accept_with_an_edit_is_recorded_as_human(tmp_path: Path) -> None:
    audio = _track(tmp_path)
    en.propose(audio, "bpm", 123.0, method="librosa beat tracking")

    record = en.accept(audio, "bpm", edited_value=61.5)

    assert record.bpm == 61.5 and record.sources["bpm"] == "human"


def test_reject_leaves_the_field_empty(tmp_path: Path) -> None:
    audio = _track(tmp_path)
    en.propose(audio, "tags", "folk, slow", method="MOSS-Music")

    record = en.reject(audio, "tags")

    assert record.tags is None and en.open_proposals(SLUG) == []
    assert record.proposals["tags"][0]["status"] == "rejected"


def test_two_engines_must_be_chosen_between_explicitly(tmp_path: Path) -> None:
    audio = _track(tmp_path)
    en.propose(audio, "lyrics", "from asr", method="Qwen3-ASR")
    en.propose(audio, "lyrics", "from moss", method="MOSS-Music")

    with pytest.raises(en.EnrichError, match="name the method"):
        en.accept(audio, "lyrics")
    record = en.accept(audio, "lyrics", method="Qwen3-ASR")

    assert record.lyrics == "from asr" and record.sources["lyrics"] == "Qwen3-ASR"
    assert [r["method"] for r in en.open_proposals(SLUG)] == ["MOSS-Music"]


def test_re_running_a_method_replaces_only_its_own_proposal(tmp_path: Path) -> None:
    audio = _track(tmp_path)
    en.propose(audio, "lyrics", "first", method="Qwen3-ASR")
    en.propose(audio, "lyrics", "other", method="MOSS-Music")
    en.propose(audio, "lyrics", "second", method="Qwen3-ASR")

    values = {r["method"]: r["value"] for r in en.open_proposals(SLUG)}
    assert values == {"Qwen3-ASR": "second", "MOSS-Music": "other"}


def test_accepting_instrumental_sets_the_flag_not_fake_lyrics(tmp_path: Path) -> None:
    audio = _track(tmp_path)
    en.propose(audio, "lyrics", "[Instrumental]", method="MOSS-Music")

    record = en.accept(audio, "lyrics")

    assert record.instrumental is True and record.lyrics is None


def test_accepting_a_description_writes_reviewed_text_with_provenance(tmp_path: Path) -> None:
    audio = _track(tmp_path)
    en.propose(audio, "description", "warm lo-fi piano", method="MOSS-Music",
               model="MOSS-Music-8B-Instruct")

    en.accept(audio, "description")

    assert audio.with_suffix(".txt").read_text(encoding="utf-8").strip() == "warm lo-fi piano"
    record = prov.read_provenance(audio)
    assert (record.source, record.model, record.reviewed) == (
        "vlm", "MOSS-Music-8B-Instruct", True)


def test_accepting_an_edited_transcript_is_human(tmp_path: Path) -> None:
    audio = _track(tmp_path, "utt.wav", role="speech")
    en.propose(audio, "transcript", "helo world", method="Qwen3-ASR")

    en.accept(audio, "transcript", edited_value="Hello, world.")

    assert audio.with_suffix(".txt").read_text(encoding="utf-8").strip() == "Hello, world."
    assert prov.read_provenance(audio).source == "human"


@pytest.mark.parametrize(
    ("call", "match"),
    [(lambda a: en.propose(a, "mood", "x", method="m"), "unknown field"),
     (lambda a: en.accept(a, "bpm"), "no open proposal"),
     (lambda a: en.reject(a, "lyrics", method="nobody"), "no open proposal")])
def test_bad_proposal_requests(tmp_path: Path, call: Any, match: str) -> None:
    audio = _track(tmp_path)

    with pytest.raises(en.EnrichError, match=match):
        call(audio)


def test_loop_detection_flags_repetition_not_real_lyrics() -> None:
    assert en.looks_like_a_loop("and I'm on my way " * 60) is True
    assert en.looks_like_a_loop("short line repeated repeated") is False
    varied = " ".join(f"word{n}" for n in range(200))
    assert en.looks_like_a_loop(varied) is False


# ── library runs (tool call replaced) ────────────────────────────────────────


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Replace the tool runner; ``answers[tool]`` maps a file name to a result."""
    calls: list[tuple[str, dict]] = []
    answers: dict[str, Any] = {}

    def fake_run(tool: str, payload: dict, **kwargs: Any) -> dict:
        calls.append((tool, payload))
        make = answers[tool]
        results = [r for r in (make(Path(f)) for f in payload["files"]) if r is not None]
        return {"ok": True, "results": results, "failed": [],
                "method": {"transcribe": "Qwen3-ASR", "music_caption": "MOSS-Music"}.get(tool),
                "model": "local-model", "max_seconds": 240.0}

    monkeypatch.setattr(ar, "run_tool", fake_run)
    for key in ar.MODEL_ENV.values():
        path = tmp_path / key
        path.mkdir()
        monkeypatch.setenv(key, str(path))
    return calls, answers


def test_analysis_proposes_flagged_estimates(tmp_path: Path, tools) -> None:
    calls, answers = tools
    audio = _track(tmp_path)
    answers["analyze"] = lambda f: {
        "file": str(f), "bpm": 123.0, "bpm_half": 61.5, "bpm_double": 246.0,
        "keyscale": "G major", "key_correlation": 0.41, "key_runner_up": "C major",
        "key_runner_up_correlation": 0.4, "key_uncertain": True}

    report = en.analyze_library(SLUG)

    notes = {r["field"]: r["note"] for r in en.open_proposals(SLUG)}
    assert report == {"analyzed": 1, "proposed": 2, "failed": []}
    assert "may be half or double" in notes["bpm"] and "61.5 / 246.0" in notes["bpm"]
    assert "estimate" in notes["keyscale"] and "weak or ambiguous" in notes["keyscale"]
    assert al.read_record(audio).bpm is None


def test_no_beat_found_means_no_bpm_proposal(tmp_path: Path, tools) -> None:
    _calls, answers = tools
    _track(tmp_path)
    answers["analyze"] = lambda f: {"file": str(f), "bpm": None, "keyscale": None}

    assert en.analyze_library(SLUG)["proposed"] == 0
    assert en.open_proposals(SLUG) == []


def test_tracks_that_already_have_values_are_left_alone_unless_redo(tmp_path: Path, tools) -> None:
    calls, answers = tools
    source = _wav(tmp_path / "in" / "music" / "song.wav")
    source.with_name("song.meta.json").write_text(
        json.dumps({"bpm": 90, "keyscale": "A minor"}), encoding="utf-8")
    al.ingest_folder(SLUG, source.parent)
    answers["analyze"] = lambda f: {"file": str(f), "bpm": 120.0, "bpm_half": 60.0,
                                    "bpm_double": 240.0, "keyscale": None}

    assert en.analyze_library(SLUG) == {"analyzed": 0, "proposed": 0, "failed": []}
    assert calls == []
    assert en.analyze_library(SLUG, redo=True)["proposed"] == 1


def test_caption_stores_the_models_answers_unchanged_and_skips_empty_ones(
    tmp_path: Path, tools,
) -> None:
    calls, answers = tools
    _track(tmp_path)
    answers["music_caption"] = lambda f: {
        "file": str(f), "heard_seconds": 120.0, "caption": "A warm folk tune.", "tags": "  "}

    report = en.caption_library(SLUG)

    rows = en.open_proposals(SLUG)
    assert report["proposed"] == 1
    assert [(r["field"], r["value"], r["method"]) for r in rows] == [
        ("description", "A warm folk tune.", "MOSS-Music")]
    assert "heard the first 120.0 s" in rows[0]["note"]
    assert calls[0][1]["tasks"] == ["caption", "tags"]


def test_lyrics_both_engines_gives_two_proposals_and_flags_a_loop(tmp_path: Path, tools) -> None:
    _calls, answers = tools
    _track(tmp_path)
    answers["transcribe"] = lambda f: {"file": str(f), "text": "july on my knees",
                                       "language": "English"}
    answers["music_caption"] = lambda f: {"file": str(f), "heard_seconds": 240.0,
                                          "lyrics": "on my way " * 80}

    en.lyrics_library(SLUG, engine="both")

    rows = {r["method"]: r for r in en.open_proposals(SLUG)}
    assert set(rows) == {"Qwen3-ASR", "MOSS-Music"}
    assert "no section tags added" in rows["Qwen3-ASR"]["note"]
    assert "LIKELY A DECODING LOOP" in rows["MOSS-Music"]["note"]
    assert "LIKELY A DECODING LOOP" not in rows["Qwen3-ASR"]["note"]


def test_silent_transcription_proposes_nothing(tmp_path: Path, tools) -> None:
    _calls, answers = tools
    _track(tmp_path, "utt.wav", role="speech")
    answers["transcribe"] = lambda f: {"file": str(f), "text": "  ", "language": None}

    assert en.transcribe_library(SLUG)["proposed"] == 0


def test_separation_feeds_vocals_to_the_asr_and_labels_the_method(tmp_path: Path, tools) -> None:
    calls, answers = tools
    audio = _track(tmp_path)
    answers["separate"] = lambda f: {"file": str(f), "vocals": str(tmp_path / "v.flac")}
    answers["transcribe"] = lambda f: {"file": str(f), "text": "sung words", "language": "en"}

    en.lyrics_library(SLUG, engine="qwen", separate=True, work_dir=tmp_path / "work")

    assert [c[0] for c in calls] == ["separate", "transcribe"]
    assert calls[1][1]["files"] == [str(tmp_path / "v.flac")]
    (row,) = en.open_proposals(SLUG)
    assert row["method"] == "Qwen3-ASR on separated vocals" and row["path"] == str(audio)


def test_unknown_engine_and_task_are_refused(tmp_path: Path, tools) -> None:
    with pytest.raises(en.EnrichError, match="engine must be"):
        en.lyrics_library(SLUG, engine="whisper")
    with pytest.raises(en.EnrichError, match="unknown task"):
        en.caption_library(SLUG, tasks=("mood",))


@needs_ffmpeg
def test_only_accepted_values_reach_the_export_and_tags_feed_tag_profiles(
    tmp_path: Path,
) -> None:
    import export_profiles
    audio = _track(tmp_path, text="a slow folk ballad")
    en.propose(audio, "tags", "folk, slow, acoustic", method="MOSS-Music")
    en.propose(audio, "bpm", 123.0, method="librosa beat tracking")
    en.propose(audio, "lyrics", "[Verse]\nla la", method="Qwen3-ASR")
    en.accept(audio, "tags")

    export_profiles.export_dataset(SLUG, "cull-dataset", tmp_path / "ace", kind="music")
    export_profiles.export_dataset(
        SLUG, "cull-dataset", tmp_path / "yue", kind="music", caption_profile="yue2")

    ace = (tmp_path / "ace" / "data" / "song.txt").read_text(encoding="utf-8")
    yue = (tmp_path / "yue" / "data" / "song.txt").read_text(encoding="utf-8")
    assert "<CAPTION>a slow folk ballad</CAPTION>" in ace
    assert "<BPM>" not in ace and "<LYRICS>" not in ace
    assert yue == "[Tags]\nfolk, slow, acoustic\n"
    assert "bpm" not in cd.load_manifest(tmp_path / "ace")["items"][0]


# ── speaker outliers ─────────────────────────────────────────────────────────


def _clip(name: str, vectors: list[list[float]], rms: float = 0.1) -> dict[str, Any]:
    import numpy as np
    windows = []
    for index, vector in enumerate(vectors):
        unit = np.asarray(vector, dtype=float)
        unit = unit / np.linalg.norm(unit)
        windows.append({"start_s": index * 1.5, "end_s": index * 1.5 + 3, "rms": rms,
                        "embedding": unit.tolist()})
    return {"file": name, "windows": windows}


VOICE_A, VOICE_B = [1.0, 0.1, 0.0], [0.0, 0.1, 1.0]


def test_a_different_voice_is_flagged_and_matching_clips_are_not() -> None:
    clips = [_clip(f"a{n}.wav", [VOICE_A, [1.0, 0.15, 0.02]]) for n in range(4)]
    clips.append(_clip("other.wav", [VOICE_B, VOICE_B]))

    scores = {s.file: s for s in sp.score_clips(clips)}

    assert scores["other.wav"].flagged and "differs from the rest" in scores["other.wav"].reasons[0]
    assert not any(scores[f"a{n}.wav"].flagged for n in range(4))


def test_a_voice_change_inside_a_clip_is_flagged() -> None:
    clips = [_clip(f"a{n}.wav", [VOICE_A, VOICE_A, VOICE_A]) for n in range(4)]
    clips.append(_clip("mixed.wav", [VOICE_A, VOICE_A, VOICE_B]))

    (mixed,) = [s for s in sp.score_clips(clips) if s.file == "mixed.wav"]

    assert mixed.flagged and any("within the clip" in r for r in mixed.reasons)


def test_silent_clip_is_flagged_as_uncomparable_not_scored() -> None:
    clips = [_clip("a.wav", [VOICE_A]), _clip("quiet.wav", [VOICE_A], rms=0.0)]

    quiet = [s for s in sp.score_clips(clips) if s.file == "quiet.wav"][0]

    assert quiet.flagged and quiet.clip_similarity is None
    assert quiet.reasons == ("no voiced audio to compare",)


def test_single_clip_cannot_be_compared_to_a_set() -> None:
    (only,) = sp.score_clips([_clip("a.wav", [VOICE_A, VOICE_A])])

    assert only.flagged is False and only.clip_similarity == pytest.approx(1.0)


def test_thresholds_are_adjustable_and_the_report_never_claims_verification() -> None:
    clips = [_clip(f"a{n}.wav", [VOICE_A]) for n in range(3)] + [_clip("b.wav", [VOICE_B])]

    strict = sp.score_clips(clips, clip_threshold=0.99)
    loose = sp.score_clips(clips, clip_threshold=-1.0)
    report = sp.summarize(strict, clip_threshold=0.99, window_threshold=0.3)

    assert sum(s.flagged for s in strict) == 4 and sum(s.flagged for s in loose) == 0
    assert "one narrator" in report["thresholds"]["calibration"]
    assert "similar-sounding voice" in report["thresholds"]["calibration"]
    assert "NOT verified single-speaker" in report["caveat"]
    assert "not diarization" in report["caveat"]
    assert set(report["clip_similarity"]) == {"min", "p10", "median", "max"}
    assert json.dumps(report)


# ── settings that name executable code are never web-editable ────────────────


def test_audio_interpreter_and_model_paths_are_not_dashboard_settings() -> None:
    """Writing these over the settings API would be remote code execution."""
    import ast
    source = (PIPELINE_CODE / "dashboard_enhanced.py").read_text(encoding="utf-8")
    start = source.index("SETTINGS_KEYS: list[str] = [")
    opening = source.index("= [", start) + 2
    literal = source[opening:source.index("]", opening) + 1]
    keys = ast.literal_eval(literal.strip())

    assert not [key for key in keys if key.startswith("CULL_AUDIO_")]


@pytest.mark.parametrize("raw", [r"\\evil\share\python.exe", "//evil/share/python",
                                 "\\/evil/share/python.exe", "/\\evil\\share\\python.exe",
                                 r"\\?\UNC\evil\share\python.exe",
                                 "python", "envs/audio/python.exe"])
def test_interpreter_must_be_an_absolute_local_path(monkeypatch, raw: str) -> None:
    monkeypatch.setenv(ar.ENV_PYTHON, raw)

    with pytest.raises(ar.AudioRuntimeError, match="local path|absolute path"):
        ar.run_tool("analyze", {"files": []})
    assert ar.describe()["python"] is None


def test_model_path_must_be_an_absolute_local_path(monkeypatch) -> None:
    monkeypatch.setenv("CULL_AUDIO_MODEL_MUSIC", r"\\evil\share\model")

    with pytest.raises(ar.AudioRuntimeError, match="network share"):
        ar.require_model("music")
