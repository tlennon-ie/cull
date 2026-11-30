"""Tests for audio review: hand edits, per-track redo, the dashboard endpoints,
the MCP audio tools, and model-engine selection.

No model runs here; redo is tested with the model call replaced.

Runnable:
    pytest tests/test_audio_review.py -q
"""
from __future__ import annotations

import importlib
import json
import os
import struct
import sys
import time
import wave
from pathlib import Path

import pytest

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
for extra in (PIPELINE_CODE, PIPELINE_CODE / "audio_tools"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

try:
    import dotenv as _dotenv
    _dotenv.load_dotenv = lambda *a, **k: False  # type: ignore[assignment]
except Exception:  # pragma: no cover
    pass

SLUG = "arev"


def _wav(path: Path, seconds: float = 0.3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(struct.pack("<h", 3000) * int(16000 * seconds))
    return path


@pytest.fixture()
def lib(tmp_path, monkeypatch):
    """A job with one music and one speech track. Returns (modules, tmp_path)."""
    snapshot = dict(os.environ)
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PIPELINE_QUEUE", str(tmp_path / "queue"))
    monkeypatch.setenv("PIPELINE_SORTED", str(tmp_path / "sorted"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.delenv("PIPELINE_SLUG", raising=False)
    (tmp_path / ".env").write_text("BLUR_NSFW_THUMBS=true\n", encoding="utf-8")
    import categories
    monkeypatch.setattr(categories, "ACTIVE_PATH", tmp_path / "cull_categories.json")
    monkeypatch.setattr(categories, "_cache", None, raising=False)
    monkeypatch.setattr(categories, "_cache_mtime", 0.0, raising=False)
    import paths
    importlib.reload(paths)
    import job_config
    importlib.reload(job_config)
    import audio_library
    import dataset_ops
    job_config.create_job(SLUG)
    audio_library.ingest_folder(SLUG, _wav(tmp_path / "in" / "m" / "song.wav").parent,
                                role="music")
    audio_library.ingest_folder(SLUG, _wav(tmp_path / "in" / "s" / "talk.wav", 0.4).parent,
                                role="speech")
    try:
        yield dataset_ops, audio_library, tmp_path
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def _row(ops, track: str) -> dict:
    return next(r for r in ops.audio_tracks(SLUG)["tracks"] if r["track"] == track)


# ── hand edits and the review view ───────────────────────────────────────────

def test_fields_nothing_produced_stay_empty(lib) -> None:
    ops, _al, _ = lib

    row = _row(ops, "local/song.wav")

    assert row["values"] == {"description": None, "tags": None, "lyrics": None,
                             "bpm": None, "keyscale": None}
    assert row["sources"] == {} and row["proposals"] == {}
    assert set(_row(ops, "local/talk.wav")["values"]) == {"transcript"}


def test_hand_edit_is_recorded_as_human_and_can_be_cleared(lib) -> None:
    ops, al, _ = lib
    audio = al.library_dir(SLUG) / "local" / "song.wav"

    ops.audio_set_field(SLUG, "local/song.wav", "description", "slow piano ballad")
    ops.audio_set_field(SLUG, "local/song.wav", "tags", "piano, slow")
    ops.audio_set_field(SLUG, "local/song.wav", "bpm", "72")

    row = _row(ops, "local/song.wav")
    assert row["values"]["description"] == "slow piano ballad"
    assert row["values"]["tags"] == "piano, slow" and row["values"]["bpm"] == 72.0
    assert row["sources"] == {"description": "human", "tags": "human", "bpm": "human"}
    assert row["reviewed"] is True

    ops.audio_set_field(SLUG, "local/song.wav", "description", "")
    ops.audio_set_field(SLUG, "local/song.wav", "tags", "  ")
    cleared = _row(ops, "local/song.wav")
    assert cleared["values"]["description"] is None and cleared["values"]["tags"] is None
    assert "description" not in cleared["sources"] and "tags" not in cleared["sources"]
    assert not audio.with_suffix(".txt").exists()


@pytest.mark.parametrize("value", ["fast", "-3", "0"])
def test_hand_edit_rejects_a_bad_bpm(lib, value) -> None:
    ops, _al, _ = lib
    with pytest.raises(ops.DatasetOpError):
        ops.audio_set_field(SLUG, "local/song.wav", "bpm", value)


def test_review_view_shows_who_proposed_each_value(lib) -> None:
    ops, al, _ = lib
    import audio_enrich
    audio = al.library_dir(SLUG) / "local" / "song.wav"
    audio_enrich.propose(audio, "lyrics", "la la", method="Qwen3-ASR", model="qwen")
    audio_enrich.propose(audio, "lyrics", "la la la", method="MOSS-Music", model="moss")

    view = ops.audio_tracks(SLUG, role="music")

    assert view["track_count"] == 1 and view["open_count"] == 2
    methods = [p["method"] for p in view["tracks"][0]["proposals"]["lyrics"]]
    assert methods == ["Qwen3-ASR", "MOSS-Music"]
    assert view["tracks"][0]["values"]["lyrics"] is None  # a proposal is not a value


def test_redo_runs_only_the_named_track_and_keeps_the_accepted_value(lib, monkeypatch) -> None:
    ops, al, tmp = lib
    import audio_enrich
    import audio_runtime
    al.ingest_folder(SLUG, _wav(tmp / "in" / "m2" / "other.wav", 0.5).parent, role="music")
    ops.audio_set_field(SLUG, "local/song.wav", "bpm", "90")
    seen: list[list[str]] = []

    def fake(tool, payload, **_kw):
        seen.append([Path(f).name for f in payload["files"]])
        return {"results": [{"file": f, "bpm": 120.0, "bpm_half": 60.0, "bpm_double": 240.0,
                             "keyscale": "C major", "key_correlation": 0.6,
                             "key_runner_up": "A minor", "key_runner_up_correlation": 0.5,
                             "key_ambiguous": False}
                            for f in payload["files"]], "failed": []}

    monkeypatch.setattr(audio_runtime, "run_tool", fake)
    monkeypatch.setattr(audio_enrich.audio_runtime, "run_tool", fake, raising=False)

    ops.audio_redo(SLUG, "local/song.wav", "bpm")

    assert seen == [["song.wav"]]
    row = _row(ops, "local/song.wav")
    assert row["values"]["bpm"] == 90.0 and row["proposals"]["bpm"][0]["value"] == 120.0
    assert _row(ops, "local/other.wav")["proposals"] == {}


def test_redo_refuses_an_unknown_field_or_track(lib) -> None:
    ops, _al, _ = lib
    with pytest.raises(ops.DatasetOpError):
        ops.audio_redo(SLUG, "local/song.wav", "title")
    with pytest.raises(ops.DatasetOpError):
        ops.audio_redo(SLUG, "../../outside.wav", "bpm")


# ── dashboard endpoints ──────────────────────────────────────────────────────

@pytest.fixture()
def client(lib):
    import index_store
    importlib.reload(index_store)
    import thumb_cache
    importlib.reload(thumb_cache)
    import dashboard_enhanced
    dashboard = importlib.reload(dashboard_enhanced)
    dashboard.app.config.update(TESTING=True)
    return dashboard.app.test_client(), lib


def _url(tail: str, slug: str = SLUG) -> str:
    return f"/api/jobs/{slug}/audio/{tail}"


def test_page_contains_the_review_tab_and_no_leftover_markers(client) -> None:
    c, _ = client
    html = c.get("/").get_data(as_text=True)
    assert "active === 'audio'" in html and "loadAudioReview" in html
    assert "id:'audio'" in html
    assert "AUDIO_REVIEW_" not in html


def test_tracks_endpoint_lists_the_library(client) -> None:
    c, _ = client
    body = c.get(_url("tracks")).get_json()
    assert body["success"] is True and body["data"]["track_count"] == 2
    assert c.get(_url("tracks?role=speech")).get_json()["data"]["track_count"] == 1
    assert c.get(_url("tracks?role=video")).status_code == 400
    assert c.get(_url("tracks", slug="nope")).status_code == 404


def test_file_endpoint_plays_a_track_with_range_support(client) -> None:
    c, _ = client
    whole = c.get(_url("file?track=local/song.wav"))
    assert whole.status_code == 200 and whole.mimetype.startswith("audio/")
    assert whole.data[:4] == b"RIFF"
    part = c.get(_url("file?track=local/song.wav"), headers={"Range": "bytes=0-3"})
    assert part.status_code == 206 and part.data == b"RIFF"


@pytest.mark.parametrize("track", [
    "", "../../../.env", "..\\..\\..\\.env", "local/../../../.env", "local/song.track.json/x",
    "local/missing.wav", "C:/Windows/win.ini", "/etc/passwd",
])
def test_file_endpoint_refuses_paths_outside_the_library(client, track) -> None:
    c, _ = client
    response = c.get(_url("file"), query_string={"track": track})
    assert response.status_code == 404
    assert b"BLUR_NSFW" not in response.data


def test_accept_with_an_edit_then_reject_through_the_api(client) -> None:
    c, (ops, al, _) = client
    import audio_enrich
    audio = al.library_dir(SLUG) / "local" / "talk.wav"
    audio_enrich.propose(audio, "transcript", "helo world", method="Qwen3-ASR", model="q")

    ok = c.post(_url("decide"), json={"track": "local/talk.wav", "field": "transcript",
                                      "decision": "accept", "method": "Qwen3-ASR",
                                      "value": "hello world"})

    assert ok.status_code == 200
    row = _row(ops, "local/talk.wav")
    assert row["values"]["transcript"] == "hello world"
    assert row["sources"]["transcript"] == "human" and row["proposals"] == {}

    audio_enrich.propose(audio, "transcript", "second try", method="Granite speech")
    assert c.post(_url("decide"), json={"track": "local/talk.wav", "field": "transcript",
                                        "decision": "reject"}).status_code == 200
    assert _row(ops, "local/talk.wav")["values"]["transcript"] == "hello world"


def test_field_endpoint_saves_and_validates(client) -> None:
    c, (ops, _al, _) = client
    assert c.post(_url("field"), json={"track": "local/song.wav", "field": "tags",
                                       "value": "ambient"}).status_code == 200
    assert _row(ops, "local/song.wav")["sources"]["tags"] == "human"
    assert c.post(_url("field"), json={"track": "local/song.wav", "field": "bpm",
                                       "value": "quick"}).status_code == 422
    assert c.post(_url("field"), json={"track": "local/song.wav", "field": "tags",
                                       "value": 7}).status_code == 400
    assert c.post(_url("field"), json={"track": "../x.wav", "field": "tags",
                                       "value": "a"}).status_code == 422
    assert c.post(_url("field"), data="nope").status_code == 400


def test_errors_never_carry_exception_text(client) -> None:
    c, _ = client
    bad = c.post(_url("decide"), json={"track": "local/song.wav", "field": "lyrics",
                                       "decision": "accept"})
    assert bad.status_code == 422
    text = bad.get_data(as_text=True)
    assert "no open proposal" not in text and "Traceback" not in text


def _wait(c, run_id: str) -> dict:
    for _ in range(100):
        state = c.get(_url(f"redo/status?id={run_id}")).get_json()["data"]
        if state["state"] in ("done", "error"):
            return state
        time.sleep(0.05)
    raise AssertionError("redo did not finish")


def test_redo_runs_in_the_background_and_reports_a_fixed_message(client, monkeypatch) -> None:
    c, (ops, _al, tmp) = client
    calls: list[tuple] = []

    def fake(slug, track, field, **kw):
        calls.append((slug, track, field, kw))
        if field == "lyrics":
            raise ops.DatasetOpError(f"GPU is busy: 1.0 GB free; model at {tmp}")
        return {"proposed": 1, "failed": []}

    monkeypatch.setattr(ops, "audio_redo", fake)

    started = c.post(_url("redo"), json={"track": "local/song.wav", "field": "bpm"})
    assert started.status_code == 202
    assert _wait(c, started.get_json()["data"]["id"])["state"] == "done"

    failed = _wait(c, c.post(_url("redo"), json={
        "track": "local/song.wav", "field": "lyrics", "engine": "both"},
    ).get_json()["data"]["id"])
    assert failed["state"] == "error" and "GPU is busy" in failed["message"]
    assert str(tmp) not in failed["message"]
    assert calls[1][3] == {"engine": "both", "separate": False}

    assert c.post(_url("redo"), json={"track": "local/song.wav", "field": "bpm",
                                      "engine": "whisper"}).status_code == 400
    assert c.post(_url("redo"), json={"track": "local/nope.wav",
                                      "field": "bpm"}).status_code == 404
    assert c.get(_url("redo/status?id=unknown")).status_code == 404


# ── MCP tools ────────────────────────────────────────────────────────────────

AUDIO_TOOLS = {"cull_audio_env_check", "cull_audio_analyze", "cull_audio_caption",
               "cull_audio_lyrics", "cull_audio_transcribe", "cull_audio_speakers",
               "cull_audio_review"}


def test_mcp_audio_tools_review_but_never_decide(lib) -> None:
    pytest.importorskip("mcp")
    ops, al, _ = lib
    import audio_enrich
    import mcp_server
    importlib.reload(mcp_server)
    audio_enrich.propose(al.library_dir(SLUG) / "local" / "song.wav", "tags", "piano",
                         method="MOSS-Music")

    names = set(mcp_server.list_tool_names())
    assert AUDIO_TOOLS <= names
    assert not {n for n in names if "accept" in n or "reject" in n or "decide" in n}
    for name in AUDIO_TOOLS:
        assert mcp_server.TOOLS[name][2]["additionalProperties"] is False

    review = json.loads(mcp_server.dispatch("cull_audio_review", {"slug": SLUG})[0].text)
    assert review["open_count"] == 1
    assert mcp_server.is_error_result(
        mcp_server.dispatch("cull_audio_analyze", {"slug": "missing"})) is True
    assert mcp_server.is_error_result(
        mcp_server.dispatch("cull_audio_caption", {"slug": SLUG, "tasks": "tags"})) is True


# ── engine selection (no model is loaded) ────────────────────────────────────

def test_asr_engine_comes_from_the_model_config(tmp_path) -> None:
    import transcribe
    from common import ToolError
    for model_type in ("qwen3_asr", "granite_speech"):
        folder = tmp_path / model_type
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"model_type": model_type}),
                                            encoding="utf-8")
        assert transcribe.engine_of(str(folder)) == model_type
    other = tmp_path / "whisper"
    other.mkdir()
    (other / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
    with pytest.raises(ToolError, match="unsupported ASR model type"):
        transcribe.engine_of(str(other))
    with pytest.raises(ToolError, match="config.json"):
        transcribe.engine_of(str(tmp_path / "absent"))


def test_speaker_model_file_must_be_unambiguous(tmp_path) -> None:
    import speaker
    from common import ToolError
    folder = tmp_path / "spk"
    folder.mkdir()
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ToolError, match="found 0"):
        speaker._model_file(str(folder))
    ckpt = folder / "embedding_model.ckpt"
    ckpt.write_bytes(b"0")
    assert speaker._model_file(str(folder)) == str(ckpt)
    assert speaker._model_file(str(ckpt)) == str(ckpt)
    (folder / "voxceleb.onnx").write_bytes(b"0")
    with pytest.raises(ToolError, match="found 2"):
        speaker._model_file(str(folder))


def test_default_thresholds_are_the_calibrated_ones() -> None:
    import audio_speaker
    assert audio_speaker.DEFAULT_CLIP_THRESHOLD == 0.75
    assert audio_speaker.DEFAULT_WINDOW_THRESHOLD == 0.15
    assert "similar-sounding voice" in audio_speaker.CALIBRATION


# ── hardening ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_bpm_must_be_finite_by_hand_and_on_accept(lib, value) -> None:
    ops, al, _ = lib
    import audio_enrich
    audio = al.library_dir(SLUG) / "local" / "song.wav"
    audio_enrich.propose(audio, "bpm", 100.0, method="librosa beat tracking")

    with pytest.raises(ops.DatasetOpError):
        ops.audio_set_field(SLUG, "local/song.wav", "bpm", value)
    with pytest.raises(ops.DatasetOpError):
        ops.audio_decide(SLUG, "local/song.wav", "bpm", "accept", edited_value=value)

    json.dumps(ops.audio_tracks(SLUG), allow_nan=False)


def test_a_field_must_belong_to_the_track_role(lib) -> None:
    ops, _al, _ = lib
    with pytest.raises(ops.DatasetOpError, match="speech track has no"):
        ops.audio_set_field(SLUG, "local/talk.wav", "tags", "x")
    with pytest.raises(ops.DatasetOpError, match="music track has no"):
        ops.audio_set_field(SLUG, "local/song.wav", "transcript", "x")
    with pytest.raises(ops.DatasetOpError, match="speech track has no"):
        ops.audio_redo(SLUG, "local/talk.wav", "bpm")


@pytest.mark.parametrize("track", ["local/song.track.json", "local/song.txt", "local",
                                   "local/sub/song.wav", "song.wav"])
def test_only_an_audio_file_with_a_record_is_a_track(lib, track) -> None:
    ops, al, _ = lib
    folder = al.library_dir(SLUG) / "local"
    (folder / "song.txt").write_text("words", encoding="utf-8")
    _wav(folder / "sub" / "song.wav")
    _wav(al.library_dir(SLUG) / "song.wav")
    with pytest.raises(ops.DatasetOpError):
        ops.audio_track_path(SLUG, track)


def test_symlinked_library_content_is_not_listed(lib) -> None:
    ops, al, tmp = lib
    outside = tmp / "outside"
    _wav(outside / "secret.wav")
    try:
        os.symlink(outside, al.library_dir(SLUG) / "linked", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks here")
    assert ops.audio_tracks(SLUG)["track_count"] == 2


def test_a_second_redo_is_refused_while_one_runs(client, monkeypatch) -> None:
    import threading
    c, (ops, _al, _) = client
    release = threading.Event()

    def slow(*_a, **_kw):
        release.wait(5)
        return {"proposed": 1, "failed": []}

    monkeypatch.setattr(ops, "audio_redo", slow)
    body = {"track": "local/song.wav", "field": "bpm"}
    first = c.post(_url("redo"), json=body)
    try:
        assert first.status_code == 202
        assert c.post(_url("redo"), json=body).status_code == 429
    finally:
        release.set()
    assert _wait(c, first.get_json()["data"]["id"])["state"] == "done"
    assert c.post(_url("redo"), json=body).status_code == 202
