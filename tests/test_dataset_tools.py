"""Tests for the export report and the dashboard dataset-prep endpoints.

Runnable:
    pytest tests/test_dataset_tools.py -q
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
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

try:
    import dotenv as _dotenv
    _dotenv.load_dotenv = lambda *a, **k: False  # type: ignore[assignment]
except Exception:  # pragma: no cover
    pass

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cull_dataset"
SLUG = "dtool"


# -- report -------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["image", "image_edit", "video", "video_ref", "music",
                                  "speech"])
def test_report_reads_every_fixture_kind(kind) -> None:
    import dataset_report

    report = dataset_report.report_export(FIXTURES / kind, clip_rule="minimax_h3")

    assert report["kind"] == kind and report["item_count"] >= 1
    assert sum(report["splits"].values()) == report["item_count"]
    assert report["minimum_item_count"] is None
    assert "UNVERIFIED" in report["minimum_item_count_note"]
    assert ("audio" in report) == (kind in ("music", "speech"))
    assert ("video" in report) == (kind in ("video", "video_ref"))
    json.dumps(report, allow_nan=False)
    assert dataset_report.render_text(report).startswith(f"{kind} export:")


def test_report_counts_clips_off_the_frame_grid() -> None:
    import dataset_report

    on = dataset_report.report_export(FIXTURES / "video", clip_rule="minimax_h3")
    off = dataset_report.report_export(FIXTURES / "video", clip_rule="ltx2")

    assert on["video"]["clip_rule"]["off_grid_count"] == 0     # 73 = 17*4 + 5
    assert off["video"]["clip_rule"]["grid"] == "8n+1"
    assert off["video"]["clip_rule"]["off_grid_count"] == 0    # 73 = 8*9 + 1
    assert "clip_rule" not in dataset_report.report_export(FIXTURES / "video")["video"]


def test_report_flags_captions_over_the_profile_limit(tmp_path) -> None:
    import shutil

    import dataset_report
    export = tmp_path / "music"
    shutil.copytree(FIXTURES / "music", export)
    manifest = json.loads((export / "cull-dataset.json").read_text(encoding="utf-8"))
    item = manifest["items"][0]
    (export / item["caption_file"]).write_text("word " * 2000, encoding="utf-8")

    captions = dataset_report.report_export(export)["captions"]

    assert captions["token_limit"] is not None
    assert captions["over_limit_ids"] == [item["id"]]


def test_report_ignores_caption_paths_outside_the_export(tmp_path) -> None:
    import shutil

    import dataset_report
    export = tmp_path / "image"
    shutil.copytree(FIXTURES / "image", export)
    (tmp_path / "secret.txt").write_text("secret " * 50, encoding="utf-8")
    path = export / "cull-dataset.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for item in manifest["items"]:
        item["caption_file"] = "../secret.txt"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    assert dataset_report.report_export(export)["captions"]["token_estimate"] is None


def test_report_refuses_a_folder_without_a_manifest(tmp_path) -> None:
    import cull_dataset
    import dataset_report
    with pytest.raises(cull_dataset.DatasetContractError):
        dataset_report.report_export(tmp_path)


@pytest.mark.parametrize("size,bucket", [((1024, 1024), "1:1"), ((1920, 1080), "16:9"),
                                         ((832, 1216), "2:3"), ((1080, 1920), "9:16")])
def test_aspect_bucket(size, bucket) -> None:
    import dataset_report
    assert dataset_report.aspect_bucket(*size) == bucket


def test_cli_report(capsys) -> None:
    import cull_cli
    assert cull_cli.main(["export", "report", str(FIXTURES / "video"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "video"
    assert cull_cli.main(["export", "report", str(FIXTURES)]) != 0


# -- dashboard endpoints ------------------------------------------------------

def _wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(struct.pack("<h", 3000) * 4000)
    return path


@pytest.fixture()
def client(tmp_path, monkeypatch):
    snapshot = dict(os.environ)
    for key, value in {"PIPELINE_BASE_DIR": tmp_path, "PIPELINE_QUEUE": tmp_path / "queue",
                       "PIPELINE_SORTED": tmp_path / "sorted", "LOG_DIR": tmp_path / "logs",
                       "WORKSPACE_ROOT": tmp_path}.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.delenv("PIPELINE_SLUG", raising=False)
    (tmp_path / ".env").write_text("BLUR_NSFW_THUMBS=true\n", encoding="utf-8")
    import categories
    monkeypatch.setattr(categories, "ACTIVE_PATH", tmp_path / "cull_categories.json")
    monkeypatch.setattr(categories, "_cache", None, raising=False)
    monkeypatch.setattr(categories, "_cache_mtime", 0.0, raising=False)
    for name in ("paths", "job_config", "index_store", "thumb_cache"):
        importlib.reload(importlib.import_module(name))
    import dashboard_enhanced
    dashboard = importlib.reload(dashboard_enhanced)
    dashboard.app.config.update(TESTING=True)
    import job_config
    job_config.create_job(SLUG)
    import dataset_ops
    try:
        yield dashboard.app.test_client(), dataset_ops, tmp_path
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def _url(tail: str, slug: str = SLUG) -> str:
    return f"/api/jobs/{slug}/{tail}"


def _wait(c, run_id: str) -> dict:
    for _ in range(100):
        state = c.get(_url(f"runs/status?id={run_id}")).get_json()["data"]
        if state["state"] in ("done", "error"):
            return state
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_page_has_the_prep_ui_and_no_leftover_markers(client) -> None:
    c, _ops, _ = client
    html = c.get("/").get_data(as_text=True)
    for needle in ("Prepare a dataset", "Add and analyse audio", "Clip frame rule",
                   "datasetReportText", "prepRecaption"):
        assert needle in html, needle
    for marker in ("DATASET_PREP_SECTION", "DATASET_CLIP_FIELDS", "DATASET_REPORT-->",
                   "DATASET_TOOLS_JS", "AUDIO_TOOLS_CARD"):
        assert marker not in html, marker


def test_audio_ingest_from_a_folder(client) -> None:
    c, ops, tmp = client
    _wav(tmp / "in" / "a.wav")

    ok = c.post(_url("ingest/audio"), json={"input_dir": str(tmp / "in"), "role": "speech"})

    assert ok.status_code == 200 and ok.get_json()["data"]["ingested_count"] == 1
    assert ops.audio_tracks(SLUG)["track_count"] == 1


@pytest.mark.parametrize("body", [
    {}, {"input_dir": "relative/folder"}, {"input_dir": "\\\\host\\share\\x"},
    {"input_dir": "//host/share/x"}, {"input_dir": 5}, {"input_dir": "C:/x", "role": "video"},
])
def test_audio_ingest_rejects_bad_input(client, body) -> None:
    c, _ops, _ = client
    assert c.post(_url("ingest/audio"), json=body).status_code == 400


def test_ingest_errors_are_fixed_text(client) -> None:
    c, _ops, tmp = client
    missing = str(tmp / "does_not_exist")
    for tail, body in (("ingest/audio", {"input_dir": missing}),
                       ("ingest/pairs", {"targets_dir": missing, "control_dirs": [missing]}),
                       ("ingest/refs", {"targets_dir": missing, "refs_dir": missing})):
        response = c.post(_url(tail), json=body)
        assert response.status_code in (422, 500), tail
        assert "does_not_exist" not in response.get_data(as_text=True), tail
    assert c.post(_url("ingest/pairs"), json={"targets_dir": missing,
                                              "control_dirs": []}).status_code == 400
    assert c.post(_url("ingest/audio", slug="nope"), json={}).status_code == 404


def test_recaption_validates_and_previews_without_a_model(client, monkeypatch) -> None:
    c, ops, _ = client
    seen: list[dict] = []

    def fake(slug, profile, **kw):
        seen.append({"profile": profile, **kw})
        return {"captioned": [], "skipped": {"reviewed": 2}, "failed": [],
                "captioned_count": 0}

    monkeypatch.setattr(ops, "recaption_job", fake)
    profile = ops.list_caption_profiles()["profiles"][0]["id"]

    assert c.post(_url("recaption"), json={"profile": "nope"}).status_code == 400
    assert c.post(_url("recaption"), json={"profile": profile, "limit": 0}).status_code == 400
    preview = c.post(_url("recaption"), json={"profile": profile, "dry_run": True,
                                              "limit": 3})
    assert preview.status_code == 200 and seen[0]["dry_run"] is True and seen[0]["limit"] == 3

    started = c.post(_url("recaption"), json={"profile": profile})
    assert started.status_code == 202
    assert _wait(c, started.get_json()["data"]["id"])["state"] == "done"
    assert seen[1]["dry_run"] is False


def test_audio_run_is_one_at_a_time_and_hides_error_detail(client, monkeypatch) -> None:
    import threading
    c, ops, tmp = client
    release = threading.Event()

    def slow(slug, **_kw):
        release.wait(5)
        return {"analyzed": 1, "proposed": 2, "failed": []}

    def broken(slug, **_kw):
        raise ops.DatasetOpError(f"GPU is busy: 1 GB free ({tmp})")

    monkeypatch.setattr(ops, "audio_analyze", slow)
    monkeypatch.setattr(ops, "audio_transcribe", broken)

    assert c.post(_url("audio/run"), json={"step": "train"}).status_code == 400
    first = c.post(_url("audio/run"), json={"step": "analyze"})
    try:
        assert first.status_code == 202
        assert c.post(_url("audio/run"), json={"step": "analyze"}).status_code == 429
    finally:
        release.set()
    done = _wait(c, first.get_json()["data"]["id"])
    assert done["state"] == "done" and done["result"]["proposed"] == 2

    failed = _wait(c, c.post(_url("audio/run"),
                             json={"step": "transcribe"}).get_json()["data"]["id"])
    assert failed["state"] == "error" and "GPU is busy" in failed["message"]
    assert str(tmp) not in failed["message"]
    assert c.get(_url("runs/status?id=nope")).status_code == 404


def test_export_report_endpoint_only_reads_this_jobs_exports(client) -> None:
    import shutil
    c, _ops, tmp = client
    shutil.copytree(FIXTURES / "video", tmp / "exports" / SLUG / "cull-dataset_1")
    shutil.copytree(FIXTURES / "image", tmp / "elsewhere")
    (tmp / "exports" / SLUG / "not_an_export").mkdir()

    ok = c.get(_url("export/report?name=cull-dataset_1&clip_rule=minimax_h3"))

    assert ok.status_code == 200 and ok.get_json()["data"]["kind"] == "video"
    assert c.get(_url("export/report?name=not_an_export")).status_code == 422
    for name in ("", "..", "../../elsewhere", "missing", "cull-dataset_1/data"):
        assert c.get(_url("export/report"), query_string={"name": name}).status_code == 404


def test_mcp_prep_tools(tmp_path) -> None:
    pytest.importorskip("mcp")
    import mcp_server
    names = set(mcp_server.list_tool_names())
    assert {"cull_report_dataset", "cull_split_audio", "cull_split_scenes"} <= names
    report = json.loads(mcp_server.dispatch(
        "cull_report_dataset", {"export_dir": str(FIXTURES / "music")})[0].text)
    assert report["kind"] == "music"
    assert mcp_server.is_error_result(
        mcp_server.dispatch("cull_report_dataset", {"export_dir": str(tmp_path)})) is True
    assert mcp_server.is_error_result(mcp_server.dispatch(
        "cull_split_audio", {"input": str(tmp_path / "x.wav"),
                             "out_dir": str(tmp_path / "o"), "noise_db": "loud"})) is True


@pytest.mark.parametrize("tail", ["ingest/audio", "ingest/pairs", "ingest/refs"])
@pytest.mark.parametrize("addr", ["192.168.1.20", "10.0.0.5", "::ffff:192.168.1.20", ""])
def test_folder_ingest_is_refused_for_other_machines(client, tail, addr) -> None:
    c, ops, tmp = client
    _wav(tmp / "in" / "a.wav")
    body = {"input_dir": str(tmp / "in"), "targets_dir": str(tmp / "in"),
            "control_dirs": [str(tmp / "in")], "refs_dir": str(tmp / "in")}

    response = c.post(_url(tail), json=body, environ_base={"REMOTE_ADDR": addr})

    assert response.status_code == 403
    assert ops.audio_tracks(SLUG)["track_count"] == 0


# -- audio trainer rules ------------------------------------------------------

def test_every_audio_rule_names_its_source_and_pin() -> None:
    import audio_trainer_rules as rules
    assert {r.kind for r in rules.RULES} == {"music", "speech"}
    for rule in rules.RULES:
        assert rule.confirmed_in and ":" in rule.source, rule.id
        assert (rule.max_clip_s is None) or rule.over_max, rule.id


def test_speech_fit_counts_long_clips_and_the_kokoro_minimum() -> None:
    import audio_trainer_rules as rules

    fit = {e["trainer"]: e for e in rules.fit(
        "speech", {"a": 5.0, "b": 25.0, "c": 45.0}, distinct_texts=3)}

    assert fit["qwen3_tts"]["over_max_ids"] == ["c"] and fit["qwen3_tts"]["over_max"] == "dropped"
    assert fit["kokoro_voice"]["over_max_ids"] == ["b", "c"]
    assert fit["kokoro_voice"]["meets_min_items"] is False
    assert fit["voxcpm2"]["over_max_count"] == 0 and fit["voxcpm2"]["unverified"]
    assert rules.fit("speech", {str(n): 4.0 for n in range(12)},
                     distinct_texts=12)[2]["meets_min_items"] is True


def test_report_includes_trainer_fit_for_audio_only() -> None:
    import dataset_report
    music = dataset_report.report_export(FIXTURES / "music")
    speech = dataset_report.report_export(FIXTURES / "speech")
    assert [e["trainer"] for e in music["trainer_fit"]] == ["ace_step_15", "yue2"]
    assert "rejects kind=speech" in speech["trainer_fit_note"]
    assert "trainer_fit" not in dataset_report.report_export(FIXTURES / "image")
    assert "Kokoro" in dataset_report.render_text(speech)


# -- loader conformance (comparison logic only; the trainers are not in CI) ----

def _conformance():
    tools = Path(__file__).resolve().parent.parent / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    import loader_conformance
    return loader_conformance


def test_conformance_expected_items_are_the_train_split_only() -> None:
    lc = _conformance()
    kind, items = lc.expected_items(FIXTURES / "image")
    assert kind == "image" and [i["id"] for i in items] == ["img_a", "img_b"]
    assert items[0]["caption"].startswith("cullfx, ")


def test_conformance_passes_when_the_loader_matches_the_manifest() -> None:
    lc = _conformance()
    _kind, expected = lc.expected_items(FIXTURES / "image_edit")
    probe = {"items": [{"path": "x\\data\\EDIT_A.png",
                        "caption": expected[0]["caption"] + "\n",
                        "control_paths": ["x/control_1/edit_a.png"]}]}
    assert lc.compare(expected, probe, check_controls=True) == []


def test_conformance_reports_every_kind_of_mismatch() -> None:
    lc = _conformance()
    _kind, expected = lc.expected_items(FIXTURES / "image_edit")
    wrong = {"items": [{"path": "data/edit_a.png", "caption": "", "control_paths": []},
                       {"path": "val/data/stray.png", "caption": "x"}],
             "discovered_but_not_yielded": ["data/short.mp4"],
             "images_skipped_no_caption": ["data/bare.png"]}

    problems = "\n".join(lc.compare(expected, wrong, check_controls=True))

    for needle in ("caption differs", "control image was not paired", "stray: loaded by",
                   "short: found but not yielded", "bare: silently skipped"):
        assert needle in problems, needle
    assert lc.compare(expected, {"items": []}, check_controls=True) == [
        "edit_a: in the manifest but the trainer did not load it"]
    assert lc.compare(expected, {"error": "ValueError: boom"}, check_controls=True) == [
        "loader raised: ValueError: boom"]


def test_conformance_needs_a_trainer_and_a_real_export(tmp_path, capsys) -> None:
    lc = _conformance()
    with pytest.raises(SystemExit):
        lc.main([str(FIXTURES / "image")])
    assert lc.main([str(tmp_path), "--musubi", "x", "--musubi-python", "y"]) == 2
