"""Tests for the dataset-preparation operations and the CLI / MCP surfaces on
top of them: caption profiles, re-captioning and edit-pair ingest.

Runnable:
    pytest tests/test_dataset_ops.py -q
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pytest
from PIL import Image

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

SLUG = "dsops"


class FakeCaptioner:
    model = "fake-vlm"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, images: Sequence[Path], instruction: str, schema: dict[str, Any]) -> Any:
        self.calls += 1
        return {"caption": "a red square"}


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated data dir with one job; returns ``(dataset_ops, job_config, tmp_path)``."""
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PIPELINE_QUEUE", str(tmp_path / "queue"))
    monkeypatch.setenv("PIPELINE_SORTED", str(tmp_path / "sorted"))
    monkeypatch.delenv("PIPELINE_SLUG", raising=False)
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    import categories
    monkeypatch.setattr(categories, "ACTIVE_PATH", tmp_path / "cull_categories.json")
    monkeypatch.setattr(categories, "_cache", None, raising=False)
    monkeypatch.setattr(categories, "_cache_mtime", 0.0, raising=False)
    import job_config
    importlib.reload(job_config)
    import dataset_ops
    job_config.create_job(SLUG)
    return dataset_ops, job_config, tmp_path


def _png(path: Path, colour: str = "red") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), colour).save(path, format="PNG")
    return path


def _sorted_image(name: str, caption: str | None = None) -> Path:
    import categories
    import paths
    image = _png(paths.sorted_dir(SLUG) / categories.get_categories()[0] / "civitai" / name)
    if caption is not None:
        image.with_suffix(".txt").write_text(caption, encoding="utf-8")
    return image


def _pair_folders(tmp_path: Path) -> tuple[Path, Path]:
    targets, controls = tmp_path / "after", tmp_path / "before"
    for stem in ("a", "b"):
        _png(targets / f"{stem}.png", "blue")
        _png(controls / f"{stem}.png", "red")
    _png(targets / "lonely.png", "blue")
    (targets / "a.txt").write_text("make it blue", encoding="utf-8")
    return targets, controls


# ── caption profiles ─────────────────────────────────────────────────────────


def test_list_caption_profiles_covers_the_table_and_filters_by_kind(env) -> None:
    ops, _jc, _ = env
    import caption_profiles

    everything = ops.list_caption_profiles()
    music = ops.list_caption_profiles("music")

    assert [p["id"] for p in everything["profiles"]] == list(caption_profiles.PROFILES)
    assert [p["id"] for p in music["profiles"]] == ["ace_step_15", "ace_step_xl", "yue2"]
    assert "not proof" in everything["note"]
    assert json.dumps(everything)


def test_list_caption_profiles_rejects_unknown_kind(env) -> None:
    ops, _jc, _ = env

    with pytest.raises(ops.DatasetOpError, match="kind must be one of"):
        ops.list_caption_profiles("bogus")


# ── recaption ────────────────────────────────────────────────────────────────


def test_recaption_job_captions_in_place(env) -> None:
    ops, _jc, _ = env
    image = _sorted_image("one.png")
    captioner = FakeCaptioner()

    report = ops.recaption_job(SLUG, "flux1", captioner=captioner)

    assert report["slug"] == SLUG and report["captioned_count"] == 1
    assert image.with_suffix(".txt").read_text(encoding="utf-8") == "a red square"


def test_recaption_dry_run_needs_no_model_call(env) -> None:
    ops, _jc, _ = env
    _sorted_image("one.png")
    captioner = FakeCaptioner()

    report = ops.recaption_job(SLUG, "flux1", captioner=captioner, dry_run=True)

    assert report["dry_run"] is True and captioner.calls == 0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"slug": "nope", "profile": "flux1"}, "unknown job"),
        ({"slug": "Bad Slug", "profile": "flux1"}, "invalid job slug"),
        ({"slug": SLUG, "profile": "nope"}, "unknown caption profile"),
        ({"slug": SLUG, "profile": "yue2"}, "images and video only"),
        ({"slug": SLUG, "profile": "flux1", "limit": 0}, "limit must be"),
        ({"slug": SLUG, "profile": "flux1", "base_url": "http://x"}, "both base_url and model"),
    ],
)
def test_recaption_job_rejects_bad_requests(env, kwargs: dict[str, Any], match: str) -> None:
    ops, _jc, _ = env
    slug, profile = kwargs.pop("slug"), kwargs.pop("profile")

    with pytest.raises(ops.DatasetOpError, match=match):
        ops.recaption_job(slug, profile, **kwargs)


def test_recaption_without_a_configured_model_explains(env) -> None:
    ops, jc, _ = env
    job = jc.get_job(SLUG)
    job = jc.set_override(job, "vision.workers", [
        {"id": "w", "name": "w", "provider": "lmstudio",
         "base_url": "http://127.0.0.1:1234", "model": "", "api_key": "", "enabled": True}])
    jc.save_job(job)

    with pytest.raises(ops.DatasetOpError, match="model"):
        ops.recaption_job(SLUG, "flux1")


def test_recaption_uses_an_explicit_endpoint_when_given(env, monkeypatch) -> None:
    ops, _jc, _ = env
    _sorted_image("one.png")
    seen: dict[str, Any] = {}

    class _Resp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return {"choices": [{"message": {"content": '{"caption": "from server"}'}}]}

    import requests

    def fake_post(url: str, **kwargs: Any) -> _Resp:
        seen["url"] = url
        seen["model"] = kwargs["json"]["model"]
        return _Resp()

    monkeypatch.setattr(requests, "post", fake_post)

    report = ops.recaption_job(SLUG, "flux1", base_url="http://127.0.0.1:9", model="m")

    assert seen == {"url": "http://127.0.0.1:9/v1/chat/completions", "model": "m"}
    assert report["model"] == "m" and report["captioned_count"] == 1


# ── edit-pair ingest ─────────────────────────────────────────────────────────


def test_ingest_edit_pairs_queues_matches_and_reports_the_rest(env) -> None:
    ops, _jc, tmp_path = env
    import edit_pairs
    import paths
    targets, controls = _pair_folders(tmp_path)
    before = sorted(p.name for p in targets.iterdir()) + sorted(p.name for p in controls.iterdir())

    report = ops.ingest_edit_pairs(SLUG, targets, [controls])

    queue = paths.queue_dir(SLUG) / "edit_pairs"
    assert report["queue_dir"] == str(queue)
    assert report["ingested_count"] == 2
    assert report["unmatched_count"] == 1 and "lonely" in json.dumps(report["unmatched"])
    assert edit_pairs.is_pair(queue / "a.png") and edit_pairs.is_pair(queue / "b.png")
    assert edit_pairs.read_instruction(queue / "a.png") == "make it blue"
    assert not (queue / "lonely.png").exists()
    after = sorted(p.name for p in targets.iterdir()) + sorted(p.name for p in controls.iterdir())
    assert after == before


@pytest.mark.parametrize("source", ["../escape", "Has Space", "", "a/b", "x" * 65])
def test_ingest_rejects_unsafe_source_names(env, source: str) -> None:
    ops, _jc, tmp_path = env
    targets, controls = _pair_folders(tmp_path)

    with pytest.raises(ops.DatasetOpError, match="source must match"):
        ops.ingest_edit_pairs(SLUG, targets, [controls], source=source)


def test_ingest_missing_folder_is_a_clean_error(env) -> None:
    ops, _jc, tmp_path = env

    with pytest.raises(ops.DatasetOpError):
        ops.ingest_edit_pairs(SLUG, tmp_path / "nope", [tmp_path / "nope2"])


# ── CLI ──────────────────────────────────────────────────────────────────────


@pytest.fixture()
def cli(env):
    import cull_cli
    importlib.reload(cull_cli)
    return cull_cli


def test_cli_caption_profiles_json(cli, capsys) -> None:
    rc = cli.main(["caption", "profiles", "--kind", "speech", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert [p["id"] for p in payload["profiles"]] == ["transcript"]


def test_cli_caption_run_dry_run_lists_targets(cli, capsys, env) -> None:
    ops, jc, _ = env
    _sorted_image("one.png")
    job = jc.get_job(SLUG)
    job = jc.set_override(job, "vision.workers", [
        {"id": "w", "name": "w", "provider": "lmstudio",
         "base_url": "http://127.0.0.1:1234", "model": "some-vlm", "api_key": "", "enabled": True}])
    jc.save_job(job)

    rc = cli.main(["caption", "run", "--job", SLUG, "--profile", "z_image", "--dry-run", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["dry_run"] is True and payload["captioned_count"] == 1
    assert payload["model"] == "some-vlm"


def test_cli_caption_run_bad_profile_is_exit_5(cli, capsys) -> None:
    rc = cli.main(["caption", "run", "--job", SLUG, "--profile", "nope", "--json"])

    assert rc == 5
    assert "unknown caption profile" in json.loads(capsys.readouterr().out)["error"]


def test_cli_pairs_ingest(cli, capsys, env) -> None:
    _ops, _jc, tmp_path = env
    targets, controls = _pair_folders(tmp_path)

    rc = cli.main(["pairs", "ingest", "--job", SLUG, "--targets", str(targets),
                   "--controls", str(controls), "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["ingested_count"] == 2 and payload["ok"] is False


def test_cli_bare_group_prints_help_and_fails(cli, capsys) -> None:
    assert cli.main(["caption"]) == 2
    assert "profiles" in capsys.readouterr().err


# ── MCP ──────────────────────────────────────────────────────────────────────


@pytest.fixture()
def mcp(env):
    pytest.importorskip("mcp")  # tool envelopes need the SDK types
    import mcp_server
    importlib.reload(mcp_server)
    return mcp_server


def _payload(result: Any) -> dict[str, Any]:
    block = result[0] if isinstance(result, list) else result.content[0]
    return json.loads(block.text)


def test_mcp_dataset_tools_are_registered_with_strict_schemas(mcp) -> None:
    names = {"cull_list_caption_profiles", "cull_recaption", "cull_ingest_edit_pairs"}

    assert names <= set(mcp.list_tool_names())
    for name in names:
        schema = mcp.TOOLS[name][2]
        assert schema["type"] == "object" and schema["additionalProperties"] is False


def test_mcp_list_caption_profiles(mcp) -> None:
    payload = _payload(mcp.dispatch("cull_list_caption_profiles", {"kind": "music"}))

    assert [p["id"] for p in payload["profiles"]] == ["ace_step_15", "ace_step_xl", "yue2"]


def test_mcp_recaption_error_is_an_error_envelope(mcp) -> None:
    result = mcp.dispatch("cull_recaption", {"slug": SLUG, "profile": "nope"})

    assert mcp.is_error_result(result) is True
    assert "unknown caption profile" in _payload(result)["error"]


def test_mcp_ingest_edit_pairs(mcp, env) -> None:
    _ops, _jc, tmp_path = env
    targets, controls = _pair_folders(tmp_path)

    payload = _payload(mcp.dispatch("cull_ingest_edit_pairs", {
        "slug": SLUG, "targets_dir": str(targets), "control_dirs": [str(controls)]}))

    assert payload["ingested_count"] == 2 and payload["unmatched_count"] == 1


def test_mcp_ingest_rejects_non_list_controls(mcp) -> None:
    result = mcp.dispatch("cull_ingest_edit_pairs", {
        "slug": SLUG, "targets_dir": "x", "control_dirs": "y"})

    assert mcp.is_error_result(result) is True


# ── scene split ──────────────────────────────────────────────────────────────


def _two_scene_clip(path: Path) -> Path:
    import subprocess

    import media_probe
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        media_probe.ffmpeg_path(), "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:size=64x64:rate=24:duration=2",
        "-f", "lavfi", "-i", "color=c=blue:size=64x64:rate=24:duration=3",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True, capture_output=True)
    return path


def _have_ffmpeg() -> bool:
    import media_probe
    return bool(media_probe.ffmpeg_path() and media_probe.ffprobe_path())


@pytest.mark.skipif(not _have_ffmpeg(), reason="ffmpeg + ffprobe not available")
def test_split_scenes_writes_clips_and_records_and_leaves_the_source_alone(env, cli, capsys) -> None:
    ops, _jc, tmp_path = env
    source = _two_scene_clip(tmp_path / "videos" / "two.mp4")
    before = source.read_bytes()

    rc = cli.main(["clips", "split", "--input", str(source.parent),
                   "--out", str(tmp_path / "scenes"), "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert rc == 0 and payload["ok"] is True and payload["clip_count"] == 2
    assert [c["clip"] for c in payload["clips"]] == ["two_s01.mp4", "two_s02.mp4"]
    assert all(c["source"] == "two.mp4" for c in payload["clips"])
    assert sorted(p.name for p in (tmp_path / "scenes").iterdir()) == [
        "two_s01.clip.json", "two_s01.mp4", "two_s02.clip.json", "two_s02.mp4"]
    assert source.read_bytes() == before


def test_split_scenes_refuses_library_output_and_missing_input(env) -> None:
    ops, _jc, tmp_path = env
    import paths

    with pytest.raises(ops.DatasetOpError, match="outside the pipeline"):
        ops.split_scenes(tmp_path, paths.sorted_dir(SLUG) / "scenes")
    with pytest.raises(ops.DatasetOpError, match="existing video file or folder"):
        ops.split_scenes(tmp_path / "nope.mp4", tmp_path / "out")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ops.DatasetOpError, match="no video files"):
        ops.split_scenes(tmp_path / "empty", tmp_path / "out")
