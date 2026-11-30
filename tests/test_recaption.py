"""Tests for ``recaption`` — captioning already-sorted items for a caption
profile without re-sorting them. The model is always a fake: these tests prove
the plumbing, never model quality or trainer support.

Runnable:
    pytest tests/test_recaption.py -q
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pytest
from PIL import Image

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import caption_profiles as cp  # noqa: E402
import caption_provenance as prov  # noqa: E402
import recaption as rc  # noqa: E402

SLUG = "rcx"


class FakeCaptioner:
    """Returns canned answers and records every call."""

    model = "fake-vlm"

    def __init__(self, answer: Any = None) -> None:
        self.answer = {"caption": "a red square on white"} if answer is None else answer
        self.calls: list[tuple[list[Path], str, dict[str, Any]]] = []

    def complete(
        self, images: Sequence[Path], instruction: str, schema: dict[str, Any],
    ) -> Any:
        self.calls.append((list(images), instruction, schema))
        return self.answer(images) if callable(self.answer) else self.answer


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


def _add(
    root: Path, name: str, *, caption: str | None = None, source: str | None = None,
    reviewed: bool = False, category: str = "Keep",
) -> Path:
    folder = root / category / "civitai"
    folder.mkdir(parents=True, exist_ok=True)
    image = folder / name
    Image.new("RGB", (40, 24), "red").save(image, format="PNG")
    if caption is not None:
        image.with_suffix(".txt").write_text(caption, encoding="utf-8")
    if source is not None:
        prov.write_provenance(image, prov.CaptionProvenance(source=source, reviewed=reviewed))
    return image


def _run(captioner: FakeCaptioner, profile: str = "flux1", **opts: Any) -> dict[str, Any]:
    return rc.recaption_library(SLUG, profile, captioner, **opts).to_dict()


# ── Selection ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("caption", "source", "reviewed", "include_unreviewed", "expected"),
    [
        ("", "sidecar", False, False, None),
        ("  \n", "human", True, False, None),
        ("p", "source_prompt", False, False, None),
        ("p", "source_prompt", True, False, "reviewed"),
        ("c", "vlm", False, False, "already_captioned"),
        ("c", "sidecar", False, False, "user_caption"),
        ("c", "vlm", False, True, None),
        ("c", "sidecar", False, True, "user_caption"),
        ("c", "vlm", True, True, "reviewed"),
        ("c", "human", False, True, "human_caption"),
    ],
)
def test_skip_reason(
    caption: str, source: str, reviewed: bool, include_unreviewed: bool, expected: str | None,
) -> None:
    record = prov.CaptionProvenance(source=source, reviewed=reviewed)

    assert rc.skip_reason(caption, record, include_unreviewed=include_unreviewed) == expected


def test_uncaptioned_and_scraped_items_are_captioned_others_left_alone(sorted_root: Path) -> None:
    bare = _add(sorted_root, "bare.png")
    scraped = _add(sorted_root, "scraped.png", caption="masterpiece, 8k", source="source_prompt")
    human = _add(sorted_root, "human.png", caption="hand written", source="human", reviewed=True)
    auto = _add(sorted_root, "auto.png", caption="older model text", source="vlm")
    captioner = FakeCaptioner()

    report = _run(captioner)

    assert report["captioned"] == ["Keep/civitai/bare.png", "Keep/civitai/scraped.png"]
    assert report["skipped"] == {"already_captioned": 1, "human_caption": 1}
    assert report["failed"] == []
    assert [call[0] for call in captioner.calls] == [[bare], [scraped]]
    assert human.with_suffix(".txt").read_text(encoding="utf-8") == "hand written"
    assert auto.with_suffix(".txt").read_text(encoding="utf-8") == "older model text"


def test_new_caption_records_vlm_provenance_and_keeps_the_replaced_prompt(
    sorted_root: Path,
) -> None:
    scraped = _add(sorted_root, "scraped.png", caption="masterpiece, 8k", source="source_prompt")

    _run(FakeCaptioner(), profile="z_image")

    assert scraped.with_suffix(".txt").read_bytes() == b"a red square on white"
    assert prov.read_provenance(scraped) == prov.CaptionProvenance(
        source="vlm", profile="z_image", model="fake-vlm", reviewed=False,
        replaced_text="masterpiece, 8k")


def test_include_unreviewed_recaptions_model_and_unknown_captions(sorted_root: Path) -> None:
    _add(sorted_root, "auto.png", caption="older model text", source="vlm")
    _add(sorted_root, "legacy.png", caption="who knows")
    _add(sorted_root, "ok.png", caption="approved", source="vlm", reviewed=True)

    report = _run(FakeCaptioner(), include_unreviewed=True)

    assert report["captioned_count"] == 2
    assert report["skipped"] == {"reviewed": 1}


def test_items_are_never_moved_and_images_never_modified(sorted_root: Path) -> None:
    image = _add(sorted_root, "bare.png")
    before = hashlib.sha256(image.read_bytes()).hexdigest()

    _run(FakeCaptioner())

    assert hashlib.sha256(image.read_bytes()).hexdigest() == before
    assert sorted(p.name for p in image.parent.iterdir()) == [
        "bare.caption.json", "bare.png", "bare.txt"]


def test_dry_run_lists_targets_and_touches_nothing(sorted_root: Path) -> None:
    image = _add(sorted_root, "bare.png")
    captioner = FakeCaptioner()

    report = _run(captioner, dry_run=True)

    assert report["dry_run"] is True
    assert report["captioned"] == ["Keep/civitai/bare.png"]
    assert captioner.calls == []
    assert not image.with_suffix(".txt").exists()


def test_limit_caps_model_calls(sorted_root: Path) -> None:
    for index in range(5):
        _add(sorted_root, f"img{index}.png")
    captioner = FakeCaptioner()

    report = _run(captioner, limit=2)

    assert len(captioner.calls) == 2
    assert report["captioned_count"] == 2
    assert report["skipped"] == {"over_limit": 3}


def test_videos_are_skipped_not_captioned(sorted_root: Path) -> None:
    (sorted_root / "Keep" / "civitai").mkdir(parents=True)
    (sorted_root / "Keep" / "civitai" / "clip.mp4").write_bytes(b"\x00")

    report = _run(FakeCaptioner())

    assert report["skipped"] == {"not_an_image": 1}
    assert report["captioned"] == []


# ── Model failures are reported per item, never written ──────────────────────


@pytest.mark.parametrize("answer", [{"caption": ""}, {"caption": "  "}, {"other": "x"}, {"caption": 7}])
def test_unusable_answers_fail_the_item_without_writing(sorted_root: Path, answer: Any) -> None:
    image = _add(sorted_root, "bare.png")

    report = _run(FakeCaptioner(answer))

    assert report["captioned"] == []
    assert report["failed"][0]["item"] == "Keep/civitai/bare.png"
    assert not image.with_suffix(".txt").exists()
    assert prov.read_provenance(image) is None


def test_model_returning_nothing_fails_the_item_and_the_run_continues(sorted_root: Path) -> None:
    _add(sorted_root, "a.png")
    _add(sorted_root, "b.png")
    captioner = FakeCaptioner(
        lambda images: None if images[0].name == "a.png" else {"caption": "fine"})

    report = _run(captioner)

    assert [f["item"] for f in report["failed"]] == ["Keep/civitai/a.png"]
    assert report["captioned"] == ["Keep/civitai/b.png"]


def test_a_failed_recaption_keeps_the_existing_prompt(sorted_root: Path) -> None:
    scraped = _add(sorted_root, "scraped.png", caption="masterpiece, 8k", source="source_prompt")

    _run(FakeCaptioner({"caption": ""}))

    assert scraped.with_suffix(".txt").read_text(encoding="utf-8") == "masterpiece, 8k"
    assert prov.read_provenance(scraped).source == "source_prompt"


# ── Profiles ─────────────────────────────────────────────────────────────────


def test_instruction_carries_the_profile_style_and_limit() -> None:
    tags = rc.build_instruction(cp.get_profile("sdxl"))
    prose = rc.build_instruction(cp.get_profile("flux1"))

    assert "Comma-separated tags" in tags and "77 tokens" in tags
    assert "plain descriptive prose" in prose and "512 tokens" in prose
    assert "Do not invent" in prose
    assert "tokens" not in rc.build_instruction(cp.get_profile("qwen_image_21"))


def test_schema_is_strict_and_matches_the_layout() -> None:
    plain = rc.build_schema(cp.get_profile("flux1"))
    ideogram = rc.build_schema(cp.get_profile("ideogram4"))

    assert plain["required"] == ["caption"] and plain["additionalProperties"] is False
    assert ideogram["required"] == [
        "high_level_description", "style_description", "compositional_deconstruction"]


def test_ideogram_profile_writes_valid_json_without_a_trigger(sorted_root: Path) -> None:
    image = _add(sorted_root, "bare.png")
    answer = {"high_level_description": "a poster", "style_description": "flat",
              "compositional_deconstruction": "centred"}

    _run(FakeCaptioner(answer), profile="ideogram4")

    assert json.loads(image.with_suffix(".txt").read_text(encoding="utf-8")) == answer


def test_ideogram_answer_missing_a_key_fails(sorted_root: Path) -> None:
    _add(sorted_root, "bare.png")

    report = _run(FakeCaptioner({"high_level_description": "a poster"}), profile="ideogram4")

    assert report["failed"] and report["captioned"] == []


@pytest.mark.parametrize(
    ("profile", "match"),
    [("nope", "unknown caption profile"), ("ace_step_15", "images and video only"),
     ("transcript", "images and video only")],
)
def test_non_image_or_unknown_profiles_are_refused(
    sorted_root: Path, profile: str, match: str,
) -> None:
    with pytest.raises(rc.RecaptionError, match=match):
        _run(FakeCaptioner(), profile=profile)


def test_recaptioned_library_exports_with_vlm_provenance(sorted_root: Path, tmp_path: Path) -> None:
    import cull_dataset
    import export_profiles
    _add(sorted_root, "scraped.png", caption="masterpiece, 8k", source="source_prompt")
    _run(FakeCaptioner(), profile="z_image")

    export_profiles.export_dataset(
        SLUG, "cull-dataset", tmp_path / "out", caption_profile="z_image", trigger_word="trg")

    item = cull_dataset.load_manifest(tmp_path / "out")["items"][0]
    assert (item["caption_source"], item["reviewed"]) == ("vlm", False)
    assert (tmp_path / "out" / "data" / "scraped.txt").read_text(
        encoding="utf-8") == "trg, a red square on white"


# ── OpenAI-compatible captioner ──────────────────────────────────────────────


class _Response:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self._payload, self.status_code = payload, status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._payload


def _chat(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


def test_openai_captioner_sends_schema_and_image_without_following_redirects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests
    image = tmp_path / "big.png"
    Image.new("RGB", (4000, 2000), "blue").save(image, format="PNG")
    seen: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _Response:
        seen.update(url=url, **kwargs)
        return _Response(_chat('{"caption": "a blue field"}'))

    monkeypatch.setattr(requests, "post", fake_post)
    captioner = rc.OpenAICompatCaptioner("http://127.0.0.1:1234/", "vlm-x", api_key="k")

    answer = captioner.complete([image], "describe", rc.build_schema(cp.get_profile("flux1")))

    assert answer == {"caption": "a blue field"}
    assert seen["url"] == "http://127.0.0.1:1234/v1/chat/completions"
    assert seen["allow_redirects"] is False
    assert seen["headers"] == {"Authorization": "Bearer k"}
    body = seen["json"]
    assert body["model"] == "vlm-x"
    assert body["response_format"]["json_schema"]["strict"] is True
    text, picture = body["messages"][0]["content"]
    assert text == {"type": "text", "text": "describe"}
    assert picture["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_encode_image_downscales(tmp_path: Path) -> None:
    import base64
    import io
    image = tmp_path / "big.png"
    Image.new("RGB", (4000, 2000), "blue").save(image, format="PNG")

    with Image.open(io.BytesIO(base64.b64decode(rc.encode_image(image)))) as decoded:
        assert decoded.size == (1024, 512)


@pytest.mark.parametrize(
    "response",
    [_Response({}, 500), _Response({"choices": []}), _Response(_chat("not json")),
     _Response(_chat("[1, 2]"))],
)
def test_openai_captioner_returns_none_on_any_bad_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response: _Response,
) -> None:
    import requests
    image = tmp_path / "a.png"
    Image.new("RGB", (8, 8), "blue").save(image, format="PNG")
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: response)

    assert rc.OpenAICompatCaptioner("http://x", "m").complete([image], "i", {}) is None


def test_openai_captioner_returns_none_when_the_server_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests
    image = tmp_path / "a.png"
    Image.new("RGB", (8, 8), "blue").save(image, format="PNG")

    def refuse(url: str, **kwargs: Any) -> None:
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "post", refuse)

    assert rc.OpenAICompatCaptioner("http://x", "m").complete([image], "i", {}) is None


def test_captioner_from_fleet_picks_first_enabled_worker_with_a_model() -> None:
    fleet = [
        {"base_url": "http://a", "model": "m-a", "enabled": False},
        {"base_url": "http://b", "model": "", "enabled": True},
        {"base_url": "http://c", "model": "m-c", "api_key": "k", "enabled": True},
    ]

    captioner = rc.captioner_from_fleet(fleet)

    assert (captioner.base_url, captioner.model, captioner.api_key) == ("http://c", "m-c", "k")


def test_captioner_from_fleet_without_a_usable_worker_explains() -> None:
    with pytest.raises(rc.RecaptionError, match="model"):
        rc.captioner_from_fleet([{"base_url": "http://b", "model": "", "enabled": True}])


# ── Edit-instruction drafts (both images, review required) ───────────────────


def _add_pair(root: Path, tmp_path: Path, name: str, *, instruction: str | None = None) -> Path:
    import edit_pairs
    target = _add(root, name)
    before = tmp_path / "before" / name
    before.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 24), "green").save(before, format="PNG")
    edit_pairs.write_pair(target, [before], instruction=instruction)
    return target


def test_edit_profile_sends_source_then_result_and_writes_an_unreviewed_draft(
    sorted_root: Path, tmp_path: Path,
) -> None:
    import edit_pairs
    target = _add_pair(sorted_root, tmp_path, "edit.png")
    _add(sorted_root, "plain.png")
    captioner = FakeCaptioner({"caption": "Make the square blue."})

    report = _run(captioner, profile="qwen_image_edit")

    (call,) = captioner.calls
    assert call[0] == [edit_pairs.read_pair(target).controls[0], target]
    assert call[1].startswith("You are given two images: the FIRST is the source")
    assert "imperative sentence" in call[1]
    assert report["captioned"] == ["Keep/civitai/edit.png"]
    assert report["skipped"] == {"not_an_edit_pair": 1}
    assert edit_pairs.read_instruction(target) == "Make the square blue."
    record = prov.read_provenance(target)
    assert (record.source, record.reviewed, record.profile) == ("vlm", False, "qwen_image_edit")


def test_draft_instruction_is_refused_by_export_until_reviewed(
    sorted_root: Path, tmp_path: Path,
) -> None:
    import cull_dataset
    import export_profiles
    target = _add_pair(sorted_root, tmp_path, "edit.png")
    _run(FakeCaptioner({"caption": "Make the square blue."}), profile="qwen_image_edit")

    with pytest.raises(cull_dataset.DatasetContractError) as excinfo:
        export_profiles.export_dataset(SLUG, "cull-dataset", tmp_path / "a", kind="image_edit")
    assert excinfo.value.item_ids == ("edit",)

    prov.mark_reviewed(target, edited=False)
    export_profiles.export_dataset(SLUG, "cull-dataset", tmp_path / "b", kind="image_edit")
    item = cull_dataset.load_manifest(tmp_path / "b")["items"][0]
    assert (item["caption_source"], item["reviewed"]) == ("vlm", True)


def test_plain_profile_never_overwrites_an_edit_instruction(
    sorted_root: Path, tmp_path: Path,
) -> None:
    import edit_pairs
    target = _add_pair(sorted_root, tmp_path, "edit.png")
    captioner = FakeCaptioner()

    report = _run(captioner, profile="flux1", include_unreviewed=True)

    assert captioner.calls == []
    assert report["skipped"] == {"edit_pair": 1}
    assert edit_pairs.read_instruction(target) == ""


def test_pair_with_a_missing_source_image_fails_the_item(sorted_root: Path, tmp_path: Path) -> None:
    import edit_pairs
    target = _add_pair(sorted_root, tmp_path, "edit.png")
    edit_pairs.read_pair(target).controls[0].unlink()
    captioner = FakeCaptioner({"caption": "Make it blue."})

    report = _run(captioner, profile="qwen_image_edit")

    assert captioner.calls == []
    assert report["failed"][0]["item"] == "Keep/civitai/edit.png"
    assert "control_1" in report["failed"][0]["reason"]


def test_unrecorded_caption_is_unknown_not_a_user_caption() -> None:
    record = prov.CaptionProvenance(source="sidecar")

    assert rc.skip_reason("c", record, include_unreviewed=False, recorded=False) \
        == "already_captioned"
    assert rc.skip_reason("c", record, include_unreviewed=True, recorded=False) is None


def test_recorded_user_caption_is_never_replaced(sorted_root: Path) -> None:
    mine = _add(sorted_root, "mine.png", caption="my own dataset caption", source="sidecar")
    captioner = FakeCaptioner()

    report = _run(captioner, include_unreviewed=True)

    assert captioner.calls == [] and report["skipped"] == {"user_caption": 1}
    assert mine.with_suffix(".txt").read_text(encoding="utf-8") == "my own dataset caption"


def test_caption_write_is_atomic_and_leaves_no_temp_file(sorted_root: Path) -> None:
    image = _add(sorted_root, "bare.png")

    _run(FakeCaptioner())

    assert not list(image.parent.glob("*.tmp"))
