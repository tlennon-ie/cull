"""Tests for ``caption_profiles`` (the per-model table) and ``caption_layouts``
(rendering + validating sidecar text per layout, including trigger placement
and JSON validity).

Runnable:
    pytest tests/test_caption_layouts.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import caption_layouts as cl  # noqa: E402
import caption_profiles as cp  # noqa: E402
import cull_dataset as cd  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cull_dataset"
TRG = "zxq"


def _codes(issues: list[cd.Issue], severity: str) -> set[str]:
    return {issue.code for issue in issues if issue.severity == severity}


def _check(profile_id: str, text: str, trigger: str = TRG) -> list[cd.Issue]:
    return cl.validate_sidecar(cp.get_profile(profile_id), text, trigger, item_id="it")


# ── Profile table ────────────────────────────────────────────────────────────


def test_table_is_internally_consistent() -> None:
    for profile in cp.PROFILES.values():
        assert cd.CAPTION_PROFILE_RE.match(profile.id), profile.id
        assert profile.style in cp.STYLES, profile.id
        assert profile.style in cp.STYLE_GUIDANCE, profile.id
        assert profile.layout in cp.LAYOUTS, profile.id
        assert profile.over_limit in cp.OVER_LIMIT, profile.id
        assert profile.kinds and set(profile.kinds) <= set(cd.KINDS), profile.id
        assert profile.token_limit is None or profile.token_limit > 0, profile.id


@pytest.mark.parametrize(
    ("profile_id", "limit"),
    [("sdxl", 77), ("sd15", 77), ("hidream", 128), ("lumina2", 256), ("framepack", 256),
     ("flux1", 512), ("flux2", 512), ("z_image", 512), ("krea2", 512), ("chroma", 512),
     ("wan", 512), ("minimax_h3", 512), ("anima", 512), ("qwen_image", 1024),
     ("ltx2", 1024), ("hunyuan_video_15", 1024), ("mage_flow", 2048), ("ideogram4", 2048),
     ("moss_image", 4096), ("flux3", 8192), ("ace_step_15", 190)],
)
def test_token_limits_match_the_brief(profile_id: str, limit: int) -> None:
    assert cp.get_profile(profile_id).token_limit == limit


@pytest.mark.parametrize("profile_id", ["qwen_image_21", "yue2", "fibo2", "qwen_image_edit"])
def test_unverified_limits_stay_unknown(profile_id: str) -> None:
    profile = cp.get_profile(profile_id)

    assert profile.token_limit is None
    assert "UNVERIFIED" in profile.note


def test_ideogram_refuses_over_limit_and_others_truncate() -> None:
    assert cp.get_profile("ideogram4").over_limit == "refuse"
    assert cp.get_profile("flux1").over_limit == "truncate"


def test_every_kind_has_a_default_profile_valid_for_it() -> None:
    for kind in cd.KINDS:
        default = cp.get_profile(cp.default_profile_for_kind(kind))
        assert kind in default.kinds
        assert default in cp.profiles_for_kind(kind)


def test_unknown_profile_raises_listing_choices() -> None:
    with pytest.raises(cp.UnknownCaptionProfile, match="z_image"):
        cp.get_profile("nope")


def test_only_transcript_refuses_a_trigger() -> None:
    refusing = [p.id for p in cp.PROFILES.values() if not p.takes_trigger]

    assert refusing == ["transcript"]


# ── plain ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a cat", f"{TRG}, a cat"),
        (f"{TRG}, a cat", f"{TRG}, a cat"),
        ("a cat,\n  on a mat\r\n", f"{TRG}, a cat, on a mat"),
        ("1girl, solo, brown_hair", f"{TRG}, 1girl, solo, brown_hair"),
        ("赤い四角 🟥", f"{TRG}, 赤い四角 🟥"),
    ],
)
def test_plain_puts_trigger_first_once(text: str, expected: str) -> None:
    rendered = cl.render(cp.get_profile("flux1"), cl.CaptionRecord(text=text), TRG)

    assert rendered == expected
    assert _check("flux1", rendered) == []


def test_plain_without_trigger_is_unchanged() -> None:
    assert cl.render(cp.get_profile("plain"), cl.CaptionRecord(text="a cat")) == "a cat"


def test_plain_empty_text_cannot_render() -> None:
    with pytest.raises(cl.CaptionRenderError, match="empty"):
        cl.render(cp.get_profile("plain"), cl.CaptionRecord(text="  \n"), TRG)


def test_empty_sidecar_is_an_error_in_every_layout() -> None:
    for profile in cp.PROFILES.values():
        issues = cl.validate_sidecar(profile, " \n", "", item_id="it")
        assert [(i.severity, i.code, i.item_id) for i in issues] == [
            ("error", "empty_caption", "it")], profile.id


def test_plain_missing_trigger_is_a_warning() -> None:
    issues = _check("flux1", "a cat")

    assert _codes(issues, "warning") == {"missing_trigger"}
    assert _codes(issues, "error") == set()


def test_too_long_is_a_warning_labelled_as_an_estimate() -> None:
    issues = _check("sdxl", f"{TRG}, " + ", ".join(f"tag{n}" for n in range(120)))

    (warning,) = [i for i in issues if i.code == "too_long"]
    assert warning.severity == "warning"
    assert "estimate" in warning.message and "77" in warning.message
    assert "silently cut" in warning.message


def test_no_length_warning_without_a_known_limit() -> None:
    assert _check("qwen_image_21", f"{TRG}, " + "word " * 5000) == []


def test_music_markup_in_a_plain_caption_is_a_wrong_layout_error() -> None:
    assert "wrong_layout" in _codes(_check("flux1", "<CAPTION>x</CAPTION>"), "error")
    assert "wrong_layout" in _codes(_check("flux1", "[Tags]\npop\n[Lyrics]\n[Verse]\nla"), "error")


def test_estimate_tokens_is_monotonic_and_zero_for_empty() -> None:
    assert cl.estimate_tokens("") == 0
    assert cl.estimate_tokens("a cat") < cl.estimate_tokens("a cat on a mat, at night")
    assert cl.estimate_tokens("x" * 400) >= 100


# ── ACE-Step ─────────────────────────────────────────────────────────────────

ACE_RECORD = cl.CaptionRecord(
    text="warm lo-fi with soft electric piano",
    lyrics="[Verse 1]\nla la la\n[Chorus]\noh oh",
    bpm=92, keyscale="C major", timesignature="4/4", duration_s=183.5, language="en",
)


def test_ace_step_trigger_goes_inside_caption_tag() -> None:
    text = cl.render(cp.get_profile("ace_step_15"), ACE_RECORD, TRG)

    fields = cl.parse_ace_step(text)
    assert fields["CAPTION"] == f"{TRG}, warm lo-fi with soft electric piano"
    assert fields == {
        "CAPTION": f"{TRG}, warm lo-fi with soft electric piano",
        "LYRICS": "[Verse 1]\nla la la\n[Chorus]\noh oh",
        "BPM": "92", "KEYSCALE": "C major", "TIMESIGNATURE": "4/4",
        "DURATION": "183.5", "LANGUAGE": "en",
    }
    assert text.startswith("<CAPTION>")
    assert _check("ace_step_15", text) == []


def test_ace_step_omits_unknown_fields_instead_of_inventing_them() -> None:
    text = cl.render(cp.get_profile("ace_step_xl"), cl.CaptionRecord(text="ambient pad"), TRG)

    assert text == f"<CAPTION>{TRG}, ambient pad</CAPTION>\n"
    assert _codes(_check("ace_step_xl", text), "warning") == {
        "missing_bpm", "missing_duration", "missing_lyrics"}


def test_ace_step_instrumental_only_when_flagged() -> None:
    record = cl.CaptionRecord(text="ambient pad", instrumental=True, duration_s=30)

    text = cl.render(cp.get_profile("ace_step_15"), record, "")

    assert "<LYRICS>[Instrumental]</LYRICS>" in text
    assert "lyrics_without_sections" not in _codes(_check("ace_step_15", text, ""), "warning")


def test_ace_step_untagged_text_is_an_error() -> None:
    issues = _check("ace_step_15", f"{TRG}, warm lo-fi")

    (error,) = [i for i in issues if i.severity == "error"]
    assert error.code == "wrong_layout" and "EMPTY prompt" in error.message


def test_ace_step_rejects_the_yue2_layout() -> None:
    yue2 = cl.render(cp.get_profile("yue2"), ACE_RECORD, TRG)

    assert "wrong_layout" in _codes(_check("ace_step_15", yue2), "error")


@pytest.mark.parametrize("tag", ["BPM", "DURATION"])
def test_ace_step_non_numeric_numbers_are_errors(tag: str) -> None:
    text = f"<CAPTION>{TRG}, x</CAPTION>\n<{tag}>fast</{tag}>\n"

    (error,) = [i for i in _check("ace_step_15", text) if i.code == "bad_number"]
    assert error.severity == "error" and tag in error.message


def test_ace_step_unclosed_tag_is_an_error() -> None:
    text = f"<CAPTION>{TRG}, x</CAPTION>\n<LYRICS>[Verse]\nla"

    assert "wrong_layout" in _codes(_check("ace_step_15", text), "error")


def test_ace_step_lyrics_without_sections_and_misplaced_trigger_warn() -> None:
    text = f"{TRG}\n<CAPTION>warm lo-fi</CAPTION>\n<LYRICS>la la la</LYRICS>\n<BPM>90</BPM>\n<DURATION>10</DURATION>\n"

    assert _codes(_check("ace_step_15", text), "warning") == {
        "lyrics_without_sections", "missing_trigger"}


def test_ace_step_long_description_warns_at_about_190_tokens() -> None:
    text = f"<CAPTION>{TRG}, {'word ' * 300}</CAPTION>\n<BPM>90</BPM>\n<DURATION>10</DURATION>\n<LYRICS>[Instrumental]</LYRICS>\n"

    assert _codes(_check("ace_step_15", text), "warning") == {"too_long"}


def test_music_fixture_sidecar_is_valid_ace_step() -> None:
    manifest = cd.load_manifest(FIXTURES / "music")
    text = (FIXTURES / "music" / manifest["items"][0]["caption_file"]).read_text(encoding="utf-8")

    issues = cl.validate_sidecar(
        cp.get_profile(manifest["caption_profile"]), text, manifest["trigger_word"])

    assert _codes(issues, "error") == set()
    assert _codes(issues, "warning") == {"missing_bpm"}


# ── YuE2 ─────────────────────────────────────────────────────────────────────


def test_yue2_trigger_starts_the_style_block() -> None:
    text = cl.render(cp.get_profile("yue2"), ACE_RECORD, TRG)

    assert text == (
        f"[Tags]\n{TRG}, warm lo-fi with soft electric piano\n"
        "[Lyrics]\n[Verse 1]\nla la la\n[Chorus]\noh oh\n"
    )
    sections = cl.parse_yue2(text)
    assert sections["tags"].startswith(f"{TRG}, ")
    assert sections["lyrics"].startswith("[Verse 1]")
    assert _check("yue2", text) == []


def test_yue2_style_only_has_no_lyrics_header() -> None:
    text = cl.render(cp.get_profile("yue2"), cl.CaptionRecord(text="pop, upbeat"), TRG)

    assert text == f"[Tags]\n{TRG}, pop, upbeat\n"
    assert _check("yue2", text) == []


def test_yue2_never_emits_ace_only_metadata() -> None:
    text = cl.render(cp.get_profile("yue2"), ACE_RECORD, TRG)

    assert "92" not in text and "C major" not in text and "<" not in text


def test_yue2_lyrics_without_sections_warn() -> None:
    assert _codes(_check("yue2", f"[Tags]\n{TRG}, pop\n[Lyrics]\nla la la\n"), "warning") == {
        "lyrics_without_sections"}


def test_yue2_ace_tags_are_legacy_warning_not_error() -> None:
    ace = cl.render(cp.get_profile("ace_step_15"), ACE_RECORD, TRG)

    issues = _check("yue2", ace)

    assert _codes(issues, "error") == set()
    assert "legacy_layout" in _codes(issues, "warning")


def test_yue2_missing_style_is_an_error() -> None:
    assert _codes(_check("yue2", "[Lyrics]\n[Verse]\nla\n"), "error") == {"wrong_layout"}


# ── Ideogram 4 (JSON) ────────────────────────────────────────────────────────

IDEOGRAM = {
    "high_level_description": 'A poster that says "hello" — café',
    "style_description": "flat vector, two colours",
    "compositional_deconstruction": {"foreground": "text", "background": "plain"},
}


def test_ideogram_trigger_goes_inside_a_text_field_and_json_stays_valid() -> None:
    text = cl.render(cp.get_profile("ideogram4"), cl.CaptionRecord(structured=IDEOGRAM), TRG)

    payload = json.loads(text)
    assert payload["high_level_description"] == f'{TRG}, A poster that says "hello" — café'
    assert payload["style_description"] == IDEOGRAM["style_description"]
    assert payload["compositional_deconstruction"] == IDEOGRAM["compositional_deconstruction"]
    assert not text.startswith(TRG)
    assert _check("ideogram4", text) == []


def test_ideogram_render_does_not_mutate_the_record() -> None:
    record = cl.CaptionRecord(structured=IDEOGRAM)

    cl.render(cp.get_profile("ideogram4"), record, TRG)

    assert record.structured["high_level_description"].startswith("A poster")


def test_ideogram_trigger_is_idempotent_through_a_round_trip() -> None:
    profile = cp.get_profile("ideogram4")
    once = cl.render(profile, cl.CaptionRecord(structured=IDEOGRAM), TRG)

    twice = cl.render(profile, cl.record_from_sidecar(profile, once), TRG)

    assert twice == once


@pytest.mark.parametrize("missing", cl.IDEOGRAM_KEYS)
def test_ideogram_missing_key_cannot_render_and_fails_validation(missing: str) -> None:
    partial = {k: v for k, v in IDEOGRAM.items() if k != missing}

    with pytest.raises(cl.CaptionRenderError, match=missing):
        cl.render(cp.get_profile("ideogram4"), cl.CaptionRecord(structured=partial), "")
    assert "wrong_layout" in _codes(_check("ideogram4", json.dumps(partial), ""), "error")


@pytest.mark.parametrize("text", ["a plain caption", "{not json", "[1, 2]", f"{TRG}, {{}}"])
def test_ideogram_non_object_text_is_a_wrong_layout_error(text: str) -> None:
    assert "wrong_layout" in _codes(_check("ideogram4", text), "error")


def test_ideogram_plain_text_cannot_be_lifted_into_a_record() -> None:
    with pytest.raises(cl.CaptionRenderError):
        cl.record_from_sidecar(cp.get_profile("ideogram4"), "a plain caption")


def test_ideogram_over_limit_warning_says_refused() -> None:
    big = {**IDEOGRAM, "style_description": "word " * 3000}

    (warning,) = [i for i in _check("ideogram4", json.dumps(big), "") if i.code == "too_long"]
    assert "REFUSES" in warning.message


# ── transcript ───────────────────────────────────────────────────────────────


def test_transcript_is_one_line_and_never_takes_a_trigger() -> None:
    profile = cp.get_profile("transcript")

    assert cl.render(profile, cl.CaptionRecord(text="Hello,  world.\n")) == "Hello, world."
    with pytest.raises(cl.CaptionRenderError, match="trigger"):
        cl.render(profile, cl.CaptionRecord(text="Hello."), TRG)


def test_transcript_validation_ignores_trigger_and_rejects_multiple_lines() -> None:
    assert _check("transcript", "Hello, world.\n") == []
    assert _codes(_check("transcript", "Hello.\nWorld.\n"), "error") == {"wrong_layout"}


# ── Review regressions ───────────────────────────────────────────────────────


def test_json_caption_in_a_plain_profile_is_a_wrong_layout_error() -> None:
    assert "wrong_layout" in _codes(_check("flux1", json.dumps(IDEOGRAM), ""), "error")
    assert _codes(_check("flux1", "{curly} braces in prose", ""), "error") == set()


@pytest.mark.parametrize("text", ["nice</CAPTION><LYRICS>la", "a <BPM>200</BPM> song"])
def test_ace_step_refuses_to_render_embedded_tag_markup(text: str) -> None:
    with pytest.raises(cl.CaptionRenderError, match="tag markup"):
        cl.render(cp.get_profile("ace_step_15"), cl.CaptionRecord(text=text), TRG)


@pytest.mark.parametrize("value", ["-5", "0", "nan", "inf"])
def test_ace_step_non_positive_or_non_finite_numbers_are_errors(value: str) -> None:
    text = f"<CAPTION>{TRG}, x</CAPTION>\n<BPM>{value}</BPM>\n"

    assert "bad_number" in _codes(_check("ace_step_15", text), "error")


def test_ace_step_repeated_tag_is_an_error() -> None:
    text = f"<CAPTION>{TRG}, x</CAPTION>\n<CAPTION>second</CAPTION>\n"

    assert "wrong_layout" in _codes(_check("ace_step_15", text), "error")


def test_token_estimate_counts_cjk_per_character() -> None:
    assert cl.estimate_tokens("赤" * 300) >= 300
