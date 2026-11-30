"""Render and validate caption sidecars for every :mod:`caption_profiles` layout.

One structured :class:`CaptionRecord` is rendered into the final ``<id>.txt``
text a trainer reads, with the trigger word already in the right place:

  * ``plain``      — ``trigger, text`` on one paragraph.
  * ``ace_step``   — tagged fields; the trigger goes INSIDE ``<CAPTION>``
                     (untagged text is parsed as an empty prompt).
  * ``yue2``       — ``[Tags]`` / style / ``[Lyrics]`` / sectioned lyrics; the
                     trigger starts the style block.
  * ``ideogram4``  — a JSON object; the trigger goes inside
                     ``high_level_description`` so the JSON stays valid.
  * ``transcript`` — exactly the words spoken, one line, never a trigger.

:func:`validate_sidecar` checks finished text and returns ``error`` issues
(empty, wrong layout, bad ACE numbers) and ``warning`` issues (too long, lyrics
without sections, missing trigger). Nothing here invents content: a field that
is unknown is omitted, never defaulted.

Token counts are ESTIMATES (no model tokenizer is loaded) and are labelled so.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

from caption_profiles import CaptionProfile
from cull_dataset import Issue

INSTRUMENTAL: str = "[Instrumental]"
IDEOGRAM_KEYS: tuple[str, ...] = (
    "high_level_description", "style_description", "compositional_deconstruction",
)
IDEOGRAM_TRIGGER_KEY: str = "high_level_description"
ACE_NUMERIC_TAGS: tuple[str, ...] = ("BPM", "DURATION")
ACE_TAGS: tuple[str, ...] = (
    "CAPTION", "LYRICS", "BPM", "KEYSCALE", "TIMESIGNATURE", "DURATION", "LANGUAGE",
)

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SECTION_LINE_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")
_YUE2_HEADER_RE = re.compile(r"^\s*\[(Tags|Lyrics|Duration)\]\s*$", re.IGNORECASE)
_CHARS_PER_TOKEN: int = 4
_WIDE_SCRIPT_START: int = 0x2E80
_ACE_MARKUP_RE = re.compile(r"</?(?:%s)>" % "|".join(ACE_TAGS))


class CaptionRenderError(ValueError):
    """A record cannot be rendered in the requested layout."""


@dataclass(frozen=True)
class CaptionRecord:
    """Layout-independent caption content. Unknown fields stay ``None``.

    ``text`` is the description / tags / edit instruction / style / transcript.
    ``instrumental`` must be set explicitly — absent lyrics are never assumed
    to mean an instrumental track.
    """

    text: str = ""
    lyrics: str | None = None
    instrumental: bool = False
    bpm: float | None = None
    keyscale: str | None = None
    timesignature: str | None = None
    duration_s: float | None = None
    language: str | None = None
    structured: Mapping[str, Any] | None = None


# ── Shared helpers ───────────────────────────────────────────────────────────


def estimate_tokens(text: str) -> int:
    """Rough token count: the larger of a word/punctuation count and chars/4.

    An estimate only — real tokenizers differ per model.
    """
    if not text:
        return 0
    # CJK and similar scripts tokenise at roughly one token per character,
    # which neither a word count nor chars/4 reflects.
    wide = sum(1 for char in text if ord(char) >= _WIDE_SCRIPT_START)
    return max(len(_TOKEN_RE.findall(text)), math.ceil(len(text) / _CHARS_PER_TOKEN), wide)


def _one_paragraph(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _has_leading_trigger(body: str, trigger: str) -> bool:
    return body == trigger or body.startswith((f"{trigger},", f"{trigger} "))


def with_trigger(body: str, trigger: str) -> str:
    """Prefix ``trigger`` to ``body`` once (idempotent, comma-joined)."""
    if not trigger or not body or _has_leading_trigger(body, trigger):
        return body
    return f"{trigger}, {body}"


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _lyrics_text(record: CaptionRecord) -> str | None:
    """Lyrics to write, ``[Instrumental]`` when explicitly flagged, else ``None``."""
    lyrics = (record.lyrics or "").strip()
    if lyrics:
        return lyrics
    return INSTRUMENTAL if record.instrumental else None


def _require_text(record: CaptionRecord, what: str) -> str:
    body = _one_paragraph(record.text)
    if not body:
        raise CaptionRenderError(f"{what} is empty")
    return body


# ── Renderers ────────────────────────────────────────────────────────────────


def _render_plain(record: CaptionRecord, trigger: str) -> str:
    return with_trigger(_require_text(record, "caption"), trigger)


def _render_transcript(record: CaptionRecord, trigger: str) -> str:
    if trigger:
        raise CaptionRenderError("speech transcripts never carry a trigger word")
    return _require_text(record, "transcript")


def _render_ace_step(record: CaptionRecord, trigger: str) -> str:
    for value in (record.text, record.lyrics or "", record.keyscale or "",
                  record.timesignature or "", record.language or "", trigger):
        if _ACE_MARKUP_RE.search(value):
            raise CaptionRenderError("text contains ACE-Step tag markup; remove it")
    fields: list[tuple[str, str | None]] = [
        ("CAPTION", with_trigger(_require_text(record, "caption"), trigger)),
        ("LYRICS", _lyrics_text(record)),
        ("BPM", _number(record.bpm) if record.bpm is not None else None),
        ("KEYSCALE", (record.keyscale or "").strip() or None),
        ("TIMESIGNATURE", (record.timesignature or "").strip() or None),
        ("DURATION", _number(record.duration_s) if record.duration_s is not None else None),
        ("LANGUAGE", (record.language or "").strip() or None),
    ]
    return "".join(f"<{tag}>{value}</{tag}>\n" for tag, value in fields if value is not None)


def _render_yue2(record: CaptionRecord, trigger: str) -> str:
    lines = ["[Tags]", with_trigger(_require_text(record, "style text"), trigger)]
    lyrics = _lyrics_text(record)
    if lyrics is not None:
        lines += ["[Lyrics]", lyrics]
    return "\n".join(lines) + "\n"


def _render_ideogram4(record: CaptionRecord, trigger: str) -> str:
    structured = dict(record.structured or {})
    missing = [key for key in IDEOGRAM_KEYS if not structured.get(key)]
    if missing:
        raise CaptionRenderError(f"structured caption is missing {missing}")
    if trigger:
        head = structured[IDEOGRAM_TRIGGER_KEY]
        if not isinstance(head, str):
            raise CaptionRenderError(
                f"cannot place the trigger word: {IDEOGRAM_TRIGGER_KEY} is not a string"
            )
        structured[IDEOGRAM_TRIGGER_KEY] = with_trigger(head.strip(), trigger)
    return json.dumps(structured, ensure_ascii=False, indent=2) + "\n"


_RENDERERS = {
    "plain": _render_plain,
    "transcript": _render_transcript,
    "ace_step": _render_ace_step,
    "yue2": _render_yue2,
    "ideogram4": _render_ideogram4,
}


def render(profile: CaptionProfile, record: CaptionRecord, trigger_word: str = "") -> str:
    """Final sidecar text for ``record`` in ``profile``'s layout.

    Raises:
        CaptionRenderError: required content is missing, or a trigger word was
            given for a layout that never takes one.
    """
    return _RENDERERS[profile.layout](record, (trigger_word or "").strip())


def record_from_sidecar(profile: CaptionProfile, text: str) -> CaptionRecord:
    """Lift existing sidecar text into a record for (re-)rendering.

    For ``ideogram4`` the text must already be the JSON object; every other
    layout treats the text as the plain description.
    """
    if profile.layout != "ideogram4":
        return CaptionRecord(text=text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CaptionRenderError(f"caption is not a JSON object: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise CaptionRenderError("caption is not a JSON object")
    return CaptionRecord(structured=payload)


# ── Parsers used by the validator (mirror the trainers' own) ─────────────────


def parse_ace_step(text: str) -> dict[str, str | None]:
    """``<TAG>..</TAG>`` fields as the ACE-Step trainer reads them; ``None`` = absent."""
    parsed: dict[str, str | None] = {}
    for tag in ACE_TAGS:
        match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
        parsed[tag] = match.group(1).strip() if match else None
    return parsed


def parse_yue2(text: str) -> dict[str, str]:
    """Style / lyrics / duration blocks as YuE2's ``parse_caption`` splits them."""
    sections: dict[str, list[str]] = {"tags": []}
    current = "tags"
    for line in text.splitlines():
        header = _YUE2_HEADER_RE.match(line)
        if header:
            current = header.group(1).lower()
            sections.setdefault(current, [])
            continue
        if current == "tags" and "lyrics" not in sections and _SECTION_LINE_RE.match(line):
            current = "lyrics"
            sections["lyrics"] = []
        sections.setdefault(current, []).append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


# ── Validation ───────────────────────────────────────────────────────────────


class _Issues:
    def __init__(self, item_id: str | None) -> None:
        self._item_id = item_id
        self.found: list[Issue] = []

    def error(self, code: str, message: str) -> None:
        self.found.append(Issue("error", code, message, self._item_id))

    def warning(self, code: str, message: str) -> None:
        self.found.append(Issue("warning", code, message, self._item_id))


def _check_length(out: _Issues, text: str, limit: int | None, behaviour: str, what: str) -> None:
    if limit is None:
        return
    estimate = estimate_tokens(text)
    if estimate > limit:
        effect = "the trainer REFUSES longer text" if behaviour == "refuse" \
            else "the rest is silently cut"
        out.warning(
            "too_long",
            f"{what} is about {estimate} tokens (estimate); the encoder keeps {limit} — {effect}",
        )


def _check_trigger(out: _Issues, body: str, trigger: str, where: str) -> None:
    if trigger and not _has_leading_trigger(body, trigger):
        out.warning("missing_trigger", f"trigger word {trigger!r} does not start {where}")


def _check_lyrics(out: _Issues, lyrics: str, limit: int | None) -> None:
    if lyrics == INSTRUMENTAL:
        return
    if not any(_SECTION_LINE_RE.match(line) for line in lyrics.splitlines()):
        out.warning("lyrics_without_sections", "lyrics have no [Verse]/[Chorus]-style section lines")
    _check_length(out, lyrics, limit, "truncate", "lyrics")


def _validate_plain(out: _Issues, profile: CaptionProfile, text: str, trigger: str) -> None:
    body = text.strip()
    if "<CAPTION>" in body or _YUE2_HEADER_RE.match(body.splitlines()[0]):
        out.error("wrong_layout", "music-layout markup found in a plain-text caption")
    if body.startswith("{") and _is_json_object(body):
        out.error("wrong_layout", "a JSON caption found in a plain-text profile "
                                  "(it was written for a structured-JSON model)")
    _check_trigger(out, body, trigger, "the caption")
    _check_length(out, body, profile.token_limit, profile.over_limit, "caption")


def _is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except json.JSONDecodeError:
        return False


def _validate_transcript(out: _Issues, profile: CaptionProfile, text: str, trigger: str) -> None:
    if len(text.strip().splitlines()) != 1:
        out.error("wrong_layout", "a transcript must be exactly one line")


def _validate_ace_step(out: _Issues, profile: CaptionProfile, text: str, trigger: str) -> None:
    fields = parse_ace_step(text)
    for tag in ACE_TAGS:
        if fields[tag] is None and f"<{tag}>" in text:
            out.error("wrong_layout", f"<{tag}> has no closing tag")
    caption = fields["CAPTION"]
    if not caption:
        out.error("wrong_layout", "no <CAPTION>…</CAPTION>: ACE-Step reads untagged text "
                                  "as an EMPTY prompt")
        return
    if any(text.count(f"<{tag}>") > 1 for tag in ACE_TAGS):
        out.error("wrong_layout", "a tag appears more than once; only the first is read")
    for tag in ACE_NUMERIC_TAGS:
        value = fields[tag]
        if value:
            try:
                number = float(value)
            except ValueError:
                out.error("bad_number", f"<{tag}> is not numeric ({value!r}); the trainer raises")
                continue
            if not (math.isfinite(number) and number > 0):
                out.error("bad_number", f"<{tag}> must be a positive number, got {value!r}")
    if not fields["BPM"]:
        out.warning("missing_bpm", "no <BPM>: the trainer assumes 120")
    if not fields["DURATION"]:
        out.warning("missing_duration", "no <DURATION>: the trainer assumes 1 second")
    if not fields["LYRICS"]:
        out.warning("missing_lyrics", f"no <LYRICS>; write {INSTRUMENTAL} if nothing is sung")
    else:
        _check_lyrics(out, fields["LYRICS"], profile.lyrics_token_limit)
    _check_trigger(out, caption, trigger, "<CAPTION>")
    _check_length(out, caption, profile.token_limit, profile.over_limit, "<CAPTION>")


def _validate_yue2(out: _Issues, profile: CaptionProfile, text: str, trigger: str) -> None:
    if "<CAPTION>" in text or "<LYRICS>" in text:
        out.warning("legacy_layout", "ACE-style tags are only accepted by YuE2 as a legacy form")
        style = parse_ace_step(text)["CAPTION"] or ""
        lyrics = parse_ace_step(text)["LYRICS"] or ""
    else:
        sections = parse_yue2(text)
        style, lyrics = sections.get("tags", ""), sections.get("lyrics", "")
    if not style:
        out.error("wrong_layout", "no style text before the lyrics")
        return
    if lyrics:
        _check_lyrics(out, lyrics, profile.lyrics_token_limit)
    _check_trigger(out, style, trigger, "the style block")
    _check_length(out, style, profile.token_limit, profile.over_limit, "style text")


def _validate_ideogram4(out: _Issues, profile: CaptionProfile, text: str, trigger: str) -> None:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        out.error("wrong_layout", f"caption is not valid JSON: {exc.msg}")
        return
    if not isinstance(payload, dict):
        out.error("wrong_layout", "caption JSON must be an object")
        return
    missing = [key for key in IDEOGRAM_KEYS if not payload.get(key)]
    if missing:
        out.error("wrong_layout", f"caption JSON is missing {missing}")
    head = payload.get(IDEOGRAM_TRIGGER_KEY)
    _check_trigger(out, head.strip() if isinstance(head, str) else "", trigger,
                   IDEOGRAM_TRIGGER_KEY)
    _check_length(out, text, profile.token_limit, profile.over_limit, "caption JSON")


_VALIDATORS = {
    "plain": _validate_plain,
    "transcript": _validate_transcript,
    "ace_step": _validate_ace_step,
    "yue2": _validate_yue2,
    "ideogram4": _validate_ideogram4,
}


def validate_sidecar(
    profile: CaptionProfile, text: str, trigger_word: str = "", *, item_id: str | None = None,
) -> list[Issue]:
    """Issues in finished sidecar ``text`` for ``profile`` (empty list = clean)."""
    out = _Issues(item_id)
    if not text.strip():
        out.error("empty_caption", "caption is empty")
        return out.found
    trigger = (trigger_word or "").strip() if profile.takes_trigger else ""
    _VALIDATORS[profile.layout](out, profile, text, trigger)
    return out.found


__all__ = [
    "INSTRUMENTAL", "IDEOGRAM_KEYS", "CaptionRecord", "CaptionRenderError",
    "estimate_tokens", "with_trigger", "render", "record_from_sidecar",
    "parse_ace_step", "parse_yue2", "validate_sidecar",
]
