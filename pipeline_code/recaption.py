"""Re-caption sorted items in place — captioning separated from classification.

The vision worker captions inside the classification call, with one global
style. This module captions ALREADY-SORTED items for a chosen
:mod:`caption_profiles` profile without moving, re-scoring or re-sorting them:

    report = recaption_library("myjob", "z_image", captioner)

What gets (re)captioned — never guessed, always reported:

  * items with no caption, and items whose ``.txt`` is a scraped generation
    prompt (``caption_source == "source_prompt"``);
  * with ``include_unreviewed=True``, also unreviewed model captions and
    captions of unknown origin (no provenance record);
  * a caption a person wrote or reviewed, or one that came with the user's
    own files (recorded ``sidecar``), is NEVER replaced.

Each new caption is written to ``<stem>.txt`` with provenance
``{source: "vlm", profile, model, reviewed: false}``; the text it replaced is
kept in the provenance record. The trigger word is NOT written here — the
export places it per layout.

Edit-instruction profiles (``style == "edit_instruction"``) work on edit
pairs only: the source image and the edited result are sent TOGETHER and the
answer becomes a draft instruction. A draft is ``vlm`` / unreviewed, and the
``image_edit`` export refuses it until a person reviews it. Plain profiles
skip pairs, so an instruction is never replaced by a single-image caption.

The model is reached through the small :class:`Captioner` protocol.
:class:`OpenAICompatCaptioner` talks to a local OpenAI-compatible server
(LM Studio / llama.cpp / Ollama ``/v1``) with a strict JSON schema; nothing is
downloaded and no request leaves the configured endpoint.

Video profiles caption a clip from several timestamped frames spread across
it (never one frame), tell the model to describe only what those frames
show, and record the timestamps used in the provenance. Audio profiles are
refused until that lane exists.
"""
from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

from PIL import Image

import caption_layouts
import caption_profiles
import caption_provenance
import edit_pairs
import frame_sheet
import media_probe
from caption_profiles import CaptionProfile
from caption_provenance import CaptionProvenance
from pipeline_logging import get_logger

logger = get_logger(__name__)

IMAGE_KINDS: frozenset[str] = frozenset({"image", "image_edit"})
VIDEO_KINDS: frozenset[str] = frozenset({"video", "video_ref"})
VIDEO_STYLE: str = "video_prose"
VIDEO_CAPTION_FRAMES: int = 6
MAX_IMAGE_SIDE: int = 1024
REQUEST_TIMEOUT_S: int = 600
_PROTECTED_SOURCES: frozenset[str] = frozenset({"human"})
_REPLACEABLE_BY_DEFAULT: frozenset[str] = frozenset({"source_prompt"})
EDIT_STYLE: str = "edit_instruction"
_EDIT_PREAMBLE: str = (
    "You are given two images: the FIRST is the source, the SECOND is the "
    "edited result."
)


class RecaptionError(ValueError):
    """The request cannot be run (bad profile, unsupported media, no endpoint)."""


class Captioner(Protocol):
    """Anything that can turn images + an instruction into a JSON object."""

    model: str

    def complete(
        self, images: Sequence[Path], instruction: str, schema: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Return the parsed JSON object, or ``None`` when the model failed."""


# ── Prompt + schema (pure) ───────────────────────────────────────────────────


def _frames_preamble(frames_s: Sequence[float]) -> str:
    stamps = ", ".join(f"{moment:g}s" for moment in frames_s)
    return (
        f"You are given {len(frames_s)} frames from ONE video clip, in time order, "
        f"taken at {stamps}. Describe only what is visible across these frames; if "
        "they show no camera movement or action, say the shot is static."
    )


def build_instruction(profile: CaptionProfile, frames_s: Sequence[float] = ()) -> str:
    """The captioning instruction for ``profile`` (style guidance + limits)."""
    parts = [
        _EDIT_PREAMBLE if profile.style == EDIT_STYLE else "",
        _frames_preamble(frames_s) if frames_s else "",
        f"Write a training caption for the model family: {profile.label}.",
        caption_profiles.STYLE_GUIDANCE[profile.style],
        "Describe only what is actually visible. Do not invent details, names, "
        "text or brands. Do not mention that this is an image or a caption.",
    ]
    if profile.token_limit:
        parts.append(f"Stay under about {profile.token_limit} tokens.")
    parts.append("Answer with the JSON object only.")
    return " ".join(part for part in parts if part)


def build_schema(profile: CaptionProfile) -> dict[str, Any]:
    """Strict JSON schema for the model's answer in ``profile``'s layout."""
    keys = caption_layouts.IDEOGRAM_KEYS if profile.layout == "ideogram4" else ("caption",)
    return {
        "type": "object",
        "properties": {key: {"type": "string"} for key in keys},
        "required": list(keys),
        "additionalProperties": False,
    }


def caption_text_from_answer(profile: CaptionProfile, answer: dict[str, Any]) -> str:
    """Sidecar text (no trigger word) from a model answer.

    Raises:
        caption_layouts.CaptionRenderError: the answer lacks required content.
    """
    if profile.layout == "ideogram4":
        record = caption_layouts.CaptionRecord(structured={
            key: answer.get(key) for key in caption_layouts.IDEOGRAM_KEYS
        })
    else:
        text = answer.get("caption")
        record = caption_layouts.CaptionRecord(text=text if isinstance(text, str) else "")
    return caption_layouts.render(profile, record, "")


# ── Selection (pure) ─────────────────────────────────────────────────────────


def skip_reason(
    caption: str, provenance: CaptionProvenance, *, include_unreviewed: bool,
    recorded: bool = True,
) -> str | None:
    """Why an item is left alone, or ``None`` when it should be (re)captioned.

    ``recorded`` is False when ``provenance`` was inferred (no record on disk):
    a RECORDED ``sidecar`` is the user's own caption and is protected, an
    inferred one is merely unknown.
    """
    if not caption.strip():
        return None
    if provenance.source in _PROTECTED_SOURCES:
        return "human_caption"
    if provenance.reviewed:
        return "reviewed"
    if recorded and provenance.source == caption_provenance.UNKNOWN_SOURCE:
        return "user_caption"
    if provenance.source in _REPLACEABLE_BY_DEFAULT or include_unreviewed:
        return None
    return "already_captioned"


# ── Report ───────────────────────────────────────────────────────────────────


@dataclass
class RecaptionReport:
    """Outcome of one :func:`recaption_library` run."""

    profile: str
    model: str
    dry_run: bool
    captioned: list[str] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    failed: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "model": self.model,
            "dry_run": self.dry_run,
            "captioned_count": len(self.captioned),
            "captioned": list(self.captioned),
            "skipped": dict(sorted(self.skipped.items())),
            "failed": list(self.failed),
        }


# ── Core ─────────────────────────────────────────────────────────────────────


def resolve_image_profile(profile_id: str) -> CaptionProfile:
    """Look up ``profile_id`` and insist it is a still-image profile."""
    try:
        profile = caption_profiles.get_profile(profile_id)
    except caption_profiles.UnknownCaptionProfile as exc:
        raise RecaptionError(str(exc)) from None
    if not (IMAGE_KINDS | VIDEO_KINDS).intersection(profile.kinds):
        raise RecaptionError(
            f"profile {profile.id!r} is for {list(profile.kinds)}; re-captioning "
            "currently handles images and video only"
        )
    return profile


def wants_video(profile: CaptionProfile) -> bool:
    """True for profiles that caption clips (from several frames)."""
    return profile.style == VIDEO_STYLE


def images_for(media_path: Path, profile: CaptionProfile) -> list[Path]:
    """The images the model must see: the item itself, or for an edit
    instruction the source (control_1) followed by the edited result.

    Raises:
        RecaptionError: an edit profile was asked for an item whose pair is
            invalid or has a missing control.
    """
    if profile.style != EDIT_STYLE:
        return [media_path]
    try:
        pair = edit_pairs.read_pair(media_path)
    except edit_pairs.EditPairError as exc:
        raise RecaptionError(f"invalid edit pair: {exc}") from exc
    if pair is None or not pair.controls or pair.missing_controls:
        raise RecaptionError("edit pair has no readable source image (control_1)")
    return [pair.controls[0], media_path]


def video_frames_for(
    media_path: Path, count: int = VIDEO_CAPTION_FRAMES,
) -> tuple[list[Path], tuple[float, ...]]:
    """Frames spread across a clip and the timestamps they were taken at.

    Raises:
        RecaptionError: the clip cannot be measured, or fewer than two frames
            could be extracted (one frame cannot show motion).
    """
    info = media_probe.probe(media_path)
    if info is None or not info.has_video or not info.duration_s:
        raise RecaptionError("clip could not be measured (ffmpeg + ffprobe are required)")
    times = frame_sheet.sample_times(info.duration_s, count)
    frames = frame_sheet.extract_frames(media_path, times)
    if len(frames) < 2 or len(frames) != len(times):
        frame_sheet.cleanup(frames)
        raise RecaptionError("could not extract frames across the clip")
    return frames, tuple(times)


def caption_one(
    media_path: Path, profile: CaptionProfile, captioner: Captioner, *, previous_text: str = "",
) -> str:
    """Caption one item and write ``<stem>.txt`` + provenance. Returns the text.

    Raises:
        RecaptionError: the model gave no usable answer for this profile.
    """
    frames: list[Path] = []
    frames_s: tuple[float, ...] = ()
    try:
        if wants_video(profile):
            frames, frames_s = video_frames_for(media_path)
            images = frames
        else:
            images = images_for(media_path, profile)
        answer = captioner.complete(
            images, build_instruction(profile, frames_s), build_schema(profile))
    finally:
        frame_sheet.cleanup(frames)
    if not isinstance(answer, dict):
        raise RecaptionError("the model returned no JSON object")
    try:
        text = caption_text_from_answer(profile, answer)
    except caption_layouts.CaptionRenderError as exc:
        raise RecaptionError(f"unusable model answer: {exc}") from exc
    errors = [i for i in caption_layouts.validate_sidecar(profile, text) if i.severity == "error"]
    if errors:
        raise RecaptionError(f"unusable model answer: {errors[0].message}")
    # Text first (atomically), record second: a crash in between leaves the
    # new text under the OLD label, which an export still refuses - never a
    # scraped prompt under a "vlm" label.
    txt_path = media_path.with_suffix(".txt")
    tmp_path = txt_path.with_name(txt_path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp_path, txt_path)
    caption_provenance.write_provenance(media_path, CaptionProvenance(
        source="vlm", profile=profile.id, model=captioner.model or None,
        reviewed=False, replaced_text=previous_text.strip() or None,
        frames_s=frames_s or None,
    ))
    return text


def recaption_samples(
    samples: Iterable[Any],
    profile: CaptionProfile,
    captioner: Captioner,
    *,
    include_unreviewed: bool = False,
    limit: int | None = None,
    dry_run: bool = False,
) -> RecaptionReport:
    """(Re)caption ``samples`` (``export_profiles.Sample``-shaped) in place."""
    report = RecaptionReport(profile=profile.id, model=captioner.model, dry_run=dry_run)
    for sample in samples:
        name = f"{sample.category}/{sample.source}/{sample.image_path.name}"
        if sample.is_video != wants_video(profile):
            reason = "not_a_video" if wants_video(profile) else "not_an_image"
            report.skipped[reason] = report.skipped.get(reason, 0) + 1
            continue
        wants_pairs = profile.style == EDIT_STYLE
        if not sample.is_video and edit_pairs.is_pair(sample.image_path) != wants_pairs:
            reason = "not_an_edit_pair" if wants_pairs else "edit_pair"
            report.skipped[reason] = report.skipped.get(reason, 0) + 1
            continue
        recorded = caption_provenance.read_provenance(sample.image_path)
        provenance = recorded or caption_provenance.resolve(
            sample.image_path, sample.caption, sample.meta)
        reason = skip_reason(
            sample.caption, provenance, include_unreviewed=include_unreviewed,
            recorded=recorded is not None)
        if reason:
            report.skipped[reason] = report.skipped.get(reason, 0) + 1
            continue
        if limit is not None and len(report.captioned) + len(report.failed) >= limit:
            report.skipped["over_limit"] = report.skipped.get("over_limit", 0) + 1
            continue
        if dry_run:
            report.captioned.append(name)
            continue
        try:
            caption_one(sample.image_path, profile, captioner, previous_text=sample.caption)
            report.captioned.append(name)
        except (RecaptionError, OSError) as exc:
            logger.warning("re-caption failed for %s: %s", name, exc)
            report.failed.append({"item": name, "reason": str(exc)})
    return report


def recaption_library(
    slug: str,
    profile_id: str,
    captioner: Captioner,
    *,
    categories: Iterable[str] | None = None,
    include_unreviewed: bool = False,
    limit: int | None = None,
    dry_run: bool = False,
) -> RecaptionReport:
    """(Re)caption the KEPT items of ``data/sorted/<slug>`` for ``profile_id``.

    Items are never moved or re-sorted; only ``<stem>.txt`` and
    ``<stem>.caption.json`` beside each captioned image are written.
    """
    import export_profiles

    profile = resolve_image_profile(profile_id)
    samples = export_profiles.iter_samples(slug, categories=categories)
    return recaption_samples(
        samples, profile, captioner,
        include_unreviewed=include_unreviewed, limit=limit, dry_run=dry_run,
    )


# ── OpenAI-compatible captioner ──────────────────────────────────────────────


def encode_image(path: Path, max_side: int = MAX_IMAGE_SIDE) -> str:
    """Base64 JPEG of ``path``, downscaled so its longest side is ``max_side``.

    The format is sniffed from the bytes, so a stored edit control
    (``*.ctrl``) encodes like any other image.
    """
    with Image.open(path) as img:
        frame = img.convert("RGB")
        frame.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        frame.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@dataclass
class OpenAICompatCaptioner:
    """Captioner for a local OpenAI-compatible ``/v1/chat/completions`` server."""

    base_url: str
    model: str
    api_key: str = ""
    timeout: int = REQUEST_TIMEOUT_S

    def _payload(
        self, images: Sequence[Path], instruction: str, schema: dict[str, Any],
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
        content += [
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{encode_image(path)}"}}
            for path in images
        ]
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.2,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "caption", "strict": True, "schema": schema},
            },
        }

    def complete(
        self, images: Sequence[Path], instruction: str, schema: dict[str, Any],
    ) -> dict[str, Any] | None:
        import requests

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            response = requests.post(
                f"{self.base_url.rstrip('/')}/v1/chat/completions",
                json=self._payload(images, instruction, schema),
                headers=headers, timeout=self.timeout, allow_redirects=False,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (requests.RequestException, OSError, ValueError, KeyError, IndexError,
                TypeError) as exc:
            logger.warning("captioner request to %s failed: %s", self.base_url, exc)
            return None
        return parsed if isinstance(parsed, dict) else None


def captioner_from_fleet(workers: Sequence[dict[str, Any]]) -> OpenAICompatCaptioner:
    """Build a captioner from the first enabled vision-fleet worker with a model.

    Raises:
        RecaptionError: no enabled worker names both a base URL and a model
            (model auto-detection is the vision worker's job, not ours).
    """
    for worker in workers:
        if not worker.get("enabled", True):
            continue
        base_url = str(worker.get("base_url") or "").strip()
        model = str(worker.get("model") or "").strip()
        if base_url and model:
            return OpenAICompatCaptioner(
                base_url=base_url, model=model, api_key=str(worker.get("api_key") or ""))
    raise RecaptionError(
        "no enabled vision worker has both a base URL and a model set; set the "
        "model on a worker in the Vision tab (or pass --base-url and --model)"
    )


__all__ = [
    "RecaptionError", "Captioner", "RecaptionReport", "OpenAICompatCaptioner",
    "build_instruction", "build_schema", "caption_text_from_answer", "skip_reason",
    "resolve_image_profile", "wants_video", "images_for", "video_frames_for",
    "caption_one", "recaption_samples", "recaption_library",
    "encode_image", "captioner_from_fleet",
]
