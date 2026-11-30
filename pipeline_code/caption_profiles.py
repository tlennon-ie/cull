"""Per-model caption profiles — the single table of style, layout and limits.

A *caption profile* names how the ``<id>.txt`` sidecar for one model family
must look: the writing ``style`` (what a captioner is asked to produce), the
file ``layout`` (plain text, ACE-Step tags, YuE2 sections, Ideogram JSON, a
bare transcript), the text encoder's ``token_limit`` and what happens past it.
The trigger-word placement follows from the layout (see
:mod:`caption_layouts`).

Provenance of the numbers: the token limits were collected by reading
ai-toolkit and musubi-tuner source for the 2026-11-30 upgrade brief and are
NOT all re-confirmed here — ``confirmed_in`` records the pinned source a
profile's *layout* was re-read from. ``None`` means "not yet confirmed" (or,
for a limit, unknown). Trainers change: re-confirm before relying on a number.

Listing a profile does NOT mean cull or any trainer supports that model. A
dataset type is only ``supported`` once a real training run has saved an
adapter from a cull export; every profile here is ``unproven`` until then.
"""
from __future__ import annotations

from dataclasses import dataclass

# Pinned sources a layout was re-read from.
AI_TOOLKIT_PIN: str = "ostris/ai-toolkit@c3e949f7d761a927627975ec794c53ffeb0a9004"
MUSUBI_PIN: str = "kohya-ss/musubi-tuner@f8a1b03794a49239a3539015075f5123d6c07d66"

STYLES: tuple[str, ...] = (
    "prose", "tags", "video_prose", "edit_instruction",
    "music_prose", "music_tags", "structured_json", "transcript",
)
LAYOUTS: tuple[str, ...] = ("plain", "ace_step", "yue2", "ideogram4", "transcript")
OVER_LIMIT: tuple[str, ...] = ("truncate", "refuse")

# What a captioner is asked to write, per style. Convention, not enforced by
# trainers. ``transcript`` has no style instruction: it is the words spoken.
STYLE_GUIDANCE: dict[str, str] = {
    "prose": (
        "One paragraph of plain descriptive prose: subject, composition, setting, "
        "lighting and style. For a subject or style LoRA, describe what should stay "
        "changeable and leave out what the LoRA should absorb."
    ),
    "tags": (
        "Comma-separated tags: subject first, then appearance, pose, setting, "
        "lighting and medium. For a subject or style LoRA, tag what should stay "
        "changeable and leave out what the LoRA should absorb."
    ),
    "video_prose": (
        "One paragraph: camera movement, subject and action over time, setting, "
        "lighting and style. Describe only what is visible across the sampled "
        "frames; do not infer motion that the frames do not show."
    ),
    "edit_instruction": (
        "One imperative sentence naming only what changes between the source "
        "image and the edited result."
    ),
    "music_prose": (
        "One paragraph under 80 words: genre, mood, instrumentation, tempo feel, "
        "production and vocal style. No BPM, key, time signature, chords, timings "
        "or lyric quotes."
    ),
    "music_tags": (
        "One line of comma-separated tags: genre, mood, vocal or instrumental, "
        "instruments, tempo feel."
    ),
    "structured_json": (
        "A JSON object with high_level_description, style_description and "
        "compositional_deconstruction."
    ),
    "transcript": "",
}


@dataclass(frozen=True)
class CaptionProfile:
    """How captions for one model family are written and laid out."""

    id: str
    label: str
    kinds: tuple[str, ...]
    style: str
    layout: str
    token_limit: int | None = None
    over_limit: str = "truncate"
    lyrics_token_limit: int | None = None
    confirmed_in: str | None = None
    note: str = ""

    @property
    def takes_trigger(self) -> bool:
        """Speech transcripts never carry a trigger word."""
        return self.layout != "transcript"


_IMAGE = ("image",)
_IMAGE_AND_EDIT = ("image", "image_edit")
_EDIT = ("image_edit",)
_VIDEO = ("video",)
_VIDEO_AND_REF = ("video", "video_ref")
_MUSIC = ("music",)
_UNVERIFIED_LIMIT = "token limit UNVERIFIED"

_PROFILES: tuple[CaptionProfile, ...] = (
    CaptionProfile("plain", "Generic plain text (no model-specific limit)",
                   ("image", "image_edit", "video", "video_ref"), "prose", "plain"),
    # ── Image ───────────────────────────────────────────────────────────────
    CaptionProfile("sdxl", "SDXL", _IMAGE, "tags", "plain", 77, note="CLIP"),
    CaptionProfile("sd15", "SD 1.5", _IMAGE, "tags", "plain", 77, note="CLIP"),
    CaptionProfile("flux1", "FLUX.1", _IMAGE, "prose", "plain", 512),
    CaptionProfile("flux2", "FLUX.2", _IMAGE_AND_EDIT, "prose", "plain", 512),
    CaptionProfile("flux3", "FLUX.3", _IMAGE_AND_EDIT, "prose", "plain", 8192),
    CaptionProfile("z_image", "Z-Image", _IMAGE, "prose", "plain", 512),
    CaptionProfile("krea2", "Krea 2", _IMAGE, "prose", "plain", 512),
    CaptionProfile("chroma", "Chroma", _IMAGE, "prose", "plain", 512),
    CaptionProfile("lumina2", "Lumina2", _IMAGE, "prose", "plain", 256),
    CaptionProfile("hidream", "HiDream", _IMAGE, "prose", "plain", 128),
    CaptionProfile("qwen_image", "Qwen-Image (musubi)", _IMAGE, "prose", "plain", 1024),
    CaptionProfile("qwen_image_21", "Qwen-Image 2.1", _IMAGE_AND_EDIT, "prose", "plain",
                   note=_UNVERIFIED_LIMIT),
    CaptionProfile("moss_image", "MOSS-Image", _IMAGE_AND_EDIT, "prose", "plain", 4096),
    CaptionProfile("anima", "Anima", _IMAGE, "tags", "plain", 512),
    CaptionProfile("mage_flow", "Mage-Flow", _IMAGE_AND_EDIT, "prose", "plain", 2048),
    CaptionProfile("kandinsky5", "Kandinsky 5", _IMAGE, "prose", "plain", 256,
                   note="encoder keeps 256 or 512 tokens; the lower bound is used"),
    CaptionProfile("ideogram4", "Ideogram 4", _IMAGE, "structured_json", "ideogram4", 2048,
                   over_limit="refuse", confirmed_in=MUSUBI_PIN,
                   note="musubi accepts plain text unless --validate_caption_structure; "
                        "value types of the three keys are UNVERIFIED"),
    CaptionProfile("fibo2", "Fibo 2.0", _IMAGE, "prose", "plain",
                   note="trainer takes structured JSON or plain text; JSON schema and "
                        "token limit UNVERIFIED, so plain text is written"),
    # ── Edit (instruction captions) ─────────────────────────────────────────
    CaptionProfile("qwen_image_edit", "Qwen-Image-Edit", _EDIT, "edit_instruction", "plain",
                   note=_UNVERIFIED_LIMIT),
    CaptionProfile("flux1_kontext", "FLUX.1 Kontext", _EDIT, "edit_instruction", "plain",
                   note=_UNVERIFIED_LIMIT),
    CaptionProfile("boogu_edit", "Boogu edit", _EDIT, "edit_instruction", "plain",
                   note=_UNVERIFIED_LIMIT),
    CaptionProfile("ming", "Ming", _EDIT, "edit_instruction", "plain", note=_UNVERIFIED_LIMIT),
    # ── Video ───────────────────────────────────────────────────────────────
    CaptionProfile("ltx2", "LTX-2 / LTX-2.5", _VIDEO, "video_prose", "plain", 1024),
    CaptionProfile("minimax_h3", "MiniMax-H3", _VIDEO_AND_REF, "video_prose", "plain", 512),
    CaptionProfile("wan", "Wan 2.1 / 2.2", _VIDEO, "video_prose", "plain", 512),
    CaptionProfile("hunyuan_video_15", "HunyuanVideo 1.5", _VIDEO, "video_prose", "plain", 1024),
    CaptionProfile("framepack", "FramePack", _VIDEO, "video_prose", "plain", 256),
    # ── Music ───────────────────────────────────────────────────────────────
    CaptionProfile("ace_step_15", "ACE-Step 1.5", _MUSIC, "music_prose", "ace_step", 190,
                   lyrics_token_limit=2048, confirmed_in=AI_TOOLKIT_PIN,
                   note="caption + instruction/metadata truncate at 256 tokens, "
                        "leaving about 190 for the description"),
    CaptionProfile("ace_step_xl", "ACE-Step XL", _MUSIC, "music_prose", "ace_step", 190,
                   lyrics_token_limit=2048, confirmed_in=AI_TOOLKIT_PIN,
                   note="same tagged layout as ACE-Step 1.5"),
    CaptionProfile("yue2", "YuE2", _MUSIC, "music_tags", "yue2", confirmed_in=AI_TOOLKIT_PIN,
                   note=_UNVERIFIED_LIMIT),
    # ── Speech ──────────────────────────────────────────────────────────────
    CaptionProfile("transcript", "Speech transcript (TTS)", ("speech",), "transcript",
                   "transcript", note="consumer TTS layouts UNVERIFIED"),
)

PROFILES: dict[str, CaptionProfile] = {profile.id: profile for profile in _PROFILES}
DEFAULT_PROFILE: str = "plain"


class UnknownCaptionProfile(ValueError):
    """The requested caption profile id is not in the table."""


def get_profile(profile_id: str) -> CaptionProfile:
    """Look up a profile by id, raising :class:`UnknownCaptionProfile` if absent."""
    try:
        return PROFILES[profile_id]
    except KeyError:
        raise UnknownCaptionProfile(
            f"unknown caption profile {profile_id!r}; choose one of {sorted(PROFILES)}"
        ) from None


def profiles_for_kind(kind: str) -> tuple[CaptionProfile, ...]:
    """Every profile usable for a ``cull-dataset`` kind, in table order."""
    return tuple(profile for profile in _PROFILES if kind in profile.kinds)


def default_profile_for_kind(kind: str) -> str:
    """The profile used when a caller names none."""
    return {"music": "ace_step_15", "speech": "transcript"}.get(kind, DEFAULT_PROFILE)


__all__ = [
    "AI_TOOLKIT_PIN", "MUSUBI_PIN", "STYLES", "LAYOUTS", "STYLE_GUIDANCE",
    "CaptionProfile", "PROFILES", "DEFAULT_PROFILE", "UnknownCaptionProfile",
    "get_profile", "profiles_for_kind", "default_profile_for_kind",
]
