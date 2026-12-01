"""What each audio trainer does with clip length, sample rate and layout.

Read from trainer SOURCE at the commits named in ``confirmed_in``; nothing here
is inferred from a model's name. A value that could not be found in the source
is ``None`` and listed in ``unverified``. These rules only feed warnings in the
export report (:mod:`dataset_report`); cull never trims, resamples or drops a
clip because of them - every trainer listed resamples and windows on its own.

Re-read the source and update ``confirmed_in`` whenever a trainer pin moves.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

AI_TOOLKIT_PIN = "ostris/ai-toolkit c3e949f7"
TWILL_PIN = "twill d8b32b86"


@dataclass(frozen=True)
class AudioTrainerRule:
    """One trainer's handling of a ``music`` or ``speech`` export."""

    id: str
    label: str
    kind: str                       # "music" or "speech"
    sample_rate: int                # the trainer resamples to this itself
    max_clip_s: float | None        # longer clips are dropped or cut (see ``over_max``)
    over_max: str                   # "dropped" | "truncated" | "random_window" | ""
    min_items: int | None           # a hard minimum the trainer enforces
    single_speaker: bool
    confirmed_in: str
    source: str                     # file:line references
    note: str = ""
    unverified: tuple[str, ...] = ()


RULES: tuple[AudioTrainerRule, ...] = (
    AudioTrainerRule(
        "ace_step_15", "ACE-Step 1.5 (ai-toolkit)", "music", 48000, None, "", None, False,
        AI_TOOLKIT_PIN,
        "toolkit/dataloader_mixins.py:555-561, extensions_built_in/audio_models/ace_step/"
        "ace_step_15_model.py:61,68",
        note="stereo, resampled by the trainer; no crop or length limit in the shared "
             "loader; batches are bucketed by exact length, so clips of different "
             "lengths never share a batch; a missing caption is NOT an error there",
        unverified=("maximum clip length",)),
    AudioTrainerRule(
        "yue2", "YuE2 (ai-toolkit)", "music", 48000, 60.0, "random_window", None, False,
        AI_TOOLKIT_PIN,
        "extensions_built_in/audio_models/yue2/yue2_model.py:199,410-418, "
        "yue2/src/vae.py:17, yue2/src/model.py:31",
        note="trains on a random 60 s window of each longer track by default "
             "(model_kwargs.train_window_frames=1500 at 25 fps; 0 = whole song)"),
    AudioTrainerRule(
        "qwen3_tts", "Qwen3-TTS 1.7B LoRA (Twill)", "speech", 24000, 30.0, "dropped", None,
        True, TWILL_PIN,
        "training/trainers/qwen3_tts.py:75,290, training/env_scripts/qwen3_tts_train.py:"
        "41,104-117",
        note="clips over max_clip_seconds (default 30, settable 0-120) are dropped; the "
             "reference clip is picked from clips of 3-15 s"),
    AudioTrainerRule(
        "voxcpm2", "VoxCPM2 LoRA (Twill)", "speech", 16000, None, "dropped", None, True,
        TWILL_PIN,
        "training/trainers/voxcpm.py:67,285-287, training/env_scripts/voxcpm_train.py:75-81",
        note="clips over max_batch_tokens (default 8192) are dropped; an empty clip is "
             "an error",
        unverified=("max_batch_tokens expressed in seconds", "single-speaker requirement")),
    AudioTrainerRule(
        "kokoro_voice", "Kokoro 82M voice fit (Twill)", "speech", 16000, 20.0, "truncated",
        12, True, TWILL_PIN,
        "training/trainers/kokoro_voice.py:64,258, training/env_scripts/"
        "kokoro_voice_train.py:30,47",
        note="reads only the first max_clip_seconds of each clip (default 20, settable "
             "3-60); needs at least 12 clips with distinct transcripts; English only"),
)

SPEECH_LAYOUT_NOTE = (
    "Twill's speech trainers read audio files with a same-stem .txt transcript "
    "(training/trainers/speech.py:8,24-33) - the layout of a cull speech export's data/ "
    "folder. A clip without a transcript is a hard error there. Bracket has no speech "
    "consumer and rejects kind=speech (bracket/dataset/cull.py:39-41,128-131)."
)


def rules_for(kind: str) -> tuple[AudioTrainerRule, ...]:
    return tuple(rule for rule in RULES if rule.kind == kind)


def fit(kind: str, durations: dict[str, float], distinct_texts: int | None = None,
        ) -> list[dict[str, Any]]:
    """How the items (id -> seconds) of an export meet each trainer's rules.

    Informational: it reports what each trainer would do, and never says a
    dataset is good enough to train on.
    """
    out: list[dict[str, Any]] = []
    for rule in rules_for(kind):
        over = sorted(i for i, d in durations.items()
                      if rule.max_clip_s is not None and d > rule.max_clip_s)
        entry: dict[str, Any] = {
            "trainer": rule.id, "label": rule.label, "sample_rate": rule.sample_rate,
            "max_clip_s": rule.max_clip_s, "over_max": rule.over_max,
            "over_max_count": len(over), "over_max_ids": over[:50],
            "single_speaker": rule.single_speaker, "note": rule.note,
            "confirmed_in": rule.confirmed_in, "source": rule.source,
            "unverified": list(rule.unverified),
        }
        if rule.min_items is not None:
            have = distinct_texts if distinct_texts is not None else len(durations)
            entry["min_items"] = rule.min_items
            entry["meets_min_items"] = have >= rule.min_items
        out.append(entry)
    return out


__all__ = ["AudioTrainerRule", "RULES", "SPEECH_LAYOUT_NOTE", "rules_for", "fit"]
