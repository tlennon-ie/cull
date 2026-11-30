"""Clip rules per video model family — frame grids and frame rates.

A video trainer only accepts clips whose frame count sits on its grid
(``step * n + offset``) at its frame rate. cull measures and conforms clips;
the training orchestrator validates them. This module is the single table of
those rules plus the pure planning maths:

    plan = plan_clip(available_frames=310, rule=get_rule("minimax_h3"))
    plan.frame_count   # 311 does not fit; 294 = 17*17+5 is the largest that does

Planning never pads and never time-stretches: it only chooses how many
frames to KEEP. A clip too short for the grid's minimum is rejected with a
reason.

The numbers come from the 2026-11-30 upgrade brief (read from ai-toolkit,
musubi-tuner and LTX-2 trainer source). They are not all re-confirmed here;
re-check them against a pinned trainer before relying on one. Resolution,
buckets and ``target_frames`` are training choices and are NOT decided here.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class ClipRule:
    """Frame grid ``step * n + offset`` (n >= 0) at ``fps`` for one family."""

    id: str
    label: str
    step: int
    offset: int
    fps: Fraction
    min_frames: int
    max_frames: int | None = None
    size_multiple: int | None = None
    note: str = ""

    def fits(self, frames: int) -> bool:
        """True when ``frames`` is on the grid and within the min/max bounds."""
        if frames < self.min_frames or (self.max_frames and frames > self.max_frames):
            return False
        return frames >= self.offset and (frames - self.offset) % self.step == 0

    def snap_down(self, frames: int, min_frames: int | None = None) -> int | None:
        """Largest allowed frame count ``<= frames``, or ``None`` if too short.

        ``min_frames`` raises (never lowers) the rule's own minimum.
        """
        floor = max(self.min_frames, min_frames or 0)
        ceiling = min(frames, self.max_frames) if self.max_frames else frames
        if ceiling < self.offset:
            return None
        snapped = ceiling - (ceiling - self.offset) % self.step
        return snapped if snapped >= floor else None


_RULES: tuple[ClipRule, ...] = (
    ClipRule("minimax_h3", "MiniMax-H3", 17, 5, Fraction(24), min_frames=5,
             size_multiple=32,
             note="grid points are 5, 22, 39, ...; musubi's official range is "
                  "124..345 frames (5-15 s) and ai-toolkit defaults to 39 - pass "
                  "min_frames / max_frames to match the trainer you use"),
    ClipRule("ltx2", "LTX-2 / LTX-2.5", 8, 1, Fraction(24), min_frames=9,
             note="Bracket's ai-toolkit preset uses 49 frames"),
    ClipRule("wan21", "Wan 2.1", 4, 1, Fraction(16), min_frames=5),
    ClipRule("wan22", "Wan 2.2", 4, 1, Fraction(24), min_frames=5,
             note="24 fps is the Wan 2.2 5B rate in ai-toolkit"),
    ClipRule("hunyuan_video", "HunyuanVideo (musubi)", 4, 1, Fraction(24), min_frames=5),
    ClipRule("framepack", "FramePack", 4, 1, Fraction(30), min_frames=5),
)

RULES: dict[str, ClipRule] = {rule.id: rule for rule in _RULES}

# The clip rule a caption profile implies when the caller names none.
PROFILE_RULES: dict[str, str] = {
    "minimax_h3": "minimax_h3",
    "ltx2": "ltx2",
    "wan": "wan21",
    "hunyuan_video_15": "hunyuan_video",
    "framepack": "framepack",
}


class UnknownClipRule(ValueError):
    """The requested clip rule id is not in the table."""


def get_rule(rule_id: str) -> ClipRule:
    try:
        return RULES[rule_id]
    except KeyError:
        raise UnknownClipRule(
            f"unknown clip rule {rule_id!r}; choose one of {sorted(RULES)}") from None


@dataclass(frozen=True)
class ClipPlan:
    """How many frames of a source to keep, and why (if any were dropped)."""

    frame_count: int
    fps: Fraction
    dropped_frames: int

    @property
    def duration_s(self) -> float:
        return float(Fraction(self.frame_count) / self.fps)


@dataclass(frozen=True)
class ClipRejection:
    """Why a source cannot yield a clip for a rule."""

    reason: str


def frames_at_fps(frame_count: int, source_fps: Fraction, target_fps: Fraction) -> int:
    """Frames available after converting ``source_fps`` -> ``target_fps``.

    Conversion drops or repeats frames to keep the same duration (no
    time-stretching), so the count scales with the rate and is floored.
    """
    if source_fps == target_fps:
        return frame_count
    return int(Fraction(frame_count) * target_fps / source_fps)


def plan_clip(
    available_frames: int, rule: ClipRule, *,
    max_frames: int | None = None, min_frames: int | None = None,
) -> ClipPlan | ClipRejection:
    """Choose the frame count to keep from ``available_frames`` at ``rule.fps``.

    ``max_frames`` caps the clip length and ``min_frames`` raises the shortest
    clip accepted (both are trainer choices the caller passes through; a cap
    that is not itself on the grid is lowered to the next grid point).
    """
    if available_frames <= 0:
        return ClipRejection("no frames available")
    ceiling = min(available_frames, max_frames) if max_frames else available_frames
    snapped = rule.snap_down(ceiling, min_frames)
    if snapped is None:
        floor = max(rule.min_frames, min_frames or 0)
        return ClipRejection(
            f"too short: {available_frames} frame(s) at {float(rule.fps):g} fps, but "
            f"{rule.label} needs at least {floor} on the {rule.step}n+{rule.offset} grid"
        )
    return ClipPlan(
        frame_count=snapped, fps=rule.fps, dropped_frames=available_frames - snapped)


def size_warning(width: int | None, height: int | None, rule: ClipRule) -> str | None:
    """A note when the frame size is not on the rule's multiple (never an error:
    resizing is a training choice)."""
    multiple = rule.size_multiple
    if not multiple or not width or not height:
        return None
    if width % multiple == 0 and height % multiple == 0:
        return None
    return f"{width}x{height} is not a multiple of {multiple}; the trainer will resize or crop"


__all__ = [
    "ClipRule", "RULES", "PROFILE_RULES", "UnknownClipRule", "get_rule", "ClipPlan",
    "ClipRejection", "frames_at_fps", "plan_clip", "size_warning",
]
