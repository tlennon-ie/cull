"""Read-only size / shape report for a ``cull-dataset`` export.

Answers "what did I just export?" before a training run: how many items per
split, which resolutions and aspect ratios, clip lengths against the frame
grid, audio durations and sample rates, and caption lengths against the caption
profile's token limit.

It reports measurements recorded in the manifest; it never judges whether a
dataset is "enough" - cull has no verified minimum item counts for any trainer,
so none are invented here. Token counts are estimates.
"""
from __future__ import annotations

from collections import Counter
from math import gcd
from pathlib import Path
from statistics import median
from typing import Any, Iterable

import audio_trainer_rules
import caption_layouts
import caption_profiles
import clip_rules
import cull_dataset

# Common training aspect ratios, used only to group items for reading.
_ASPECTS: tuple[tuple[str, float], ...] = (
    ("9:21", 9 / 21), ("9:16", 9 / 16), ("2:3", 2 / 3), ("3:4", 3 / 4), ("4:5", 4 / 5),
    ("1:1", 1.0), ("5:4", 5 / 4), ("4:3", 4 / 3), ("3:2", 3 / 2), ("16:9", 16 / 9),
    ("21:9", 21 / 9),
)
_MAX_LISTED = 50


def aspect_bucket(width: int, height: int) -> str:
    """The nearest common aspect ratio to ``width`` x ``height``."""
    ratio = width / height
    return min(_ASPECTS, key=lambda item: abs(item[1] - ratio))[0]


def _spread(values: Iterable[float]) -> dict[str, float] | None:
    numbers = sorted(v for v in values if isinstance(v, (int, float)))
    if not numbers:
        return None
    return {"min": numbers[0], "median": median(numbers), "max": numbers[-1],
            "total": round(sum(numbers), 3)}


def _counts(values: Iterable[Any]) -> dict[str, int]:
    return {str(k): v for k, v in sorted(Counter(values).items(), key=lambda kv: (-kv[1],
                                                                                 str(kv[0])))}


def _image_part(items: list[dict[str, Any]]) -> dict[str, Any]:
    sized = [(i["width"], i["height"]) for i in items
             if isinstance(i.get("width"), int) and isinstance(i.get("height"), int)
             and i["width"] > 0 and i["height"] > 0]
    exact = []
    for w, h in sized:
        d = gcd(w, h)
        exact.append(f"{w // d}:{h // d}")
    return {
        "measured_count": len(sized),
        "resolutions": _counts(f"{w}x{h}" for w, h in sized),
        "aspect_buckets": _counts(aspect_bucket(w, h) for w, h in sized),
        "exact_aspects": _counts(exact),
        "megapixels": _spread(round(w * h / 1e6, 3) for w, h in sized),
        "shortest_side": _spread(min(w, h) for w, h in sized),
    }


def _video_part(items: list[dict[str, Any]], rule_id: str | None) -> dict[str, Any]:
    frames = [i["frame_count"] for i in items if isinstance(i.get("frame_count"), int)]
    part: dict[str, Any] = {
        "fps": _counts(i["fps"] for i in items if i.get("fps") is not None),
        "frame_count": _spread(frames),
        "frame_counts": _counts(frames),
        "duration_s": _spread(i["duration_s"] for i in items if "duration_s" in i),
        "with_audio": sum(1 for i in items if i.get("has_audio") is True),
        "without_audio": sum(1 for i in items if i.get("has_audio") is False),
    }
    if rule_id and rule_id in clip_rules.RULES:
        rule = clip_rules.RULES[rule_id]
        off = [i["id"] for i in items if isinstance(i.get("frame_count"), int)
               and (i["frame_count"] - rule.offset) % rule.step != 0]
        part["clip_rule"] = {
            "id": rule.id, "grid": f"{rule.step}n+{rule.offset}", "note": rule.note,
            "off_grid_count": len(off), "off_grid_ids": off[:_MAX_LISTED]}
    return part


def _audio_part(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "duration_s": _spread(i["duration_s"] for i in items if "duration_s" in i),
        "sample_rates": _counts(i["sample_rate"] for i in items if i.get("sample_rate")),
        "channels": _counts(i["channels"] for i in items if i.get("channels")),
    }


def _caption_part(root: Path, items: list[dict[str, Any]], profile_id: str | None,
                  ) -> dict[str, Any]:
    limit = None
    if profile_id:
        try:
            limit = caption_profiles.get_profile(profile_id).token_limit
        except (KeyError, ValueError):
            limit = None
    estimates: dict[str, int] = {}
    texts: set[str] = set()
    for item in items:
        rel = item.get("caption_file")
        if not isinstance(rel, str):
            continue
        path = (root / rel).resolve()
        if root not in path.parents or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        estimates[str(item.get("id"))] = caption_layouts.estimate_tokens(text)
        texts.add(" ".join(text.split()).lower())
    over = sorted(k for k, v in estimates.items() if limit is not None and v > limit)
    return {
        "profile": profile_id, "token_limit": limit,
        "token_estimate": _spread(estimates.values()),
        "over_limit_count": len(over), "over_limit_ids": over[:_MAX_LISTED],
        "sources": _counts(i.get("caption_source") or "unknown" for i in items),
        "reviewed": sum(1 for i in items if i.get("reviewed") is True),
        "distinct_texts": len(texts),
        "note": "token counts are estimates, not the trainer's tokenizer",
    }


def report_export(export_dir: str | Path, *, clip_rule: str | None = None) -> dict[str, Any]:
    """Size and shape of the export at ``export_dir`` (read-only).

    Raises :class:`cull_dataset.DatasetContractError` when there is no readable
    manifest. ``clip_rule`` checks clip lengths against that frame grid.
    """
    root = Path(export_dir).resolve()
    manifest = cull_dataset.load_manifest(root)
    items = [i for i in manifest.get("items", []) if isinstance(i, dict)]
    kind = manifest.get("kind")
    report: dict[str, Any] = {
        "export_dir": str(root), "kind": kind, "item_count": len(items),
        "splits": _counts(i.get("split") or "train" for i in items),
        "trigger_word": manifest.get("trigger_word"),
        "captions": _caption_part(root, items, manifest.get("caption_profile")),
        "controls_per_item": _counts(len(i.get("controls") or []) for i in items),
        "references_per_item": _counts(len(i.get("references") or []) for i in items),
        "minimum_item_count": None,
        "minimum_item_count_note": "UNVERIFIED - apart from any trainer rule listed "
                                   "above, cull has no confirmed minimum, so it does not "
                                   "judge whether this is enough",
    }
    if kind in ("image", "image_edit", "video", "video_ref"):
        report["frames"] = _image_part(items)
    if kind in ("video", "video_ref"):
        report["video"] = _video_part(items, clip_rule)
    if kind in ("music", "speech"):
        report["audio"] = _audio_part(items)
        durations = {str(i.get("id")): float(i["duration_s"]) for i in items
                     if isinstance(i.get("duration_s"), (int, float))}
        report["trainer_fit"] = audio_trainer_rules.fit(
            kind, durations, report["captions"]["distinct_texts"])
        if kind == "speech":
            report["trainer_fit_note"] = audio_trainer_rules.SPEECH_LAYOUT_NOTE
    return report


def render_text(report: dict[str, Any]) -> str:
    """A short human-readable version of :func:`report_export`."""
    lines = [f"{report['kind']} export: {report['item_count']} items "
             f"({', '.join(f'{k} {v}' for k, v in report['splits'].items()) or 'none'})"]
    frames = report.get("frames")
    if frames and frames["measured_count"]:
        lines.append("aspect ratios: " + ", ".join(
            f"{k} x{v}" for k, v in frames["aspect_buckets"].items()))
        lines.append("resolutions:   " + ", ".join(
            f"{k} x{v}" for k, v in list(frames["resolutions"].items())[:12]))
    video = report.get("video")
    if video and video["frame_count"]:
        fc = video["frame_count"]
        lines.append(f"frames: {fc['min']}..{fc['max']} (median {fc['median']}); "
                     f"fps {', '.join(video['fps']) or '?'}; with audio {video['with_audio']}")
        if "clip_rule" in video:
            rule = video["clip_rule"]
            lines.append(f"clip rule {rule['id']} ({rule['grid']}): "
                         f"{rule['off_grid_count']} off the grid")
    audio = report.get("audio")
    if audio and audio["duration_s"]:
        d = audio["duration_s"]
        lines.append(f"audio: {d['total']} s total, {d['min']}..{d['max']} s; "
                     f"sample rates {', '.join(audio['sample_rates']) or '?'}")
    for entry in report.get("trainer_fit", []):
        parts = [f"resamples to {entry['sample_rate']} Hz"]
        if entry["max_clip_s"] is not None:
            parts.append(f"{entry['over_max_count']} clip(s) over {entry['max_clip_s']:g} s "
                         f"would be {entry['over_max'].replace('_', ' ')}")
        if "min_items" in entry:
            parts.append(f"needs {entry['min_items']} distinct clips: "
                         f"{'met' if entry['meets_min_items'] else 'NOT met'}")
        if entry["unverified"]:
            parts.append("unverified: " + ", ".join(entry["unverified"]))
        lines.append(f"  {entry['label']}: " + "; ".join(parts))
    cap = report["captions"]
    if cap["token_estimate"]:
        t = cap["token_estimate"]
        limit = cap["token_limit"] if cap["token_limit"] is not None else "unknown"
        lines.append(f"caption tokens (estimate): {t['min']}..{t['max']}, limit {limit}, "
                     f"{cap['over_limit_count']} over")
    lines.append("minimum item count: " + report["minimum_item_count_note"])
    return "\n".join(lines)


__all__ = ["aspect_bucket", "report_export", "render_text"]
