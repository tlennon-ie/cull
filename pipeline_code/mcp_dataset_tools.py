"""MCP tools for dataset preparation: caption profiles, re-captioning, edit pairs.

Kept out of ``mcp_server.py`` (already large). :func:`build_tools` returns
entries in the same ``name -> (description, handler, input_schema)`` shape as
``mcp_server.TOOLS``; the server merges them in. Handlers receive the server's
own ``ok`` / ``error`` envelope builders so responses stay uniform.
"""
from __future__ import annotations

from typing import Any, Callable

import cull_dataset
import dataset_ops

Envelope = Callable[..., Any]


def build_tools(ok: Envelope, error: Envelope) -> dict[str, tuple[str, Any, dict[str, Any]]]:
    """Tool registry entries bound to the server's response envelopes."""

    def list_caption_profiles(args: dict[str, Any]) -> Any:
        try:
            return ok(dataset_ops.list_caption_profiles(args.get("kind") or None))
        except dataset_ops.DatasetOpError as exc:
            return error(str(exc))

    def recaption(args: dict[str, Any]) -> Any:
        limit = args.get("limit")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)):
            return error("limit must be an integer")
        try:
            report = dataset_ops.recaption_job(
                str(args.get("slug") or ""), str(args.get("profile") or ""),
                categories=args.get("categories"),
                include_unreviewed=bool(args.get("include_unreviewed", False)),
                limit=args.get("limit"), dry_run=bool(args.get("dry_run", False)),
            )
        except dataset_ops.DatasetOpError as exc:
            return error(f"recaption failed: {exc}")
        return ok(report)

    def ingest_edit_pairs(args: dict[str, Any]) -> Any:
        controls = args.get("control_dirs")
        if not isinstance(controls, list) or not all(isinstance(c, str) for c in controls):
            return error("control_dirs must be a list of folder paths (control_1 first)")
        try:
            report = dataset_ops.ingest_edit_pairs(
                str(args.get("slug") or ""), str(args.get("targets_dir") or ""), controls,
                source=str(args.get("source") or dataset_ops.DEFAULT_PAIR_SOURCE),
            )
        except dataset_ops.DatasetOpError as exc:
            return error(f"pair ingest failed: {exc}")
        return ok(report)

    def ingest_reference_sets(args: dict[str, Any]) -> Any:
        try:
            report = dataset_ops.ingest_reference_sets(
                str(args.get("slug") or ""), str(args.get("targets_dir") or ""),
                str(args.get("refs_dir") or ""),
                source=str(args.get("source") or dataset_ops.DEFAULT_REFS_SOURCE),
            )
        except dataset_ops.DatasetOpError as exc:
            return error(f"reference ingest failed: {exc}")
        return ok(report)

    def ingest_audio(args: dict[str, Any]) -> Any:
        try:
            report = dataset_ops.ingest_audio(
                str(args.get("slug") or ""), str(args.get("input_dir") or ""),
                source=str(args.get("source") or "local"),
                role=str(args.get("role") or "music"),
            )
        except dataset_ops.DatasetOpError as exc:
            return error(f"audio ingest failed: {exc}")
        return ok(report)

    return {
        "cull_ingest_audio": (
            "Copy a folder of audio files into a job's audio library for music or "
            "speech datasets. role=music: <stem>.txt is the description and "
            "<stem>.lrc / <stem>.lyrics.txt the lyrics; role=speech: <stem>.txt is "
            "the transcript. BPM, key, time signature and language are taken only "
            "from <stem>.meta.json - nothing is inferred. Identical audio is "
            "ingested once; the source folder is only read.",
            ingest_audio,
            {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "input_dir": {"type": "string"},
                    "role": {"type": "string", "enum": ["music", "speech"]},
                    "source": {"type": "string"},
                },
                "required": ["slug", "input_dir"], "additionalProperties": False,
            },
        ),
        "cull_ingest_reference_sets": (
            "Queue target videos with ordered references (image, video, audio; at "
            "most 12) for video_ref datasets. refs_dir holds one sub-folder per "
            "target stem; its files in file-name order are the references, and a "
            "video named '<x>.visual.<ext>' is visual-only. Nothing is guessed: a "
            "target without a folder (or the reverse) is returned as unmatched.",
            ingest_reference_sets,
            {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "targets_dir": {"type": "string"},
                    "refs_dir": {"type": "string"},
                    "source": {"type": "string"},
                },
                "required": ["slug", "targets_dir", "refs_dir"],
                "additionalProperties": False,
            },
        ),
        "cull_list_caption_profiles": (
            "List per-model caption profiles: writing style, sidecar layout, "
            "token limit and trigger-word handling. A listed profile is a "
            "caption format, not proof a trainer supports that model.",
            list_caption_profiles,
            {
                "type": "object",
                "properties": {"kind": {"type": "string", "enum": list(cull_dataset.KINDS)}},
                "additionalProperties": False,
            },
        ),
        "cull_recaption": (
            "Caption a job's already-sorted items for a caption profile, in "
            "place, without re-sorting. Uses the job's configured local vision "
            "endpoint. Captions items with no caption or a scraped prompt; "
            "human-written and reviewed captions are never replaced. With an "
            "edit profile (e.g. qwen_image_edit) it drafts edit instructions "
            "from both images; drafts need human review before export. Use "
            "dry_run first to see what would be captioned.",
            recaption,
            {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "profile": {"type": "string"},
                    "categories": {"type": "array", "items": {"type": "string"}},
                    "include_unreviewed": {"type": "boolean"},
                    "limit": {"type": "integer", "minimum": 1},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["slug", "profile"], "additionalProperties": False,
            },
        ),
        "cull_ingest_edit_pairs": (
            "Queue edit pairs for a job from a folder of edited results plus "
            "ordered control folder(s) (control_1 = source image first), "
            "matched by identical file stem. Never guesses a pair: unmatched "
            "and ambiguous stems are returned, not resolved. The user's "
            "folders are only read.",
            ingest_edit_pairs,
            {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "targets_dir": {"type": "string"},
                    "control_dirs": {"type": "array", "items": {"type": "string"},
                                     "minItems": 1, "maxItems": 3},
                    "source": {"type": "string"},
                },
                "required": ["slug", "targets_dir", "control_dirs"],
                "additionalProperties": False,
            },
        ),
    }


__all__ = ["build_tools"]
