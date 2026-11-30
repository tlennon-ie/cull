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

    def _audio(label: str, call: Callable[[], Any]) -> Any:
        try:
            return ok(call())
        except dataset_ops.DatasetOpError as exc:
            return error(f"{label} failed: {exc}")
        except (OSError, ValueError) as exc:
            return error(f"{label} failed: {type(exc).__name__}: {exc}")

    def _slug(args: dict[str, Any]) -> str:
        return str(args.get("slug") or "")

    def audio_env_check(args: dict[str, Any]) -> Any:
        return _audio("audio env-check", dataset_ops.audio_env_check)

    def audio_analyze(args: dict[str, Any]) -> Any:
        return _audio("audio analyze", lambda: dataset_ops.audio_analyze(
            _slug(args), redo=bool(args.get("redo", False))))

    def audio_caption(args: dict[str, Any]) -> Any:
        tasks = args.get("tasks") or ["caption", "tags"]
        if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
            return error("tasks must be a list of strings")
        return _audio("audio caption", lambda: dataset_ops.audio_caption(
            _slug(args), tasks=tasks, redo=bool(args.get("redo", False))))

    def audio_lyrics(args: dict[str, Any]) -> Any:
        return _audio("audio lyrics", lambda: dataset_ops.audio_lyrics(
            _slug(args), engine=str(args.get("engine") or "qwen"),
            redo=bool(args.get("redo", False)), separate=bool(args.get("separate", False))))

    def audio_transcribe(args: dict[str, Any]) -> Any:
        return _audio("audio transcribe", lambda: dataset_ops.audio_transcribe(
            _slug(args), redo=bool(args.get("redo", False)),
            language=str(args["language"]) if args.get("language") else None))

    def audio_speakers(args: dict[str, Any]) -> Any:
        return _audio("audio speakers", lambda: dataset_ops.audio_speakers(_slug(args)))

    def audio_review(args: dict[str, Any]) -> Any:
        return _audio("audio review", lambda: dataset_ops.audio_tracks(
            _slug(args), role=str(args["role"]) if args.get("role") else None))

    def report_dataset(args: dict[str, Any]) -> Any:
        import cull_dataset
        import dataset_report
        export_dir = str(args.get("export_dir") or "").strip()
        if not export_dir:
            return error("export_dir is required")
        try:
            return ok(dataset_report.report_export(
                export_dir, clip_rule=str(args["clip_rule"]) if args.get("clip_rule") else None))
        except (cull_dataset.DatasetContractError, OSError) as exc:
            return error(f"report failed: {exc}")

    def _number(args: dict[str, Any], key: str) -> float | None:
        value = args.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise dataset_ops.DatasetOpError(f"{key} must be a number")
        return float(value)

    def split_audio(args: dict[str, Any]) -> Any:
        return _audio("audio split", lambda: dataset_ops.split_audio(
            str(args.get("input") or ""), str(args.get("out_dir") or ""),
            **{k: _number(args, k) for k in ("noise_db", "min_silence_s", "min_seconds",
                                             "max_seconds", "pad_s")}))

    def split_scenes(args: dict[str, Any]) -> Any:
        return _audio("scene split", lambda: dataset_ops.split_scenes(
            str(args.get("input") or ""), str(args.get("out_dir") or ""),
            threshold=_number(args, "threshold"), min_seconds=_number(args, "min_seconds")))

    num = {"type": "number"}
    slug_only = {"type": "object", "properties": {"slug": {"type": "string"},
                                                  "redo": {"type": "boolean"}},
                 "required": ["slug"], "additionalProperties": False}
    audio_tools = {
        "cull_audio_env_check": (
            "Show the audio-model interpreter, the configured local model paths, free GPU "
            "memory, and per tool whether it is usable and why not. Call this first.",
            audio_env_check,
            {"type": "object", "properties": {}, "additionalProperties": False},
        ),
        "cull_audio_analyze": (
            "Propose BPM and key for a job's music from librosa signal analysis (no model, "
            "no GPU). Results are PROPOSALS for a person to accept: BPM may be half or "
            "double the real tempo and key is an estimate.",
            audio_analyze, slug_only,
        ),
        "cull_audio_caption": (
            "Propose music descriptions and tags with the local music model (needs about "
            "19 GB of free GPU; refuses if the GPU is busy - ask the user before running). "
            "Answers are stored unchanged as proposals; the model can exceed length limits "
            "and get tags wrong.",
            audio_caption,
            {"type": "object",
             "properties": {"slug": {"type": "string"}, "redo": {"type": "boolean"},
                            "tasks": {"type": "array", "items": {
                                "type": "string", "enum": ["caption", "tags", "lyrics"]}}},
             "required": ["slug"], "additionalProperties": False},
        ),
        "cull_audio_lyrics": (
            "Propose sung lyrics. engine: qwen (ASR model, measured more accurate), moss "
            "(music model, unreliable for lyrics) or both (one proposal each, to compare). "
            "separate=true isolates vocals first. No section tags are ever added. Uses the "
            "GPU; ask the user before running.",
            audio_lyrics,
            {"type": "object",
             "properties": {"slug": {"type": "string"}, "redo": {"type": "boolean"},
                            "engine": {"type": "string", "enum": ["qwen", "moss", "both"]},
                            "separate": {"type": "boolean"}},
             "required": ["slug"], "additionalProperties": False},
        ),
        "cull_audio_transcribe": (
            "Propose transcripts for a job's speech clips with the local ASR model (GPU; ask "
            "the user before running). A transcript must be accepted by a person before it "
            "can be exported.",
            audio_transcribe,
            {"type": "object",
             "properties": {"slug": {"type": "string"}, "redo": {"type": "boolean"},
                            "language": {"type": "string"}},
             "required": ["slug"], "additionalProperties": False},
        ),
        "cull_audio_speakers": (
            "Flag speech clips whose voice may differ from the rest of the set or changes "
            "within the clip. Not diarization; may miss overlapping or similar-sounding "
            "voices; NEVER report an unflagged clip as verified single-speaker.",
            audio_speakers,
            {"type": "object", "properties": {"slug": {"type": "string"}},
             "required": ["slug"], "additionalProperties": False},
        ),
        "cull_audio_review": (
            "List a job's audio tracks with each field's value, where it came from, and the "
            "proposals waiting for a decision. Accepting or rejecting a proposal is the "
            "user's decision and is done in the dashboard or with 'cull audio accept/reject' "
            "- there is deliberately no tool for it.",
            audio_review,
            {"type": "object",
             "properties": {"slug": {"type": "string"},
                            "role": {"type": "string", "enum": ["music", "speech"]}},
             "required": ["slug"], "additionalProperties": False},
        ),
    }
    prep_tools = {
        "cull_report_dataset": (
            "Read-only size / shape report of a cull-dataset export: items per split, "
            "resolutions and aspect ratios, clip lengths (optionally against a clip_rule "
            "frame grid), audio durations, caption token estimates against the profile "
            "limit. It never judges whether the item count is enough (no verified minimum).",
            report_dataset,
            {"type": "object",
             "properties": {"export_dir": {"type": "string"}, "clip_rule": {"type": "string"}},
             "required": ["export_dir"], "additionalProperties": False},
        ),
        "cull_split_audio": (
            "Split a recording (or a folder of them) at silences into FLAC segments with a "
            "record of source and cut times. No model. out_dir must be outside cull's data "
            "folders; sources are only read. Segments cut at max_seconds are flagged hard_cut.",
            split_audio,
            {"type": "object",
             "properties": {"input": {"type": "string"}, "out_dir": {"type": "string"},
                            "noise_db": num, "min_silence_s": num, "min_seconds": num,
                            "max_seconds": num, "pad_s": num},
             "required": ["input", "out_dir"], "additionalProperties": False},
        ),
        "cull_split_scenes": (
            "Cut a video (or a folder of them) into one clip per scene with ffmpeg, audio "
            "kept in sync, each with a record of source and cut times. out_dir must be "
            "outside cull's queue and sorted folders; sources are only read.",
            split_scenes,
            {"type": "object",
             "properties": {"input": {"type": "string"}, "out_dir": {"type": "string"},
                            "threshold": num, "min_seconds": num},
             "required": ["input", "out_dir"], "additionalProperties": False},
        ),
    }
    return {
        **audio_tools,
        **prep_tools,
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
