"""``cull caption …`` and ``cull pairs …`` — dataset-preparation CLI verbs.

Kept out of ``cull_cli.py`` (already large); :func:`register` adds the two
command groups to its sub-parser. The work lives in :mod:`dataset_ops`.

    cull caption profiles [--kind KIND] [--json]
    cull caption run --profile P [--job SLUG] [--dry-run] [--limit N]
                     [--include-unreviewed] [--categories A B]
                     [--base-url URL --model NAME [--api-key KEY]] [--json]
    cull pairs ingest --targets DIR --controls DIR [DIR ...] [--job SLUG]
                      [--source NAME] [--json]
    cull clips split --input FILE_OR_DIR --out DIR [--threshold T]
                     [--min-seconds S] [--json]
    cull refs ingest --targets DIR --refs DIR [--job SLUG] [--source NAME] [--json]
    cull audio ingest --input DIR [--role music|speech] [--job SLUG]
                      [--source NAME] [--json]
    cull audio split --input FILE_OR_DIR --out DIR [--noise-db N]
                     [--min-silence S] [--min-seconds S] [--max-seconds S]
                     [--pad S] [--json]
"""
from __future__ import annotations

import argparse
import sys
from typing import Any

import dataset_ops


def _cli() -> Any:
    """The host CLI module (imported lazily: it imports this module)."""
    import cull_cli
    return cull_cli


def _fail(args: argparse.Namespace, message: str) -> int:
    cli = _cli()
    return cli._emit_error_json(
        message, code=cli.EXIT_SUBPROCESS_FAIL, as_json=getattr(args, "json", False))


# ── caption ──────────────────────────────────────────────────────────────────


def cmd_caption_profiles(args: argparse.Namespace) -> int:
    cli = _cli()
    try:
        payload = dataset_ops.list_caption_profiles(args.kind)
    except dataset_ops.DatasetOpError as exc:
        return _fail(args, str(exc))
    if args.json:
        cli._emit(payload, as_json=True)
        return cli.EXIT_OK
    for row in payload["profiles"]:
        limit = row["token_limit"] if row["token_limit"] is not None else "?"
        print(f"{row['id']:<18} {row['layout']:<10} {row['style']:<17} "
              f"limit={limit!s:<5} {','.join(row['kinds'])}  {row['label']}")
    print(payload["note"], file=sys.stderr)
    return cli.EXIT_OK


def cmd_caption_run(args: argparse.Namespace) -> int:
    cli = _cli()
    job, code = cli._job_or_error(args.job, as_json=args.json)
    if job is None:
        return code
    try:
        report = dataset_ops.recaption_job(
            job.slug, args.profile, categories=args.categories,
            include_unreviewed=args.include_unreviewed, limit=args.limit,
            dry_run=args.dry_run, base_url=args.base_url, model=args.model,
            api_key=args.api_key,
        )
    except dataset_ops.DatasetOpError as exc:
        return _fail(args, f"caption run failed: {exc}")
    if args.json:
        cli._emit({"ok": not report["failed"], **report}, as_json=True)
    else:
        verb = "would caption" if report["dry_run"] else "captioned"
        print(f"{verb} {report['captioned_count']} item(s) for profile "
              f"{report['profile']!r} with {report['model']!r}; "
              f"skipped={report['skipped']} failed={len(report['failed'])}")
        for failure in report["failed"]:
            print(f"  FAILED {failure['item']}: {failure['reason']}", file=sys.stderr)
    return cli.EXIT_SUBPROCESS_FAIL if report["failed"] else cli.EXIT_OK


# ── pairs ────────────────────────────────────────────────────────────────────


def cmd_pairs_ingest(args: argparse.Namespace) -> int:
    cli = _cli()
    job, code = cli._job_or_error(args.job, as_json=args.json)
    if job is None:
        return code
    try:
        report = dataset_ops.ingest_edit_pairs(
            job.slug, args.targets, args.controls, source=args.source)
    except dataset_ops.DatasetOpError as exc:
        return _fail(args, f"pair ingest failed: {exc}")
    problems = report["unmatched_count"] + report["ambiguous_count"]
    if args.json:
        cli._emit({"ok": problems == 0, **report}, as_json=True)
    else:
        print(f"queued {report['ingested_count']} edit pair(s) -> {report['queue_dir']}; "
              f"unmatched={report['unmatched_count']} ambiguous={report['ambiguous_count']} "
              f"skipped={report['skipped_count']}")
        for kind in ("unmatched", "ambiguous", "skipped"):
            for entry in report[kind]:
                print(f"  {kind.upper()} {entry}", file=sys.stderr)
    # Nothing queued and something wrong is a failure; a partial ingest is a
    # success whose JSON ``ok: false`` + lists say what was left out.
    if problems and not report["ingested_count"]:
        return cli.EXIT_SUBPROCESS_FAIL
    return cli.EXIT_OK


# ── clips ────────────────────────────────────────────────────────────────────


def cmd_clips_split(args: argparse.Namespace) -> int:
    cli = _cli()
    try:
        report = dataset_ops.split_scenes(
            args.input, args.out, threshold=args.threshold, min_seconds=args.min_seconds)
    except dataset_ops.DatasetOpError as exc:
        return _fail(args, f"scene split failed: {exc}")
    if args.json:
        cli._emit({"ok": not report["failed"], **report}, as_json=True)
    else:
        print(f"wrote {report['clip_count']} scene clip(s) -> {report['out_dir']}; "
              f"failed={len(report['failed'])}")
        for failure in report["failed"]:
            print(f"  FAILED {failure['source']}: {failure['reason']}", file=sys.stderr)
    return cli.EXIT_SUBPROCESS_FAIL if report["failed"] else cli.EXIT_OK


# ── refs ─────────────────────────────────────────────────────────────────────


def cmd_refs_ingest(args: argparse.Namespace) -> int:
    cli = _cli()
    job, code = cli._job_or_error(args.job, as_json=args.json)
    if job is None:
        return code
    try:
        report = dataset_ops.ingest_reference_sets(
            job.slug, args.targets, args.refs, source=args.source)
    except dataset_ops.DatasetOpError as exc:
        return _fail(args, f"reference ingest failed: {exc}")
    problems = report["unmatched_count"] + report["skipped_count"]
    if args.json:
        cli._emit({"ok": problems == 0, **report}, as_json=True)
    else:
        print(f"queued {report['ingested_count']} video(s) with references -> "
              f"{report['queue_dir']}; unmatched={report['unmatched_count']} "
              f"skipped={report['skipped_count']}")
        for kind in ("unmatched", "skipped"):
            for entry in report[kind]:
                print(f"  {kind.upper()} {entry}", file=sys.stderr)
    if problems and not report["ingested_count"]:
        return cli.EXIT_SUBPROCESS_FAIL
    return cli.EXIT_OK


# ── audio ────────────────────────────────────────────────────────────────────


def cmd_audio_ingest(args: argparse.Namespace) -> int:
    cli = _cli()
    job, code = cli._job_or_error(args.job, as_json=args.json)
    if job is None:
        return code
    try:
        report = dataset_ops.ingest_audio(
            job.slug, args.input, source=args.source, role=args.role)
    except dataset_ops.DatasetOpError as exc:
        return _fail(args, f"audio ingest failed: {exc}")
    if args.json:
        cli._emit({"ok": not report["failed"], **report}, as_json=True)
    else:
        print(f"ingested {report['ingested_count']} {report['role']} file(s) -> "
              f"{report['library_dir']}; duplicates={report['duplicate_count']} "
              f"failed={len(report['failed'])}")
    return cli.EXIT_SUBPROCESS_FAIL if report["failed"] else cli.EXIT_OK


def cmd_audio_split(args: argparse.Namespace) -> int:
    cli = _cli()
    try:
        report = dataset_ops.split_audio(
            args.input, args.out, noise_db=args.noise_db, min_silence_s=args.min_silence,
            min_seconds=args.min_seconds, max_seconds=args.max_seconds, pad_s=args.pad)
    except dataset_ops.DatasetOpError as exc:
        return _fail(args, f"audio split failed: {exc}")
    if args.json:
        cli._emit({"ok": not report["failed"], **report}, as_json=True)
    else:
        print(f"wrote {report['segment_count']} segment(s) -> {report['out_dir']}; "
              f"hard cuts={report['hard_cut_count']} failed={len(report['failed'])}")
        for failure in report["failed"]:
            print(f"  FAILED {failure['source']}: {failure['reason']}", file=sys.stderr)
    return cli.EXIT_SUBPROCESS_FAIL if report["failed"] else cli.EXIT_OK


# ── registration ─────────────────────────────────────────────────────────────


def _group(sub: Any, name: str, help_text: str) -> tuple[argparse.ArgumentParser, Any]:
    parser = sub.add_parser(name, help=help_text)
    parser.set_defaults(func=lambda _args: _cli()._require_subcommand(parser))
    return parser, parser.add_subparsers(dest=f"{name}_command", metavar="<subcommand>")


def register(sub: Any) -> None:
    """Add the ``caption`` and ``pairs`` command groups to the root sub-parser."""
    cli = _cli()

    _caption, caption_sub = _group(
        sub, "caption", "Caption profiles and re-captioning of sorted items.")
    p_profiles = caption_sub.add_parser(
        "profiles", help="List per-model caption profiles (style, layout, limits).")
    p_profiles.add_argument("--kind", default=None, help="Only profiles for this dataset kind.")
    cli._add_json_flag(p_profiles)
    p_profiles.set_defaults(func=cmd_caption_profiles)

    p_run = caption_sub.add_parser(
        "run", help="Caption sorted items for a profile, in place (no re-sorting). "
                    "Calls the job's local vision endpoint.")
    p_run.add_argument("--profile", required=True, help="Caption profile id.")
    p_run.add_argument("--job", default=None, help="Job slug (default: active job).")
    p_run.add_argument("--categories", nargs="+", default=None, metavar="NAME")
    p_run.add_argument("--limit", type=int, default=None, help="Caption at most N items.")
    p_run.add_argument("--dry-run", action="store_true",
                       help="List what would be captioned; call no model.")
    p_run.add_argument("--include-unreviewed", action="store_true",
                       help="Also replace unreviewed model/unknown captions "
                            "(human and reviewed captions are never replaced).")
    p_run.add_argument("--base-url", default=None, help="Override: OpenAI-compatible server URL.")
    p_run.add_argument("--model", default=None, help="Override: model id on that server.")
    p_run.add_argument("--api-key", default=None, help="Override: API key for that server.")
    cli._add_json_flag(p_run)
    p_run.set_defaults(func=cmd_caption_run)

    _pairs, pairs_sub = _group(sub, "pairs", "Edit pairs (target + ordered controls).")
    p_ingest = pairs_sub.add_parser(
        "ingest", help="Queue edit pairs from a targets folder and control folder(s), "
                       "matched by identical file stem. Nothing is guessed.")
    p_ingest.add_argument("--targets", required=True, help="Folder of edited results.")
    p_ingest.add_argument("--controls", required=True, nargs="+", metavar="DIR",
                          help="Control folder(s) in order: control_1 (source) first.")
    p_ingest.add_argument("--job", default=None, help="Job slug (default: active job).")
    p_ingest.add_argument("--source", default=dataset_ops.DEFAULT_PAIR_SOURCE,
                          help="Queue source name for the pairs.")
    cli._add_json_flag(p_ingest)
    p_ingest.set_defaults(func=cmd_pairs_ingest)

    _clips, clips_sub = _group(sub, "clips", "Derived video clips (sources are never modified).")
    p_split = clips_sub.add_parser(
        "split", help="Cut a video (or a folder of videos) into one clip per scene, "
                      "audio kept, each with a record of its source and cut times.")
    p_split.add_argument("--input", required=True, help="Video file or folder of videos.")
    p_split.add_argument("--out", required=True, help="Folder for the derived clips.")
    p_split.add_argument("--threshold", type=float, default=None,
                         help="Scene-change sensitivity 0-1 (default 0.4; lower = more cuts).")
    p_split.add_argument("--min-seconds", type=float, default=None,
                         help="Drop scenes shorter than this (default 1.0).")
    cli._add_json_flag(p_split)
    p_split.set_defaults(func=cmd_clips_split)

    _refs, refs_sub = _group(sub, "refs", "Reference sets for video targets (video_ref).")
    p_refs = refs_sub.add_parser(
        "ingest", help="Queue target videos with ordered references. --refs holds one "
                       "sub-folder per target stem; its files in name order are the "
                       "references (name a video '<x>.visual.mp4' for visual-only).")
    p_refs.add_argument("--targets", required=True, help="Folder of target videos.")
    p_refs.add_argument("--refs", required=True, help="Folder of per-target reference folders.")
    p_refs.add_argument("--job", default=None, help="Job slug (default: active job).")
    p_refs.add_argument("--source", default=dataset_ops.DEFAULT_REFS_SOURCE,
                        help="Queue source name.")
    cli._add_json_flag(p_refs)
    p_refs.set_defaults(func=cmd_refs_ingest)

    _audio, audio_sub = _group(sub, "audio", "Audio library for music and speech datasets.")
    p_audio = audio_sub.add_parser(
        "ingest", help="Copy a folder of audio into the job's audio library. Lyrics, "
                       "BPM, key and language come only from sidecar files you supply.")
    p_audio.add_argument("--input", required=True, help="Folder of audio files.")
    p_audio.add_argument("--role", choices=("music", "speech"), default="music",
                         help="music: <stem>.txt is the description; "
                              "speech: <stem>.txt is the transcript.")
    p_audio.add_argument("--job", default=None, help="Job slug (default: active job).")
    p_audio.add_argument("--source", default="local", help="Library source name.")
    cli._add_json_flag(p_audio)
    p_audio.set_defaults(func=cmd_audio_ingest)

    p_asplit = audio_sub.add_parser(
        "split", help="Split recordings at silences (no model) into FLAC segments, each "
                      "with a record of its source and cut times.")
    p_asplit.add_argument("--input", required=True, help="Audio file or folder.")
    p_asplit.add_argument("--out", required=True, help="Folder for the segments.")
    p_asplit.add_argument("--noise-db", type=float, default=None,
                          help="Silence threshold in dB (default -40; raise for noisy audio).")
    p_asplit.add_argument("--min-silence", type=float, default=None,
                          help="Shortest silence that splits, seconds (default 0.4).")
    p_asplit.add_argument("--min-seconds", type=float, default=None,
                          help="Shortest segment kept (default 2).")
    p_asplit.add_argument("--max-seconds", type=float, default=None,
                          help="Longest segment; longer stretches are hard-cut and flagged "
                               "(default 30).")
    p_asplit.add_argument("--pad", type=float, default=None,
                          help="Silence kept at each edge, seconds (default 0.1).")
    cli._add_json_flag(p_asplit)
    p_asplit.set_defaults(func=cmd_audio_split)


__all__ = ["register", "cmd_caption_profiles", "cmd_caption_run", "cmd_pairs_ingest",
           "cmd_clips_split", "cmd_refs_ingest", "cmd_audio_ingest", "cmd_audio_split"]
