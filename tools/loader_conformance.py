"""Run each trainer's OWN dataset loader over a ``cull-dataset`` export.

    python tools/loader_conformance.py EXPORT_DIR
        --ai-toolkit REPO --ai-toolkit-python PY
        --musubi REPO --musubi-python PY
        --sd-scripts REPO --sd-scripts-python PY      [--json]

(or the env vars ``CULL_TRAINER_AI_TOOLKIT`` / ``..._PYTHON``,
``CULL_TRAINER_MUSUBI`` / ``..._PYTHON``, ``CULL_TRAINER_SD_SCRIPTS`` /
``..._PYTHON``). Trainers you do not name are skipped.

Each probe in ``tools/loader_probes/`` runs in that trainer's interpreter, on
CPU, offline, with no model weights, and drives the trainer's real dataset
classes (file discovery, caption-sidecar lookup, control pairing, size probe,
bucketing, decode). This script then checks that what the trainer would train
on is exactly the manifest's ``train`` items with the same captions and
controls.

This is half of what makes a dataset type ``supported``. The other half is a
real training run that saves an adapter; passing here proves only that the
loader reads the export the way the manifest describes. Not part of CI: it
needs the trainers installed, and it is slow (about 30 s per ai-toolkit run).

Known limits, stated in the output: ai-toolkit's model object is a stub (so a
model's own caption parsing is not exercised); ``video_ref`` references and
musubi audio are not probed; the ``val`` split is not given to any trainer.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

PROBES = Path(__file__).resolve().parent / "loader_probes"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline_code"))

import cull_dataset  # noqa: E402

TIMEOUT_S = 900
# (trainer, kinds it is probed for, probe script, how the kind maps to the probe's --kind)
_PLAN: dict[str, dict[str, str]] = {
    "ai_toolkit": {"image": "image", "image_edit": "image_edit", "video": "video",
                   "video_ref": "video", "music": "audio", "speech": "audio"},
    "musubi": {"image": "image", "image_edit": "image_edit", "video": "video",
               "video_ref": "video"},
    "sd_scripts": {"image": "image", "image_edit": "image_edit"},
}
_SCRIPT = {"ai_toolkit": "probe_aitoolkit.py", "musubi": "probe_musubi.py",
           "sd_scripts": "probe_sdscripts.py"}
_NOTES = {
    "ai_toolkit": "model object is a stub: the model's own caption parsing is not exercised",
    "musubi": "architecture defaults: qi (image), qie (image_edit), wan (video)",
    "sd_scripts": "control images are checked through conditioning_data_dir",
}


def _stem(path: str) -> str:
    return Path(str(path).replace("\\", "/")).stem.lower()


def expected_items(export_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    """Manifest ``train`` items as ``{id, caption, controls}`` (captions read from disk)."""
    manifest = cull_dataset.load_manifest(export_dir)
    out = []
    for item in manifest.get("items", []):
        if item.get("split", "train") != "train":
            continue
        caption = (export_dir / item["caption_file"]).read_text(encoding="utf-8")
        out.append({"id": _stem(item["target"]), "caption": caption.strip(),
                    "controls": [_stem(c) for c in item.get("controls") or []]})
    return str(manifest.get("kind")), out


def compare(expected: list[dict[str, Any]], probe: dict[str, Any], *,
            check_controls: bool) -> list[str]:
    """Differences between the manifest and what the trainer's loader returned."""
    problems: list[str] = []
    if "error" in probe:
        return [f"loader raised: {probe['error']}"]
    seen: dict[str, dict[str, Any]] = {}
    for item in probe.get("items", []):
        seen.setdefault(_stem(item["path"]), item)   # musubi yields one row per frame bucket
    want = {e["id"]: e for e in expected}
    for missing in sorted(set(want) - set(seen)):
        problems.append(f"{missing}: in the manifest but the trainer did not load it")
    for extra in sorted(set(seen) - set(want)):
        problems.append(f"{extra}: loaded by the trainer but not a train item in the manifest")
    for key in sorted(set(want) & set(seen)):
        got = seen[key]
        if (got.get("caption") or "").strip() != want[key]["caption"]:
            problems.append(f"{key}: caption differs from the sidecar")
        if got.get("load_error"):
            problems.append(f"{key}: {got['load_error']}")
        if check_controls and want[key]["controls"]:
            paths = got.get("control_paths") or ([got["control_path"]]
                                                 if got.get("control_path") else [])
            if not paths:
                problems.append(f"{key}: control image was not paired by the trainer")
    for dropped in probe.get("discovered_but_not_yielded") or []:
        problems.append(f"{_stem(dropped)}: found but not yielded (too short for the "
                        "target frames?)")
    for skipped in probe.get("images_skipped_no_caption") or []:
        problems.append(f"{_stem(skipped)}: silently skipped (no caption)")
    return problems


def _snapshot(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*")}


def run_probe(trainer: str, python: str, repo: str, kind: str, export_dir: Path,
              work_dir: Path, frames: int) -> dict[str, Any]:
    data = export_dir / cull_dataset.DATA_DIR
    control = export_dir / "control_1"
    cmd = [python, str(PROBES / _SCRIPT[trainer]), str(data), "--repo", repo]
    probe_kind = _PLAN[trainer][kind]
    if trainer != "sd_scripts":
        cmd += ["--kind", probe_kind]
    if kind == "image_edit":
        cmd += ["--control", str(control)]
    if trainer == "ai_toolkit" and probe_kind == "video":
        cmd += ["--num-frames", str(frames)]
    if trainer == "musubi" and probe_kind == "video":
        cmd += ["--target-frames", str(frames)]
    if trainer in ("musubi", "sd_scripts"):
        cmd += ["--work-dir", str(work_dir)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    env.pop("PYTHONPATH", None)
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", env=env, timeout=TIMEOUT_S, cwd=repo)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"could not run the probe: {exc}"}
    start = done.stdout.find("{")
    try:
        return json.loads(done.stdout[start:]) if start >= 0 else {
            "error": f"no JSON from the probe (exit {done.returncode}): "
                     f"{done.stderr.strip()[-400:]}"}
    except json.JSONDecodeError:
        return {"error": f"unreadable probe output (exit {done.returncode}): "
                         f"{done.stdout.strip()[-400:]}"}


def check_export(export_dir: Path, trainers: dict[str, tuple[str, str]], work_dir: Path,
                 frames: int = 9) -> dict[str, Any]:
    kind, expected = expected_items(export_dir)
    before = _snapshot(export_dir)
    results = []
    for trainer, (repo, python) in trainers.items():
        if kind not in _PLAN[trainer]:
            results.append({"trainer": trainer, "status": "not_probed",
                            "reason": f"no {kind} loader probe for this trainer"})
            continue
        probe = run_probe(trainer, python, repo, kind, export_dir, work_dir, frames)
        problems = compare(expected, probe, check_controls=kind == "image_edit")
        results.append({"trainer": trainer, "status": "fail" if problems else "pass",
                        "loaded": probe.get("count"), "expected": len(expected),
                        "problems": problems, "note": _NOTES[trainer]})
    changed = sorted(_snapshot(export_dir) ^ before)
    limits = ["the val split is not given to any trainer"]
    if kind == "video_ref":
        limits.append("references (refs/) are not probed: no trainer reads them from a "
                      "folder; they need a trainer config rendered from the manifest")
    return {"export_dir": str(export_dir), "kind": kind, "results": results,
            "export_changed": changed, "limits": limits,
            "ok": bool(results) and not changed
            and all(r["status"] != "fail" for r in results)
            and any(r["status"] == "pass" for r in results),
            "meaning": "the trainer's loader reads this export as the manifest describes; "
                       "it does not prove training works"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("export_dir")
    for name, flag in (("ai_toolkit", "ai-toolkit"), ("musubi", "musubi"),
                       ("sd_scripts", "sd-scripts")):
        env = "CULL_TRAINER_" + name.upper()
        parser.add_argument(f"--{flag}", dest=name, default=os.environ.get(env),
                            help=f"{flag} repository (or {env})")
        parser.add_argument(f"--{flag}-python", dest=name + "_python",
                            default=os.environ.get(env + "_PYTHON"),
                            help=f"that trainer's interpreter (or {env}_PYTHON)")
    parser.add_argument("--frames", type=int, default=9,
                        help="frames per clip to ask the video loaders for (default 9)")
    parser.add_argument("--work-dir", default=None,
                        help="scratch folder for trainer temp files (default: system temp)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    trainers = {}
    for name in _PLAN:
        repo, python = getattr(args, name), getattr(args, name + "_python")
        if repo and python:
            trainers[name] = (repo, python)
    if not trainers:
        parser.error("name at least one trainer (repository and interpreter)")
    import tempfile
    work = Path(args.work_dir or tempfile.mkdtemp(prefix="cull_conformance_"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        report = check_export(Path(args.export_dir).resolve(), trainers, work, args.frames)
    except (cull_dataset.DatasetContractError, OSError, KeyError) as exc:
        print(f"conformance failed: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        for row in report["results"]:
            line = f"{row['status'].upper():10} {row['trainer']}"
            if row["status"] == "not_probed":
                line += f"  ({row['reason']})"
            else:
                line += f"  loaded {row['loaded']} of {row['expected']}"
            print(line)
            for problem in row.get("problems", []):
                print(f"           - {problem}")
        if report["export_changed"]:
            print("EXPORT CHANGED by a loader:", ", ".join(report["export_changed"]))
        for limit in report["limits"]:
            print(f"limit: {limit}")
        print("note:", report["meaning"])
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
