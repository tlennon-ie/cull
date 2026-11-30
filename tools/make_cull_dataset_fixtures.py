"""Generate the tiny ``cull-dataset`` v1 fixtures (one export per kind).

cull and Bracket keep the SAME fixtures and test against them. Run this once,
commit the output, and copy the directory into the other repo unchanged::

    python tools/make_cull_dataset_fixtures.py                 # all kinds
    python tools/make_cull_dataset_fixtures.py --kinds image music
    python tools/make_cull_dataset_fixtures.py --out some/dir

Images use Pillow and audio uses the stdlib ``wave`` module. The two video
kinds need an ``ffmpeg`` + ``ffprobe`` on PATH (clips are encoded, then
measured with ffprobe — manifest values are never guessed). Encoder output
differs between ffmpeg builds, so regenerate only on purpose and copy the
result to both repos rather than regenerating independently.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Callable

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "pipeline_code"))

import cull_dataset as cd  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures" / "cull_dataset"

TRIGGER = "cullfx"
IMAGE_SIZE = (32, 32)
VIDEO_FPS = 24
# 73 = 17*4+5 = 8*9+1 = 4*18+1: on the MiniMax-H3, LTX and Wan/Hunyuan grids.
VIDEO_FRAMES = 73
SAMPLE_RATE = 16000
TONE_SECONDS = 0.25

ACE_STEP_CAPTION = (
    f"<CAPTION>{TRIGGER}, warm lo-fi instrumental with soft electric piano</CAPTION>\n"
    "<LYRICS>[Instrumental]</LYRICS>\n"
    f"<DURATION>{TONE_SECONDS}</DURATION>\n"
    "<LANGUAGE>en</LANGUAGE>\n"
)


class FixtureToolError(RuntimeError):
    """A required external tool (ffmpeg/ffprobe) is missing or failed."""


# ── Media writers ────────────────────────────────────────────────────────────


def _write_png(path: Path, colour: tuple[int, int, int]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", IMAGE_SIZE, colour).save(path, format="PNG")
    with Image.open(path) as img:
        width, height = img.size
    return {"width": width, "height": height}


def _write_wav(path: Path, frequency: float) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(SAMPLE_RATE * TONE_SECONDS)
    frames = b"".join(
        struct.pack("<h", int(12000 * math.sin(2 * math.pi * frequency * n / SAMPLE_RATE)))
        for n in range(count)
    )
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(frames)
    with wave.open(str(path), "rb") as probe:
        return {
            "duration_s": round(probe.getnframes() / probe.getframerate(), 6),
            "sample_rate": probe.getframerate(),
            "channels": probe.getnchannels(),
        }


def _tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise FixtureToolError(f"{name} not found on PATH; needed for video fixtures")
    return found


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise FixtureToolError(f"{Path(cmd[0]).name} failed: {proc.stderr.strip()[-400:]}")
    return proc.stdout


def _probe_video(path: Path) -> dict[str, Any]:
    """Measure a clip with ffprobe (frames are counted, not estimated)."""
    raw = _run([
        _tool("ffprobe"), "-v", "error", "-count_frames", "-show_streams",
        "-show_format", "-of", "json", str(path),
    ])
    info = json.loads(raw)
    streams = info.get("streams") or []
    video = next(s for s in streams if s.get("codec_type") == "video")
    num, den = (video.get("avg_frame_rate") or "0/1").split("/")
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": round(float(num) / float(den), 6),
        "frame_count": int(video["nb_read_frames"]),
        "duration_s": round(float(info["format"]["duration"]), 6),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def _write_mp4(path: Path, *, with_audio: bool) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    size = f"{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}"
    cmd = [
        _tool("ffmpeg"), "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate={VIDEO_FPS}",
    ]
    if with_audio:
        seconds = VIDEO_FRAMES / VIDEO_FPS
        cmd += ["-f", "lavfi", "-i",
                f"sine=frequency=440:sample_rate={SAMPLE_RATE}:duration={seconds:.6f}"]
    cmd += ["-frames:v", str(VIDEO_FRAMES), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "veryslow", "-crf", "51", "-g", str(VIDEO_FRAMES)]
    cmd += ["-c:a", "aac", "-b:a", "8k", "-ac", "1"] if with_audio else ["-an"]
    cmd += ["-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
            "-flags:a", "+bitexact", "-movflags", "+faststart", str(path)]
    _run(cmd)
    return _probe_video(path)


# ── Item assembly ────────────────────────────────────────────────────────────


def _item(
    root: Path, item_id: str, split: str, ext: str, caption: str,
    measured: dict[str, Any], *, caption_source: str = "human",
    controls: list[str] | None = None, references: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write the sidecar and return the manifest item for an existing target."""
    data_dir = cd.data_dir_for(split)
    target = f"{data_dir}/{item_id}{ext}"
    caption_file = f"{data_dir}/{item_id}{cd.CAPTION_EXT}"
    (root / caption_file).write_text(caption, encoding="utf-8", newline="\n")
    return {
        "id": item_id,
        "split": split,
        "target": target,
        "caption_file": caption_file,
        "controls": controls or [],
        "references": references or [],
        "sha256": cd.sha256_file(root / target),
        "caption_source": caption_source,
        "reviewed": True,
        **measured,
    }


def _finish(root: Path, kind: str, profile: str, trigger: str, items: list[dict[str, Any]]) -> None:
    cd.write_manifest(root, cd.build_manifest(
        kind=kind, caption_profile=profile, trigger_word=trigger, items=items,
    ))


def make_image(root: Path) -> None:
    specs = (("img_a", "train", (200, 40, 40), "a red square on a plain background"),
             ("img_b", "train", (40, 200, 40), "a green square, café lighting ☕"),
             ("img_c", "val", (40, 40, 200), "a blue square on a plain background"))
    items = []
    for item_id, split, colour, text in specs:
        measured = _write_png(root / cd.data_dir_for(split) / f"{item_id}.png", colour)
        items.append(_item(root, item_id, split, ".png", f"{TRIGGER}, {text}", measured))
    _finish(root, "image", "plain", TRIGGER, items)


def make_image_edit(root: Path) -> None:
    measured = _write_png(root / "data" / "edit_a.png", (200, 200, 40))
    _write_png(root / "control_1" / "edit_a.png", (40, 40, 40))
    item = _item(root, "edit_a", "train", ".png", f"{TRIGGER}, make the square yellow",
                 measured, controls=["control_1/edit_a.png"])
    _finish(root, "image_edit", "plain", TRIGGER, [item])


def make_video(root: Path) -> None:
    measured = _write_mp4(root / "data" / "clip_a.mp4", with_audio=True)
    caption = f"{TRIGGER}, a static test pattern with colour bars while a steady tone plays"
    _finish(root, "video", "plain", TRIGGER,
            [_item(root, "clip_a", "train", ".mp4", caption, measured)])


def make_video_ref(root: Path) -> None:
    measured = _write_mp4(root / "data" / "ref_a.mp4", with_audio=True)
    _write_png(root / "refs" / "ref_a_1.png", (120, 60, 180))
    _write_mp4(root / "refs" / "ref_a_2.mp4", with_audio=False)
    _write_wav(root / "refs" / "ref_a_3.wav", 330.0)
    references = [
        {"type": "image", "path": "refs/ref_a_1.png"},
        {"type": "video", "path": "refs/ref_a_2.mp4", "audio_path": None},
        {"type": "audio", "path": "refs/ref_a_3.wav"},
    ]
    caption = f"{TRIGGER}, the test pattern holds still while a steady tone plays"
    _finish(root, "video_ref", "plain", TRIGGER,
            [_item(root, "ref_a", "train", ".mp4", caption, measured, references=references)])


def make_music(root: Path) -> None:
    measured = _write_wav(root / "data" / "song_a.wav", 440.0)
    _finish(root, "music", "ace_step_15", TRIGGER,
            [_item(root, "song_a", "train", ".wav", ACE_STEP_CAPTION, measured)])


def make_speech(root: Path) -> None:
    measured = {**_write_wav(root / "data" / "utt_a.wav", 220.0), "language": "en"}
    _finish(root, "speech", "transcript", "",
            [_item(root, "utt_a", "train", ".wav", "This is a test sentence.\n", measured)])


MAKERS: dict[str, Callable[[Path], None]] = {
    "image": make_image,
    "image_edit": make_image_edit,
    "video": make_video,
    "video_ref": make_video_ref,
    "music": make_music,
    "speech": make_speech,
}


def generate(out_dir: Path, kinds: list[str]) -> list[Path]:
    """(Re)generate the fixture for each kind; returns the export directories."""
    written = []
    for kind in kinds:
        root = out_dir / kind
        if root.exists():
            shutil.rmtree(root)
        (root / "data").mkdir(parents=True)
        MAKERS[kind](root)
        cd.require_valid(root)
        written.append(root)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--kinds", nargs="+", choices=sorted(MAKERS), default=list(cd.KINDS))
    args = parser.parse_args(argv)
    try:
        written = generate(args.out, args.kinds)
    except (FixtureToolError, cd.DatasetContractError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for root in written:
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        print(f"{root.relative_to(args.out.parent)}  {size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
