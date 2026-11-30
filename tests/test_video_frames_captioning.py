"""A clip is judged and captioned from several frames, never one:

  * ``frame_sheet``  — sampling times, frame extraction, contact sheets.
  * ``recaption``    — video profiles send timestamped frames and record them.
  * ``vision_worker_base`` — classification sees a contact sheet.
  * ``vision_prompt`` — the motion style no longer asks the model to invent motion.

Runnable:
    pytest tests/test_video_frames_captioning.py -q
"""
from __future__ import annotations

import importlib
import io
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Sequence

import pytest
from PIL import Image

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))

import caption_profiles as cp  # noqa: E402
import caption_provenance as prov  # noqa: E402
import frame_sheet as fs  # noqa: E402
import media_probe as mp  # noqa: E402
import recaption as rc  # noqa: E402

HAVE_FFMPEG = bool(mp.ffmpeg_path() and mp.ffprobe_path())
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg + ffprobe not available")


@pytest.fixture(autouse=True)
def _restore_environ():
    snapshot = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def _clip(path: Path, frames: int = 96) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([mp.ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=64x48:rate=24", "-frames:v", str(frames), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-preset", "ultrafast", str(path)],
                   check=True, capture_output=True)
    return path


class FakeCaptioner:
    model = "fake-vlm"

    def __init__(self, answer: Any = None) -> None:
        self.answer = answer or {"caption": "A static shot of a test pattern."}
        self.calls: list[tuple[list[Path], str]] = []
        self.existed: list[bool] = []

    def complete(self, images: Sequence[Path], instruction: str, schema: dict[str, Any]) -> Any:
        self.calls.append((list(images), instruction))
        self.existed = [Path(p).is_file() for p in images]
        return self.answer


# ── frame_sheet ──────────────────────────────────────────────────────────────


def test_sample_times_are_slice_centres_never_the_edges() -> None:
    assert fs.sample_times(8.0, 4) == [1.0, 3.0, 5.0, 7.0]
    assert fs.sample_times(8.0, 1) == [4.0]
    assert fs.sample_times(0.0, 4) == [0.0]
    assert len(fs.sample_times(8.0, 100)) == fs.MAX_FRAMES


def test_contact_sheet_tiles_frames_in_reading_order(tmp_path: Path) -> None:
    colours = ["red", "lime", "blue", "white"]
    frames = []
    for index, colour in enumerate(colours):
        path = tmp_path / f"f{index}.jpg"
        Image.new("RGB", (40, 30), colour).save(path, format="JPEG", quality=95)
        frames.append(path)

    with Image.open(io.BytesIO(fs.contact_sheet(frames))) as sheet:
        assert sheet.size == (80, 60)
        corners = [sheet.getpixel(xy) for xy in ((10, 10), (50, 10), (10, 40), (50, 40))]

    assert corners[0][0] > 200 and corners[1][1] > 200 and corners[2][2] > 200
    assert min(corners[3]) > 200


def test_contact_sheet_needs_frames() -> None:
    with pytest.raises(ValueError):
        fs.contact_sheet([])


@needs_ffmpeg
def test_extract_frames_returns_one_file_per_time_and_cleans_up(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "c.mp4")

    frames = fs.extract_frames(clip, fs.sample_times(4.0, 3))

    assert len(frames) == 3 and all(f.is_file() for f in frames)
    fs.cleanup(frames)
    assert not frames[0].parent.exists()


def test_extract_frames_without_ffmpeg_is_empty(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(mp, "ffmpeg_path", lambda: None)

    assert fs.extract_frames(tmp_path / "c.mp4", [0.5]) == []


# ── recaption: video profiles ────────────────────────────────────────────────


class _Sample:
    def __init__(self, path: Path, caption: str = "") -> None:
        self.image_path, self.caption, self.meta = path, caption, None
        self.category, self.source = "Keep", "yt"
        self.is_video = path.suffix == ".mp4"


@needs_ffmpeg
def test_video_caption_uses_timestamped_frames_and_records_them(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "c.mp4")  # 96 frames @ 24 fps = 4 s
    captioner = FakeCaptioner()

    report = rc.recaption_samples(
        [_Sample(clip)], rc.resolve_image_profile("ltx2"), captioner)

    (images, instruction), = captioner.calls
    assert len(images) == rc.VIDEO_CAPTION_FRAMES == 6
    assert captioner.existed == [True] * 6
    assert not images[0].parent.exists()  # temp frames are removed afterwards
    assert "6 frames from ONE video clip" in instruction
    assert "only what is visible across these frames" in instruction
    assert "0.333s" in instruction and "3.667s" in instruction
    assert report.captioned == ["Keep/yt/c.mp4"]
    record = prov.read_provenance(clip)
    assert (record.source, record.profile, record.reviewed) == ("vlm", "ltx2", False)
    assert record.frames_s == (0.333, 1.0, 1.667, 2.333, 3.0, 3.667)
    assert clip.with_suffix(".txt").read_text(
        encoding="utf-8") == "A static shot of a test pattern."


@needs_ffmpeg
def test_video_and_image_profiles_each_skip_the_other_media(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "c.mp4", frames=24)
    still = tmp_path / "s.png"
    Image.new("RGB", (16, 16), "red").save(still)
    samples = [_Sample(clip), _Sample(still)]

    video = rc.recaption_samples(samples, rc.resolve_image_profile("wan"), FakeCaptioner())
    image = rc.recaption_samples(
        samples, rc.resolve_image_profile("flux1"), FakeCaptioner({"caption": "a red square"}))

    assert video.captioned == ["Keep/yt/c.mp4"] and video.skipped == {"not_a_video": 1}
    assert image.captioned == ["Keep/yt/s.png"] and image.skipped == {"not_an_image": 1}


def test_unmeasurable_clip_fails_the_item_without_calling_the_model(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    captioner = FakeCaptioner()

    report = rc.recaption_samples([_Sample(junk)], rc.resolve_image_profile("ltx2"), captioner)

    assert captioner.calls == []
    assert report.failed[0]["item"] == "Keep/yt/junk.mp4"
    assert not junk.with_suffix(".txt").exists()


def test_video_instruction_forbids_inferring_motion() -> None:
    text = rc.build_instruction(cp.get_profile("minimax_h3"), (0.5, 1.5))

    assert "do not infer motion" in text and "say the shot is static" in text
    assert "512 tokens" in text


def test_frames_round_trip_through_the_provenance_record(tmp_path: Path) -> None:
    media = tmp_path / "c.mp4"
    prov.write_provenance(media, prov.CaptionProvenance(source="vlm", frames_s=(0.5, 1.5)))

    assert prov.read_provenance(media).frames_s == (0.5, 1.5)


# ── classification sees more than one frame ──────────────────────────────────


def test_motion_style_no_longer_asks_for_invented_motion() -> None:
    import vision_prompt
    text = vision_prompt._CAPTION_STYLE_INSTRUCTIONS["motion"]

    assert "infer the most plausible motion" not in text
    assert "do NOT invent camera movement" in text


def _worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, frames: list[Path]):
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PIPELINE_SORTED", str(tmp_path / "sorted"))
    import paths
    importlib.reload(paths)
    import vision_worker_base
    importlib.reload(vision_worker_base)
    asked: dict[str, int] = {}
    fake = types.ModuleType("video_frames")
    fake.is_video = lambda path: True  # type: ignore[attr-defined]
    fake.is_enabled = lambda: True  # type: ignore[attr-defined]
    fake.cleanup_frames = lambda found: None  # type: ignore[attr-defined]

    def _extract(path: Path, max_frames: int = 1) -> list[Path]:
        asked["max_frames"] = max_frames
        return frames[:max_frames]

    fake.extract_keyframes = _extract  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "video_frames", fake)

    class _Worker(vision_worker_base.BaseVisionWorker):
        name = "t"

        def classify_image_bytes(self, b64_jpeg, prompt_instruction):  # pragma: no cover
            return None

    ctx = vision_worker_base.ClassifyContext(
        image_path=tmp_path / "clip.mp4", processing_path=tmp_path / "clip.mp4.processing",
        source_name="yt", prompt_text="", metadata={})
    return _Worker(), ctx, asked


def _frames(tmp_path: Path, count: int) -> list[Path]:
    paths = []
    for index in range(count):
        path = tmp_path / f"k{index}.jpg"
        Image.new("RGB", (32, 24), (index * 60, 0, 0)).save(path, format="JPEG")
        paths.append(path)
    return paths


def test_worker_classifies_a_contact_sheet_of_several_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    worker, ctx, asked = _worker(monkeypatch, tmp_path, _frames(tmp_path, 4))

    data = worker._acquire_classify_bytes(ctx, ctx.processing_path)

    assert asked["max_frames"] == 4
    with Image.open(io.BytesIO(data)) as sheet:
        assert sheet.size == (64, 48)


def test_worker_frame_count_is_configurable_and_one_frame_passes_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    frames = _frames(tmp_path, 4)
    monkeypatch.setenv("VIDEO_CLASSIFY_FRAMES", "1")
    worker, ctx, asked = _worker(monkeypatch, tmp_path, frames)

    data = worker._acquire_classify_bytes(ctx, ctx.processing_path)

    assert asked["max_frames"] == 1 and data == frames[0].read_bytes()
    monkeypatch.setenv("VIDEO_CLASSIFY_FRAMES", "nonsense")
    assert worker._video_classify_frames() == 4
    monkeypatch.setenv("VIDEO_CLASSIFY_FRAMES", "50")
    assert worker._video_classify_frames() == 9
