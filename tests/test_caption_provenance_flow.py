"""Caption provenance is recorded where captions are born or changed:

  * ``vision_worker_base._finalise`` (sort time): ``vlm`` / ``source_prompt`` /
    ``sidecar``, and a record that travels with a requeued item is preserved.
  * the dashboard caption editors: a human save marks the caption reviewed.

Runnable:
    pytest tests/test_caption_provenance_flow.py -q
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

PIPELINE_CODE = Path(__file__).resolve().parent.parent / "pipeline_code"
if str(PIPELINE_CODE) not in sys.path:
    sys.path.insert(0, str(PIPELINE_CODE))


@pytest.fixture(autouse=True)
def _restore_environ():
    snapshot = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """``(vision_worker_base, worker)`` sorting into a temp tree."""
    monkeypatch.setenv("PIPELINE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PIPELINE_SORTED", str(tmp_path / "sorted"))
    monkeypatch.delenv("PIPELINE_ACTIVE_SLUGS_JSON", raising=False)
    import paths
    importlib.reload(paths)
    import vision_worker_base
    importlib.reload(vision_worker_base)

    class _Worker(vision_worker_base.BaseVisionWorker):
        name = "test-worker"
        model = "test-vlm"

        def classify_image_bytes(self, b64_jpeg, prompt_instruction):  # pragma: no cover
            return None

    instance = _Worker()
    monkeypatch.setattr(instance, "_store_phash", lambda final_img: None)
    return vision_worker_base, instance


def _queue_item(
    vwb: Any, tmp_path: Path, *, prompt: str = "", metadata: dict[str, Any] | None = None,
) -> Any:
    """A claimed ``.processing`` image (+ optional prompt .txt) and its context."""
    folder = tmp_path / "queue" / "civitai"
    folder.mkdir(parents=True, exist_ok=True)
    image = folder / "pic.jpg"
    Image.new("RGB", (32, 32), "red").save(image, format="JPEG")
    if prompt:
        image.with_suffix(".txt").write_text(prompt, encoding="utf-8")
    processing = Path(str(image) + ".processing")
    image.rename(processing)
    return vwb.ClassifyContext(
        image_path=image, processing_path=processing, source_name="civitai",
        prompt_text=prompt, metadata=metadata or {},
    )


def _sorted_provenance(tmp_path: Path) -> Any:
    import caption_provenance
    (image,) = list((tmp_path / "sorted").rglob("*.jpg"))
    return caption_provenance.read_provenance(image), image


RESULT = {"category": "DISCARD", "caption": "a model caption"}


def test_model_caption_is_recorded_as_vlm_with_style_and_model(
    worker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vwb, instance = worker
    monkeypatch.setenv("AUTO_CAPTION_ENABLED", "true")
    monkeypatch.setenv("AUTO_CAPTION_STYLE", "natural_language")

    instance._finalise(_queue_item(vwb, tmp_path), dict(RESULT))

    record, image = _sorted_provenance(tmp_path)
    assert (record.source, record.profile, record.model, record.reviewed) == (
        "vlm", "natural_language", "test-vlm", False)
    assert image.with_suffix(".txt").read_text(encoding="utf-8") == "a model caption"


def test_kept_scraped_prompt_is_recorded_as_source_prompt(
    worker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vwb, instance = worker
    monkeypatch.setenv("AUTO_CAPTION_ENABLED", "true")  # on, but overwrite is off

    instance._finalise(_queue_item(vwb, tmp_path, prompt="masterpiece, 8k"), dict(RESULT))

    record, image = _sorted_provenance(tmp_path)
    assert record.source == "source_prompt"
    assert image.with_suffix(".txt").read_text(encoding="utf-8") == "masterpiece, 8k"


def test_overwrite_replaces_the_prompt_and_records_vlm(
    worker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vwb, instance = worker
    monkeypatch.setenv("AUTO_CAPTION_ENABLED", "true")
    monkeypatch.setenv("AUTO_CAPTION_OVERWRITE", "true")

    instance._finalise(_queue_item(vwb, tmp_path, prompt="masterpiece, 8k"), dict(RESULT))

    assert _sorted_provenance(tmp_path)[0].source == "vlm"


def test_local_folder_caption_is_recorded_as_sidecar(worker, tmp_path: Path) -> None:
    vwb, instance = worker
    ctx = _queue_item(vwb, tmp_path, prompt="my own caption",
                      metadata={"prompt_origin": "sidecar"})

    instance._finalise(ctx, dict(RESULT))

    assert _sorted_provenance(tmp_path)[0].source == "sidecar"


def test_no_caption_file_means_no_provenance_record(worker, tmp_path: Path) -> None:
    vwb, instance = worker

    instance._finalise(_queue_item(vwb, tmp_path), dict(RESULT))

    record, image = _sorted_provenance(tmp_path)
    assert record is None
    assert not image.with_suffix(".txt").exists()


def test_requeued_provenance_travels_and_is_not_relabelled(worker, tmp_path: Path) -> None:
    import caption_provenance
    vwb, instance = worker
    ctx = _queue_item(vwb, tmp_path, prompt="a reviewed human caption")
    caption_provenance.write_provenance(
        ctx.image_path, caption_provenance.CaptionProvenance(source="human", reviewed=True))

    instance._finalise(ctx, dict(RESULT))

    record, _image = _sorted_provenance(tmp_path)
    assert (record.source, record.reviewed) == ("human", True)
    assert not list((tmp_path / "queue").rglob("*.caption.json"))


def test_provenance_failure_never_breaks_finalise(
    worker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import caption_provenance
    vwb, instance = worker

    def boom(*args: Any, **kwargs: Any) -> None:
        raise OSError("read-only disk")

    monkeypatch.setattr(caption_provenance, "write_provenance", boom)

    category = instance._finalise(_queue_item(vwb, tmp_path, prompt="p"), dict(RESULT))

    assert category == "DISCARD"
    assert list((tmp_path / "sorted").rglob("*.jpg"))


@pytest.mark.parametrize("feeder", ["feed_local_folder.py", "feed_kohya_folder.py"])
def test_folder_feeders_mark_their_captions_as_sidecar(feeder: str) -> None:
    source = (PIPELINE_CODE / feeder).read_text(encoding="utf-8")

    assert '"prompt_origin": "sidecar"' in source
