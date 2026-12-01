"""Probe: run ai-toolkit's own AiToolkitDataset over a folder on CPU, no weights.

Run with ai-toolkit's interpreter:
  <ai-toolkit>/.venv/Scripts/python.exe probe_aitoolkit.py --repo <ai-toolkit> --kind image DATA_DIR

The ONLY stub is the model object (`sd`): a plain object carrying the handful of
attributes the dataset reads off the model. Everything else (file walk, size
probe, caption sidecar lookup, control lookup, bucketing, pixel/audio decode) is
ai-toolkit code.

SIDE EFFECT: AiToolkitDataset._scan_source always writes `<folder>/.aitk_size.json`.
probe() removes it afterwards when it did not exist before (keep_size_db=False).
"""
import argparse
import contextlib
import io
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")


class _StubModel:
    """Stands in for toolkit.models.base_model.BaseModel. Values = BaseModel defaults."""

    vae = None
    unet = None
    is_xl = is_vega = is_ssd = is_flux = False
    encode_control_in_text_embeddings = False
    supports_video_control_images = False
    use_raw_control_images = False
    te_padding_side = "right"
    load_rgba = False
    sample_rate = 48000  # BaseAudioModel.sample_rate

    def __init__(self, is_audio_model=False, bucket_divisibility=16, video_controls=False):
        self.is_audio_model = is_audio_model
        self.supports_video_control_images = video_controls
        self._div = bucket_divisibility

    def get_bucket_divisibility(self):
        return self._div

    def get_latent_space_version(self):
        return "probe"

    def get_text_embedding_space_version(self):
        return "probe"


def probe(data_dir, repo=None, kind="image", control_dirs=None, resolution=512,
          num_frames=None, trigger_word=None, load=True, keep_size_db=False,
          quiet=True, **dataset_kwargs):
    """Enumerate what ai-toolkit would train on.

    data_dir      folder holding the targets + same-stem .txt (cull: <export>/data)
    control_dirs  list of control folders (cull: [<export>/control_1, ...])
    kind          image | image_edit | video | audio
    load          also decode each item through the trainer's __getitem__ path
    """
    repo = repo or os.environ["AI_TOOLKIT_REPO"]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink if quiet else sys.stdout):
        from toolkit.config_modules import DatasetConfig, preprocess_dataset_raw_config
        from toolkit.data_loader import AiToolkitDataset

        raw = {"folder_path": data_dir, "resolution": resolution, "caption_ext": "txt"}
        if trigger_word:
            raw["trigger_word"] = trigger_word
        if control_dirs:
            raw["control_path"] = list(control_dirs) if len(control_dirs) > 1 else control_dirs[0]
        if kind == "video":
            raw["num_frames"] = num_frames or 9
        raw.update(dataset_kwargs)

        size_db = os.path.join(data_dir, ".aitk_size.json")
        had_db = os.path.exists(size_db)
        sd = _StubModel(is_audio_model=(kind == "audio"))
        items, load_errors = [], []
        try:
            configs = [DatasetConfig(**c) for c in preprocess_dataset_raw_config([raw])]
            for cfg in configs:
                ds = AiToolkitDataset(cfg, batch_size=1, sd=sd)
                bucket_of = {}
                for key, bucket in getattr(ds, "buckets", {}).items():
                    for idx in bucket.file_list_idx:
                        bucket_of[idx] = key
                for idx, fi in enumerate(ds.file_list):
                    fi.load_caption(ds.caption_dict)  # same call __getitem__ makes
                    cp = fi.control_path
                    rec = {
                        "path": fi.path,
                        "caption": fi.caption,
                        "raw_caption": fi.raw_caption,
                        "caption_file_exists": os.path.exists(os.path.splitext(fi.path)[0] + cfg.caption_ext),
                        "width": fi.width,
                        "height": fi.height,
                        "bucket": bucket_of.get(idx),
                        "is_video": fi.is_video,
                        "num_frames": fi.num_frames,
                        "has_control_image": fi.has_control_image,
                        "control_paths": [cp] if isinstance(cp, str) else (cp or []),
                        "control_video_paths": getattr(fi, "control_video_paths", None) or [],
                    }
                    if kind == "audio":
                        rec["duration_ms"] = fi.width
                    if load:
                        # bypass _get_single_item: it swallows decode errors and
                        # silently substitutes ANOTHER item (retries 10x)
                        import copy
                        one = copy.deepcopy(fi)
                        try:
                            one.load_and_process_image(one.dataloader_transforms or ds.transform)
                            t = one.tensor
                            rec["tensor_shape"] = list(t.shape) if t is not None else None
                            ct = one.control_tensor
                            rec["control_tensor_shape"] = list(ct.shape) if ct is not None else None
                        except Exception as e:  # noqa: BLE001
                            rec["load_error"] = f"{type(e).__name__}: {e}"
                            load_errors.append(rec["path"])
                    items.append(rec)
        finally:
            if not had_db and not keep_size_db and os.path.exists(size_db):
                os.remove(size_db)
    return {"items": items, "count": len(items), "load_errors": load_errors,
            "trainer_log": sink.getvalue() if quiet else ""}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--repo", default=os.environ.get("AI_TOOLKIT_REPO"))
    ap.add_argument("--kind", default="image", choices=["image", "image_edit", "video", "audio"])
    ap.add_argument("--control", action="append", default=[])
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--num-frames", type=int, default=None)
    ap.add_argument("--trigger-word", default=None)
    ap.add_argument("--no-load", action="store_true")
    ap.add_argument("--show-log", action="store_true")
    a = ap.parse_args()
    try:
        out = probe(a.data_dir, repo=a.repo, kind=a.kind, control_dirs=a.control,
                    resolution=a.resolution, num_frames=a.num_frames,
                    trigger_word=a.trigger_word, load=not a.no_load)
    except Exception as e:  # noqa: BLE001
        import traceback
        print(json.dumps({"error": f"{type(e).__name__}: {e}",
                          "traceback": traceback.format_exc()}, indent=1))
        sys.exit(1)
    if not a.show_log:
        out.pop("trainer_log", None)
    print(json.dumps(out, indent=1))
