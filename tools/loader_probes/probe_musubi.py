"""Probe: run musubi-tuner's own dataset pipeline over a folder on CPU, no weights.

Run with the musubi interpreter:
  <venv-kohya>/Scripts/python.exe probe_musubi.py --repo <musubi-tuner> --kind image DATA_DIR

Nothing is stubbed. The path is exactly the one `cache_latents.py` takes before
it touches the VAE:
  config_utils.load_user_config(toml) -> BlueprintGenerator(ConfigSanitizer()).generate(...)
  -> generate_dataset_group_by_blueprint(...) -> dataset.retrieve_latent_cache_batches(n)
which globs files, pairs caption sidecars + control files, decodes pixels and
assigns bucket resolutions. The dataset TOML is written to a temp dir, and
cache_directory points at a temp dir, so the dataset folder is not written to.
"""
import argparse
import json
import logging
import os
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _toml_str(s):
    return json.dumps(str(s).replace("\\", "/"))  # JSON string == valid TOML basic string


def build_toml(data_dir, kind, control_dir, resolution, cache_dir, target_frames,
               frame_extraction, caption_extension, extra_lines=()):
    lines = [
        "[general]",
        f"resolution = [{resolution[0]}, {resolution[1]}]",
        f"caption_extension = {_toml_str(caption_extension)}",
        "batch_size = 1",
        "enable_bucket = true",
        "bucket_no_upscale = false",
        "",
        "[[datasets]]",
    ]
    if kind in ("video", "video_control"):
        lines.append(f"video_directory = {_toml_str(data_dir)}")
        lines.append(f"target_frames = {list(target_frames)}")
        lines.append(f"frame_extraction = {_toml_str(frame_extraction)}")
    else:
        lines.append(f"image_directory = {_toml_str(data_dir)}")
    if control_dir:
        lines.append(f"control_directory = {_toml_str(control_dir)}")
    lines.append(f"cache_directory = {_toml_str(cache_dir)}")
    lines.extend(extra_lines)
    return "\n".join(lines) + "\n"


def probe(data_dir, repo=None, kind="image", architecture=None, control_dir=None,
          resolution=(64, 64), target_frames=(1,), frame_extraction="head",
          caption_extension=".txt", num_workers=1, extra_toml_lines=(), work_dir=None):
    """Enumerate what musubi-tuner would cache/train on.

    data_dir      folder holding targets + same-stem captions (cull: <export>/data)
    control_dir   control folder (cull: <export>/control_1)
    kind          image | image_edit | video | video_control
    architecture  musubi short name; default "qi" (image), "qie" (image_edit), "wan" (video)
    """
    repo = repo or os.environ["MUSUBI_TUNER_REPO"]
    src = os.path.join(repo, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from musubi_tuner.dataset import config_utils
    from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer

    if architecture is None:
        architecture = {"image": "qi", "image_edit": "qie"}.get(kind, "wan")

    captured = []

    class _Grab(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                captured.append(f"{record.levelname}: {record.getMessage()}")

    grab = _Grab()
    logging.getLogger().addHandler(grab)
    items, dropped, no_caption = [], [], []
    try:
        with tempfile.TemporaryDirectory(prefix="musubi_probe_", dir=work_dir) as tmp:
            cache_dir = os.path.join(tmp, "cache")
            toml_path = os.path.join(tmp, "dataset.toml")
            toml_text = build_toml(data_dir, kind, control_dir, resolution, cache_dir,
                                   target_frames, frame_extraction, caption_extension,
                                   extra_toml_lines)
            with open(toml_path, "w", encoding="utf-8") as f:
                f.write(toml_text)

            user_config = config_utils.load_user_config(toml_path)
            blueprint = BlueprintGenerator(ConfigSanitizer()).generate(
                user_config, argparse.Namespace(debug_dataset=False), architecture=architecture)
            group = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group)

            for ds in group.datasets:
                src_ds = ds.datasource
                ctrl = getattr(src_ds, "control_paths", None) or {}
                discovered = list(getattr(src_ds, "image_paths", None) or getattr(src_ds, "video_paths", []))
                if hasattr(src_ds, "image_paths"):
                    # musubi's own un-filtered glob vs the caption-filtered list it trains on
                    from musubi_tuner.dataset.media_utils import glob_images
                    no_caption += [p for p in glob_images(src_ds.image_directory) if p not in discovered]
                for bucket_key, batch in ds.retrieve_latent_cache_batches(num_workers):
                    for it in batch:
                        # video item_key is "<stem>_<pos>-<frames>.<ext>"; map back via the record index
                        di = getattr(it, "datasource_index", None)
                        source = discovered[di] if di is not None and di < len(discovered) else it.item_key
                        cp = ctrl.get(source)
                        content = it.content
                        cc = it.control_content
                        items.append({
                            "path": source,
                            "item_key": it.item_key,
                            "caption": it.caption,
                            "original_size": list(it.original_size),
                            "bucket": list(bucket_key),
                            "bucket_size": list(it.bucket_size) if it.bucket_size is not None else None,
                            "frame_count": it.frame_count,
                            "frame_pos": it.frame_pos,
                            "content_shape": [list(c.shape) for c in content] if isinstance(content, list) else list(content.shape),
                            "control_paths": [cp] if isinstance(cp, str) else list(cp or []),
                            "control_shapes": None if cc is None else (
                                [list(c.shape) for c in cc] if isinstance(cc, list) else list(cc.shape)),
                            "latent_cache_path": os.path.basename(it.latent_cache_path or ""),
                        })
                yielded = {i["path"] for i in items}
                dropped += [p for p in discovered if p not in yielded]
    finally:
        logging.getLogger().removeHandler(grab)
    return {"items": items, "count": len(items), "architecture": architecture,
            "discovered_but_not_yielded": dropped,
            "images_skipped_no_caption": no_caption, "warnings": captured, "toml": toml_text}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--repo", default=os.environ.get("MUSUBI_TUNER_REPO"))
    ap.add_argument("--kind", default="image", choices=["image", "image_edit", "video", "video_control"])
    ap.add_argument("--arch", default=None)
    ap.add_argument("--control", default=None)
    ap.add_argument("--resolution", type=int, nargs=2, default=[64, 64])
    ap.add_argument("--target-frames", type=int, nargs="+", default=[1])
    ap.add_argument("--frame-extraction", default="head")
    ap.add_argument("--caption-extension", default=".txt")
    ap.add_argument("--work-dir", default=None, help="where the temp TOML + cache dir go")
    a = ap.parse_args()
    try:
        out = probe(a.data_dir, repo=a.repo, kind=a.kind, architecture=a.arch,
                    control_dir=a.control, resolution=tuple(a.resolution),
                    target_frames=tuple(a.target_frames), frame_extraction=a.frame_extraction,
                    caption_extension=a.caption_extension, work_dir=a.work_dir)
    except BaseException as e:  # noqa: BLE001
        import traceback
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(json.dumps({"error": f"{type(e).__name__}: {e}",
                          "where": f"{tb.filename}:{tb.lineno} in {tb.name}"}, indent=1))
        sys.exit(1)
    print(json.dumps(out, indent=1))
