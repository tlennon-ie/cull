"""Probe: run sd-scripts' own dataset config + DreamBooth/ControlNet dataset on CPU, no weights.

  <venv-kohya>/Scripts/python.exe probe_sdscripts.py DATA_DIR --repo <sd-scripts> [--control DIR]

Nothing is stubbed: the same calls train_network.py makes
(ConfigSanitizer -> BlueprintGenerator.generate -> generate_dataset_group_by_blueprint),
with argparse defaults from the trainer's own add_dataset_arguments/add_training_arguments.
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


def probe(data_dir, repo=None, control_dir=None, resolution=512, caption_extension=".txt",
          work_dir=None):
    repo = repo or os.environ["SD_SCRIPTS_REPO"]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from library import config_util
    from library import args as args_util
    from library.config_util import BlueprintGenerator, ConfigSanitizer

    captured = []

    class _Grab(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                captured.append(f"{record.levelname}: {record.getMessage()}")

    grab = _Grab()
    logging.getLogger().addHandler(grab)
    try:
        def q(s):
            return json.dumps(str(s).replace("\\", "/"))

        toml_text = (
            "[general]\n"
            f"resolution = {resolution}\n"
            f"caption_extension = {q(caption_extension)}\n"
            "enable_bucket = true\nbatch_size = 1\n\n"
            "[[datasets]]\n\n  [[datasets.subsets]]\n"
            f"  image_dir = {q(data_dir)}\n  num_repeats = 1\n"
        )
        if control_dir:
            toml_text += f"  conditioning_data_dir = {q(control_dir)}\n"
        with tempfile.TemporaryDirectory(prefix="sdscripts_probe_", dir=work_dir) as tmp:
            toml_path = os.path.join(tmp, "dataset.toml")
            with open(toml_path, "w", encoding="utf-8") as f:
                f.write(toml_text)
            parser = argparse.ArgumentParser()
            args_util.add_dataset_arguments(parser, True, True, True)
            args_util.add_training_arguments(parser, True)
            args = parser.parse_args([])
            user_config = config_util.load_user_config(toml_path)
            sanitizer = ConfigSanitizer(True, True, bool(control_dir), True)
            blueprint = BlueprintGenerator(sanitizer).generate(user_config, args)
            train_group, _val = config_util.generate_dataset_group_by_blueprint(blueprint.dataset_group)
            items = []
            for ds in train_group.datasets:
                # generate_dataset_group_by_blueprint already ran ds.make_buckets() (image sizes + buckets)
                for key, info in ds.image_data.items():
                    items.append({
                        "path": info.absolute_path,
                        "caption": info.caption,
                        "image_size": list(info.image_size) if info.image_size else None,
                        "bucket": list(info.bucket_reso) if info.bucket_reso else None,
                        "control_path": getattr(info, "cond_img_path", None),
                        "num_repeats": info.num_repeats,
                    })
    finally:
        logging.getLogger().removeHandler(grab)
    return {"items": items, "count": len(items), "warnings": captured, "toml": toml_text}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--repo", default=os.environ.get("SD_SCRIPTS_REPO"))
    ap.add_argument("--control", default=None)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--work-dir", default=None)
    a = ap.parse_args()
    sys.argv = sys.argv[:1]
    try:
        out = probe(a.data_dir, repo=a.repo, control_dir=a.control, resolution=a.resolution,
                    work_dir=a.work_dir)
    except BaseException as e:  # noqa: BLE001
        import traceback
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(json.dumps({"error": f"{type(e).__name__}: {e}",
                          "where": f"{tb.filename}:{tb.lineno} in {tb.name}"}, indent=1))
        sys.exit(1)
    print(json.dumps(out, indent=1))
