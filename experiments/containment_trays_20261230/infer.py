"""CPU-only offline transfer check. No training, no sales records, no remote APIs."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
sys.path.insert(0, str(ROOT))
from backend.services.dino_clip import LocalRunner, TRIAL_CONFIG, photo_clip_configuration
from experiments.yolo26_real_comparison.compare_real import sha

ROUND5 = EXP / "yolo11n_bread14_round5_20261130"
EXCLUDED = {"27111a7799d70394", "22150939"}  # rule development photo, inactive target
EXPECTED = {"tray_e7a8a434fe7f4ba9", "tray_eb4a027260e0462c", "tray_01bbcbd7d07643b8",
            "6071095", "29596492", "177801810", "7418f4ba97714332", "2513894", "10302225",
            "0f78162c042bb8c5"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sources():
    photos = read(ROUND5 / "data_audit.json")["independent_trays"]
    selected = {item["id"]: item for item in photos if item["id"] not in EXCLUDED}
    if set(selected) != EXPECTED:
        raise ValueError("Unexpected photo selection")
    for i in range(2):
        path = ROUND5 / f"data/stress/empty_{i}.jpg"
        selected[f"empty_{i}"] = dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path))
    seen = {read(EXP / "dino_luna_20261230/sample.json")["image_sha256"]}
    for item in selected.values():
        digest = sha(ROOT / item["path"])
        if item["sha256"] != digest or digest in seen:
            raise ValueError("Image mismatch or duplication")
        seen.add(digest)
    return selected


def main(output):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1")
    import torch
    import transformers
    torch.set_num_threads(4)
    photos = sources()
    output.mkdir(exist_ok=False, parents=True)
    prompts, classes = photo_clip_configuration()
    runner = LocalRunner(ROOT / "models/dino-clip/dino", ROOT / "models/dino-clip/clip",
                         clip_prompt_sets=prompts)
    settings = {key: TRIAL_CONFIG[key] for key in
                ("box_threshold","text_threshold","max_area_ratio","nms_iou","min_relative_area")}
    with (output / "settings.json").open("x", encoding="utf8") as f:
        json.dump(dict(settings=settings, torch=torch.__version__, transformers=transformers.__version__,
                       threads=torch.get_num_threads(), config_sha256=sha(ROOT/"backend/services/dino_clip_config.json")),
                  f, indent=2)
    for key, src in photos.items():
        with Image.open(ROOT / src["path"]) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        start = perf_counter()
        found = runner(image, trial=True)
        seconds = perf_counter() - start
        rows = [dict(query=i, box=box, class_id=classes[label], confidence=confidence)
                for i, (box, confidence, (label, _), _) in enumerate(found)]
        with (output / f"{key}.json").open("x", encoding="utf8") as f:
            json.dump(dict(id=key, sha256=src["sha256"], size=image.size, seconds=seconds, rows=rows),
                      f, allow_nan=False, indent=2)
        print(key, len(rows), round(seconds, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
