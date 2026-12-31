"""Cache only local default DINO+CLIP detections on the frozen public test cases."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from annotations import LABELS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data" / HERE.name
sys.path.insert(0, str(ROOT))


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      BAKERY_DINO_CHECKPOINT=str(ROOT / "models/dino-clip/dino"),
                      BAKERY_CLIP_CHECKPOINT=str(ROOT / "models/dino-clip/clip"))
    import torch
    from backend.catalog import ACTIVE_CLASSES
    from backend.services.dino_clip import DinoClip, photo_clip_configuration

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with (HERE.with_name("yolo11n_bread14_round5_20261130") / "class_mapping.csv").open(
            encoding="utf-8-sig") as f:
        products = [dict(id=int(p["product_id"]), class_id=int(p["catalog_class_id"]),
                         name=p["product"], price=int(p["price"])) for p in csv.DictReader(f)]
    assert [p["class_id"] for p in products] == sorted(ACTIVE_CLASSES)
    prompts, mapping = photo_clip_configuration()
    model = DinoClip(clip_prompt_sets=prompts, class_ids=mapping)
    cache = HERE / "photo"
    cache.mkdir(exist_ok=True)
    for key, _, split, _, _ in LABELS:
        if split not in ("test", "challenge"):
            continue
        path = cache / (key + ".json")
        content = (RAW / (key + ".jpg")).read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        if path.exists():
            assert json.loads(path.read_text(encoding="utf8"))["sha256"] == sha
            continue
        result = model.analyze(content, products)
        with path.open("x", encoding="utf8") as f:
            json.dump(dict(sha256=sha, detections=result["detections"]), f, ensure_ascii=False)
        print(key, len(result["detections"]), flush=True)


if __name__ == "__main__":
    main()
