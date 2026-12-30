"""Build the B+ upload overlay from the full visual review and frozen B inputs."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image


PILOT = Path("artifacts/rtdetr_dense_tray_pilot_20261120")
BASE = Path("artifacts/rtdetr_bread_dataset_v1")
EXPERIMENT = Path("experiments/rtdetr_colab_ab")
B = Path("artifacts/rtdetr_ab_final_analysis_20261120/extracted/rtdetr_real_synthetic")

# After reviewing the four contact sheets, retain the less repetitive layouts
# and prioritize useful contact, occlusion and repeated croissant scenes.
ACCEPT = {
    2, 4, 6, 8, 9, 12, 13, 15, 16, 17, 18, 20, 21, 22, 24,
    25, 28, 29, 31, 32, 33, 35, 36, 37, 38, 40, 41, 44, 48, 49,
    52, 53, 56, 57, 60, 61, 64, 65, 68, 69, 72, 73,
    76, 77, 80, 81, 84, 85, 88, 89, 92, 93, 96, 97,
}
VISUAL_EXCLUSIONS = {
    0: "two similar dark cutouts clustered in a corner",
    1: "two cutouts clustered in a corner on near-empty background",
    5: "corner-only composition and conspicuous lighting mismatch",
    27: "repetitive topping cutouts and regular rows",
    43: "strongly mismatched highlights and regular rows",
    63: "conspicuous bright cutout edge and regular rows",
    75: "two uniform rows despite useful croissant repetition",
    91: "regular grid with repeated cutout scale and lighting",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(out):
    rows = read(PILOT/"manifest.json")["trays"]
    real = {row["id"]: row for row in read(BASE/"real_manifest.json")}
    held_groups = {row["group"] for row in real.values() if row["split"] != "train"}
    checkpoint = B/read(B/"best.json")["directory"]
    assert checkpoint.name == "best_epoch_15"
    assert len(rows) == 100 and len({row["id"] for row in rows}) == 100
    assert {int(key) for key in read(checkpoint/"config.json")["id2label"]} == set(range(8))
    splits = ("train", "valid", "test", "dev_trays")
    expected_sizes = dict(train=1353, valid=257, test=251, dev_trays=2)
    files = {}
    base_zip = EXPERIMENT/"bakevision_rtdetr_ab_inputs.zip"
    with ZipFile(base_zip) as original:
        dataset_bytes = {split: original.read(f"dataset/{split}.coco.json") for split in splits}
        for split in splits:
            assert len(json.loads(dataset_bytes[split])["images"]) == expected_sizes[split]
        train = json.loads(dataset_bytes["train"])
        base_images = [item["file_name"] for item in train["images"]]
        assert all(f"dataset/{name}" in original.namelist() for name in base_images)
    assert all(dataset_bytes[split] == (BASE/f"{split}.coco.json").read_bytes() for split in splits[:3])
    image_id = max(item["id"] for item in train["images"])
    annotation_id = max(item["id"] for item in train["annotations"])
    counts, visual = Counter(), []
    for row in rows:
        stem = row["id"]
        index = int(stem.rsplit("_", 1)[1])
        path = PILOT/"images"/f"{stem}.jpg"
        data = path.read_bytes()
        assert sha(data) == row["sha256"] and row["split"] == "train"
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        for label, obj in zip((PILOT/"labels"/f"{stem}.txt").read_text().splitlines(), row["objects"], strict=True):
            src = real[obj["source"]]
            cls, cx, cy, w, h = map(float, label.split())
            x,y,bw,bh = obj["bbox"]
            assert src["split"] == "train" and src["group"] == obj["group"] and src["group"] not in held_groups
            assert cls == obj["cls"] == src["cls"] and 0 <= cls <= 7
            assert 0 <= x < x+bw <= width and 0 <= y < y+bh <= height
            decoded = [(cx-w/2)*width,(cy-h/2)*height,w*width,h*height]
            assert all(abs(a-b)<1e-5 for a,b in zip(decoded,obj["bbox"]))
        selected = index in ACCEPT
        reason = ("retain as supplementary synthetic example" if selected else
                  VISUAL_EXCLUSIONS.get(index, "regular spacing, repeated background or redundant composition"))
        visual.append(dict(image=stem, decision="include" if selected else "exclude", visual_reason=reason,
                           count=len(row["objects"]), contact=row["contact"], occlusion=row["overlap"]))
        if not selected:
            continue
        relative = f"train/images/bplus_{stem}.jpg"
        files[f"dataset/{relative}"] = data
        image_id += 1
        train["images"].append(dict(id=image_id,file_name=relative,width=width,height=height,origin="synthetic_tray"))
        for obj in row["objects"]:
            annotation_id += 1
            x,y,w,h = obj["bbox"]
            train["annotations"].append(dict(id=annotation_id,image_id=image_id,category_id=obj["cls"],
                                              bbox=[x,y,w,h],area=w*h,iscrowd=0))
            counts[obj["cls"]] += 1

    train_json = json.dumps(train,indent=2).encode()
    files["dataset/train.bplus.coco.json"] = train_json
    for filename in ("model.safetensors", "config.json", "preprocessor_config.json"):
        files[f"b_checkpoint/{filename}"] = (checkpoint/filename).read_bytes()
    for split, source in (("valid","valid_cuda"),("dev_trays","dev_trays_cuda")):
        files[f"baseline/{split}.json"] = (B/source/"evaluation.json").read_bytes()
    config = dict(
        settings=dict(epochs=5,lr=3e-6,batch=4,size=640,seed=42,threshold=.25,match_iou=.5,precision="float32"),
        train_images=len(train["images"]),
        base_zip_sha256=hashlib.file_digest(base_zip.open("rb"),"sha256").hexdigest(),
        dataset_sha256={**{f"{split}.coco.json":sha(dataset_bytes[split]) for split in splits[1:]},
                        "train.coco.json":sha(train_json),
                        **{name.removeprefix("dataset/"):sha(data)
                           for name,data in files.items() if name.startswith("dataset/train/images/")}},
        checkpoint_sha256={name.removeprefix("b_checkpoint/"):sha(data)
                           for name,data in files.items() if name.startswith("b_checkpoint/")})
    files["bplus_config.json"] = json.dumps(config,indent=2).encode()
    for name in ("run_ab.py","run_bplus.py"):
        files[name] = (EXPERIMENT/name).read_bytes()
    with (out/"visual_review.csv").open("x",encoding="utf-8-sig",newline="") as output:
        writer = csv.DictWriter(output,fieldnames=visual[0])
        writer.writeheader()
        writer.writerows(visual)
    with ZipFile(out/"BAKEVISION_RTDETR_BPLUS_OVERLAY.zip","x",compression=ZIP_DEFLATED,compresslevel=1) as archive:
        for name, data in files.items():
            archive.writestr(name,data)
    summary = dict(accepted=len(ACCEPT),excluded=len(rows)-len(ACCEPT),added_objects=sum(counts.values()),
                   classes={c:counts[c] for c in range(8)},train_images=config["train_images"],
                   valid=257,test=251,contact=sum(row["contact"] for row in visual if row["decision"]=="include"),
                   occlusion=sum(row["occlusion"] for row in visual if row["decision"]=="include"))
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
