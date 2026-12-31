"""Small offline CPU trial for the six active products missing from webcam YOLO."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import sys

import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.with_name("yolo11n_bread14_round5_20261130")
START = OLD / "runs/mosaic_s416_f10_e5/weights/best.pt"
LIVE = ROOT / "models/best.pt"
sys.path.insert(0, str(ROOT))
from backend.catalog import ACTIVE_CLASSES

IDS = sorted(ACTIVE_CLASSES)
NEW = IDS[8:]
SEED = 20261231
SIDE = 416


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def configure(dest):
    config = dest / "config"
    config.mkdir(exist_ok=True)
    os.environ.update(YOLO_CONFIG_DIR=str(config), YOLO_AUTOINSTALL="false",
                      YOLO_OFFLINE="true", CUDA_VISIBLE_DEVICES="-1",
                      MKL_NUM_THREADS="3", OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3")
    import torch
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    from ultralytics import YOLO, settings
    settings.update({"sync": False, "tensorboard": False, "wandb": False, "mlflow": False})
    return YOLO


def checked_sources():
    with (ROOT / "products.csv").open(encoding="utf-8-sig") as f:
        products = {int(p["class_id"]): p["name"] for p in csv.DictReader(line for line in f if line.strip())}
    audit = read(OLD / "data_audit.json")
    mapping = audit["operating_class_mapping"]
    assert NEW == [8, 11, 12, 13, 17, 19]
    assert [(p["yolo_class_id"], p["catalog_class_id"], p["product"]) for p in mapping] == [
        (i, c, products[c]) for i, c in enumerate(IDS)]
    assert digest(START) == next(x["best_sha256"] for x in read(OLD / "verification.json")["models"]
                                 if x["run"] == START.parents[1].name)
    old_train = {digest(p) for p in (ROOT / "data/bread_clean/train/images").iterdir() if p.is_file()}
    assert old_train
    trays = {x["sha256"] for x in audit["independent_trays"]}
    assert not old_train & trays
    skip = {p["other"] for p in read(OLD / "leakage_audit.json")["review_candidates"]
            if p["other_split"] == "test"}
    sources = [r for r in audit["records"] if r["kind"] == "real_single_object"]
    sources.extend(read(OLD / "supplemental_boxes.json"))
    splits, excluded = {}, Counter()
    keep = []
    for row in sources:
        split, sha = row["split"], row["sha256"]
        assert digest(ROOT / row["source"]) == sha and sha not in trays
        for key in (sha, row["group"]):
            assert splits.setdefault(key, split) == split
        if split != "train" and (sha in old_train or row["source"] in skip):
            excluded[split] += 1
            continue
        if "xyxy_norm" in row:
            path, c = ROOT / row["source"], row["class_id"]
            box = row["xyxy_norm"]
        else:
            path = OLD / row["path"]
            c, = row["class_ids"]
            label = path.parents[1] / "labels" / (path.stem + ".txt")
            k, x, y, w, h = map(float, label.read_text().split())
            assert k == IDS.index(c)
            box = [x-w/2, y-h/2, x+w/2, y+h/2]
        # YOLO text stores centers and widths rounded to seven decimal places.
        assert min(box) >= -1e-7 and max(box) <= 1+1e-7
        box = [min(1., max(0., v)) for v in box]
        assert box[0] < box[2] and box[1] < box[3]
        keep.append(dict(split=split, path=path.relative_to(ROOT).as_posix(), class_id=c,
                         source=row["source"], sha256=sha, box=box, image_sha256=digest(path)))
    return mapping, keep, excluded


def load_source(row):
    with Image.open(ROOT / row["path"]) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    return image, tuple(round(a*b) for a, b in zip(row["box"], image.size*2))


def spaced(pool, rng, i):
    # Cells never overlap. Each parent belongs only to this split.
    bg = rng.choice([(209, 204, 194), (231, 225, 210), (74, 70, 66), (165, 170, 172)])
    image = Image.new("RGB", (SIDE, SIDE), bg)
    boxes, parents = [], []
    n = rng.choice([2, 3])
    size = (SIDE-12)//n
    cells = [(6+x*size, 6+y*size) for x in range(n) for y in range(n)]
    rng.shuffle(cells)
    count = rng.randint(2, n*n)
    if i % 23 == 0:
        count = 0
    for j, (x, y) in enumerate(cells[:count]):
        c = NEW[i % len(NEW)] if not j or i % 5 == 0 else rng.choice(list(pool) + NEW)
        row, crop = rng.choice(pool[c])
        cut = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if rng.random() < .5 else crop.copy()
        bound = rng.randint(int(size*.60), size-10)
        cut = ImageOps.contain(cut, (bound, bound))
        w, h = cut.size
        left, top = x+rng.randint(4, size-w-4), y+rng.randint(4, size-h-4)
        mask = Image.new("L", cut.size)
        radius = round(min(w, h)*rng.uniform(.3, .5))
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, w-1, h-1), radius, fill=255)
        image.paste(cut, (left, top), mask.filter(ImageFilter.GaussianBlur(1.5)))
        boxes.append((c, (left, top, left+w, top+h)))
        parents.append(row["path"])
    return image, boxes, parents


def prepare(dest):
    mapping, sources, exclusions = checked_sources()
    samples = []
    for idx, (split, count) in enumerate([("train", 112), ("valid", 24), ("test", 36)]):
        rng = Random(SEED + idx)
        folder = dest / "data" / split
        for sub in ("images", "labels"):
            (folder / sub).mkdir(parents=True)
        pool = defaultdict(list)
        for row in sources:
            if row["split"] == split:
                image, box = load_source(row)
                pool[row["class_id"]].append((row, image.crop(box)))
        assert set(NEW) <= pool.keys()

        def write(name, image, boxes, parents):
            path = folder / "images" / (name + ".jpg")
            image.save(path, quality=94)
            w, h = image.size
            labels = [f"{IDS.index(c)} {(x+r)/(2*w):.7f} {(y+b)/(2*h):.7f} {(r-x)/w:.7f} {(b-y)/h:.7f}\n"
                      for c, (x, y, r, b) in boxes]
            (folder / "labels" / (name+".txt")).write_text("".join(labels), encoding="ascii")
            samples.append(dict(path=path.relative_to(dest).as_posix(), split=split,
                                parents=parents, boxes=boxes, sha256=digest(path)))

        for i in range(count):
            write(f"spaced_{i:03}", *spaced(pool, rng, i))
        # Replay two single objects per class to retain large-object examples.
        if split == "train":
            for c in IDS:
                for j, (row, _) in enumerate(rng.sample(pool[c], 2)):
                    image, box = load_source(row)
                    write(f"single_{c}_{j}", image, [(c, box)], [row["path"]])

    config = dict(path=(dest / "data").as_posix(), train="train/images", val="valid/images",
                  test="test/images", names=[p["name"] for p in mapping])
    (dest / "dataset.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf8")
    counts = {split:Counter(c for row in samples if row["split"] == split for c, _ in row["boxes"])
              for split in ["train", "valid", "test"]}
    assert set(counts["train"]) == set(IDS)
    save(dest / "manifest.json", dict(seed=SEED, start=digest(START), live=digest(LIVE),
         mapping=mapping, excluded=exclusions, sources=sources, samples=samples, counts=counts))
    print("Checked data", counts, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "train"])
    cli.add_argument("--run", type=int, default=1)
    args = cli.parse_args()
    dest = HERE / f"run_{args.run:02}"
    if args.action == "prepare":
        dest.mkdir(exist_ok=True)
        if any(dest.iterdir()):
            raise FileExistsError(dest)
        prepare(dest)
        return
    manifest = read(dest / "manifest.json")
    assert not (dest / "fit").exists()
    assert digest(START) == manifest["start"] and digest(LIVE) == manifest["live"]
    assert all(digest(dest / r["path"]) == r["sha256"] for r in manifest["samples"])
    YOLO = configure(dest)
    model = YOLO(str(START))
    assert list(model.names.values()) == [p["name"] for p in manifest["mapping"]]
    assert list(YOLO(str(LIVE)).names.values()) == yaml.safe_load(
        (ROOT / "data/bread_clean/data.yaml").read_text(encoding="utf8"))["names"] == list(model.names.values())[:8]
    model.train(data=str(dest / "dataset.yaml"), project=str(dest), name="fit", device="cpu",
                epochs=5, imgsz=SIDE, batch=4, workers=0, freeze=10, seed=42, deterministic=True,
                optimizer="AdamW", lr0=.0015, nbs=16, warmup_epochs=1., warmup_bias_lr=.01,
                mosaic=0., close_mosaic=0, fliplr=.5, degrees=5., scale=.10, translate=.035,
                hsv_s=.22, hsv_v=.2, amp=False, plots=False, verbose=False)
    assert digest(START) == manifest["start"] and digest(LIVE) == manifest["live"]


if __name__ == "__main__":
    main()
