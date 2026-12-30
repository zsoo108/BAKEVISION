"""Validate the existing dense-tray ZIP and optionally train RT-DETR-L on an approved GPU."""

import argparse
from collections import Counter
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import shutil
import zipfile

CLASSES = (
    "bagel", "croissant", "custardcreambread", "pizzabread",
    "redbeanbread", "saltbread", "soboro", "whitebread",
)
EXPECTED = {"train": 1477, "val": 257}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def inspect(archive):
    members = archive.namelist()
    if len(members) != len(set(members)):
        raise ValueError("Duplicate ZIP member names.")
    config = archive.read("data.yaml").decode()
    required = {"train: train/images", "val: val/images", "nc: 8", "names:"}
    class_lines = [f"{i}: {name}" for i, name in enumerate(CLASSES)]
    lines = [line.strip() for line in config.splitlines() if line.strip()]
    if not required.issubset(lines) or [line for line in lines if line[0].isdigit()] != class_lines:
        raise ValueError("Unexpected dataset layout or class mapping.")
    selected = []
    report = {}
    image_hashes = {}
    for split, expected in EXPECTED.items():
        images = {}
        labels = {}
        for name in members:
            parts = name.split("/")
            if len(parts) != 3 or parts[0] != split or not parts[2]:
                continue
            filename = Path(parts[2])
            if filename.name != parts[2] or "\\" in parts[2] or ":" in parts[2]:
                raise ValueError(f"Invalid archive filename: {name}")
            if parts[1] == "images" and filename.suffix.lower() in IMAGE_SUFFIXES:
                target = images
            elif parts[1] == "labels" and filename.suffix == ".txt":
                target = labels
            else:
                continue
            if filename.stem in target:
                raise ValueError(f"Duplicate image or label stem: {name}")
            target[filename.stem] = name
        if len(images) != expected or images.keys() != labels.keys():
            raise ValueError(f"{split}: expected {expected} paired images and labels.")
        counts = Counter()
        for stem, image in images.items():
            label = labels[stem]
            image_hashes[image] = hashlib.sha256(archive.read(image)).hexdigest()
            rows = archive.read(label).decode().splitlines()
            unique = set()
            if not rows:
                raise ValueError(f"No objects in {label}")
            for row in rows:
                class_text, *coords = row.split()
                category = int(class_text)
                x, y, w, h = map(float, coords)
                box = (category, x, y, w, h)
                if (
                    not 0 <= category < len(CLASSES)
                    or not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h))
                    or min(w, h) <= 0
                    or min(x - w / 2, y - h / 2) < -1e-6
                    or max(x + w / 2, y + h / 2) > 1 + 1e-6
                    or box in unique
                ):
                    raise ValueError(f"Invalid or repeated box in {label}")
                unique.add(box)
                counts[category] += 1
            selected.extend((image, label))
        report[split] = {
            "images": len(images),
            "objects": sum(counts.values()),
            "by_class": {name: counts[i] for i, name in enumerate(CLASSES)},
        }
    train_hashes = {value for key, value in image_hashes.items() if key.startswith("train/")}
    val_hashes = {value for key, value in image_hashes.items() if key.startswith("val/")}
    if train_hashes & val_hashes:
        raise ValueError("Byte-identical images appear in train and validation.")
    groups = {}
    for split, source in (("train", "train"), ("val", "valid")):
        rows = list(csv.DictReader(StringIO(archive.read(f"{split}_real_provenance.csv").decode())))
        if (
            len(rows) != {"train": 1179, "val": 257}[split]
            or len({row["file"] for row in rows}) != len(rows)
        ):
            raise ValueError(f"Unexpected real-image provenance for {split}.")
        for row in rows:
            key = f"{split}/images/{row['file']}"
            if row["source_train_valid_test"] != source or image_hashes.get(key) != row["sha256"]:
                raise ValueError(f"Image disagrees with provenance: {key}")
        groups[split] = {row["group"] for row in rows}
    if groups["train"] & groups["val"]:
        raise ValueError("Real source groups span train and validation.")
    return selected, report


def train(archive, members, args, report):
    import torch
    import ultralytics
    from ultralytics import RTDETR

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Training was not started.")
    output = args.output.resolve()
    if args.weights.name != "rtdetr-l.pt" or not args.weights.is_file():
        raise ValueError("Supply an existing official Ultralytics rtdetr-l.pt file.")
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "dataset"
    for name in members:
        path = dataset / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(name) as source, path.open("xb") as dest:
            shutil.copyfileobj(source, dest)
    originals = archive.read("data.yaml").decode()
    yaml = dataset / "data.yaml"
    yaml.write_text(
        "path: " + json.dumps(dataset.as_posix()) + "\n"
        + "\n".join(line for line in originals.splitlines() if not line.startswith("path:")),
        encoding="utf-8",
    )
    settings = {
        "epochs": args.epochs, "imgsz": 640, "batch": args.batch, "device": 0,
        "workers": 2, "seed": 42, "amp": False,
    }
    details = {
        **report, "settings": settings, "gpu": torch.cuda.get_device_name(0),
        "ultralytics": ultralytics.__version__, "torch": torch.__version__,
        "initial_weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
    }
    (output / "inputs.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    model = RTDETR(str(args.weights.resolve()))
    model.train(data=str(yaml), project=str(output), name="train", exist_ok=False, **settings)
    best = output / "train/weights/best.pt"
    if not best.is_file():
        raise RuntimeError("Expected best.pt was not written.")
    validation = RTDETR(str(best)).val(
        data=str(yaml), split="val", imgsz=640, batch=args.batch, device=0,
        project=str(output), name="validation", exist_ok=False,
    )
    (output / "validation.json").write_text(
        json.dumps({key: float(value) for key, value in validation.results_dict.items()}, indent=2),
        encoding="utf-8",
    )
    print(f"Best checkpoint: {best}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--run", action="store_true", help="Start training on an explicitly approved GPU")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, help="New output directory outside the source dataset")
    parser.add_argument("--epochs", type=int, default=1, choices=range(1, 6), metavar="1-5")
    parser.add_argument("--batch", type=int, default=2, choices=(1, 2, 4))
    args = parser.parse_args()
    if args.run and (args.weights is None or args.output is None):
        parser.error("--run requires --weights and --output")
    with zipfile.ZipFile(args.zip) as archive:
        members, report = inspect(archive)
        print(json.dumps(report, indent=2))
        if args.run:
            train(archive, members, args, report)


if __name__ == "__main__":
    main()
