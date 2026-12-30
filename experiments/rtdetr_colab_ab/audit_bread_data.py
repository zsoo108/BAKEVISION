"""Read-only audit of the data used by RT-DETR B."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(root):
    manifest = read(root / "manifest.json")
    real = {row["id"]: row for row in manifest["real"]}
    synth = {row["id"]: row for row in manifest["synthetic"]}
    by_split = {}
    synthetic_sizes, synthetic_classes = Counter(), Counter()
    repeated_trays = occluded_trays = 0
    groups = defaultdict(set)
    for row in real.values():
        for key in ("group", "sha256", "stem", "video"):
            if row.get(key):
                groups[key, row[key]].add(row["split"])
    for split in ("train", "valid", "test"):
        coco = read(root / f"{split}.coco.json")
        images = {row["id"]: row for row in coco["images"]}
        if len(images) != len(coco["images"]):
            raise ValueError(f"{split}: duplicate image ID")
        boxes = defaultdict(list)
        for ann in coco["annotations"]:
            image = images[ann["image_id"]]
            x, y, w, h = ann["bbox"]
            if not (all(map(math.isfinite, (x, y, w, h))) and w > 0 and h > 0 and x >= 0 and y >= 0
                    and x+w <= image["width"]+1e-6 and y+h <= image["height"]+1e-6
                    and ann["category_id"] in range(8)):
                raise ValueError(f"{split}: invalid annotation {ann['id']}")
            boxes[image["id"]].append(ann["category_id"])
        origins, counts = Counter(), defaultdict(Counter)
        for image in images.values():
            image_id = Path(image["file_name"]).stem
            origin = image["origin"]
            origins[origin] += 1
            if not (root / image["file_name"]).is_file():
                raise FileNotFoundError(image["file_name"])
            labels = boxes[image["id"]]
            counts[origin].update(labels)
            if origin == "real_single":
                if real[image_id]["split"] != split or labels != [real[image_id]["cls"]]:
                    raise ValueError(f"Real manifest mismatch: {image_id}")
            else:
                row = synth[image_id]
                objects = row["objects"]
                if split != "train" or Counter(labels) != Counter(obj["cls"] for obj in objects):
                    raise ValueError(f"Synthetic manifest mismatch: {image_id}")
                if origin == "synthetic_tray":
                    synthetic_sizes[len(labels)] += 1
                    synthetic_classes.update(set(labels))
                    repeated_trays += len(set(labels)) == 1
                    occluded_trays += any(obj["occluded_pixels"] > 0 for obj in objects)
                    for obj in objects:
                        original = real[obj["source"]]
                        if original["split"] != "train" or original["group"] != obj["group"] or original["cls"] != obj["cls"]:
                            raise ValueError(f"Invalid synthetic source: {image_id}")
        by_split[split] = {"images_by_origin": dict(origins), "objects_by_origin_and_class": counts}
    cross_split = Counter(key for (key, _), splits in groups.items() if len(splits) > 1)
    near_pairs = sum(a["split"] != b["split"] and (a["phash"] ^ b["phash"]).bit_count() <= 5
                     for a, b in combinations(real.values(), 2))
    return dict(splits=by_split, synthetic_tray_size=dict(sorted(synthetic_sizes.items())),
                synthetic_trays_by_class=synthetic_classes, single_class_trays=repeated_trays,
                synthetic_trays_with_occlusion=occluded_trays, cross_split_metadata=cross_split,
                cross_split_real_phash_pairs=near_pairs,
                recorded_synthetic_leakage_scan=read(root / "synthetic_leakage_scan.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    print(json.dumps(audit(parser.parse_args().dataset), indent=2, sort_keys=True))
