"""Review newly captured tray photos and stage approved 8-class training inputs."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import runpy
from io import BytesIO
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from PIL import Image, ImageDraw, ImageOps

WORKSPACE = Path(__file__).resolve().parent
PROJECT = WORKSPACE.parents[1]
EXPERIMENTS = PROJECT / "experiments"
HISTORY = EXPERIMENTS / "yolo26_real_tray_data_20261124"
INDEX = HISTORY / "hold_recheck/fingerprint_index.json"
PRIOR = PROJECT / "datasets/external_candidates/review_20261124/hold_refinement/dataset_v4"
EVAL = EXPERIMENTS / "bplusplus_public_eval/evaluation_manifest.json"
BASE = EXPERIMENTS / "rtdetr_colab_ab/bakevision_rtdetr_ab_inputs.zip"
SYNTH = EXPERIMENTS / "synthetic_tray_train_200"
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
COLUMNS = (
    "image", "capture_group", "captured_at", "view", "lighting", "tray_background",
    "expected_objects", "expected_croissants", "contact", "occlusion",
    "unsupported_present", "review_complete", "decision", "notes",
)
EPSILON = 1e-7
DISTANCE = 6


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(photo):
    gray = ImageOps.exif_transpose(photo).convert("L")
    values = []
    for view in (gray, ImageOps.mirror(gray)):
        tiny = view.resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(tiny.get_flattened_data() if hasattr(tiny, "get_flattened_data") else tiny.getdata())
        values.append(sum(
            (pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
            for y in range(8) for x in range(8)
        ))
    return values


def image_signature(path):
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as photo:
        photo.load()
        return sha(data), fingerprint(photo)


def distance(a, b):
    return min((left ^ right).bit_count() for left in a for right in b)


def baseline_index():
    snapshot = read_json(INDEX)
    roots = [PROJECT.parent / rel for rel in snapshot["roots"]]
    include = [PRIOR / "images/train", SYNTH / "images", PROJECT / "data/bread_clean"]
    rows = {p: (digest, bits) for p, digest, bits in snapshot["rows"] if digest}
    for folder in set(roots + include):
        if not folder.is_dir():
            raise ValueError(f"Missing baseline folder: {folder}")
        for path in folder.rglob("*"):
            if (path.suffix.lower() not in SUFFIXES or not path.is_file()
                    or path.is_relative_to(WORKSPACE)):
                continue
            rel = path.relative_to(PROJECT.parent).as_posix()
            if rel not in rows:
                rows[rel] = image_signature(path)
    for row in read_json(EVAL)["samples"]:
        image = EVAL.parent / row["path"]
        signature = image_signature(image)
        if signature[0] != row["sha256"]:
            raise ValueError(f"Independent evaluation image checksum mismatch: {image.name}")
        rows[image.relative_to(PROJECT.parent).as_posix()] = signature
    return [(p, digest, bits) for p, (digest, bits) in rows.items()]


def prior_candidates():
    if not BASE.is_file():
        raise ValueError("Original YOLO26n base archive is missing")
    coco = read_json(PRIOR / "annotations.coco.json")
    classes = {str(x["id"]): x["name"] for x in coco["categories"]}
    if classes != read_json(WORKSPACE / "class_map.json"):
        raise ValueError("Class map differs from the accepted candidates")
    results = []
    for record in coco["images"]:
        image = PRIOR / record["file_name"]
        if sha(image.read_bytes()) != record["sha256"]:
            raise ValueError(f"Previously accepted photo differs: {image.name}")
        label = PRIOR / "labels/train" / f"{image.stem}.txt"
        expected = Counter(x["category_id"] for x in coco["annotations"] if x["image_id"] == record["id"])
        observed = Counter(cls for cls, _ in read_boxes(label, set(map(int, classes))))
        if observed != expected:
            raise ValueError(f"Previously accepted labels differ: {label.name}")
        results.append({"image": str(image), "label": str(label), "kind": record["subset"],
                        "sha256": record["sha256"], "capture_group": record["session_group"]})
    return results


def read_boxes(path, classes):
    if not path.is_file():
        raise ValueError("missing_label")
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or not re.fullmatch(r"[0-9]+", fields[0]):
            raise ValueError(f"invalid_yolo_row:{line_number}")
        cls = int(fields[0])
        try:
            x, y, w, h = map(float, fields[1:])
        except ValueError as error:
            raise ValueError(f"non_numeric_box:{line_number}") from error
        if (cls not in classes or not all(math.isfinite(v) for v in (x, y, w, h))
                or not (0 < w <= 1 and 0 < h <= 1)
                or min(x - w/2, y - h/2) < -EPSILON
                or max(x + w/2, y + h/2) > 1 + EPSILON):
            raise ValueError(f"invalid_box_or_class:{line_number}")
        box = (x - w/2, y - h/2, x + w/2, y + h/2)
        if any(max(abs(p - q) for p, q in zip(box, other)) <= EPSILON for _, other in boxes):
            raise ValueError(f"duplicate_box:{line_number}")
        boxes.append((cls, box))
    if not boxes:
        raise ValueError("empty_label")
    return boxes


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("capture_manifest.csv columns do not match the template")
        entries = {}
        for item in reader:
            if None in item or any(value is None for value in item.values()):
                raise ValueError(f"Malformed CSV row {reader.line_num}")
            row = {k: v.strip() for k, v in item.items()}
            key = row["image"].casefold()
            if not key or Path(row["image"]).name != row["image"] or key in entries:
                raise ValueError(f"Invalid or duplicate manifest image: {row['image']!r}")
            entries[key] = row
        return entries


def check_metadata(row, counts):
    if not row:
        return ["missing_manifest_row"]
    errors = []
    for key in ("capture_group", "captured_at", "view", "lighting", "tray_background"):
        if not row[key]:
            errors.append(f"missing_{key}")
    if row["contact"] not in {"yes", "no"} or row["occlusion"] not in {"yes", "no"}:
        errors.append("contact_and_occlusion_require_yes_or_no")
    if row["unsupported_present"] != "no" or row["review_complete"] != "yes":
        errors.append("visual_review_incomplete_or_unsupported_food")
    try:
        if int(row["expected_objects"]) != sum(counts.values()) or int(row["expected_croissants"]) != counts[1]:
            errors.append("object_count_mismatch")
    except ValueError:
        errors.append("invalid_expected_counts")
    if row["decision"] not in {"approve", "hold", "exclude"}:
        errors.append("set_decision_to_approve_hold_or_exclude")
    return errors


def overlay(photo, boxes, names, path):
    canvas = photo.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for number, (cls, (x1, y1, x2, y2)) in enumerate(boxes, 1):
        left, top = max(0, x1*photo.width), max(0, y1*photo.height)
        draw.rectangle((left, top, min(photo.width - 1, x2*photo.width), min(photo.height - 1, y2*photo.height)),
                       outline="#00d8ff", width=max(2, photo.width // 350))
        draw.text((left + 3, top + 3), f"{number} {names[str(cls)]}", fill="white",
                  stroke_width=2, stroke_fill="black")
    canvas.thumbnail((1200, 900))
    canvas.save(path, quality=92)


def review_batch(images, labels, manifest, result, corpus=None):
    names = read_json(WORKSPACE / "class_map.json")
    entries = read_manifest(manifest)
    files = sorted((p for p in images.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES),
                   key=lambda p: p.name.casefold())
    stems = Counter(p.stem.casefold() for p in files)
    if corpus is None:
        corpus = baseline_index()
    result.mkdir(parents=True, exist_ok=False)
    (result / "overlays").mkdir()
    reports = []
    for path in files:
        row = entries.get(path.name.casefold(), {})
        label = labels / f"{path.stem}.txt"
        record = {"image": path.name, "image_path": str(path.resolve()), "label_path": str(label.resolve()),
                  "capture_group": row.get("capture_group", ""), "contact": row.get("contact", ""),
                  "occlusion": row.get("occlusion", ""), "requested_decision": row.get("decision", ""),
                  "objects": 0, "croissants": 0, "class_counts": {}, "issues": [], "baseline_matches": [],
                  "batch_matches": []}
        reports.append(record)
        try:
            boxes = read_boxes(label, set(map(int, names)))
            record["label_sha256"] = sha(label.read_bytes())
        except (ValueError, UnicodeError) as error:
            record["issues"].append(str(error))
            boxes = []
        counts = Counter(cls for cls, _ in boxes)
        record.update(objects=len(boxes), croissants=counts[1], class_counts=dict(counts))
        record["issues"].extend(check_metadata(row, counts))
        if stems[path.stem.casefold()] > 1:
            record["issues"].append("shared_label_stem")
        try:
            data = path.read_bytes()
            with Image.open(BytesIO(data)) as photo:
                photo.load()
                record["sha256"], record["dhash"] = sha(data), fingerprint(photo)
                if photo.format not in {"JPEG", "PNG", "WEBP"}:
                    record["issues"].append("unsupported_image_format")
                if photo.getexif().get(274, 1) != 1:
                    record["issues"].append("normalize_exif_orientation_on_a_working_copy_before_labeling")
                if boxes:
                    overlay(ImageOps.exif_transpose(photo), boxes, names,
                            result / "overlays" / f"{path.name}.jpg")
        except (OSError, ValueError, Image.DecompressionBombError):
            record["issues"].append("invalid_image")
        if "dhash" in record:
            for name, digest, hashes in corpus:
                gap = distance(record["dhash"], hashes)
                if record["sha256"] == digest or gap <= DISTANCE:
                    record["baseline_matches"].append({"file": name, "dhash_distance": gap,
                                                       "exact": record["sha256"] == digest})
            if record["baseline_matches"]:
                record["issues"].append("existing_dataset_duplicate_candidate")

    for index, left in enumerate(reports):
        for right in reports[index+1:]:
            if "dhash" not in left or "dhash" not in right:
                continue
            gap = distance(left["dhash"], right["dhash"])
            if left["sha256"] == right["sha256"] or gap <= DISTANCE:
                left["batch_matches"].append({"image": right["image"], "dhash_distance": gap})
                right["batch_matches"].append({"image": left["image"], "dhash_distance": gap})
                if left["capture_group"].casefold() != right["capture_group"].casefold():
                    left["issues"].append("similar_photo_in_different_capture_group")
                    right["issues"].append("similar_photo_in_different_capture_group")

    eligible_groups = Counter(
        r["capture_group"].casefold() for r in reports if r["requested_decision"] == "approve" and not r["issues"]
    )
    for record in reports:
        if record["requested_decision"] == "exclude":
            record["status"] = "excluded"
        else:
            if eligible_groups[record["capture_group"].casefold()] > 1:
                record["issues"].append("approve_only_one_representative_per_capture_group")
            record["status"] = ("approved" if record["requested_decision"] == "approve" and not record["issues"]
                                else "hold")
    counts = Counter(r["status"] for r in reports)
    approved = [r for r in reports if r["status"] == "approved"]
    class_totals = Counter()
    for record in approved:
        class_totals.update(record["class_counts"])
    unmatched = sorted(set(entries) - {path.name.casefold() for path in files})
    orphan_labels = sorted(p.name for p in labels.glob("*.txt") if p.stem.casefold() not in stems)
    report = {"baseline_indexed": len(corpus), "photos": len(files), "decisions": dict(counts),
              "approved_groups": len({r["capture_group"].casefold() for r in approved}),
              "approved_croissant_2_to_5_contact_or_occlusion": sum(
                  2 <= r["croissants"] <= 5 and "yes" in (r["contact"], r["occlusion"]) for r in approved),
              "approved_class_counts": {i: class_totals[i] for i in sorted(map(int, names))},
              "unmatched_manifest_rows": unmatched, "orphan_labels": orphan_labels, "images": reports}
    write_json(result / "report.json", report)
    fields = ["image", "capture_group", "status", "contact", "occlusion", "objects", "croissants", "issues"]
    with (result / "review.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reports)
    return report


def stage_training(output, report, prior):
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if not output.resolve().is_relative_to(WORKSPACE):
        raise ValueError("Choose a new staging directory inside this experiment")
    if report["unmatched_manifest_rows"] or report["orphan_labels"]:
        raise ValueError("Resolve orphan labels and manifest entries before staging")
    approved = [r for r in report["images"] if r["status"] == "approved"]
    selected = list(prior)
    for r in approved:
        image, label = Path(r["image_path"]), Path(r["label_path"])
        if sha(label.read_bytes()) != r["label_sha256"]:
            raise ValueError(f"Reviewed label changed: {label.name}")
        selected.append({**r, "image": str(image), "label": str(label), "kind": "new_capture"})
    prepare = runpy.run_path(str(SYNTH / "prepare_yolo26_data.py"))["prepare"]
    with tempfile.TemporaryDirectory(prefix="stage-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        prepare(BASE, staging)
        seen = {sha(p.read_bytes()) for split in ("train", "val") for p in (staging / split / "images").iterdir()}
        additions = []
        for source in selected:
            image, label = Path(source["image"]), Path(source["label"])
            digest = source["sha256"]
            if digest in seen or sha(image.read_bytes()) != digest:
                raise ValueError(f"Duplicate or changed image in staging: {image.name}")
            seen.add(digest)
            destination = f"capture_{digest[:16]}_{image.name}"
            shutil.copyfile(image, staging / "train/images" / destination)
            shutil.copyfile(label, staging / "train/labels" / Path(destination).with_suffix(".txt"))
            additions.append({"file": destination, "original": image.name, "sha256": digest,
                              "kind": source["kind"], "capture_group": source["capture_group"]})
        write_json(staging / "capture_sources.json", additions)
        config = staging / "data.yaml"
        original_path = "path: " + json.dumps(staging.resolve().as_posix())
        final_path = "path: " + json.dumps(output.resolve().as_posix())
        template = config.read_text(encoding="utf-8")
        if original_path not in template.splitlines():
            raise ValueError("Prepared dataset configuration has an unexpected root path")
        config.write_text(template.replace(original_path, final_path, 1), encoding="utf-8")
        preflight = read_json(staging / "preflight.json")
        preflight["added_train_by_kind"] = dict(Counter(source["kind"] for source in selected))
        preflight["train_total"] += len(selected)
        write_json(staging / "preflight.json", preflight)
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["review", "stage"])
    parser.add_argument("--output", type=Path, help="New path inside the experiment, for stage")
    args = parser.parse_args()
    if bool(args.output) != (args.command == "stage"):
        parser.error("--output is required for stage and is only used with stage")
    if args.output and (args.output.exists() or not args.output.resolve().is_relative_to(WORKSPACE)):
        parser.error("--output must be a new directory inside this experiment")
    prior = prior_candidates()
    runs = WORKSPACE / "runs"
    runs.mkdir(exist_ok=True)
    result = Path(tempfile.mkdtemp(prefix="review-", dir=runs)) / "report"
    report = review_batch(WORKSPACE / "input/images", WORKSPACE / "input/labels",
                          WORKSPACE / "capture_manifest.csv", result)
    report["previous_candidates"] = dict(Counter(r["kind"] for r in prior))
    write_json(result / "report.json", report)
    if args.command == "stage":
        stage_training(args.output.resolve(), report, prior)
    print(json.dumps({"report": str(result / "report.json"),
                      **{k: v for k, v in report.items() if k != "images"}}, indent=2))


if __name__ == "__main__":
    main()


