"""Apply the frozen DINO+CLIP settings and offline POS review rules to labeled photos."""

import json
from functools import cache
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/dino_clip_stage_audit_20261126"))
from run import (CONFIG, LocalRunner, classify, filter_detection_boxes, iou,
                 photo_clip_configuration, sha)

BASELINE = dict(box_threshold=.20, max_area_ratio=.20, nms_iou=.40)
RELAXED = dict(box_threshold=.15, max_area_ratio=.30, nms_iou=.55)
REVIEW_CONF, REVIEW_IOU = .20, .40


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def matched(pred, truth):
    if not pred or not truth:
        return []
    overlap = [[iou(p["box"], g) for g in truth] for p in pred]
    @cache
    def assign(i, used):
        if i == len(overlap):
            return 0, 0.0, ()
        best = assign(i + 1, used)
        for j, value in enumerate(overlap[i]):
            if value < .5 or used & (1 << j):
                continue
            count, total, tail = assign(i + 1, used | (1 << j))
            if (count + 1, total + value) > best[:2]:
                best = count + 1, total + value, ((i, j), *tail)
        return best

    return [{"query": pred[i]["query"], "truth_index": int(j), "iou": overlap[i][j]}
            for i, j in assign(0, 0)[2]]


def score(rows, truth):
    croissants = [r for r in rows if r["label"] == "croissant"]
    matches = matched(croissants, truth)
    return {"croissants": len(croissants), "matched": len(matches), "matches": matches,
            "count_error": len(croissants) - len(truth), "false_positive": len(croissants) - len(matches)}


def review(rows):
    result = {row["query"]: [] for row in rows}
    for i, row in enumerate(rows):
        reasons = result[row["query"]]
        if row["score"] < REVIEW_CONF:
            reasons.append("low_dino_confidence")
        for other in rows[i + 1:]:
            overlap = iou(row["box"], other["box"])
            if overlap >= REVIEW_IOU:
                reasons.append(f'overlap_query_{other["query"]}')
                result[other["query"]].append(f'overlap_query_{row["query"]}')
    return result


def rows_for(runner, image, found, config, ids):
    keep = found["scores"] > config["box_threshold"]
    indices = keep.nonzero().flatten()
    native = found["boxes"][keep]
    scores = found["scores"][keep]
    boxes = native.clone()
    boxes[:, 0::2].clamp_(0, image.width)
    boxes[:, 1::2].clamp_(0, image.height)
    sizes = boxes[:, 2:] - boxes[:, :2]
    areas = sizes.prod(dim=1)
    valid = (sizes > 0).all(dim=1) & (areas <= image.width * image.height * config["max_area_ratio"])
    selected = valid.nonzero().flatten()
    selected = selected[runner.nms(boxes[selected], scores[selected], config["nms_iou"])]
    if len(selected):
        selected = selected[areas[selected] >= areas[selected].quantile(.5) * CONFIG["min_relative_area"]]
    if config == BASELINE:
        ref_box, ref_score = filter_detection_boxes(native, scores, image.width, image.height, runner.nms)
        assert torch.equal(ref_box, boxes[selected]) and torch.equal(ref_score, scores[selected])
    coords = boxes[selected].tolist()
    labels = classify(runner, image, coords, ids)
    return [dict(query=int(indices[j]), box=box, score=float(scores[j]), **label)
            for j, box, label in zip(selected.tolist(), coords, labels, strict=True)]


def overlay(image, truth, rows, flags, path):
    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", max(12, frame.width // 72))
    for box in truth:
        draw.rectangle(box, outline="#f8dc70", width=3)
    # Render the predictions counted as croissants and the conflicting boxes.
    for row in rows:
        if row["label"] != "croissant" and not flags[row["query"]]:
            continue
        color = "#ff9464" if flags[row["query"]] else "#54e0ff"
        box = row["box"]
        draw.rectangle(box, outline=color, width=3)
        draw.text((box[0], max(0, box[1] - 14)), f'{row["query"]} {row["label"]}',
                  fill=color, font=font, stroke_width=2, stroke_fill="#182535")
    frame.save(path, quality=92)


def main():
    output = HERE / "results"
    output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    prompts, ids = photo_clip_configuration()
    runner = LocalRunner(ROOT / "models/dino-clip/dino", ROOT / "models/dino-clip/clip", clip_prompt_sets=prompts)
    public = ROOT / "experiments/yolo26_real_tray_data_20261124/reviewed_dataset_v2"
    dev = ROOT / "experiments/rtdetr_colab_ab/preflight/dataset"
    samples = []
    for folder, metadata, group, select in (
        (public, "annotations.coco.json", "public_reviewed_prior_yolo_training", {2, 3, 4}),
        (dev, "dev_trays.coco.json", "previous_development_tray", {2}),
    ):
        data = read(folder / metadata)
        for image in data["images"]:
            if image["id"] not in select:
                continue
            boxes = []
            for value in data["annotations"]:
                if value["image_id"] == image["id"] and value["category_id"] == 1:
                    x, y, w, h = value["bbox"]
                    boxes.append([x, y, x+w, y+h])
            assert boxes
            samples.append((folder / image["file_name"], image, boxes, group))
    all_rows = []
    for path, metadata, truth, group in samples:
        checksum = sha(path)
        if "sha256" in metadata:
            assert checksum == metadata["sha256"]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        assert image.size == (metadata["width"], metadata["height"])
        with torch.inference_mode():
            start = perf_counter()
            inputs = runner.dino_processor(images=image, text=CONFIG["dino_prompt"], return_tensors="pt")
            found = runner.dino_processor.post_process_grounded_object_detection(
                runner.dino(**inputs), inputs.input_ids, box_threshold=0.0,
                text_threshold=CONFIG["text_threshold"], target_sizes=[(image.height, image.width)],
            )[0]
            detect = perf_counter() - start
            timings = {}
            variants = {}
            for name, cfg in (("baseline", BASELINE), ("relaxed", RELAXED)):
                start = perf_counter()
                variants[name] = rows_for(runner, image, found, cfg, ids)
                timings[name] = detect + perf_counter() - start
        relaxed = variants["relaxed"]
        flags = review(relaxed)
        policies = {"baseline": variants["baseline"], "relaxed": relaxed}
        for name, predicate in (
            ("confidence_review", lambda f: "low_dino_confidence" in f),
            ("overlap_review", lambda f: any(x.startswith("overlap_") for x in f)),
            ("combined_review", bool),
        ):
            policies[name] = [row for row in relaxed if not predicate(flags[row["query"]])]
        scored = {k: score(v, truth) for k, v in policies.items()}
        all_rows.append({"image": str(path), "sha256": checksum, "group": group,
                         "author": metadata.get("author"), "source_url": metadata.get("flickr_url"),
                         "truth_croissants": truth, "predictions": variants, "review_flags": flags,
                         "score": scored, "cpu_seconds": timings})
        if group == "public_reviewed_prior_yolo_training":
            overlay(image, truth, relaxed, flags, output / f"{path.stem}_review.jpg")
        print(path.name, len(truth), {k: (v["matched"], v["count_error"], v["false_positive"])
              for k, v in scored.items()}, timings, flush=True)
    (output / "results.json").write_text(json.dumps({
        "settings": {"baseline": BASELINE, "relaxed": RELAXED, "review_confidence": REVIEW_CONF,
                     "review_iou": REVIEW_IOU, "cpu_threads": torch.get_num_threads()},
        "samples": all_rows,
    }, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
