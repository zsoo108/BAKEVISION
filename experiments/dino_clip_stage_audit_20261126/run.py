"""Read-only CPU audit of candidate retention on the frozen real-tray image."""
import json
from math import ceil, floor
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/yolo26_real_comparison")]
from backend.services.dino_clip import (CONFIG, LocalRunner, clip_relative_scores,
                                        filter_detection_boxes, photo_clip_configuration)
from compare_real import EVAL, MANIFEST_SHA, iou, metrics, sha


def classify(runner, image, boxes, ids):
    rows = []
    for start in range(0, len(boxes), 16):
        crops = [image.crop((floor(x), floor(y), ceil(u), ceil(v)))
                 for x, y, u, v in boxes[start:start + 16]]
        pixels = runner.clip_processor(images=crops, return_tensors="pt")
        scores = clip_relative_scores(runner.clip.get_image_features(**pixels),
                                      runner.class_vectors, runner.clip.logit_scale)
        for item in scores.tolist():
            ranked = sorted(zip(runner.classes, item, strict=True), key=lambda row: -row[1])
            label, score = ranked[0]
            gap = score - ranked[1][1]
            rows.append(dict(label=label, class_id=ids[label], clip_score=score, clip_margin=gap,
                             needs_review=gap < CONFIG["score_gap_review_threshold"],
                             clip_ranked=[dict(label=k, score=v) for k, v in ranked]))
    return rows


def visualize(image, truth, rows, title, target, *, raw=False):
    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    for item in truth:
        draw.rectangle(item["xyxy"], outline="#ffe070", width=3)
    for rank, row in reversed(list(enumerate(sorted(rows, key=lambda x: -x["score"])))):
        box = row["box"]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        color = "#53dcff" if not raw or rank < 25 else "#677788"
        draw.rectangle(box, outline=color, width=2 if not raw or rank < 25 else 1)
        if raw and rank >= 25:
            continue
        title_text = f'{row["query"]} {row.get("label", row.get("dino_phrase", ""))} {row["score"]:.3f}'
        pos = max(0, box[0]), max(28, min(frame.height - 19, box[1] + (rank % 4) * 17))
        draw.text(pos, title_text, font=font, fill="#ffffff", stroke_width=2, stroke_fill="#172535")
    draw.rectangle((0, 0, frame.width, 25), fill="#172535")
    draw.text((8, 4), title + " | gold: GT | Andrew Malone, CC BY 2.0", fill="white", font=font)
    frame.save(target, quality=91)
    return frame


def main(out):
    torch.set_num_threads(4)
    manifest = EVAL / "evaluation_manifest.json"
    assert sha(manifest) == MANIFEST_SHA
    sample, = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
    source = EVAL / sample["path"]
    assert sha(source) == sample["sha256"]
    with Image.open(source) as handle:
        image = ImageOps.exif_transpose(handle).convert("RGB")
    prompts, ids = photo_clip_configuration()
    runner = LocalRunner(ROOT / "models/dino-clip/dino", ROOT / "models/dino-clip/clip", clip_prompt_sets=prompts)
    variants = {
        "baseline": {},
        "confidence_015": {"box_threshold": .15},
        "max_area_030": {"max_area_ratio": .30},
        "nms_055": {"nms_iou": .55},
        "area_030_nms_055": {"max_area_ratio": .30, "nms_iou": .55},
        "confidence_015_area_030": {"box_threshold": .15, "max_area_ratio": .30},
        "confidence_015_nms_055": {"box_threshold": .15, "nms_iou": .55},
        "confidence_015_area_030_nms_055": {"box_threshold": .15, "max_area_ratio": .30, "nms_iou": .55},
    }
    out.mkdir()
    all_results = {}
    truth = sample["objects"]
    with torch.inference_mode():
        start = perf_counter()
        inputs = runner.dino_processor(images=image, text=CONFIG["dino_prompt"], return_tensors="pt")
        outputs = runner.dino(**inputs)
        dino_ms = (perf_counter() - start) * 1000
        decoded = runner.dino_processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=-1, text_threshold=CONFIG["text_threshold"],
            target_sizes=[(image.height, image.width)],
        )[0]
        raw_boxes = decoded["boxes"]
        raw_scores = decoded["scores"]
        boxes = raw_boxes.clone()
        boxes[:, 0::2].clamp_(0, image.width)
        boxes[:, 1::2].clamp_(0, image.height)
        sizes = boxes[:, 2:] - boxes[:, :2]
        areas = sizes.prod(dim=1)
        rows = [dict(query=i, box=box, score=score, raw_box=raw_boxes[i].tolist(),
                     dino_phrase=decoded["text_labels"][i], area_ratio=float(areas[i]) / (image.width * image.height))
                for i, (box, score) in enumerate(zip(boxes.tolist(), raw_scores.tolist(), strict=True))]
        for name, overrides in variants.items():
            start = perf_counter()
            cfg = {**CONFIG, **overrides}
            confidence = (raw_scores > cfg["box_threshold"]).nonzero().flatten().tolist()
            valid = [i for i in confidence if bool((sizes[i] > 0).all()) and rows[i]["area_ratio"] <= cfg["max_area_ratio"]]
            after_nms = [valid[i] for i in runner.nms(boxes[valid], raw_scores[valid], cfg["nms_iou"]).tolist()]
            minimum = float(areas[after_nms].quantile(.5)) * cfg["min_relative_area"] if after_nms else 0
            final = [i for i in after_nms if float(areas[i]) >= minimum]
            if name == "baseline":
                ref_boxes, ref_scores = filter_detection_boxes(raw_boxes[confidence], raw_scores[confidence],
                                                               image.width, image.height, runner.nms)
                assert torch.equal(ref_boxes, boxes[final]) and torch.equal(ref_scores, raw_scores[final])
            classes = classify(runner, image, [rows[i]["box"] for i in final], ids)
            elapsed = (perf_counter() - start) * 1000
            predictions = [{**rows[i], **label} for i, label in zip(final, classes, strict=True)]
            stages = dict(raw=list(range(len(rows))), confidence=confidence, max_area=valid,
                          nms=after_nms, relative_area=final, clip=final)
            reasons = {}
            for i in stages["raw"]:
                if i not in confidence:
                    reason = "box confidence below or equal to threshold"
                elif i not in valid:
                    reason = "invalid clipped box" if not bool((sizes[i] > 0).all()) else "above max frame-area ratio"
                elif i not in after_nms:
                    suppressor = next(j for j in after_nms if iou(rows[i]["box"], rows[j]["box"]) > cfg["nms_iou"])
                    reason = f"NMS suppressed by query {suppressor}"
                elif i not in final:
                    reason = "below minimum relative area"
                else:
                    reason = "kept"
                reasons[i] = reason
            scored = metrics(predictions, truth, sample["ignore_objects"])
            all_results[name] = dict(
                settings={k: cfg[k] for k in ("box_threshold", "text_threshold", "max_area_ratio", "nms_iou", "min_relative_area")},
                counts={key: len(seq) for key, seq in stages.items()}, stages=stages, removal_reasons=reasons,
                predictions=predictions, metrics=scored, postprocess_clip_ms=elapsed,
                cpu_estimate_ms=dino_ms + elapsed,
            )
        # Classify all candidates in the relaxed confidence range for review,
        # including those removed before CLIP. These scores never affect selection.
        audited = (raw_scores > .15).nonzero().flatten().tolist()
        audited = [i for i in audited if bool((sizes[i] > 0).all())]
        for i, result in zip(audited, classify(runner, image, [rows[i]["box"] for i in audited], ids), strict=True):
            rows[i]["offline_clip"] = result
    for row in rows:
        row["iou_to_gt"] = [iou(row["box"], g["xyxy"]) for g in truth]
    (out / "results.json").write_text(json.dumps(dict(image=str(source), image_sha256=sample["sha256"],
        truth=truth, device="cpu", threads=4, dino_ms=dino_ms, raw_candidates=rows, variants=all_results),
        indent=2, allow_nan=False), encoding="utf-8")
    for key, indices in all_results["baseline"]["stages"].items():
        layer = all_results["baseline"]["predictions"] if key == "clip" else [rows[i] for i in indices]
        visualize(image, truth, layer, f"Baseline {key}: {len(layer)}", out / f"baseline_{key}.jpg", raw=key == "raw")
    panels = [visualize(image, truth, result["predictions"], f"{name}: {result['metrics']['class_correct']}/3",
                        out / f"{name}_final.jpg") for name, result in all_results.items()]
    comparison = Image.new("RGB", (1024, 384 * ceil(len(panels) / 2)), "#172535")
    for i, panel in enumerate(panels):
        comparison.paste(panel.resize((512, 384)), (i % 2 * 512, i // 2 * 384))
    comparison.save(out / "comparison.jpg", quality=93)
    for name, result in all_results.items():
        print(name, result["counts"], result["metrics"]["class_correct"], result["cpu_estimate_ms"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
