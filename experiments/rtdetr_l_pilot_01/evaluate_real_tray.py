"""Compare the pilot checkpoint with the established real-tray baselines."""

import csv
import json
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/yolo26_real_comparison"))
from compare_real import EVAL, MANIFEST_SHA, NAMES, area, iou, metrics, sha


def infer(model, image):
    def predict():
        return model.predict(image, device="cpu", imgsz=640, conf=0.25, iou=0.7, verbose=False)[0].boxes

    predict()
    times = []
    for _ in range(3):
        start = perf_counter()
        boxes = predict()
        times.append((perf_counter() - start) * 1000)
    rows = []
    for coords, cls, score in zip(boxes.xyxy.tolist(), boxes.cls.int().tolist(), boxes.conf.tolist(), strict=True):
        box = [min(max(0, v), image.width if i % 2 == 0 else image.height) for i, v in enumerate(coords)]
        if area(box) > 0:
            rows.append(dict(box=box, class_id=cls, score=score))
    return rows, times


def render(image, truth, results, names, output):
    w, h = 600, round(600 * image.height / image.width)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    header = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 24)
    canvas = Image.new("RGB", (2 * (w + 16), 2 * (h + 88) + 30), "#f2f5f8")
    chart = ImageDraw.Draw(canvas)
    panels = {"Ground truth": {"raw_predictions": [
        {"box": g["xyxy"], "label": f"GT {i}: Croissant"} for i, g in enumerate(truth["objects"], 1)
    ] + [{"box": g["xyxy"], "label": "Unverified pastry (ignore)"}
         for g in truth["ignore_objects"]]}, **results}
    for index, (title, result) in enumerate(panels.items()):
        panel = image.resize((w, h), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(panel)
        groups = {}
        for i, pred in enumerate(result["raw_predictions"]):
            xy = tuple(round(v * (w / image.width if j % 2 == 0 else h / image.height)) for j, v in enumerate(pred["box"]))
            color = "#ffc475" if i in result.get("merged_indices", []) else "#86e0ff"
            if title == "Ground truth":
                color = "#93e6ab" if i < len(truth["objects"]) else "#dddddd"
            if i in result.get("ignored_overlap_indices", []):
                color = "#dddddd"
            label = pred.get("label")
            if label is None:
                label = f'{names[pred["class_id"]]} {pred["score"]:.2f}'
            _, labels = groups.setdefault(xy, (color, []))
            labels.append(label)
        occupied = []
        for xy, (color, _) in groups.items():
            draw.rectangle(xy, outline=color, width=3)
        for i, (xy, (color, labels)) in enumerate(groups.items()):
            if color == "#ffc475":
                labels.insert(0, "Merged region" if len(labels) == 1 else f"Merged region ({len(labels)} predictions)")
            tw = max(round(draw.textlength(label, font=font)) for label in labels) + 10
            label_height = 22 * len(labels)
            y0 = xy[1] if i % 2 == 0 else xy[3] - label_height
            anchors = [(xy[0], y0), (xy[0] + tw + 7, y0), (xy[0], y0 + label_height + 7)]
            anchors.extend((x, y) for y in range(0, h - label_height, 12) for x in range(0, w - tw, 20))
            for anchor_x, anchor_y in anchors:
                x = max(0, min(anchor_x, w - tw))
                y = max(0, min(anchor_y, h - label_height - 1))
                label_box = x, y, x + tw, y + label_height
                if all(label_box[2] + 3 < a or d + 3 < label_box[1] or
                       c + 3 < label_box[0] or label_box[3] + 3 < b
                       for a, b, c, d in occupied):
                    break
            occupied.append(label_box)
            if (anchor_x, anchor_y) != anchors[0]:
                draw.line((xy[0], max(xy[1], min(y0, xy[3])), x, y), fill=color, width=2)
            draw.rectangle((x, y, x + tw, y + label_height), fill=color)
            for j, label in enumerate(labels):
                draw.text((x + 5, y + 1 + j * 22), label, fill="#142033", font=font)
        panel.save(output / f"{title.lower().replace(' ', '_').replace('+', 'plus')}.jpg", quality=94)
        x, y = (index % 2) * (w + 16) + 8, (index // 2) * (h + 88) + 5
        chart.text((x, y), title, fill="#142033", font=header)
        canvas.paste(panel, (x, y + 31))
        if title != "Ground truth":
            count = result["product_count"]["croissant"]["raw"]
            chart.text((x, y + h + 37), f'Boxes {result["predictions"]} | Matched {result["location_matches"]}/3 | '
                       f'Correct class {result["class_correct"]}/3 | Croissant count {count}/3',
                       fill="#142033", font=font)
    chart.text((8, canvas.height - 28), "Photo: Andrew Malone, CC BY 2.0 | Orange: merged prediction | Grey: ignore region",
               fill="#344b60", font=font)
    canvas.save(output / "model_comparison.jpg", quality=94)


def main():
    import torch
    from ultralytics import RTDETR, YOLO, __version__, settings

    torch.set_num_threads(4)
    settings.update({"sync": False})
    manifest_path = EVAL / "evaluation_manifest.json"
    assert sha(manifest_path) == MANIFEST_SHA
    truth, = json.loads(manifest_path.read_text(encoding="utf-8"))["samples"]
    image_path = EVAL / truth["path"]
    assert sha(image_path) == truth["sha256"]
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    source = ROOT / "experiments/yolo26_tray_eval_20261124/dino_clip.json"
    prior = json.loads(source.read_text(encoding="utf-8"))
    assert prior["evaluation_manifest_sha256"] == MANIFEST_SHA
    for weight, expected in prior["checkpoint_sha256"].items():
        assert sha(ROOT / weight) == expected
    dino, = prior["samples"]
    assert dino["image_id"] == truth["image_id"]
    names = {i: name for name, i in prior["class_map"].items()}
    results = {}
    detector_specs = (("YOLO11n", YOLO, ROOT / "models/best.pt"), ("RT-DETR-L", RTDETR, HERE / "best.pt"))
    for name, architecture, weights in detector_specs:
        model = architecture(str(weights))
        if model.names != dict(enumerate(NAMES)):
            raise ValueError(f"{name}: unexpected class mapping")
        args = model.ckpt.get("train_args", {})
        model_type = type(model.model).__name__
        if name == "RT-DETR-L" and (model_type != "RTDETRDetectionModel" or not str(args.get("model")).endswith("rtdetr-l.pt")):
            raise ValueError("Checkpoint does not identify as Ultralytics RT-DETR-L")
        predictions, times = infer(model, image)
        results[name] = {
            **metrics(predictions, truth["objects"], truth["ignore_objects"]),
            "raw_predictions": predictions, "elapsed_ms_median": median(times),
            "elapsed_ms_trials": times, "source": "new CPU evaluation",
            "checkpoint": str(weights), "sha256": sha(weights), "architecture": model_type,
            "training_epochs": args.get("epochs"), "weights_argument": args.get("model"),
        }
        del model
    results = {"YOLO11n": results["YOLO11n"], "DINO+CLIP": {
        **dino, "source": str(source), "native_filter": prior["native_filter"],
    }, "RT-DETR-L": results["RT-DETR-L"]}
    for row in results.values():
        row["iou_matrix"] = [
            [iou(p["box"], g["xyxy"]) for g in truth["objects"]] for p in row["raw_predictions"]
        ]
    output = HERE / "real_tray_comparison_20261126"
    output.mkdir()
    payload = {
        "image": str(image_path), "image_sha256": truth["sha256"], "manifest_sha256": MANIFEST_SHA,
        "truth": truth["objects"], "ignore_objects": truth["ignore_objects"], "device": "cpu",
        "class_map": names,
        "threads": 4, "imgsz": 640, "confidence": 0.25, "match_iou": 0.5,
        "versions": {"torch": torch.__version__, "ultralytics": __version__}, "models": results,
    }
    (output / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (output / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "boxes", "location_matches", "correct_class", "predicted_croissants",
                         "croissant_count_error", "merged_boxes", "cpu_median_ms", "source"])
        for name, row in results.items():
            count = row["product_count"]["croissant"]
            writer.writerow([name, row["predictions"], row["location_matches"], row["class_correct"],
                             count["raw"], count["raw_error"], row["merged_boxes"],
                             f'{row["elapsed_ms_median"]:.2f}', row["source"]])
    render(image, truth, results, names, output)


if __name__ == "__main__":
    os.environ.update({"CUDA_VISIBLE_DEVICES": "-1", "YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true"})
    with TemporaryDirectory(prefix="bakevision-rtdetr-eval-") as config:
        os.environ["YOLO_CONFIG_DIR"] = config
        main()
