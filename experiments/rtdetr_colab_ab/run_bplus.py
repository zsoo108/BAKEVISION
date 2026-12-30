"""Isolated continuation from B weights using the original A/B training loop."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

import run_ab as ab


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def tray_metrics(rows):
    metrics = []
    for row in rows:
        pred = row["predictions"]
        supported = [item for item in row["truth_boxes"] if item["class"] in range(8)]
        unsupported = [item for item in row["truth_boxes"] if item["class"] not in range(8)]
        locations = ab.match(pred, supported, False)
        wrong_labels = ab.match([item for i, item in enumerate(pred) if i not in locations], unsupported, False)
        metrics.append(dict(
            image=row["image"],
            individual_location_matches=row["location_matches_all"],
            truth_count=row["truth"],
            merged_boxes=row["merged_boxes"],
            duplicate_pairs_iou_90=sum(ab.iou(a["box"], b["box"]) >= .9
                                       for i, a in enumerate(pred) for b in pred[i+1:]),
            supported_count_error={ab.NAMES[c]:sum(p["class"] == c for p in pred)
                                   -sum(t["class"] == c for t in supported) for c in range(8)},
            unsupported_as_supported=len(wrong_labels),
        ))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "evaluate"))
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = read(args.package/"bplus_config.json")
    args.weights = args.package/"b_checkpoint"
    args.arm = "B"
    out = args.results/"rtdetr_bplus"
    if out.resolve().is_relative_to(args.package.resolve()) or out.resolve().is_relative_to(args.data.resolve()):
        raise ValueError("Use a separate directory for B+ results.")
    for rel, sha in config["dataset_sha256"].items():
        if digest(args.data/rel) != sha:
            raise ValueError(f"Dataset mismatch: {rel}")
    for rel, sha in config["checkpoint_sha256"].items():
        if digest(args.weights/rel) != sha:
            raise ValueError(f"Checkpoint mismatch: {rel}")
    ab.RUNS = {"B": "rtdetr_bplus"}
    ab.SETTINGS.update(config["settings"], bplus_config_sha256=digest(args.package/"bplus_config.json"))
    ab.MODEL_HASH = config["checkpoint_sha256"]["model.safetensors"]
    original_loader = ab.model_and_processor
    # B already has the correct eight-class head. Use the same loader without
    # the public COCO checkpoint initializer, which replaces that head.
    ab.model_and_processor = lambda path, initializing: original_loader(path, False)

    if args.action == "check":
        torch.set_num_threads(min(4, torch.get_num_threads()))
        train = ab.Bread(args.data, "train", "B")
        assert len(train) == config["train_images"]
        assert len(ab.Bread(args.data, "valid", "B")) == 257
        assert len(ab.Bread(args.data, "test", "B")) == 251
        assert len(ab.Bread(args.data, "dev_trays", "B")) == 2
        model, processor = original_loader(args.weights, False)
        image, annotation, _ = train[-1]
        encoded = ab.targets(processor, [image], [annotation])
        with torch.inference_mode():
            logits = model.eval()(**{k:v for k,v in encoded.items() if k != "labels"}).logits
        assert logits.shape[-1] == 8 and torch.isfinite(logits).all()
        print("B checkpoint, split counts, labels and one CPU forward verified.")
    elif args.action == "train":
        ab.train(args)
    else:
        best = read(out/"best.json")
        log = read(out/"epoch_log.json")
        assert [row["epoch"] for row in log] == list(range(1, config["settings"]["epochs"]+1))
        best_row = max(log, key=lambda row: row["valid"]["map_50_95"])
        assert best == dict(epoch=best_row["epoch"], directory=f"best_epoch_{best_row['epoch']:02d}",
                            map_50_95=best_row["valid"]["map_50_95"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, processor = original_loader(out/best["directory"], False)
        model.to(device)
        comparison = {}
        for split in ("valid", "dev_trays"):
            folder = out/f"{split}_{device.type}"
            folder.mkdir(exist_ok=False)
            result = ab.evaluate(model, processor, ab.Bread(args.data, split, "B"), device,
                                 output=folder, ap=split=="valid")
            result.update(checkpoint=best, device=device.type)
            ab.write_json(folder/"evaluation.json", result)
            compare = read(args.package/"baseline"/f"{split}.json")
            comparison[split] = (dict(B=compare["summary"], B_plus=result["summary"]) if split=="valid"
                                 else dict(B=tray_metrics(compare["images"]), B_plus=tray_metrics(result["images"])))
        ab.write_json(out/"comparison_with_b.json", comparison)


if __name__ == "__main__":
    main()
