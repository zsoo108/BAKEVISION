"""Run both YOLO26n weights with the existing frozen real-tray evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = ROOT / "models/yolo26n_best.pt"
EVALUATOR = ROOT / "experiments/yolo26_real_comparison/compare_real.py"
FIXED = ("evaluation_manifest_sha256", "device", "threads", "confidence", "input_target",
         "matching_iou", "duplicate_iou", "merge_truth_coverage", "repeats", "versions")
METRICS = ("ground_truth", "location_matches", "class_correct", "merged_boxes",
           "duplicate_pairs", "ignored_overlap_indices", "elapsed_ms_median")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def compare(before, after):
    for key in FIXED:
        if before[key] != after[key]:
            raise ValueError(f"Evaluator setting differs: {key}")
    if [s["image_id"] for s in before["samples"]] != [s["image_id"] for s in after["samples"]]:
        raise ValueError("Evaluation images differ")
    rows = []
    for old, new in zip(before["samples"], after["samples"], strict=True):
        row = {"image_id": old["image_id"]}
        for title, sample in (("baseline", old), ("pilot", new)):
            counts = sample.get("product_count", {}).get("croissant", {})
            row[title] = {**{key:sample[key] for key in METRICS},
                          "croissant_scoped_count":counts.get("scoped"),
                          "croissant_scoped_count_error":counts.get("scoped_error")}
        rows.append(row)
    return rows

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    config = json.loads((HERE / "pilot_config.json").read_text(encoding="utf-8"))
    new = args.candidate.resolve(strict=True)
    if new.suffix != ".pt" or digest(new) == digest(BASELINE) or digest(BASELINE) != config["model_sha256"]:
        cli.error("Supply the new pilot weights and preserve the baseline checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    payloads = []
    for title, weights in (("baseline", BASELINE), ("pilot", new)):
        dest = args.output / f"{title}.json"
        subprocess.run([sys.executable, "-B", str(EVALUATOR), "--engine", "yolo26",
                        "--weights", str(weights), "--output", str(dest)], check=True, cwd=ROOT)
        payloads.append(json.loads(dest.read_text(encoding="utf-8")))
    result = {"settings": {k:payloads[0][k] for k in FIXED}, "rows": compare(*payloads),
              "scope": "Frozen independent real image for final case comparison only"}
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()

