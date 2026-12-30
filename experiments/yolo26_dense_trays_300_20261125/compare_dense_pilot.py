"""Compare the new YOLO26n pilot with two saved runs on the fixed development scene."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / "experiments/yolo26_real_finetune_pilot"
sys.path.insert(0, str(PREVIOUS))
from compare_pilot import BASELINE, EVALUATOR, FIXED, compare, digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(payloads):
    baseline, real5, dense = payloads
    compare(baseline, real5)
    compare(baseline, dense)
    rows = []
    for title, payload in zip(("baseline", "real5", "dense298"), payloads, strict=True):
        for sample in payload["samples"]:
            scoped = sample["predictions"] - len(sample["ignored_overlap_indices"])
            rows.append({
                "model": title,
                "image_id": sample["image_id"],
                "truth": sample["ground_truth"],
                "location_matches": sample["location_matches"],
                "location_and_class_matches": sample["class_correct"],
                "merged_boxes": sample["merged_boxes"],
                "duplicate_pairs": sample["duplicate_pairs"],
                "location_misses": sample["ground_truth"] - sample["location_matches"],
                "location_false_positives": scoped - sample["location_matches"],
                "location_and_class_misses": sample["ground_truth"] - sample["class_correct"],
                "location_and_class_false_positives": scoped - sample["class_correct"],
                "ignored_predictions": len(sample["ignored_overlap_indices"]),
                "croissant_count_error": sample["product_count"]["croissant"]["scoped_error"],
                "cpu_ms_median": sample["elapsed_ms_median"],
            })
    return {
        "scope": "Reused development scene; no claim about unseen real trays",
        "settings": {key: baseline[key] for key in FIXED},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    if not candidate.is_file() or candidate.suffix != ".pt":
        parser.error(f"Supply the completed dense pilot .pt checkpoint: {candidate}")
    cached = PREVIOUS / "final_eval_20261124"
    baseline, real5 = (read(cached / name) for name in ("baseline.json", "pilot.json"))
    known_hashes = set()
    for weights, payload in ((BASELINE, baseline), (ROOT / "models/yolo26n_real5_best.pt", real5)):
        checksum = digest(weights)
        if list(payload["checkpoint_sha256"].values()) != [checksum]:
            parser.error(f"Cached evaluation does not match {weights.name}")
        known_hashes.add(checksum)
    if digest(candidate) in known_hashes:
        parser.error("Candidate is identical to an existing reference checkpoint")
    compare(baseline, real5)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = output / "dense298.json"
    subprocess.run(
        [sys.executable, "-B", str(EVALUATOR), "--engine", "yolo26", "--weights",
         str(candidate), "--output", str(result)],
        cwd=ROOT, env={**os.environ, "YOLO_OFFLINE": "true"}, check=True,
    )
    summary = summarize((baseline, real5, read(result)))
    (output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output / "comparison.json")


if __name__ == "__main__":
    main()
