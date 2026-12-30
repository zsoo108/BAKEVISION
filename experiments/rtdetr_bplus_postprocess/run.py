import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rtdetr_colab_ab"))
from run_ab import Bread, NAMES, area, intersection, iou, match, model_and_processor, truth_for


def coverage(outer, inner):
    return intersection(outer, inner) / max(area(inner), 1e-9)


def suppress(rows, same_class):
    kept = []
    for p in rows:
        if not any((not same_class or p["class"] == q["class"])
                   and iou(p["box"], q["box"]) >= .9 for q in kept):
            kept.append(p)
    return kept


def remove_parents(rows):
    removed = set()
    for p in rows:
        children = [q for q in rows if area(q["box"]) <= .5 * area(p["box"])
                    and coverage(p["box"], q["box"]) >= .85]
        if any(iou(a["box"], b["box"]) <= .2 for a, b in combinations(children, 2)):
            removed.add(p["rank"])
    return [p for p in rows if p["rank"] not in removed]


def assess(rows, truth):
    covered = [[j + 1 for j, g in enumerate(truth) if coverage(p["box"], g["box"]) >= .5]
               for p in rows]
    single = [p for i, p in enumerate(rows) if len(covered[i]) < 2]
    hits = match(single, truth, False)
    classified = sum(single[i]["class"] == truth[j]["class"] for i, j in hits.items())
    actual = Counter(g["class"] for g in truth)
    predicted = Counter(p["class"] for p in rows)
    unknown = {single[i]["rank"] for i, j in hits.items() if truth[j]["class"] >= 8}
    unknown.update(p["rank"] for p, targets in zip(rows, covered)
                   if targets and all(truth[j - 1]["class"] >= 8 for j in targets))
    return dict(
        boxes=len(rows), locations=len(hits), correct=classified,
        positional_truth=sorted(j + 1 for j in hits.values()),
        merged={p["rank"]: t for p, t in zip(rows, covered) if len(t) >= 2},
        duplicates=[[a["rank"], b["rank"]] for a, b in combinations(rows, 2)
                    if iou(a["box"], b["box"]) >= .9],
        unsupported=sorted(unknown),
        count_error={cls: predicted[cls] - actual[cls] for cls in range(8)
                     if predicted[cls] != actual[cls]},
        matches=[dict(truth=j + 1, rank=single[i]["rank"], actual=truth[j]["class"],
                      predicted=single[i]["class"], iou=iou(single[i]["box"], truth[j]["box"]))
                 for i, j in hits.items()],
        ranks=[p["rank"] for p in rows],
    )


@torch.inference_mode()
def infer(model, processor, image, size):
    inputs = processor(images=image, size=dict(height=size, width=size), return_tensors="pt")
    assert tuple(inputs.pixel_values.shape[-2:]) == (size, size)
    result = model(**inputs)
    logits, boxes = result.logits[0], result.pred_boxes[0]
    official = processor.post_process_object_detection(
        result, threshold=0., target_sizes=[(image.height, image.width)])[0]
    scores, indices = logits.sigmoid().flatten().topk(len(official["scores"]))
    assert torch.allclose(scores, official["scores"])
    assert torch.equal(indices % logits.shape[1], official["labels"])
    rows = []
    for rank, (box, score, index) in enumerate(zip(official["boxes"].tolist(),
                                                   scores.tolist(), indices.tolist()), 1):
        clipped = [min(max(0, v), image.size[k % 2]) for k, v in enumerate(box)]
        if area(clipped):
            rows.append(dict(rank=rank, query=index // logits.shape[1], score=score,
                             unclipped=box, box=clipped, **{"class": index % logits.shape[1]}))
    return dict(logits=logits.tolist(), normalized_cxcywh=boxes.tolist(),
                official_top_k=len(scores), valid_rows=rows)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    data = Bread(HERE.parent / "rtdetr_colab_ab/preflight/dataset", "dev_trays", "A")
    weights = HERE.parent / "rtdetr_live_trays/checkpoints/best_epoch_04"
    torch.set_num_threads(4)
    model, processor = model_and_processor(weights, False)
    model.eval()
    archive = HERE.parent / "rtdetr_colab_ab/received/BAKEVISION_BPLUS_EVALUATION.zip"
    with ZipFile(archive) as source:
        entries = [n for n in source.namelist() if n.endswith("dev_trays_cuda/evaluation.json")]
        if not entries:
            entries = [n for n in source.namelist() if "dev_trays_cpu/evaluation.json" in n]
        saved = json.loads(source.read(entries[0])) if entries else None
    results = []
    for image, annotation, record in data:
        truth = truth_for(annotation)
        raw = infer(model, processor, image, 640)
        alt = infer(model, processor, image, 800)
        rows = raw["valid_rows"]
        baseline = [p for p in rows if p["score"] >= .25]
        low = [p for p in rows if p["score"] >= .15]
        variants = {
            "baseline": baseline,
            "class_nms": suppress(baseline, True),
            "agnostic_nms": suppress(baseline, False),
            "containment": remove_parents(suppress(baseline, False)),
            "low_nms_containment": remove_parents(suppress(low, False)),
            "800_diagnostic": [p for p in alt["valid_rows"] if p["score"] >= .25],
        }
        variants.update({f"score_{t}": [p for p in rows if p["score"] >= t]
                         for t in (.05, .10, .15, .20, .30, .40)})
        details = {}
        for j, g in enumerate(truth, 1):
            candidates = [p for p in rows if iou(p["box"], g["box"]) >= .5
                          and sum(coverage(p["box"], item["box"]) >= .5 for item in truth) < 2]
            details[j] = [dict(rank=p["rank"], score=p["score"], label=p["class"],
                               iou=iou(p["box"], g["box"]),
                               parents=[q["rank"] for q in baseline
                                        if q["rank"] != p["rank"]
                                        and area(q["box"]) > area(p["box"])
                                        and coverage(q["box"], p["box"]) >= .85])
                          for p in candidates]
        result = dict(image=record["file_name"], truth=truth, raw640=raw, raw800=alt,
                      per_truth_candidates=details,
                      variants={name: assess(values, truth) for name, values in variants.items()})
        if saved:
            original = next(r for r in saved["images"] if Path(r["image"]).name == Path(record["file_name"]).name)
            result["saved_baseline"] = assess([dict(p, rank=k + 1) for k, p in
                                              enumerate(original["predictions"])], truth)
        results.append(result)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(dict(class_names=list(NAMES), results=results), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
