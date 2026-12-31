"""Separate diagnostic: previously used YOLO train images with cached DINO results."""
from pathlib import Path

from evaluate import EXP, assess, read, sha, sources


def replay_croissants():
    directory = EXP / "yolo26_real_tray_data_20261124/reviewed_dataset_v2"
    coco = read(directory / "annotations.coco.json")
    cache = read(EXP / "dino_clip_review_transfer_20261126/results/results.json")
    settings = read(EXP / "dino_luna_20261230/sample.json")["dino"]["완화"]["settings"]
    if any(settings[k] != v for k,v in cache["settings"]["relaxed"].items()):
        raise ValueError("Inconsistent settings")
    seen = {s["sha256"] for s in sources().values()}
    outcomes = []
    for image in coco["images"]:
        path = directory / image["file_name"]
        digest = sha(path)
        saved, = [item for item in cache["samples"] if item["sha256"] == digest]
        if digest in seen or digest != image["sha256"]:
            raise ValueError("Photo mismatch or duplicate")
        seen.add(digest)
        boxes = []
        for gt in coco["annotations"]:
            if gt["image_id"] == image["id"] and gt["category_id"] == 1:
                x,y,w,h = gt["bbox"]
                boxes.append([x, y, x+w, y+h])
        if boxes != saved["truth_croissants"]:
            raise ValueError("Labels changed")
        truth = [dict(box=b, class_id=1) for b in boxes]
        ref = dict(truth=truth, scope="target", ignored=[])
        outcomes.append(assess(Path(path).stem, saved["predictions"]["relaxed"], ref))
    return outcomes


if __name__ == "__main__":
    for row in replay_croissants():
        print(row["id"], row["truth"], len(row["removed"]), row["lost_positions"], row["lost_correct"],
              [{k:row[s][k] for k in ("correct","fp","quantity_error")} for s in ("before","after")])
