"""Run a box-prompted SAM experiment on the frozen BAKEVISION development image."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from backend.services.dino_clip import (
    CLASS_ALIASES, LocalRunner, clip_relative_scores, photo_clip_configuration,
)
sys.path.insert(0, str(ROOT / "experiments/yolo26_real_comparison"))
from compare_real import EVAL, MANIFEST_SHA, metrics, sha

CONFIG = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)


def elapsed(start):
    return (perf_counter() - start) * 1000


def as_prediction(box, score, first, second, ids):
    label = CLASS_ALIASES.get(first[0], first[0])
    return dict(box=box, score=score, class_id=ids[label], label=label,
                clip_score=first[1], clip_second=second[0], clip_margin=first[1]-second[1])


def sam_segment(image, candidates, checkpoint, torch):
    from transformers import SamModel, SamProcessor

    start = perf_counter()
    model = SamModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True).eval()
    processor = SamProcessor.from_pretrained(checkpoint, local_files_only=True)
    load_ms = elapsed(start)
    start = perf_counter()
    with torch.inference_mode():
        inputs = processor(images=image, input_boxes=[[item["box"] for item in candidates]],
                           return_tensors="pt")
        result = model(pixel_values=inputs["pixel_values"], input_boxes=inputs["input_boxes"],
                       multimask_output=True)
        masks = processor.image_processor.post_process_masks(
            result.pred_masks.cpu(), inputs["original_sizes"], inputs["reshaped_input_sizes"],
        )[0].numpy().astype(bool)
    quality = result.iou_scores[0].cpu().tolist()
    assert len(masks) == len(quality) == len(candidates)
    selected = []
    for index, (prompt, variants, scores) in enumerate(zip(candidates, masks, quality, strict=True), 1):
        x1,y1,x2,y2 = np.rint(prompt["box"]).astype(int)
        for variant in sorted(range(len(scores)), key=lambda j: scores[j], reverse=True):
            mask = variants[variant]
            area = int(mask.sum())
            if area < CONFIG["min_mask_area_px"]:
                continue
            inside = int(mask[y1:y2,x1:x2].sum())
            if inside / area < CONFIG["min_fraction_inside_prompt"]:
                continue
            y,x = np.nonzero(mask)
            box = [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]
            selected.append(dict(prompt_id=index, mask=mask, box=box, area=area,
                                 sam_score=scores[variant], variant=variant))
            break
    return selected, int(masks.shape[0] * masks.shape[1]), elapsed(start), load_ms


def classify(runner, image, selected, candidates, ids):
    crops = []
    for item in selected:
        mask = Image.fromarray(item["mask"])
        isolated = Image.composite(image, Image.new("RGB", image.size, (127,127,127)), mask)
        crops.append(isolated.crop(tuple(item["box"])))
    if not crops:
        return
    with runner.torch.inference_mode():
        pixels = runner.clip_processor(images=crops, return_tensors="pt")
        features = runner.clip.get_image_features(**pixels)
        relative = clip_relative_scores(features, runner.class_vectors, runner.clip.logit_scale)
        values, ranks = relative.topk(2, dim=1)
        for item, probabilities, labels in zip(selected, values.tolist(), ranks.tolist(), strict=True):
            first,second = [(runner.classes[name],score) for name,score in zip(labels,probabilities,strict=True)]
            item.update(as_prediction(item["box"],candidates[item["prompt_id"]-1]["score"],first,second,ids))


def suppress(selected):
    keep = []
    for item in sorted(selected, key=lambda r: (r["sam_score"],r["score"]), reverse=True):
        duplicate = False
        for other in keep:
            intersection = int(np.count_nonzero(item["mask"] & other["mask"]))
            if intersection / (item["area"] + other["area"] - intersection) >= CONFIG["mask_nms_iou"]:
                item["duplicate_of_prompt"] = other["prompt_id"]
                duplicate = True
                break
        if not duplicate:
            keep.append(item)
    return keep


def draw_panel(image, entries, title):
    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    for i,item in enumerate(entries,1):
        box = item.get("box", item.get("xyxy"))
        x,y = box[:2]
        draw.rectangle(box,outline="#45ffd0",width=4)
        label = item.get("label", f"{i}")
        if "score" in item:
            label = f"{i} {label} {item['score']:.3f}"
        draw.text((min(x,image.width-220),max(y-15,2)),label,fill="white",stroke_fill="black",stroke_width=2)
    panel = Image.new("RGB",(520,420),"#eef2f8")
    ImageDraw.Draw(panel).text((8,8),title,fill="black")
    frame.thumbnail((520,390))
    panel.paste(frame,(0,30))
    return panel


def summarize(predictions, truth):
    result = metrics(predictions, truth["objects"], truth["ignore_objects"])
    scoped = result["predictions"] - len(result["ignored_overlap_indices"])
    result.update(location_misses=result["ground_truth"]-result["location_matches"],
                  location_false_positives=scoped-result["location_matches"],
                  class_misses=result["ground_truth"]-result["class_correct"],
                  class_false_positives=scoped-result["class_correct"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam", type=Path, default=HERE / "checkpoints/slimsam-50-uniform")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import transformers

    torch.set_num_threads(CONFIG["cpu_threads"])
    assert sha(EVAL/"evaluation_manifest.json")==MANIFEST_SHA
    truth, = read(EVAL/"evaluation_manifest.json")["samples"]
    image_path = EVAL/truth["path"]
    assert sha(image_path)==truth["sha256"]
    with Image.open(image_path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    assert list(image.size)==truth["size"]
    args.output.mkdir(parents=True,exist_ok=False)
    prompt_sets, ids = photo_clip_configuration()
    start = perf_counter()
    runner = LocalRunner(ROOT/"models/dino-clip/dino", ROOT/"models/dino-clip/clip",
                         clip_prompt_sets=prompt_sets)
    model_load_ms = elapsed(start)
    start = perf_counter()
    rows = runner(image)
    dino_clip_ms = elapsed(start)
    candidates = [as_prediction(*row, ids) for row in rows]
    report = dict(sample=truth["image_id"], scope="reused development image",
                  device="cpu", cpu_threads=CONFIG["cpu_threads"], torch=torch.__version__,
                  transformers=transformers.__version__, dino_clip_load_ms=model_load_ms,
                  dino_clip_single_ms=dino_clip_ms, stage_counts=runner.stage_counts, dino_candidate_count=len(candidates),
                  dino_candidates=candidates, dino_clip=summarize(candidates,truth))
    paths = [ROOT/"experiments/yolo26_tray_eval_20261124"/name for name in ("yolo26_serial.json","dino_clip.json")]
    stored = [read(path) for path in paths]
    assert all(r["evaluation_manifest_sha256"]==MANIFEST_SHA and r["samples"][0]["image_id"]==truth["image_id"] for r in stored)
    report["historical_baselines"] = {path.stem:r["samples"][0] for path,r in zip(paths,stored,strict=True)}
    report["sam_checkpoint"] = str(args.sam.resolve())
    required = ("config.json","preprocessor_config.json","model.safetensors")
    missing = [name for name in required if not (args.sam/name).is_file()]
    panels = [draw_panel(image,[dict(box=g["xyxy"],label=f"GT {i}") for i,g in enumerate(truth["objects"],1)],"Ground truth"),
              draw_panel(image,stored[0]["samples"][0]["raw_predictions"],"YOLO26n | stored"),
              draw_panel(image,candidates,"DINO + CLIP | run in this experiment")]
    if missing:
        report.update(status="blocked_missing_sam_checkpoint", sam_missing_files=missing,
                      sam=None, final=None)
    else:
        selected, raw_masks, sam_ms, load_ms = sam_segment(image,candidates,args.sam,torch)
        masked_start = perf_counter()
        classify(runner,image,selected,candidates,ids)
        keep = suppress(selected)
        post_ms = elapsed(masked_start)
        out = [dict((k,v) for k,v in r.items() if k!="mask") for r in keep]
        for r in selected:
            mask = Image.fromarray(r["mask"])
            mask.save(args.output/f"prompt_{r['prompt_id']:02d}_mask.png")
            overlay = Image.blend(image,Image.new("RGB",image.size,"#37e0cc"),.45)
            overlay = Image.composite(overlay,image,mask)
            draw_panel(overlay,[r],f"Prompt {r['prompt_id']} | SAM mask").save(
                args.output/f"prompt_{r['prompt_id']:02d}_overlay.jpg",quality=94)
        report.update(status="completed", selected_checkpoint_sha256=sha(args.sam/"model.safetensors"),
                      sam=dict(raw_mask_count=raw_masks, selected_mask_count=len(selected),
                               load_ms=load_ms, single_ms=sam_ms, masked_clip_and_nms_ms=post_ms,
                               pipeline_ms_including_original_clip=dino_clip_ms+sam_ms+post_ms,
                               candidates=[{k:v for k,v in r.items() if k!="mask"} for r in selected]),
                      final=dict(predictions=out,**{"metrics":summarize(out,truth)}))
        panels.append(draw_panel(image,out,"DINO + SAM + CLIP"))
    sheet = Image.new("RGB",(520*len(panels),420))
    for i,panel in enumerate(panels):
        sheet.paste(panel,(i*520,0))
    sheet.save(args.output/"comparison.jpg",quality=94)
    write(args.output/"results.json",report)
    print(json.dumps({k:report[k] for k in ("status","dino_candidate_count","dino_clip_single_ms","sam","final")},ensure_ascii=False))
    return 2 if missing else 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    raise SystemExit(main())

