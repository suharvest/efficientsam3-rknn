#!/usr/bin/env python3
"""COCO-based benchmark for "box one exemplar -> all instances of that category".

For each selected image the largest GT instance of a category is the exemplar box;
every other GT instance of that category must be found (box IoU >= 0.5).

usage: bench_exemplar.py <backbone> <model_name> <ckpt> [--max-images N] [--resolution R]
         [--categories a,b,c] [--save features.npz]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2 as v2f

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))
torch.set_num_threads(16)

from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

from es3_wrappers import build_model  # noqa: E402

COCO = os.path.join(ROOT, "data", "coco")
ANIMALS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]
ap = argparse.ArgumentParser()
ap.add_argument("backbone"); ap.add_argument("model_name"); ap.add_argument("ckpt")
ap.add_argument("--max-images", type=int, default=100)
ap.add_argument("--resolution", type=int, default=1008)
ap.add_argument("--min-instances", type=int, default=3)
ap.add_argument("--categories", default=",".join(ANIMALS))
ap.add_argument("--save", default="", help="save encoder inputs + FPN features of the first N images to this npz")
ap.add_argument("--save-n", type=int, default=4)
ap.add_argument("--out", default="")
args = ap.parse_args()

ann = json.load(open(os.path.join(COCO, "annotations", "instances_val2017.json")))
cat_id = {c["id"]: c["name"] for c in ann["categories"]}
want = set(args.categories.split(","))
by_img = {}
for a in ann["annotations"]:
    if a.get("iscrowd") or cat_id[a["category_id"]] not in want or a["area"] < 400:
        continue
    by_img.setdefault(a["image_id"], {}).setdefault(cat_id[a["category_id"]], []).append(a)
picked = []
for img in ann["images"]:
    cats = by_img.get(img["id"], {})
    for c, lst in cats.items():
        if len(lst) >= args.min_instances:
            picked.append((img, c, sorted(lst, key=lambda a: -a["area"])))
            break
    if len(picked) >= args.max_images:
        break
print(f"{len(picked)} (image, category) cases, categories={args.categories}, resolution={args.resolution}")

model = build_model(os.path.join(ROOT, "weights", args.ckpt), backbone_type=args.backbone, model_name=args.model_name,
                    enable_inst_interactivity=False, exported_prefixes=("backbone.vision_backbone.",))
proc = Sam3Processor(model, resolution=args.resolution, confidence_threshold=0.3)


def iou_box(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)


def mask_iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


rows, saved, t_enc = [], 0, 0.0
for img, cat, insts in picked:
    im = Image.open(os.path.join(COCO, "val2017", img["file_name"])).convert("RGB")
    W, H = im.size
    ex = insts[0]; bx, by, bw, bh = ex["bbox"]
    with torch.inference_mode():
        t0 = time.time(); state = proc.set_image(im); t_enc += time.time() - t0
        if args.save and saved < args.save_n:
            bo = state["backbone_out"]
            np.savez(args.save.replace(".npz", f"_{saved}.npz"), image=proc.transform(v2f.to_image(im))[None].numpy(),
                     fpn0=bo["backbone_fpn"][0].numpy(), fpn1=bo["backbone_fpn"][1].numpy(), fpn2=bo["backbone_fpn"][2].numpy())
            saved += 1
        state = proc.add_geometric_prompt([(bx + bw / 2) / W, (by + bh / 2) / H, bw / W, bh / H], True, state)
    pred = state["boxes"].numpy(); pm = state["masks"].numpy()[:, 0]; ps = state["scores"].numpy()
    order = np.argsort(-ps)
    gt = [i for i in insts[1:]]
    gtm = []
    from pycocotools import mask as mask_utils
    for g in gt:
        m = mask_utils.decode(mask_utils.frPyObjects(g["segmentation"], H, W))
        m = (m[:, :, 0] if m.ndim == 3 else m) > 0
        gtm.append(m)
    used, hit, mious = set(), 0, []
    for k, g in enumerate(gt):
        x, y, w, h = g["bbox"]; gb = [x, y, x + w, y + h]
        best, bj = 0, -1
        for j in order:
            if j in used:
                continue
            v = iou_box(gb, pred[j])
            if v >= 0.5 and v > best:
                best, bj = v, j
        if bj >= 0:
            used.add(bj); hit += 1; mious.append(mask_iou(gtm[k], pm[bj]))
    # false positives: predictions not matched to any GT of the category
    allg = [([i["bbox"][0], i["bbox"][1], i["bbox"][0] + i["bbox"][2], i["bbox"][1] + i["bbox"][3]]) for i in insts]
    fp = sum(1 for j in range(len(pred)) if j not in used and max(iou_box(pred[j], g) for g in allg) < 0.5)
    rows.append({"image": img["file_name"], "category": cat, "n_gt": len(gt), "hit": hit, "fp": fp,
                 "mask_iou": float(np.mean(mious)) if mious else None})
    print(f"  {img['file_name']} {cat:9s} gt={len(gt)} hit={hit} fp={fp} maskIoU={np.mean(mious) if mious else float('nan'):.3f}", flush=True)

recall = sum(r["hit"] for r in rows) / max(sum(r["n_gt"] for r in rows), 1)
mi = [r["mask_iou"] for r in rows if r["mask_iou"] is not None]
summary = {"cases": len(rows), "gt": sum(r["n_gt"] for r in rows), "recall@0.5": round(recall, 4),
           "mean_mask_iou": round(float(np.mean(mi)), 4) if mi else None, "false_positives": sum(r["fp"] for r in rows),
           "encoder_s_per_image": round(t_enc / len(rows), 3), "resolution": args.resolution, "backbone": args.backbone}
print("SUMMARY", json.dumps(summary))
if args.out:
    json.dump({"summary": summary, "rows": rows}, open(args.out, "w"), indent=1)
