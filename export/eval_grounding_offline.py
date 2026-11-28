#!/usr/bin/env python3
"""Does an NPU encoder's numerical error change the exemplar detections?

Feeds either the PyTorch FPN features (reference) or an on-device dump
(runtime/dump_pcs_encoder.py) into the upstream grounding head and compares the
instances: box matching at IoU>=0.5, mask IoU, score change.

usage: eval_grounding_offline.py <device_dump.npz> <backbone> <model_name> <ckpt>
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))
torch.set_num_threads(16)

from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

from es3_wrappers import build_model  # noqa: E402

dump, backbone, model_name, ckpt = sys.argv[1:5]
dev = np.load(dump)
model = build_model(os.path.join(ROOT, "weights", ckpt), backbone_type=backbone, model_name=model_name,
                    enable_inst_interactivity=False, exported_prefixes=("backbone.vision_backbone.",))
proc = Sam3Processor(model, confidence_threshold=0.3)
CASES = {  # image: [(name, x0,y0,x1,y1 exemplar box in pixels, min expected instances)]
    "truck": [("wheel", 425, 600, 700, 875, 3), ("headlight", 75, 275, 1725, 850, 0)],
    "groceries": [("paper_bag", 375, 205, 445, 335, 3)],
}


def iou_mask(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def iou_box(a, b):
    ax0, ay0, ax1, ay1 = a; bx0, by0, bx1, by1 = b
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / max((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter, 1e-6)


def run(img_name, box, feats):
    img = Image.open(os.path.join(ROOT, "upstream/sam3/assets/images", f"{img_name}.jpg")).convert("RGB")
    W, H = img.size
    with torch.inference_mode():
        state = proc.set_image(img)
        if feats is not None:
            bo = state["backbone_out"]
            for i in range(3):
                bo["backbone_fpn"][i] = torch.from_numpy(feats[f"{img_name}_fpn{i}"].astype(np.float32))
            bo["vision_features"] = bo["backbone_fpn"][2]
        x0, y0, x1, y1 = box
        state = proc.add_geometric_prompt([(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H], True, state)
    return {"boxes": state["boxes"].numpy().tolist(), "scores": state["scores"].numpy().tolist(),
            "masks": state["masks"].numpy()[:, 0].astype(bool)}


report = {}
for img_name, cases in CASES.items():
    for name, x0, y0, x1, y1, _min in cases:
        ref = run(img_name, (x0, y0, x1, y1), None)
        d = run(img_name, (x0, y0, x1, y1), dev)
        matched, mask_ious, used = 0, [], set()
        for rb, rm in zip(ref["boxes"], ref["masks"]):
            best, bj = 0.0, -1
            for j, db in enumerate(d["boxes"]):
                if j in used:
                    continue
                v = iou_box(rb, db)
                if v > best:
                    best, bj = v, j
            if best >= 0.5 and bj >= 0:
                used.add(j); matched += 1
                mask_ious.append(iou_mask(rm, d["masks"][bj]))
        report[f"{img_name}:{name}"] = {
            "ref_instances": len(ref["boxes"]), "dev_instances": len(d["boxes"]), "ref_matched_in_dev": matched,
            "mask_iou_matched": [round(v, 3) for v in mask_ious],
            "dev_extra": len(d["boxes"]) - matched,
            "ref_scores": [round(s, 3) for s in ref["scores"]], "dev_scores": [round(s, 3) for s in d["scores"]],
            "dev_extra_boxes": [b for j, b in enumerate(d["boxes"]) if j not in used],
        }
        print(f"[{img_name}:{name}] ref={len(ref['boxes'])} dev={len(d['boxes'])} matched={matched} "
              f"maskIoU={np.round(mask_ious, 3).tolist()} extra_in_dev={len(d['boxes']) - matched}")
        print(f"    ref scores {np.round(ref['scores'], 3).tolist()}\n    dev scores {np.round(d['scores'], 3).tolist()}")
json.dump(report, open(os.path.join(ROOT, "results", f"grounding_offline_{os.path.basename(dump)}"), "w"), indent=1)
