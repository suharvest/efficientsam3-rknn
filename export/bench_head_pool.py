#!/usr/bin/env python3
"""Does the grounding head survive a coarser token map? Host experiment.

The grounding head consumes only the 72x72 FPN level (5184 tokens) through 6 layers of
global attention, which costs ~5 s on RK3576. This pools that level (and its positional
encoding) by `pool` before the head and upsamples the head's output back for the pixel
decoder, then runs the same COCO exemplar benchmark as bench_exemplar.py.

usage: bench_head_pool.py <pool 1|2|3> [--max-images N]
"""
import argparse
import importlib.util
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))

ap = argparse.ArgumentParser()
ap.add_argument("pool", type=int)
ap.add_argument("--max-images", type=int, default=60)
ap.add_argument("--out", default="")
args = ap.parse_args()

# reuse the benchmark module, patching the model after it is built
spec = importlib.util.spec_from_file_location("bench", os.path.join(ROOT, "export", "bench_exemplar.py"))
bench = importlib.util.module_from_spec(spec)
sys.argv = ["bench", "efficientvit", "b1", "efficient_sam3_efficientvit_m_geo_ft.pt",
            "--max-images", str(args.max_images), "--out", args.out or os.path.join(ROOT, "results", f"bench_headpool{args.pool}.json")]
spec.loader.exec_module(bench)
model, proc = bench.model, bench.proc

_orig_get = model._get_img_feats
_orig_pix = model.segmentation_head.pixel_decoder
P = args.pool


def pooled_get(backbone_out, img_ids):
    backbone_out, img_feats, img_pos, sizes = _orig_get(backbone_out, img_ids)
    if P > 1:
        feats = [F.avg_pool2d(f, P) for f in img_feats]
        pos = [F.avg_pool2d(p, P) for p in img_pos]
        sizes = [(h // P, w // P) for h, w in sizes]
        return backbone_out, feats, pos, sizes
    return backbone_out, img_feats, img_pos, sizes


class PixelDecoderUpsample(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, feats):
        if P > 1:
            feats = feats[:-1] + [F.interpolate(feats[-1], scale_factor=P, mode="bilinear", align_corners=False)]
        return self.inner(feats)


model._get_img_feats = pooled_get
model.segmentation_head.pixel_decoder = PixelDecoderUpsample(_orig_pix)
print(f"head token map pooled by {P}: {72 // P}x{72 // P} = {(72 // P) ** 2} tokens")
rows = bench.picked
import json  # noqa: E402
import time  # noqa: F401,F811
# run the same loop as bench_exemplar.py main (copied minimal)
from pycocotools import mask as mask_utils  # noqa: E402
res = []
for img, cat, insts in rows:
    from PIL import Image
    import numpy as np
    im = Image.open(os.path.join(bench.COCO, "val2017", img["file_name"])).convert("RGB")
    W, H = im.size
    ex = insts[0]; bx, by, bw, bh = ex["bbox"]
    with torch.inference_mode():
        st = proc.set_image(im)
        st = proc.add_geometric_prompt([(bx + bw / 2) / W, (by + bh / 2) / H, bw / W, bh / H], True, st)
    pred = st["boxes"].numpy(); ps = st["scores"].numpy(); order = np.argsort(-ps)
    gt = insts[1:]; gtm = []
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
            v = bench.iou_box(gb, pred[j])
            if v >= 0.5 and v > best:
                best, bj = v, j
        if bj >= 0:
            used.add(bj); hit += 1
            a = gtm[k]; b = st["masks"].numpy()[:, 0][bj]
            mious.append(float((a & b).sum() / max((a | b).sum(), 1)))
    allg = [([i["bbox"][0], i["bbox"][1], i["bbox"][0] + i["bbox"][2], i["bbox"][1] + i["bbox"][3]]) for i in insts]
    fp = sum(1 for j in range(len(pred)) if j not in used and max(bench.iou_box(pred[j], g) for g in allg) < 0.5)
    res.append({"n_gt": len(gt), "hit": hit, "fp": fp, "miou": float(np.mean(mious)) if mious else None})
s = {"pool": P, "tokens": (72 // P) ** 2, "cases": len(res), "gt": sum(r["n_gt"] for r in res),
     "recall@0.5": round(sum(r["hit"] for r in res) / max(sum(r["n_gt"] for r in res), 1), 4),
     "mean_mask_iou": round(float(np.mean([r["miou"] for r in res if r["miou"] is not None])), 4),
     "false_positives": sum(r["fp"] for r in res)}
print("SUMMARY", json.dumps(s))
if args.out:
    json.dump({"summary": s, "rows": res}, open(args.out, "w"), indent=1)
