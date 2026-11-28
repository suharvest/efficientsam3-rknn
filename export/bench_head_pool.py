#!/usr/bin/env python3
"""Does the grounding head survive a coarser token map? Host experiment.

The grounding head consumes only the 72x72 FPN level (5184 tokens) through 6 layers of
global attention. This pools that level (and its positional encoding) by `pool` before
the head and upsamples the fused encoder memory back to 72x72 inside
UniversalSegmentationHead._embed_pixels (after the per-token LN + cross-attn, which do
NOT commute with bilinear upsampling; patching pixel_decoder.forward directly is too
late because _embed_pixels already reshapes by the ORIGINAL 72x72 size). Then runs the
same COCO exemplar benchmark as bench_exemplar.py.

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
_orig_embed = model.segmentation_head._embed_pixels
P = args.pool


def pool_seq(mem, h, w):
    """(H*W, B, C) seq-first -> avg_pool2d -> ((H/P)*(W/P), B, C)."""
    x = mem.permute(1, 2, 0).reshape(mem.shape[1], -1, h, w)
    return F.avg_pool2d(x, P).flatten(2).permute(2, 0, 1)


def pooled_get(backbone_out, img_ids):
    backbone_out, img_feats, img_pos, sizes = _orig_get(backbone_out, img_ids)
    if P > 1:
        f2, p2, s2 = [], [], []
        for f, p, (h, w) in zip(img_feats, img_pos, sizes):
            f2.append(pool_seq(f, h, w))
            p2.append(pool_seq(p, h, w))
            s2.append((h // P, w // P))
        return backbone_out, f2, p2, s2
    return backbone_out, img_feats, img_pos, sizes


def upsampled_embed(backbone_feats, image_ids, encoder_hidden_states):
    if P > 1:
        hw = encoder_hidden_states.shape[0]
        s = int(hw ** 0.5)
        x = encoder_hidden_states.permute(1, 2, 0).reshape(
            encoder_hidden_states.shape[1], -1, s, s)
        x = F.interpolate(x, scale_factor=P, mode="bilinear", align_corners=False)
        encoder_hidden_states = x.flatten(2).permute(2, 0, 1)
    return _orig_embed(backbone_feats, image_ids, encoder_hidden_states)


model._get_img_feats = pooled_get
model.segmentation_head._embed_pixels = upsampled_embed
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
    allg = [(g["bbox"][0], g["bbox"][1], g["bbox"][0] + g["bbox"][2],
             g["bbox"][1] + g["bbox"][3]) for g in insts]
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
    fp = sum(1 for j in range(len(pred)) if j not in used and
             max(bench.iou_box(pred[j], g) for g in allg) < 0.5)
    res.append(dict(file=img["file_name"], cat=cat, gt=len(gt), hit=hit,
                    mask_iou=float(np.mean(mious)) if mious else None, fp=fp))
    print(f"{img['file_name']} {cat}: {hit}/{len(gt)} maskIoU={np.mean(mious) if mious else float('nan'):.3f} fp={fp}")

tot_gt = sum(r["gt"] for r in res)
tot_hit = sum(r["hit"] for r in res)
tot_fp = sum(r["fp"] for r in res)
mi = [r["mask_iou"] for r in res if r["mask_iou"] is not None]
miou = float(np.mean(mi))
print(f"SUMMARY pool={P}: recall={tot_hit}/{tot_gt}={tot_hit/max(tot_gt,1)*100:.2f}% "
      f"maskIoU={miou:.3f} false_positives={tot_fp} on {len(res)} images")
with open(args.out or os.path.join(ROOT, "results", f"bench_headpool{args.pool}.json"), "w") as f:
    json.dump(dict(pool=P, recall=tot_hit / max(tot_gt, 1), mask_iou=miou,
                   false_positives=tot_fp, rows=res), f, indent=1)
