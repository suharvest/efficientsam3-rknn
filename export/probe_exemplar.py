#!/usr/bin/env python3
"""Probe the visual-exemplar path (box one object -> all instances of the concept).

usage: probe_exemplar.py <backbone_type> <model_name> <checkpoint> <image> <x0,y0,x1,y1> [ckpt2.json]

Runs Sam3Processor.set_image + add_geometric_prompt (geometry-only, dummy text
"visual"), prints per-stage shapes / timings and the detections, and writes an
overlay next to the image for visual inspection.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
torch.set_num_threads(16)

from sam3.model_builder import build_efficientsam3_image_model  # noqa: E402
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

backbone, model_name, ckpt, image_path, box = sys.argv[1:6]
x0, y0, x1, y1 = [float(v) for v in box.split(",")]

model = build_efficientsam3_image_model(
    enable_segmentation=True, enable_inst_interactivity=False,
    checkpoint_path=ckpt, backbone_type=backbone, model_name=model_name, device="cpu").eval()
img = Image.open(image_path).convert("RGB")
W, H = img.size
proc = Sam3Processor(model, confidence_threshold=0.3)

t0 = time.time()
state = proc.set_image(img)
t_img = time.time() - t0
bo = state["backbone_out"]
print(f"set_image {t_img:.2f}s")
for k, v in bo.items():
    if isinstance(v, dict):
        for k2, v2 in v.items():
            print(f"  backbone_out.{k}.{k2}: {tuple(v2.shape) if torch.is_tensor(v2) else type(v2).__name__}")
    elif torch.is_tensor(v):
        print(f"  backbone_out.{k}: {tuple(v.shape)}")
    elif isinstance(v, (list, tuple)):
        print(f"  backbone_out.{k}: list of {[tuple(x.shape) if torch.is_tensor(x) else type(x).__name__ for x in v]}")

t0 = time.time()
model.backbone.forward_text(["visual"], device="cpu")
t_txt = time.time() - t0
print(f'text("visual") {t_txt:.2f}s (constant: computed once on the host)')
t0 = time.time()
t_txt2 = model.backbone.forward_text(["visual"], device="cpu")
print(f"text output keys: {list(t_txt2.keys())} shapes: {[tuple(v.shape) for v in t_txt2.values()]}")

cx, cy, bw, bh = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H
captured = {}
_orig = model.forward_grounding


def spy(backbone_out, find_input, geometric_prompt, find_target):
    t0 = time.time()
    out = _orig(backbone_out=backbone_out, find_input=find_input, geometric_prompt=geometric_prompt,
                find_target=find_target)
    captured["grounding_s"] = time.time() - t0
    captured["out"] = out
    return out


model.forward_grounding = spy
t0 = time.time()
state = proc.add_geometric_prompt([cx, cy, bw, bh], True, state)
t_prompt = time.time() - t0
out = captured["out"]
print(f"forward_grounding {captured['grounding_s']:.2f}s")
for k in ("pred_logits", "pred_boxes", "pred_masks", "presence_logit_dec", "aux_outputs"):
    v = out.get(k)
    if isinstance(v, list):
        print(f"  {k}: {len(v)} aux outputs, first: " + str({kk: tuple(vv.shape) for kk, vv in v[0].items() if torch.is_tensor(vv)}))
    else:
        print(f"  {k}: {tuple(v.shape) if torch.is_tensor(v) else type(v).__name__}")
probs = state["scores"].numpy()
print(f"add_geometric_prompt {t_prompt:.2f}s -> {len(probs)} instances, scores={np.round(np.sort(probs)[::-1], 3)}")
print("boxes (x0y0x1y1 px):", np.round(state["boxes"].numpy()).astype(int).tolist())
if len(sys.argv) > 6:
    json.dump({"instances": int(len(probs)), "scores": [round(float(p), 4) for p in probs],
               "boxes": state["boxes"].numpy().round(1).tolist(),
               "set_image_s": t_img, "grounding_s": captured["grounding_s"]}, open(sys.argv[6], "w"))

ov = img.copy()
dr = ImageDraw.Draw(ov)
masks = state["masks"].numpy()[:, 0]
col = np.array(ov).astype(np.float32)
for i, m in enumerate(masks):
    c = np.array([30, 144, 255]) if i else np.array([255, 80, 30])
    col[m] = 0.55 * col[m] + 0.45 * c
    ys, xs = np.where(m)
    if len(xs):
        dr.rectangle([xs.min(), ys.min(), xs.max(), ys.max()], outline=tuple(int(v) for v in c), width=3)
ov = Image.fromarray(col.astype(np.uint8))
dr.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=4)
out_png = os.path.join(ROOT, "results", f"exemplar_{backbone}.png")
os.makedirs(os.path.dirname(out_png), exist_ok=True)
ov.save(out_png)
print("overlay:", out_png)
