#!/usr/bin/env python3
"""Step 0: load RV-M on CPU, run one box prompt, dump the shapes flowing through the SAM1 path."""
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

torch.set_num_threads(16)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))

from sam3.model_builder import build_efficientsam3_image_model  # noqa: E402
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

ckpt = os.path.join(ROOT, "weights", "efficientsam3_repvit.pt")
t0 = time.time()
model = build_efficientsam3_image_model(
    enable_inst_interactivity=True,
    checkpoint_path=ckpt,
    backbone_type="repvit",
    model_name="m1.1",
    device="cpu",
)
model.eval()
print(f"load {time.time()-t0:.1f}s")

print("--- top-level modules")
for n, m in model.named_children():
    p = sum(x.numel() for x in m.parameters())
    print(f"  {n:28s} {type(m).__name__:36s} params={p/1e6:.2f}M")
for n, m in model.backbone.named_children():
    p = sum(x.numel() for x in m.parameters())
    print(f"  backbone.{n:19s} {type(m).__name__:36s} params={p/1e6:.2f}M")

img = Image.open(os.path.join(ROOT, "upstream", "sam3", "assets", "images", "truck.jpg")).convert("RGB")
proc = Sam3Processor(model)
t0 = time.time()
state = proc.set_image(img)
print(f"set_image {time.time()-t0:.1f}s; {img.size}")
print("--- inference_state")
for k, v in state.items():
    if isinstance(v, dict):
        for k2, v2 in v.items():
            print(f"  {k}.{k2}: {tuple(v2.shape) if torch.is_tensor(v2) else type(v2).__name__}")
    else:
        print(f"  {k}: {tuple(v.shape) if torch.is_tensor(v) else type(v).__name__}")

box = np.array([425, 600, 700, 875])
t0 = time.time()
masks, scores, logits = model.predict_inst(state, point_coords=None, point_labels=None, box=box[None, :], multimask_output=False)
print(f"predict_inst {time.time()-t0:.1f}s masks{masks.shape} scores{scores} logits{tuple(logits.shape)}")
