#!/usr/bin/env python3
"""Host ONNX reference for the end-to-end exemplar pipeline (encoder -> geo p2c -> grounding p2c),
with the exact on-board preprocessing (PIL bilinear 1008, /255, (x-0.5)/0.5).
usage: ref_e2e_onnx.py <encoder.onnx:repvit|efficientvit> <out.json>"""
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "runtime"))
GEO_INPUTS = ["roi", "boxes", "labels", "box_mask", "mem", "mem_pos"]


def preprocess(img):  # identical to runtime/es3_rknn.py (kept in sync by test_e2e.py)
    im = img.resize((1008, 1008), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0
    return ((x - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)

from grounding_numpy import load_constants, prepare_geo_inputs, scores_and_select  # noqa: E402

enc_name, out = sys.argv[1:3]
M = os.path.join(ROOT, "models")
const = load_constants(os.path.join(M, "grounding_const.npz"))
enc = ort.InferenceSession(os.path.join(M, f"pcs_encoder_{enc_name}.onnx"), providers=["CPUExecutionProvider"])
geo = ort.InferenceSession(os.path.join(M, "pcs_geo_k1_p2c.onnx"), providers=["CPUExecutionProvider"])
gr = ort.InferenceSession(os.path.join(M, "pcs_grounding_k1_p2c_v4.onnx"), providers=["CPUExecutionProvider"])
CASES = [("groceries.jpg", "paper_bag", (375, 205, 445, 335)), ("truck.jpg", "wheel", (425, 600, 700, 875)),
         ("truck.jpg", "headlight", (75, 275, 1725, 850)), ("test_image.jpg", "kid1", (360, 285, 500, 660))]
res = {}
for fn, name, (x0, y0, x1, y1) in CASES:
    img = Image.open(os.path.join(ROOT, "upstream/sam3/assets/images", fn)).convert("RGB")
    W, H = img.size
    outs = enc.run(None, {"image": preprocess(img)})
    names = [o.name for o in enc.get_outputs()]
    by_hw = {o.shape[-1]: o for o in outs}  # 288 -> fpn0, 144 -> fpn1, 72 -> fpn2 (last one wins for the duplicated 72)
    fpn = [by_hw[288], by_hw[144], by_hw[72]]
    gi = prepare_geo_inputs(np.array([[(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]], np.float32), np.ones(1, np.int64), fpn[2], const, 1)
    ge = geo.run(["geo_embeds"], {k: gi[k] for k in GEO_INPUTS})[0]
    logits, boxes, presence = gr.run(["pred_logits", "pred_boxes", "presence"], {
        "fpn0": fpn[0], "fpn1": fpn[1], "fpn2": fpn[2], "img_pos": const["vision_pos_enc_l2"][0].reshape(256, -1).T[:, None, :],
        "txt_feats": const["language_features_valid"], "geo_embeds": ge})
    probs, keep = scores_and_select(logits, presence, 0.3)
    b = boxes[0][keep]
    xyxy = np.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H, (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], 1)
    res[f"{fn}:{name}"] = {"image": fn, "box": [x0, y0, x1, y1], "boxes": xyxy.round(1).tolist(), "scores": probs[keep].round(4).tolist()}
    print(f"{fn}:{name:10s} instances={len(keep)} scores={np.round(probs[keep], 3).tolist()}")
json.dump(res, open(out, "w"), indent=1)
print("saved", out, "encoder outputs:", names)
