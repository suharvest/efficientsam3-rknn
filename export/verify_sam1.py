#!/usr/bin/env python3
"""Numerical alignment: PyTorch end-to-end predict_inst vs ONNX Runtime
encoder -> encode_prompts -> decoder[n], for every decoder size on truck.jpg.
Also saves models/golden_sam1.npz for on-device testing.

Pass criteria per prompt: logit max abs err <= 0.05, score max abs err <= 0.01,
binary mask IoU >= 0.98 for all three multimask outputs.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image

torch.set_num_threads(16)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))

import onnxruntime as ort  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

from es3_wrappers import DECODER_NS, build_model, encode_prompts  # noqa: E402

# The interactive branch must come from the Stage-1 merged checkpoint;
# build_model() refuses to run when exported-path weights are missing.
CKPT = os.environ.get("ES3_CKPT", os.path.join(ROOT, "weights", "efficient_sam3_repvit_m_geo_ft.pt"))
torch.manual_seed(0)
np.random.seed(0)
model = build_model(CKPT)

B = np.array([425, 600, 700, 875], np.float32)
P = dict(  # truck.jpg pixel coordinates
    pos1=np.array([[520, 375]], np.float32), pos2=np.array([[520, 375], [560, 400]], np.float32),
    pos3=np.array([[520, 375], [560, 400], [600, 420]], np.float32),
    neg=np.array([[575, 750]], np.float32),
)
CASES = {  # n_tok -> [(name, point_coords, point_labels, box)]
    2: [("1pt", P["pos1"], np.ones(1, np.int32), None)],
    3: [("2pt", P["pos2"], np.ones(2, np.int32), None), ("box", None, None, B)],
    4: [("3pt", P["pos3"], np.ones(3, np.int32), None), ("box+negpt", P["neg"], np.zeros(1, np.int32), B)],
    5: [("box+2pt", P["pos2"], np.ones(2, np.int32), B)],
    6: [("box+3pt", P["pos3"], np.ones(3, np.int32), B)],
    7: [("box+4pt", np.concatenate([P["pos3"], [[640, 450]]]), np.ones(4, np.int32), B)],
    9: [("box+4pt+neg2", np.concatenate([P["pos3"], [[640, 450]], [[1125, 625]], [[700, 820]]]),
         np.array([1, 1, 1, 1, 0, 0], np.int32), B)],
}
assert sorted(CASES) == sorted(DECODER_NS)

img = Image.open(os.path.join(ROOT, "upstream/sam3/assets/images/truck.jpg")).convert("RGB")
w, h = img.size
print(f"image truck.jpg {w}x{h}")

# normalized encoder input: exact replica of Sam3Processor.set_image transform
# (sam3_image_processor.py:26-33: uint8 -> Resize(1008) -> float/255 -> Normalize 0.5)
t = v2.Compose([
    v2.ToDtype(torch.uint8, scale=True),
    v2.Resize(size=(1008, 1008)),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
image = t(v2.functional.to_image(img))[None].float().numpy()
print(f"normalized input {image.shape}")

# PyTorch baseline (end-to-end, unpadded prompts)
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

state = Sam3Processor(model).set_image(img)
base = {}
for n_tok, cases in CASES.items():
    for name, coords, labels, box in cases:
        masks, scores, low_res = model.predict_inst(
            state, point_coords=coords, point_labels=labels, box=box,
            multimask_output=True, return_logits=True)
        key = f"n{n_tok}_{name}"
        base[key] = (np.clip(low_res, -32.0, 32.0), scores)  # _predict clamps to [-32,32]
        print(f"baseline {key}: low_res{low_res.shape} scores{np.round(scores, 4)}")

# ONNX Runtime pipeline
enc_sess = ort.InferenceSession(os.path.join(ROOT, "models/es3_rvm_encoder_1008.onnx"),
                                providers=["CPUExecutionProvider"])
embed, hr0, hr1 = enc_sess.run(None, {"image": image})
print(f"ORT encoder: image_embed{embed.shape} high_res_0{hr0.shape} high_res_1{hr1.shape}")

golden = {"image": image, "image_embed": embed, "high_res_0": hr0, "high_res_1": hr1}
all_pass = True
for n_tok, cases in CASES.items():
    dec_sess = ort.InferenceSession(os.path.join(ROOT, f"models/es3_rvm_decoder_n{n_tok}.onnx"),
                                    providers=["CPUExecutionProvider"])
    for name, coords, labels, box in cases:
        key = f"n{n_tok}_{name}"
        sparse, dense, n = encode_prompts(model, coords, labels, box, orig_hw=(h, w),
                                          pad_to_fixed=False)
        assert n == n_tok, (key, n)
        low_res_o, iou_o = dec_sess.run(None, {
            "image_embed": embed, "high_res_0": hr0, "high_res_1": hr1,
            "sparse_prompt_embeddings": sparse, "dense_prompt_embeddings": dense})
        low_res_o, iou_o = np.clip(low_res_o[0], -32.0, 32.0), iou_o[0]
        bl, bs = base[key]
        logit_err = float(np.abs(low_res_o - bl).max())
        score_err = float(np.abs(iou_o - bs).max())
        ious = []
        for m_i in range(3):
            a, b = low_res_o[m_i] > 0, bl[m_i] > 0
            ious.append(float((a & b).sum() / max((a | b).sum(), 1)))
        ok = logit_err <= 0.05 and score_err <= 0.01 and min(ious) >= 0.98
        all_pass &= ok
        print(f"[{key}] logit_max_abs_err={logit_err:.6f} score_max_abs_err={score_err:.6f} "
              f"mask_IoU={np.round(ious, 6)} -> {'PASS' if ok else 'FAIL'}")
        golden.update({
            f"{key}_sparse": sparse, f"{key}_dense": dense,
            f"{key}_low_res_masks": bl, f"{key}_iou_predictions": bs,
        })

np.savez(os.path.join(ROOT, "models/golden_sam1.npz"), **golden)
print(f"saved models/golden_sam1.npz ({len(golden)} arrays)")
print("ALL PASS" if all_pass else "SOME CHECKS FAILED")
sys.exit(0 if all_pass else 1)
