#!/usr/bin/env python3
"""Export the prompt-encoder weights used by runtime/es3_prompt.py and prove the
numpy implementation equals the upstream torch one.

Writes models/prompt_weights.npz. Fails (exit 1) on any max abs diff > 1e-4.
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))
sys.path.insert(0, os.path.join(ROOT, "runtime"))

from es3_prompt import NumpyPromptEncoder  # noqa: E402
from es3_wrappers import build_model, encode_prompts  # noqa: E402

CKPT = os.environ.get("ES3_CKPT", os.path.join(ROOT, "weights", "efficient_sam3_repvit_m_geo_ft.pt"))
model = build_model(CKPT)
pe = model.inst_interactive_predictor.model.sam_prompt_encoder

np.savez(os.path.join(ROOT, "models", "prompt_weights.npz"),
         gaussian_matrix=pe.pe_layer.positional_encoding_gaussian_matrix.detach().numpy(),
         point_embeddings=torch.stack([e.weight[0] for e in pe.point_embeddings]).detach().numpy(),
         no_mask_embed=pe.no_mask_embed.weight[0].detach().numpy(),
         not_a_point_embed=pe.not_a_point_embed.weight[0].detach().numpy(),
         resolution=np.array([model.inst_interactive_predictor._transforms.resolution]),
         pe_image_size=np.array(pe.input_image_size), embed_hw=np.array(pe.image_embedding_size))
print("saved models/prompt_weights.npz")

enc = NumpyPromptEncoder(os.path.join(ROOT, "models", "prompt_weights.npz"))
B = np.array([425, 600, 700, 875], np.float32)
cases = [
    ("1pt", np.array([[520, 375]], np.float32), np.array([1]), None),
    ("2pt", np.array([[520, 375], [560, 400]], np.float32), np.array([1, 1]), None),
    ("box", None, None, B),
    ("box+negpt", np.array([[575, 750]], np.float32), np.array([0]), B),
    ("box+4pt+neg2", np.array([[520, 375], [560, 400], [600, 420], [640, 450], [1125, 625], [700, 820]], np.float32),
     np.array([1, 1, 1, 1, 0, 0]), B),
]
ok = True
for hw in ((1200, 1800), (720, 1280)):
    for name, coords, labels, box in cases:
        s_ref, d_ref, n = encode_prompts(model, coords, labels, box, orig_hw=hw, pad_to_fixed=False)
        s_np, d_np = enc.encode(coords, labels, box, hw)
        ds = float(np.abs(s_np - s_ref).max())
        dd = float(np.abs(d_np - d_ref).max())
        good = s_np.shape == s_ref.shape and ds <= 1e-4 and dd <= 1e-4
        ok &= good
        print(f"[{name} hw={hw}] N={n} sparse{ s_np.shape } sparse_max_abs_diff={ds:.2e} "
              f"dense_max_abs_diff={dd:.2e} -> {'PASS' if good else 'FAIL'}")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
