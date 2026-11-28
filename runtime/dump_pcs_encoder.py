#!/usr/bin/env python3
"""Dump the on-device PCS encoder outputs for host-side end-to-end evaluation.
usage: dump_pcs_encoder.py <models_dir> <backbone> <platform> <out.npz> <image.npz-key>"""
import sys

import numpy as np
from rknnlite.api import RKNNLite

import os

models_dir, backbone, platform, out = sys.argv[1:5]
rknn_file = sys.argv[5] if len(sys.argv) > 5 else f"pcs_encoder_{backbone}_fp16_{platform}.rknn"
g = np.load(os.path.join(models_dir, "pcs_input_" + backbone + ".npz"))  # keys: image_<name> (1,3,1008,1008) float32
rk = RKNNLite()
core = RKNNLite.NPU_CORE_0_1_2 if platform == "rk3588" else RKNNLite.NPU_CORE_0
assert rk.load_rknn(os.path.join(models_dir, rknn_file)) == 0
assert rk.init_runtime(core_mask=core) == 0
res = {}
for k in g.files:
    fpn = rk.inference(inputs=[g[k]], data_format=["nchw"])
    for i, o in enumerate(fpn):
        res[f"{k[6:]}_fpn{i}"] = o.astype(np.float16)
    print(k, [o.shape for o in fpn], flush=True)
np.savez(out, **res)
print("saved", out)
