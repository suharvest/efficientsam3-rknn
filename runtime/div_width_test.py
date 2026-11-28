#!/usr/bin/env python3
"""NPU eltwise-accuracy micro-test for awkward widths (profiling aid).
usage: div_width_test.py <models_dir> W1 [W2 ...]"""
import sys

import numpy as np
from rknnlite.api import RKNNLite

models_dir, widths = sys.argv[1], [int(w) for w in sys.argv[2:]]
for W in widths:
    g = np.load(f"{models_dir}/divtest_w{W}_ref.npz")
    r = RKNNLite()
    r.load_rknn(f"{models_dir}/divtest_w{W}.rknn")
    r.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
    o = dict(zip(("div", "mul", "add", "id"), r.inference(inputs=[g["a"], g["b"]], data_format=["nchw"] * 2)))

    def err(v, ref):
        return float(np.median(np.abs(v - ref) / np.maximum(np.abs(ref), 1e-6)))

    bad = np.abs(o["id"] - g["a"]) > 1e-3
    cols = np.argwhere(bad.any(axis=(0, 1, 2))).ravel()[:8].tolist() if bad.any() else "none"
    print(f"W={W}: div={err(o['div'], g['y']):.4f} mul={err(o['mul'], g['ym']):.4f} "
          f"add={err(o['add'], g['ya']):.4f} identity={err(o['id'], g['a']):.4f} identity_mismatch_cols={cols}")
