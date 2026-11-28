#!/usr/bin/env python3
"""MatMul accuracy vs input scale on the NPU (profiling aid). usage: mm_scale_test.py <models_dir> ks..."""
import sys

import numpy as np
from rknnlite.api import RKNNLite

d = sys.argv[1]
ks = [int(k) for k in sys.argv[2:]]
g = np.load(f"{d}/mmtest_ref.npz")
r = RKNNLite()
r.load_rknn(f"{d}/mmtest.rknn")
r.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
out = r.inference(inputs=[g["A"], g["V"], g["Q"], g["K"]], data_format=["nchw"] * 4)
outs = [o for k in ks for o in (f"o{k}", f"m{k}")]
for name, o in zip(outs, out):
    ref = g[f"ref_{name}"]
    rel = np.abs(o - ref) / np.maximum(np.abs(ref), np.percentile(np.abs(ref), 50))
    print(f"{name:4s} input x2^-{name[1:]}: |in| median={np.median(np.abs(g['A'] if name[0] == 'o' else g['Q'])) * 2.0 ** -int(name[1:]):.2e} "
          f"rel(med-normalised) median={np.median(rel):.5f} p99={np.percentile(rel, 99):.4f}")
