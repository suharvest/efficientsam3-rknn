#!/usr/bin/env python3
"""Time and check one PCS image encoder RKNN on the device against a PyTorch reference.

usage: test_pcs_encoder.py <models_dir> <backbone> <platform> [repeats]
Writes <models_dir>/pcs_encoder_<backbone>_<platform>.json and prints one summary line.
"""
import json
import os
import sys
import time

import numpy as np
from rknnlite.api import RKNNLite

models_dir, backbone, platform = sys.argv[1:4]
repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 10
g = np.load(os.path.join(models_dir, f"pcs_golden_{backbone}_slim.npz"))
rk = RKNNLite()
core = RKNNLite.NPU_CORE_0_1_2 if platform == "rk3588" else RKNNLite.NPU_CORE_0
assert rk.load_rknn(os.path.join(models_dir, f"pcs_encoder_{backbone}_fp16_{platform}.rknn")) == 0
assert rk.init_runtime(core_mask=core) == 0
x = g["image"]
out = rk.inference(inputs=[x], data_format=["nchw"])
ts = []
for _ in range(repeats + 1):
    t0 = time.perf_counter()
    out = rk.inference(inputs=[x], data_format=["nchw"])
    ts.append((time.perf_counter() - t0) * 1e3)
ts = ts[1:]
res = {"backbone": backbone, "platform": platform, "mean_ms": float(np.mean(ts)), "min_ms": float(np.min(ts)),
       "max_ms": float(np.max(ts)), "n": len(ts)}
for name, o in zip(("fpn0", "fpn1", "fpn2"), out):
    ref = g[name].astype(np.float32) if name in g else g["fpn2"].astype(np.float32)
    res[name] = {"shape": list(o.shape), "rel_rms_err": float(np.sqrt(np.mean((o - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-9))}
ok = all(v["rel_rms_err"] < 0.05 for k, v in res.items() if isinstance(v, dict))
res["pass"] = ok
with open(os.path.join(models_dir, f"pcs_encoder_{backbone}_{platform}.json"), "w") as f:
    json.dump(res, f, indent=1)
print(f"RESULT {backbone} {platform}: {res['mean_ms']:.0f} ms (min {res['min_ms']:.0f}), "
      f"rel_err={[round(v['rel_rms_err'], 5) for k, v in res.items() if isinstance(v, dict)]}, {'PASS' if ok else 'FAIL'}")
