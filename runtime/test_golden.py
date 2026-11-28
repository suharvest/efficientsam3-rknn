#!/usr/bin/env python3
"""On-device accuracy + latency test against models/golden_sam1.npz (PyTorch reference).

usage: python3 test_golden.py <models_dir> <platform> [image.jpg] [repeats]
Exit code 1 if any accuracy check fails. Pass criteria (fp16):
  encoder outputs: relative RMS error <= 5%
  decoder (reference features): mask IoU >= 0.98, score abs err <= 0.03
  end-to-end RKNN (reference preprocessed input): mask IoU >= 0.95, score abs err <= 0.05
  end-to-end with on-device PIL preprocess: mask IoU >= 0.90
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from es3_rknn import Es3RknnSegmenter, preprocess, rknn_run  # noqa: E402

models_dir, platform = sys.argv[1], sys.argv[2]
image_path = sys.argv[3] if len(sys.argv) > 3 else None
repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 10

g = np.load(os.path.join(models_dir, os.environ.get("ES3_GOLDEN", "golden_sam1.npz")))
CASES = {
    "n2_1pt": dict(point_coords=[[520, 375]], point_labels=[1], box=None),
    "n3_box": dict(point_coords=None, point_labels=None, box=[425, 600, 700, 875]),
    "n4_box+negpt": dict(point_coords=[[575, 750]], point_labels=[0], box=[425, 600, 700, 875]),
    "n7_box+4pt": dict(point_coords=[[520, 375], [560, 400], [600, 420], [640, 450]],
                      point_labels=[1, 1, 1, 1], box=[425, 600, 700, 875]),
}
report = {"platform": platform, "models_dir": models_dir}
ok_all = True


def iou(a, b):
    return [float((x & y).sum() / max((x | y).sum(), 1)) for x, y in zip(a, b)]


def check(name, cond, detail):
    global ok_all
    ok_all &= bool(cond)
    report[name] = {"pass": bool(cond), **detail}
    print(f"[{name}] {'PASS' if cond else 'FAIL'} {json.dumps(detail)}")


def timeit(fn, n):
    fn()  # warm-up
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return {"mean_ms": float(np.mean(ts)), "min_ms": float(np.min(ts)), "max_ms": float(np.max(ts)), "n": n}


t0 = time.perf_counter()
seg = Es3RknnSegmenter(models_dir, platform)
# only cases whose reference data and decoder graph are both available
CASES = {k: v for k, v in CASES.items() if f"{k}_sparse" in g and int(k[1:].split("_")[0]) in seg.decoders}
report["init_s"] = time.perf_counter() - t0
print(f"init {report['init_s']:.1f}s, decoders: {sorted(seg.decoders)}")

# 1) encoder vs reference, with the exact reference input
emb, hr0, hr1 = rknn_run(seg.encoder, [g["image"]])
enc = {}
for name, got, ref in (("image_embed", emb, g["image_embed"]), ("high_res_0", hr0, g["high_res_0"]),
                       ("high_res_1", hr1, g["high_res_1"])):
    err = float(np.sqrt(np.mean((got - ref) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-9))
    enc[name] = {"rel_rms_err": err, "max_abs_err": float(np.abs(got - ref).max())}
check("encoder", all(v["rel_rms_err"] <= 0.05 for v in enc.values()), enc)
check("encoder_latency", True, timeit(lambda: rknn_run(seg.encoder, [g["image"]]), repeats))

# 2) decoder with reference features + reference prompt embeddings
for key, kw in CASES.items():
    n = g[f"{key}_sparse"].shape[1]
    lr, sc = rknn_run(seg.decoders[n], [g["image_embed"], g["high_res_0"], g["high_res_1"],
                                        g[f"{key}_sparse"], g[f"{key}_dense"]])
    lr, sc = np.clip(lr[0], -32, 32), sc[0]
    i, s = iou(lr > 0, g[f"{key}_low_res_masks"] > 0), float(np.abs(sc - g[f"{key}_iou_predictions"]).max())
    check(f"decoder_ref_{key}", min(i) >= 0.98 and s <= 0.03, {"iou": i, "score_abs_err": s})
check("decoder_latency_n3", True, timeit(lambda: rknn_run(
    seg.decoders[3], [g["image_embed"], g["high_res_0"], g["high_res_1"],
                      g["n3_box_sparse"], g["n3_box_dense"]]), repeats))

# 3) end-to-end: RKNN encoder -> numpy prompts -> RKNN decoder (reference preprocessed input)
seg.orig_hw = (1200, 1800)
seg.features = (emb, hr0, hr1)
for key, kw in CASES.items():
    masks, scores, lr = seg.predict(**kw)
    i = iou(lr > 0, g[f"{key}_low_res_masks"] > 0)
    s = float(np.abs(scores - g[f"{key}_iou_predictions"]).max())
    check(f"e2e_{key}", min(i) >= 0.95 and s <= 0.05, {"iou": i, "score_abs_err": s, "scores": scores.tolist()})

# 4) on-device PIL preprocess
if image_path:
    img = Image.open(image_path).convert("RGB")
    x = preprocess(img)
    report["preprocess_max_abs_diff"] = float(np.abs(x - g["image"]).max())
    seg.set_image(img)
    for key, kw in CASES.items():
        masks, scores, low_res = seg.predict(**kw)
        i = iou(low_res > 0, g[f"{key}_low_res_masks"] > 0)  # masks are upsampled to (H, W)
        check(f"e2e_pil_{key}", min(i) >= 0.90, {"iou": i, "scores": scores.tolist(),
                                                "preprocess_max_abs_diff": report["preprocess_max_abs_diff"]})
    check("set_image_latency", True, timeit(lambda: seg.set_image(img), max(repeats // 2, 1)))
    check("predict_latency", True, timeit(lambda: seg.predict(**CASES["n3_box"]), repeats))

out = os.path.join(models_dir, f"device_report_{platform}.json")
with open(out, "w") as f:
    json.dump(report, f, indent=1)
print("ALL PASS" if ok_all else "SOME CHECKS FAILED", "->", out)
sys.exit(0 if ok_all else 1)
