#!/usr/bin/env python3
"""On-board check of the compact (36x36, no padding mask) exemplar head against the PyTorch
reference in golden_grounding_p2c.npz. Compares on the board, prints numbers only.

usage: probe_compact.py <models_dir> <platform>   (files *_p2c_fp16_<platform>.rknn)"""
import os
import sys
import time

import numpy as np
from rknnlite.api import RKNNLite

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from es3_rknn import rknn_run  # noqa: E402
from es3_exemplar import GEO_INPUTS  # noqa: E402
from grounding_numpy import load_constants, prepare_geo_inputs, scores_and_select  # noqa: E402

d, platform = sys.argv[1:3]
HW = {"groceries_k1": (534, 800), "truck_k1": (1200, 1800), "testimg_kid_k1": (720, 1280), "testimg_kid2_k1": (720, 1280)}
g = np.load(os.path.join(d, "p2c_refs_small.npz"))
_inputs = {c: np.load(os.path.join(d, f"p2c_inputs_{c}.npz")) for c in HW if os.path.exists(os.path.join(d, f"p2c_inputs_{c}.npz"))}
const = load_constants(os.path.join(d, "grounding_const.npz"))


def load(name):
    rk = RKNNLite()
    assert rk.load_rknn(os.path.join(d, name)) == 0, name
    core = RKNNLite.NPU_CORE_0_1_2 if platform == "rk3588" else RKNNLite.NPU_CORE_0
    assert rk.init_runtime(core_mask=core) == 0, name
    return rk


geo_rk = load(f"pcs_geo_k1_p2c_fp16_{platform}.rknn")
rk = load(f"pcs_grounding_k1_p2c_fp16_{platform}.rknn")


def rel(o, r):
    return float(np.sqrt(np.mean((o - r) ** 2)) / (np.sqrt(np.mean(r ** 2)) + 1e-9))


def iou_box(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


def to_xyxy(b, W, H):
    return np.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H,
                     (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], 1)


ok_all = True
for case in HW:
    if case not in _inputs:
        continue
    H, W = HW[case]
    fpn = [_inputs[case][f"fpn{i}"] for i in range(3)]
    gi = prepare_geo_inputs(g[f"{case}_boxes_cxcywh"], np.ones(1, np.int64), fpn[2], const, 1)
    # the toolkit drops the (now unused) box_mask input of the compact geo graph
    geo_in = [n for n in GEO_INPUTS if n != "box_mask"]
    t0 = time.perf_counter(); ge = rknn_run(geo_rk, [gi[n] for n in geo_in])[0]; t_geo = (time.perf_counter() - t0) * 1e3
    x = [fpn[0], fpn[1], fpn[2], const["vision_pos_enc_l2"][0].reshape(256, -1).T[:, None, :],
         const["language_features_valid"], ge]
    out = rknn_run(rk, x)
    ts = []
    for _ in range(5):
        t0 = time.perf_counter(); out = rknn_run(rk, x); ts.append((time.perf_counter() - t0) * 1e3)
    logits, boxes, presence = out[0], out[1], out[2]
    probs, keep = scores_and_select(logits, presence, 0.3)
    rp, rk_ = scores_and_select(g[f"{case}_ref_pred_logits"], g[f"{case}_ref_presence_logit_dec"], 0.3)
    xy, rxy = to_xyxy(boxes[0], W, H), to_xyxy(g[f"{case}_ref_pred_boxes"][0], W, H)
    used, m, bious = set(), 0, []
    for j in rk_:
        cand = [(iou_box(rxy[j], xy[keep[q]]), q) for q in range(len(keep)) if q not in used]
        if cand:
            v, q = max(cand)
            if v >= 0.5:
                used.add(q); m += 1; bious.append(v)
    s_err, b_err = float(np.abs(probs - rp).max()), float(np.abs(boxes - g[f"{case}_ref_pred_boxes"]).max())
    l_err = float(np.abs(logits - g[f"{case}_ref_pred_logits"]).max())
    good = m == len(rk_) and s_err <= 0.05 and l_err <= 0.05
    ok_all &= good
    print(f"[{case:16s}] geo_rel={rel(ge, g[case + '_geo_ref']):.4f} geo={t_geo:.0f}ms | grounding={np.mean(ts):.0f}ms (min {np.min(ts):.0f}) | "
          f"logit_err={l_err:.4f} score_err={s_err:.4f} box_err={b_err:.2e} | ref={len(rk_)} matched={m} extra={len(keep) - m} "
          f"boxIoU={np.round(bious, 3).tolist()} -> {'PASS' if good else 'FAIL'}", flush=True)
print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
