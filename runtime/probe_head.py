#!/usr/bin/env python3
"""On-board probe of the exemplar head with reference inputs (copies, first-call values).

usage: probe_head.py <models_dir> <platform> <backbone> [variant]   (prints; writes nothing)
variant "" = original 72x72 graphs / golden_grounding.npz; "_p2" = 36x36 graphs / golden_grounding_p2.npz
For golden cases: geo accuracy/latency per dtype, grounding latency split and accuracy.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from es3_exemplar import GEO_INPUTS  # noqa: E402
from es3_rknn import rknn_run  # noqa: E402
from grounding_numpy import load_constants, prepare_geo_inputs, scores_and_select  # noqa: E402

d, platform, backbone = sys.argv[1:4]
VAR = sys.argv[4] if len(sys.argv) > 4 else ""
g = np.load(os.path.join(d, "golden_grounding" + VAR + ".npz"))
const = load_constants(os.path.join(d, "grounding_const.npz"))
geo_ref = {c: np.load(os.path.join(d, f"geo_ref{VAR}_{c}.npy")) for c in ("groceries_k1", "truck_k1")}


def load(name):
    from rknnlite.api import RKNNLite
    rk = RKNNLite()
    assert rk.load_rknn(os.path.join(d, name)) == 0, name
    core = RKNNLite.NPU_CORE_0_1_2 if platform == "rk3588" else RKNNLite.NPU_CORE_0
    assert rk.init_runtime(core_mask=core) == 0, name
    return rk


def rel(o, r):
    return float(np.sqrt(np.mean((o - r) ** 2)) / np.sqrt(np.mean(r ** 2)))


cases = ("groceries_k1", "truck_k1")
for tag in ("fp16", "w4a16", "w8a8"):
    name = f"pcs_geo_k1_{VAR and VAR[1:] + '_'}{tag}_{platform}.rknn"
    if not os.path.exists(os.path.join(d, name)):
        continue
    rk = load(name)
    for c in cases:
        fpn = [g[f"{c}_fpn{i}"] for i in range(3)]
        gi = prepare_geo_inputs(g[f"{c}_boxes_cxcywh"], np.ones(1, np.int64), fpn[2], const, 1)
        x = [gi[n] for n in GEO_INPUTS]
        o = rknn_run(rk, x)[0]
        first = rel(o, geo_ref[c])
        ts = []
        for _ in range(20):
            t0 = time.perf_counter(); o2 = rknn_run(rk, x)[0]; ts.append((time.perf_counter() - t0) * 1e3)
        print(f"GEO {tag:5s} {c:13s} rel_err first={first:.4f} last={rel(o2, geo_ref[c]):.4f} "
              f"corr={np.corrcoef(o2.ravel(), geo_ref[c].ravel())[0, 1]:.4f} mean={np.mean(ts):.1f}ms min={np.min(ts):.1f}ms", flush=True)

rk = load(f"pcs_grounding_k1_{VAR and VAR[1:] + '_'}fp16_{platform}.rknn")


def iou_box(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


for c in cases:
    fpn = [g[f"{c}_fpn{i}"] for i in range(3)]
    geo_in = prepare_geo_inputs(g[f"{c}_boxes_cxcywh"], np.ones(1, np.int64), fpn[2], const, 1)
    geo_mask = np.concatenate([geo_in["box_mask"], np.zeros((1, 1), np.float32)], 1)
    H, W = (1200, 1800) if c.startswith("truck") else (534, 800)
    for src in ("golden geo", "board geo"):
        ge = geo_ref[c] if src == "golden geo" else None
        if ge is None:
            ge = rknn_run(load(f"pcs_geo_k1_{VAR and VAR[1:] + '_'}fp16_{platform}.rknn"), [geo_in[n] for n in GEO_INPUTS])[0]
        x = [fpn[0], fpn[1], fpn[2], const["vision_pos_enc_l2"][0].reshape(256, -1).T[:, None, :],
             const["language_features"], const["language_mask"], ge, geo_mask]
        out = rknn_run(rk, x)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter(); out = rknn_run(rk, x); ts.append((time.perf_counter() - t0) * 1e3)
        logits, boxes, presence = out[0], out[1], out[2]
        probs, keep = scores_and_select(logits, presence, 0.3)
        rp, rk_ = scores_and_select(g[f"{c}_ref_pred_logits"], g[f"{c}_ref_presence_logit_dec"], 0.3)
        b = boxes[0]; xy = np.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H,
                                     (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], 1)
        rb = g[f"{c}_ref_pred_boxes"][0]; rxy = np.stack([(rb[:, 0] - rb[:, 2] / 2) * W, (rb[:, 1] - rb[:, 3] / 2) * H,
                                                          (rb[:, 0] + rb[:, 2] / 2) * W, (rb[:, 1] + rb[:, 3] / 2) * H], 1)
        used, m = set(), 0
        for j in rk_:
            bj = max((q for q in range(len(keep)) if q not in used), key=lambda q: iou_box(rxy[j], xy[keep[q]]), default=None)
            if bj is not None and iou_box(rxy[rk_[list(rk_).index(j)]], xy[keep[bj]]) >= 0.5:
                used.add(bj); m += 1
        print(f"HEAD {c:13s} [{src:9s}] ref={len(rk_)} matched={m} extra={len(keep) - m} "
              f"score_err={float(np.abs(probs - rp).max()):.4f} box_err={float(np.abs(boxes - g[f'{c}_ref_pred_boxes']).max()):.2e} "
              f"geo_rel={rel(ge, geo_ref[c]):.4f} grounding mean={np.mean(ts):.0f}ms min={np.min(ts):.0f}ms", flush=True)
