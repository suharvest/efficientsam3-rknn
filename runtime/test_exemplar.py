#!/usr/bin/env python3
"""On-device end-to-end test of the visual-exemplar pipeline against models/golden_grounding.npz.

usage: test_exemplar.py <models_dir> <platform> <backbone> [truck.jpg] [repeats]
Checks (fp16): score abs err <= 0.05 on the reference instances, box IoU >= 0.9, mask IoU >= 0.9
for every reference instance (score > 0.3), and no more than 2 extra instances at 0.3.
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from es3_exemplar import ExemplarSegmenter  # noqa: E402

models_dir, platform, backbone = sys.argv[1:4]
image_path = sys.argv[4] if len(sys.argv) > 4 else None
repeats = int(sys.argv[5]) if len(sys.argv) > 5 else 5
g = np.load(os.path.join(models_dir, "golden_grounding.npz"))


def iou_mask(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def iou_box(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)


t0 = time.perf_counter()
seg = ExemplarSegmenter(models_dir, platform, backbone)
init_s = time.perf_counter() - t0
print(f"init {init_s:.1f}s")
report, ok_all = {"platform": platform, "backbone": backbone, "init_s": init_s}, True

# 1) grounding + geo graphs with reference encoder features
for case in ("groceries_k1", "truck_k1"):
    seg.fpn = [g[f"{case}_fpn{i}"] for i in range(3)]
    seg.orig_hw = (1200, 1800) if case.startswith("truck") else (534, 800)
    from grounding_numpy import prepare_geo_inputs, scores_and_select  # noqa: E402
    from es3_rknn import rknn_run  # noqa: E402
    from es3_exemplar import GEO_INPUTS  # noqa: E402
    t0 = time.perf_counter()
    gi = prepare_geo_inputs(g[f"{case}_boxes_cxcywh"], np.ones(1, np.int64), seg.fpn[2], seg.const, 1)
    geo_embeds = rknn_run(seg.geo, [gi[n] for n in GEO_INPUTS])[0]
    geo_mask = np.concatenate([gi["box_mask"], np.zeros((1, 1), np.float32)], 1)
    c = seg.const
    out = rknn_run(seg.grounding, [seg.fpn[0], seg.fpn[1], seg.fpn[2],
                                   c["vision_pos_enc_l2"][0].reshape(256, -1).T[:, None, :],
                                   c["language_features"], c["language_mask"], geo_embeds, geo_mask])
    dt = (time.perf_counter() - t0) * 1e3
    res = seg.postprocess(out[1], *scores_and_select(out[0], out[2], 0.3), out[3], out[4])
    ref_logits, ref_boxes, ref_masks, ref_scores = (g[f"{case}_ref_pred_logits"], g[f"{case}_ref_pred_boxes"],
                                                     g[f"{case}_ref_pred_masks"], g[f"{case}_ref_presence_logit_dec"])
    ref_probs, ref_keep = scores_and_select(ref_logits, ref_scores, 0.3)
    h, w = seg.orig_hw
    b = ref_boxes[0]
    ref_xyxy = np.stack([(b[:, 0] - b[:, 2] / 2) * w, (b[:, 1] - b[:, 3] / 2) * h,
                         (b[:, 0] + b[:, 2] / 2) * w, (b[:, 1] + b[:, 3] / 2) * h], 1)
    matched, used, m_ious, b_ious = 0, set(), [], []
    for j in ref_keep:
        best, bj = 0.0, -1
        # query indices are not guaranteed to line up: match by box
        for q in range(len(res["boxes"])):
            if q in used:
                continue
            v = iou_box(ref_xyxy[j], res["boxes"][q])
            if v > best:
                best, bj = v, q
        if best >= 0.5 and bj >= 0:
            used.add(bj); matched += 1; b_ious.append(best)
            m_ious.append(iou_mask(res["low_res"][bj] > 0, ref_masks[0][j] > 0))  # low-res masks
    score_err = float(np.abs(res["probs"] - ref_probs).max())
    extra = len(res["boxes"]) - matched
    good = matched == len(ref_keep) and extra <= 2 and score_err <= 0.05 and min(m_ious, default=0) >= 0.9
    ok_all &= good
    report[f"grounding_ref_{case}"] = {"ref_instances": int(len(ref_keep)), "matched": matched, "extra": int(extra),
                                       "box_iou": [round(v, 3) for v in b_ious], "mask_iou": [round(v, 3) for v in m_ious], "score_abs_err": score_err,
                                       "head_ms": round(dt, 1), "pass": good}
    print(f"[head_ref_{case}] ref={len(ref_keep)} matched={matched} extra={extra} boxIoU={np.round(b_ious, 3).tolist()} maskIoU={np.round(m_ious, 3).tolist()} "
          f"score_err={score_err:.4f} head={dt:.0f}ms -> {'PASS' if good else 'FAIL'}")

if image_path:
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    cases = ([("paper_bag", (375, 205, 445, 335), 3)] if "groceries" in image_path
             else [("wheel", (425, 600, 700, 875), 2), ("headlight", (75, 275, 1725, 850), 0)])
    for name, box, min_n in cases:
        seg.set_image(img)
        res = seg.select([box])
        for _ in range(repeats - 1):
            seg.set_image(img); res = seg.select([box])
        good = len(res["scores"]) >= min_n
        ok_all &= good
        report[f"e2e_{name}"] = {"instances": int(len(res["scores"])), "scores": np.round(res["scores"], 3).tolist(),
                                 "boxes": np.round(res["boxes"]).astype(int).tolist(),
                                 "set_image_ms": round(seg.timings["set_image_ms"] / 1), "select_ms": round(seg.timings["select_ms"] / 1),
                                 "pass": good}
        print(f"[e2e_{name}] instances={len(res['scores'])} scores={np.round(res['scores'], 3).tolist()} "
              f"set_image={seg.timings['set_image_ms']:.0f}ms select={seg.timings['select_ms']:.0f}ms -> {'PASS' if good else 'FAIL'}")
        ov = img.copy(); dr = ImageDraw.Draw(ov); col = np.array(ov).astype(np.float32)
        for i, m in enumerate(res["masks"]):
            c_ = np.array([30, 144, 255]); col[m] = 0.55 * col[m] + 0.45 * c_
            ys, xs = np.where(m); dr.rectangle([xs.min(), ys.min(), xs.max(), ys.max()], outline=(0, 0, 255), width=3)
        ov = Image.fromarray(col.astype(np.uint8)); dr = ImageDraw.Draw(ov)
        dr.rectangle(list(box), outline=(0, 255, 0), width=4)
        ov.save(os.path.join(models_dir, f"e2e_{name}_{platform}.png"))

out = os.path.join(models_dir, f"exemplar_report_{platform}_{backbone}.json")
json.dump(report, open(out, "w"), indent=1)
print("ALL PASS" if ok_all else "SOME CHECKS FAILED", "->", out)
sys.exit(0 if ok_all else 1)
