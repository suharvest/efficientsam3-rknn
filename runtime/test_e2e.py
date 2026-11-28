#!/usr/bin/env python3
"""End-to-end on-board test: image -> encoder RKNN -> geo -> grounding -> instances,
compared with the host ONNX reference (export/ref_e2e_onnx.py).

usage: test_e2e.py <models_dir> <platform> <backbone> <variant> <images_dir> <ref.json> [repeats]
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from es3_exemplar import ExemplarSegmenter  # noqa: E402

d, platform, backbone, variant, images_dir, ref_json = sys.argv[1:7]
repeats = int(sys.argv[7]) if len(sys.argv) > 7 else 3
ref = json.load(open(ref_json))
t0 = time.perf_counter()
seg = ExemplarSegmenter(d, platform, backbone=backbone, variant=variant)
init = time.perf_counter() - t0
print(f"init {init:.1f}s", flush=True)


def iou(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


ok_all, report = True, {"platform": platform, "backbone": backbone, "variant": variant, "init_s": init}
cache = {}
for key, r in ref.items():
    fn, box = r["image"], r["box"]
    if fn not in cache:
        cache[fn] = (Image.open(os.path.join(images_dir, fn)).convert("RGB"), None)
    img = cache[fn][0]
    ts_img, ts_sel, res = [], [], None
    for _ in range(repeats):
        seg.set_image(img); ts_img.append(seg.timings["set_image_ms"])
        res = seg.select([box]); ts_sel.append(seg.timings["select_ms"])
    used, m, bious = set(), 0, []
    for rb in r["boxes"]:
        cand = [(iou(rb, res["boxes"][q]), q) for q in range(len(res["boxes"])) if q not in used]
        if cand and max(cand)[0] >= 0.5:
            used.add(max(cand)[1]); m += 1; bious.append(max(cand)[0])
    extra = len(res["boxes"]) - m
    good = m == len(r["boxes"]) and extra <= 1
    ok_all &= good
    report[key] = {"ref": len(r["boxes"]), "matched": m, "extra": extra, "box_iou": [round(float(v), 3) for v in bious],
                   "set_image_ms": round(float(np.median(ts_img))), "select_ms": round(float(np.median(ts_sel))),
                   "masks": None if res["masks"] is None else [int(x.sum()) for x in res["masks"]], "pass": good}
    print(f"[{key:24s}] ref={len(r['boxes'])} matched={m} extra={extra} boxIoU={np.round(bious, 3).tolist()} "
          f"| set_image={np.median(ts_img):.0f}ms select={np.median(ts_sel):.0f}ms "
          f"masks px={report[key]['masks']} -> {'PASS' if good else 'FAIL'}", flush=True)
    if res["masks"] is not None and res["masks"].ndim == 3:
        ov = img.copy(); col = np.array(ov).astype(np.float32)
        for mk in res["masks"]:
            col[mk] = 0.55 * col[mk] + 0.45 * np.array([30, 144, 255])
        ov = Image.fromarray(col.astype(np.uint8)); dr = ImageDraw.Draw(ov)
        for b in res["boxes"]:
            dr.rectangle(list(b), outline=(0, 0, 255), width=3)
        dr.rectangle(list(box), outline=(0, 255, 0), width=5)
        ov.save(os.path.join(d, f"e2e_{key.replace(':', '_').replace('.', '_')}_{platform}.png"))
json.dump(report, open(os.path.join(d, f"e2e_report_{platform}_{backbone}_{variant}.json"), "w"), indent=1)
print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
