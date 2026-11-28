#!/usr/bin/env python3
"""Verify pcs_geo_k{K} + pcs_grounding_k{K} ONNX against PyTorch forward_grounding.

Cases: groceries.jpg box (375,205,445,335) K=1; truck.jpg tire box
(425,600,700,875) K=1; groceries with two positive boxes K=2; K=2 graph with the
second slot masked vs the K=1 baseline. Criteria: logits <=0.05, boxes <=0.005,
presence <=0.05, top-5 mask IoU >=0.98. Writes models/golden_grounding.npz.
"""
import argparse
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))
sys.path.insert(0, os.path.join(ROOT, "runtime"))
torch.set_num_threads(16)
torch.manual_seed(0)
np.random.seed(0)

from es3_wrappers import build_model  # noqa: E402
from grounding_numpy import (layer_norm_channels, load_constants,  # noqa: E402
                             masks_from_embeds, prepare_geo_inputs, roi_crop)
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

CKPT = os.path.join(ROOT, "weights", "efficient_sam3_efficientvit_m_geo_ft.pt")
PREFIXES = ("transformer.", "geometry_encoder.", "dot_prod_scoring.", "segmentation_head.")
ap = argparse.ArgumentParser()
ap.add_argument("--pool", type=int, default=1,
                help="avg-pool factor for the 72x72 token map (2 -> 36x36)")
ap.add_argument("--compact", action="store_true",
                help="verify the maskless K=1 compact graphs (reference unchanged)")
ARGS = ap.parse_args()
POOL = ARGS.pool
COMPACT = ARGS.compact
SUFFIX = f"_p{POOL}" if POOL != 1 else ""
if COMPACT:
    SUFFIX += "c"
GOLDEN = (f"golden_grounding{SUFFIX}.npz" if COMPACT or POOL == 2 else
          "golden_grounding.npz")
CASES = [
    ("groceries_k1", "groceries.jpg", [(375, 205, 445, 335)], 1),
    ("truck_k1", "truck.jpg", [(425, 600, 700, 875)], 1),
    ("groceries_k2", "groceries.jpg", [(375, 205, 445, 335), (620, 320, 690, 420)], 2),
    ("groceries_k2_masked", "groceries.jpg", [(375, 205, 445, 335)], 2),
    ("groceries_k3", "groceries.jpg",
     [(375, 205, 445, 335), (620, 320, 690, 420), (500, 400, 570, 480)], 3),
]
# compact: K=1 only; assets dir has just 3 images, so the 3rd/4th cases use two
# different exemplar boxes on test_image.jpg (kids on a basketball court).
CASES_COMPACT = [
    ("groceries_k1", "groceries.jpg", [(375, 205, 445, 335)], 1),
    ("truck_k1", "truck.jpg", [(425, 600, 700, 875)], 1),
    ("testimg_kid_k1", "test_image.jpg", [(360, 285, 500, 660)], 1),
    ("testimg_kid2_k1", "test_image.jpg", [(960, 320, 1130, 600)], 1),
]


def pool_seq(mem, h, w, pool):
    """(H*W, B, C) seq-first -> avg_pool2d -> ((H/p)*(W/p), B, C)."""
    x = mem.permute(1, 2, 0).reshape(mem.shape[1], -1, h, w)
    x = F.avg_pool2d(x, pool)
    return x.flatten(2).permute(2, 0, 1)


def patch_model_pool(model, pool):
    """Monkeypatch equivalent of the pooled export: pooled encoder/geo token map;
    encoder_hidden_states upsampled inside _embed_pixels (after the seg-head
    cross-attn + LN, which do not commute with bilinear upsampling), right
    before the NCHW reshape for the pixel decoder."""
    orig_gif = model._get_img_feats
    orig_embed = model.segmentation_head._embed_pixels
    def gif(backbone_out, img_ids):
        bo, feats, pos, sizes = orig_gif(backbone_out, img_ids)
        f2, p2, s2 = [], [], []
        for f, p, (h, w) in zip(feats, pos, sizes):
            f2.append(pool_seq(f, h, w, pool))
            p2.append(pool_seq(p, h, w, pool))
            s2.append((h // pool, w // pool))
        return bo, f2, p2, s2
    def embed(backbone_feats, image_ids, encoder_hidden_states):
        hw = encoder_hidden_states.shape[0]
        s = int(hw ** 0.5)
        x = encoder_hidden_states.permute(1, 2, 0).reshape(
            encoder_hidden_states.shape[1], -1, s, s)
        x = F.interpolate(x, scale_factor=pool, mode="bilinear", align_corners=False)
        encoder_hidden_states = x.flatten(2).permute(2, 0, 1)
        return orig_embed(backbone_feats, image_ids, encoder_hidden_states)
    model._get_img_feats = gif
    model.segmentation_head._embed_pixels = embed
    return orig_gif, orig_embed


def run_baseline(model, proc, img, boxes_px):
    """PyTorch reference: capture forward_grounding outputs."""
    captured = {}
    orig = model.forward_grounding
    def spy(**kw):
        out = orig(**kw)
        captured["out"] = {k: v.detach().clone() for k, v in out.items()
                           if torch.is_tensor(v)}
        return out
    model.forward_grounding = spy
    patched = None
    if POOL > 1:
        patched = patch_model_pool(model, POOL)
    try:
        state = proc.set_image(img)
        W, H = img.size
        for x0, y0, x1, y1 in boxes_px:
            proc.add_geometric_prompt([(x0 + x1) / 2 / W, (y0 + y1) / 2 / H,
                                       (x1 - x0) / W, (y1 - y0) / H], True, state)
    finally:
        model.forward_grounding = orig
        if patched:
            model._get_img_feats = patched[0]
            model.segmentation_head._embed_pixels = patched[1]
    bo = state["backbone_out"]
    fpn = [x.detach().float().numpy() for x in bo["backbone_fpn"]]
    return captured["out"], fpn


def avg_pool_np(x, pool):
    """(1,C,H,W) numpy avg pool (non-overlapping)."""
    n, c, h, w = x.shape
    return x.reshape(n, c, h // pool, pool, w // pool, pool).mean(
        axis=(3, 5)).astype(np.float32)


def run_onnx(sess_geo, sess_gr, fpn, boxes_cxcywh, const, k_slots):
    gi = prepare_geo_inputs(boxes_cxcywh, np.ones(len(boxes_cxcywh), np.int64),
                            fpn[2], const, k_slots)
    if POOL > 1:
        # reference RoIAlign runs on the pooled LN(fpn2) map; mem/mem_pos stay
        # unpooled (the graph pools them internally).
        pooled_ln = layer_norm_channels(avg_pool_np(fpn[2], POOL),
                                        const["geo_ln_weight"], const["geo_ln_bias"])
        gi["roi"] = roi_crop(pooled_ln, gi["boxes"], out_size=7).astype(np.float32)
    geo_embeds = sess_geo.run(["geo_embeds"], gi)[0]
    inp = {"fpn0": fpn[0], "fpn1": fpn[1], "fpn2": fpn[2],
           "img_pos": const["vision_pos_enc_l2"][0].reshape(256, -1).T[:, None, :]}
    if COMPACT:
        inp["txt_feats"] = const["language_features_valid"]
        inp["geo_embeds"] = geo_embeds
    else:
        inp["txt_feats"] = const["language_features"]
        inp["txt_mask"] = const["language_mask"]
        inp["geo_embeds"] = geo_embeds
        inp["geo_mask"] = np.concatenate([gi["box_mask"],
                                          np.zeros((1, 1), np.float32)], 1)
    out = sess_gr.run(["pred_logits", "pred_boxes", "presence", "mask_embeds",
                       "pixel_embeds"], inp)
    return out, geo_embeds


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / max(union, 1)


def check_case(name, ref, onnx_out, golden):
    logits, boxes, presence, mask_emb, pix = onnx_out
    e_log = np.abs(logits - ref["pred_logits"].numpy()).max()
    e_box = np.abs(boxes - ref["pred_boxes"].numpy()).max()
    e_pre = np.abs(presence - ref["presence_logit_dec"].numpy()).max()
    probs = 1 / (1 + np.exp(-ref["pred_logits"].numpy()[0, :, 0]))
    probs = probs * (1 / (1 + np.exp(-ref["presence_logit_dec"].numpy()[0, 0])))
    top5 = np.argsort(probs)[::-1][:5]
    ref_masks = ref["pred_masks"].numpy()[0]
    onnx_masks = masks_from_embeds(onnx_out[3], onnx_out[4])
    ious = [mask_iou(onnx_masks[q] > 0, ref_masks[q] > 0) for q in top5]
    ok = e_log <= 0.05 and e_box <= 0.005 and e_pre <= 0.05 and min(ious) >= 0.98
    print(f"[{name}] logits_err={e_log:.2e} boxes_err={e_box:.2e} "
          f"presence_err={e_pre:.2e} top5_mask_IoU={np.round(ious, 4)} "
          f"-> {'PASS' if ok else 'FAIL'}")
    golden[name] = dict(logits_err=e_log, boxes_err=e_box, ious=ious)
    return ok


def main():
    model = build_model(CKPT, backbone_type="efficientvit", model_name="b1",
                        enable_inst_interactivity=False, exported_prefixes=PREFIXES)
    proc = Sam3Processor(model, confidence_threshold=0.3)
    const = load_constants(os.path.join(ROOT, "models", "grounding_const.npz"))
    ks = (1,) if COMPACT else (1, 2, 3)
    sess = {k: (ort.InferenceSession(os.path.join(ROOT, "models", f"pcs_geo_k{k}{SUFFIX}.onnx")),
                ort.InferenceSession(os.path.join(ROOT, "models", f"pcs_grounding_k{k}{SUFFIX}.onnx")))
            for k in ks}
    golden = {}
    save = {}
    baselines = {}
    passed = []
    for name, img_name, boxes_px, k in (CASES_COMPACT if COMPACT else CASES):
        img = Image.open(os.path.join(ROOT, "upstream/sam3/assets/images", img_name)).convert("RGB")
        ref, fpn = run_baseline(model, proc, img, boxes_px)
        W, H = img.size
        boxes = np.array([[(x0 + x1) / 2 / W, (y0 + y1) / 2 / H,
                           (x1 - x0) / W, (y1 - y0) / H] for x0, y0, x1, y1 in boxes_px],
                         np.float32)
        onnx_out, geo_embeds = run_onnx(*sess[k], fpn, boxes, const, k)
        save[f"{name}_geo_ref"] = geo_embeds  # board-side reference
        if name.endswith("_masked"):
            ref = baselines["groceries_k1"]  # padded slot must not change anything
        elif k == 1:
            baselines[name] = ref
        passed.append(bool(check_case(name, ref, onnx_out, golden)))
        for i, f in enumerate(fpn):
            save[f"{name}_fpn{i}"] = f
        save[f"{name}_boxes_cxcywh"] = boxes
        for key in ("pred_logits", "pred_boxes", "pred_masks", "presence_logit_dec"):
            save[f"{name}_ref_{key}"] = ref[key].numpy()
    np.savez(os.path.join(ROOT, "models", GOLDEN), **save)
    print(f"saved models/{GOLDEN}")
    print(f"{sum(passed)}/{len(passed)} cases PASS")
    return 0 if passed and all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
