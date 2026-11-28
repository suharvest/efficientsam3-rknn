#!/usr/bin/env python3
"""Export the SAM3 visual-exemplar grounding head (EV-M geo_ft) to static ONNX.

Split (see .tasks/export_grounding.md):
  numpy: "visual" text features, vision_pos_enc, geo LayerNorm params (npz),
         RoIAlign crop from LN(fpn2) (grounding_numpy.roi_crop)
  pcs_geo_k{K}.onnx:       (K,256,7,7) roi + box coords -> geo_embeds (K+1,1,256)
  pcs_grounding_k{K}.onnx: 3-level FPN + text/geo prompt -> pred_logits,
         pred_boxes, presence, mask_embeds (200,256), pixel_embeds (1,256,288,288)
Mask logits = mask_embeds . pixel_embeds in numpy (equivalent to pred_masks).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))
sys.path.insert(0, os.path.join(ROOT, "runtime"))
torch.set_num_threads(16)
torch.manual_seed(0)
np.random.seed(0)

from es3_wrappers import build_model  # noqa: E402
from export_sam1 import export_dynamo_opset17  # noqa: E402
from fold_constants import fold  # noqa: E402
from grounding_numpy import prepare_geo_inputs  # noqa: E402
from grounding_wrappers import GeoEncoderWrapper, GroundingWrapper  # noqa: E402
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

MODELS = os.path.join(ROOT, "models")
CKPT = os.path.join(ROOT, "weights", "efficient_sam3_efficientvit_m_geo_ft.pt")
KS = (1, 2, 3)
# Every module the exported graphs execute (used to fail-closed on missing weights).
PREFIXES = ("transformer.", "geometry_encoder.", "dot_prod_scoring.", "segmentation_head.")
ap = argparse.ArgumentParser()
ap.add_argument("--pool", type=int, default=1,
                help="avg-pool factor for the 72x72 token map (2 -> 36x36)")
ap.add_argument("--compact", action="store_true",
                help="K=1, no padding slots / no key-padding masks anywhere")
ARGS = ap.parse_args()
POOL = ARGS.pool
COMPACT = ARGS.compact
SUFFIX = f"_p{POOL}" if POOL != 1 else ""
if COMPACT:
    SUFFIX += "c"
    KS = (1,)


def collect_constants(model):
    """Text('visual') features, vision_pos_enc level 2, geo img_pre_norm params."""
    img = Image.open(os.path.join(ROOT, "upstream/sam3/assets/images/groceries.jpg")).convert("RGB")
    proc = Sam3Processor(model, confidence_threshold=0.3)
    state = proc.set_image(img)
    bo = state["backbone_out"]
    txt = model.backbone.forward_text(["visual"], device="cpu")
    ln = model.geometry_encoder.img_pre_norm
    lang_feat = txt["language_features"].detach().float().numpy()
    lang_mask = txt["language_mask"].detach().float().numpy()
    valid = lang_mask[0] < 0.5  # 0 = valid token, 1 = padding
    print(f"valid text tokens: {valid.sum()} / {len(valid)}")
    const = {
        "language_features": lang_feat,
        "language_mask": lang_mask,
        "language_features_valid": lang_feat[valid],  # (3,1,256) for --compact
        "vision_pos_enc_l2": bo["vision_pos_enc"][2].detach().float().numpy(),
        "geo_ln_weight": ln.weight.detach().float().numpy(),
        "geo_ln_bias": ln.bias.detach().float().numpy(),
    }
    fpn = [x.detach().float().numpy() for x in bo["backbone_fpn"]]
    print("const:", {k: v.shape for k, v in const.items()})
    np.savez(os.path.join(MODELS, "grounding_const.npz"), **const)
    return const, fpn, proc, state


def sanity_check(model, geo_w, gr_w, const, fpn, proc, state):
    """Wrappers (numpy RoI) vs upstream forward_grounding on groceries, K=1."""
    captured = {}
    orig_geo = model.geometry_encoder.forward
    orig_fg = model.forward_grounding
    def geo_spy(**kw):
        out = orig_geo(**kw)
        captured["geo"] = out
        return out
    def fg_spy(**kw):
        out = orig_fg(**kw)
        captured["out"] = out
        return out
    model.geometry_encoder.forward = geo_spy
    model.forward_grounding = fg_spy
    img = Image.open(os.path.join(ROOT, "upstream/sam3/assets/images/groceries.jpg")).convert("RGB")
    W, H = img.size
    box = np.array([[(375 + 445) / 2 / W, (205 + 335) / 2 / H, 70 / W, 130 / H]], np.float32)
    proc.add_geometric_prompt(list(box[0]), True, state)
    model.geometry_encoder.forward = orig_geo
    model.forward_grounding = orig_fg
    geo_ref, geo_mask_ref = captured["geo"]
    out = captured["out"]

    gi = prepare_geo_inputs(box, np.array([1]), fpn[2], const, k_slots=1)
    with torch.no_grad():
        geo_out = geo_w(*[torch.from_numpy(gi[k]) for k in
                          ("roi", "boxes", "labels", "box_mask", "mem", "mem_pos")])
    print(f"[sanity] geo embeds err: {(geo_out - geo_ref).abs().max().item():.3e}")
    with torch.no_grad():
        outs = gr_w(*[torch.from_numpy(x) for x in fpn],
                    torch.from_numpy(const["vision_pos_enc_l2"]).flatten(2).permute(2, 0, 1),
                    torch.from_numpy(const["language_features"]),
                    geo_ref, torch.from_numpy(const["language_mask"]),
                    torch.zeros(1, 2))
    logits, boxes_p, pres, mask_emb, pix = [o.numpy() for o in outs]
    print(f"[sanity] logits err: {np.abs(logits - out['pred_logits'].numpy()).max():.3e}")
    print(f"[sanity] boxes  err: {np.abs(boxes_p - out['pred_boxes'].numpy()).max():.3e}")
    print(f"[sanity] presence err: {np.abs(pres - out['presence_logit_dec'].numpy()).max():.3e}")
    from grounding_numpy import masks_from_embeds
    masks = masks_from_embeds(mask_emb, pix)
    print(f"[sanity] mask-logit err: {np.abs(masks[None] - out['pred_masks'].numpy()).max():.3e}")
    assert np.abs(logits - out["pred_logits"].numpy()).max() < 1e-4


def main():
    t0 = time.time()
    model = build_model(CKPT, backbone_type="efficientvit", model_name="b1",
                        enable_inst_interactivity=False, exported_prefixes=PREFIXES)
    geo_w = GeoEncoderWrapper(model, pool=POOL, compact=COMPACT).eval()
    gr_w = GroundingWrapper(model, pool=POOL, compact=COMPACT).eval()
    if POOL != 1:
        # decoder boxRPB coord cache is pre-sized for 72x72; the static
        # compilable_stored_size == (H, W) check must hit for torch.export.
        dec = model.transformer.decoder
        side = 72 // POOL
        dec.compilable_cord_cache = dec._get_coords(side, side, device="cpu")
        dec.compilable_stored_size = (side, side)
        dec.coord_cache = {}
    const, fpn, proc, state = collect_constants(model)
    if POOL == 1 and not COMPACT:
        sanity_check(model, geo_w, gr_w, const, fpn, proc, state)
    else:
        print(f"[sanity] skipped (pool={POOL}: reference is the patched upstream "
              "forward, checked by verify_grounding.py)")

    for k in KS:
        t = time.time()
        roi = torch.zeros(k, 256, 7, 7)
        boxes = torch.full((k, 4), 0.5)
        labels = torch.ones(k, dtype=torch.int64)
        box_mask = torch.zeros(1, k)
        mem = torch.zeros(5184, 1, 256)
        export_dynamo_opset17(
            geo_w, (roi, boxes, labels, box_mask, mem, mem.clone()),
            os.path.join(MODELS, f"pcs_geo_k{k}{SUFFIX}.onnx"),
            input_names=["roi", "boxes", "labels", "box_mask", "mem", "mem_pos"],
            output_names=["geo_embeds"])
        fold(os.path.join(MODELS, f"pcs_geo_k{k}{SUFFIX}.onnx"),
             os.path.join(MODELS, f"pcs_geo_k{k}{SUFFIX}.onnx"), scale_attn=False)
        print(f"geo k={k} export {time.time()-t:.1f}s")

        t = time.time()
        fpns = [torch.zeros(1, 256, s, s) for s in (288, 144, 72)]
        img_pos = torch.zeros(5184, 1, 256)
        geo_embeds = torch.zeros(k + 1, 1, 256)
        if COMPACT:
            args = (*fpns, img_pos, torch.zeros(3, 1, 256), geo_embeds)
            names = ["fpn0", "fpn1", "fpn2", "img_pos", "txt_feats", "geo_embeds"]
        else:
            args = (*fpns, img_pos, torch.zeros(32, 1, 256), geo_embeds,
                    torch.zeros(1, 32), torch.zeros(1, k + 1))
            names = ["fpn0", "fpn1", "fpn2", "img_pos", "txt_feats", "geo_embeds",
                     "txt_mask", "geo_mask"]
        export_dynamo_opset17(
            gr_w, args,
            os.path.join(MODELS, f"pcs_grounding_k{k}{SUFFIX}.onnx"),
            input_names=names,
            output_names=["pred_logits", "pred_boxes", "presence",
                          "mask_embeds", "pixel_embeds"])
        fold(os.path.join(MODELS, f"pcs_grounding_k{k}{SUFFIX}.onnx"),
             os.path.join(MODELS, f"pcs_grounding_k{k}{SUFFIX}.onnx"), scale_attn=False)
        print(f"grounding k={k} export {time.time()-t:.1f}s")
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
