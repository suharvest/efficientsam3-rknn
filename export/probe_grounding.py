#!/usr/bin/env python3
"""Probe forward_grounding internals on EV-M geo_ft: shapes of text consts, geo
encoder I/O, encoder/decoder I/O, segmentation head intermediates."""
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
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

CKPT = os.path.join(ROOT, "weights", "efficient_sam3_efficientvit_m_geo_ft.pt")
model = build_model(CKPT, backbone_type="efficientvit", model_name="b1",
                    enable_inst_interactivity=False, exported_prefixes=())

geo = model.geometry_encoder
print("geo encoder:", type(geo).__name__, "roi_size", geo.roi_size,
      "encode_layers", len(geo.encode) if geo.encode else 0,
      "cls", geo.cls_embed is not None, "final_proj", geo.final_proj is not None)
print("img_pre_norm:", geo.img_pre_norm)
print("boxes:", geo.boxes_direct_project is not None, geo.boxes_pool_project, geo.boxes_pos_enc_project)
print("label_embed:", geo.label_embed)
print("pos_enc:", geo.pos_enc)
enc = model.transformer.encoder
dec = model.transformer.decoder
print("encoder:", type(enc).__name__, "layers", len(enc.layers), "num_feature_levels", model.num_feature_levels)
print("decoder:", type(dec).__name__, "layers", len(dec.layers), "num_queries", dec.num_queries if hasattr(dec, "num_queries") else "?",
      "dac", dec.dac, "presence", dec.presence_token if hasattr(dec, "presence_token") else "?")
print("o2m_mask_predict", model.o2m_mask_predict, "use_dot_prod_scoring", model.use_dot_prod_scoring)
print("supervise_joint_box_scores", model.supervise_joint_box_scores)
print("seg head:", type(model.segmentation_head).__name__)
sh = model.segmentation_head
print("  presence_head", sh.presence_head, "cross_attend_prompt", sh.cross_attend_prompt is not None,
      "pixel_decoder stages", sh.pixel_decoder.num_upsampling_stages, "shared", sh.pixel_decoder.shared_conv)

img = Image.open(os.path.join(ROOT, "upstream/sam3/assets/images", "groceries.jpg")).convert("RGB")
W, H = img.size
proc = Sam3Processor(model, confidence_threshold=0.3)
state = proc.set_image(img)
bo = state["backbone_out"]
for k, v in bo.items():
    if torch.is_tensor(v):
        print(f"bo.{k}: {tuple(v.shape)} {v.dtype}")
    elif isinstance(v, list):
        print(f"bo.{k}: list[{[tuple(x.shape) if torch.is_tensor(x) else x for x in v]}]")

txt = model.backbone.forward_text(["visual"], device="cpu")
for k, v in txt.items():
    print(f"text.{k}: {tuple(v.shape)} {v.dtype}")
np.savez(os.path.join(ROOT, "models", "grounding_text_probe.npz"),
         **{k: v.detach().float().numpy() for k, v in txt.items()})

box = [375, 205, 445, 335]
cx, cy, bw, bh = (box[0]+box[2])/2/W, (box[1]+box[3])/2/H, (box[2]-box[0])/W, (box[3]-box[1])/H

captured = {}
orig_geo_fwd = geo.forward
def geo_spy(geo_prompt, img_feats, img_sizes, img_pos_embeds=None):
    out = orig_geo_fwd(geo_prompt=geo_prompt, img_feats=img_feats,
                       img_sizes=img_sizes, img_pos_embeds=img_pos_embeds)
    captured["geo"] = (geo_prompt, [x.shape for x in img_feats], img_sizes, out)
    return out
geo.forward = geo_spy

t0 = time.time()
state = proc.add_geometric_prompt([cx, cy, bw, bh], True, state)
print(f"forward_grounding {time.time()-t0:.2f}s, {len(state['scores'])} instances, scores={np.round(np.sort(state['scores'].numpy())[::-1],3)}")

gp, feat_shapes, sizes, (geof, geom) = captured["geo"]
print("geo in feats:", feat_shapes, "sizes:", sizes)
print("geo out: embeds", tuple(geof.shape), "mask", tuple(geom.shape), geom.dtype)
print("prompt boxes:", gp.box_embeddings.shape, "labels:", gp.box_labels.flatten().tolist(),
      "points:", gp.point_embeddings.shape if gp.point_embeddings is not None else None)
print("box_mask:", gp.box_mask.flatten().tolist() if gp.box_mask is not None else None)

out_keys = {}
orig_fg = model.forward_grounding
def fg_spy(backbone_out, find_input, geometric_prompt, find_target):
    out = orig_fg(backbone_out=backbone_out, find_input=find_input,
                  geometric_prompt=geometric_prompt, find_target=find_target)
    out_keys.update({k: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__)
                     for k, v in out.items()})
    ehs = out["encoder_hidden_states"]
    print("encoder_hidden_states:", tuple(ehs.shape))
    return out
model.forward_grounding = fg_spy
proc.reset_all_prompts(state)
state = proc.add_geometric_prompt([cx, cy, bw, bh], True, state)
print("out:", out_keys)
print("find_stage:", proc.find_stage)
