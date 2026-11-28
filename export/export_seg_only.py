#!/usr/bin/env python3
"""Export the segmentation head alone (timing probe): prompt + encoder memory + fpn0/fpn1 -> pixel_embeds.
usage: export_seg_only.py"""
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))
from es3_wrappers import build_model  # noqa: E402
from export_sam1 import export_dynamo_opset17  # noqa: E402
from fold_constants import fold  # noqa: E402


class SegOnly(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.seg = m.segmentation_head

    def forward(self, prompt, ehs, fpn0, fpn1):
        t2 = self.seg.cross_attn_norm(ehs)
        t2 = self.seg.cross_attend_prompt(query=t2, key=prompt, value=prompt, key_padding_mask=None)[0]
        ehs = t2 + ehs
        enc_vis = ehs.permute(1, 2, 0).reshape(1, 256, 36, 36)
        enc_vis = torch.nn.functional.interpolate(enc_vis, scale_factor=2, mode="bilinear", align_corners=False)
        pixel = self.seg.pixel_decoder([fpn0, fpn1, enc_vis])
        return self.seg.instance_seg_head(pixel)


m = build_model(os.path.join(ROOT, "weights", "efficient_sam3_efficientvit_m_geo_ft.pt"), backbone_type="efficientvit",
                model_name="b1", enable_inst_interactivity=False, exported_prefixes=("segmentation_head.",)).eval()
seg = SegOnly(m).eval()
with torch.no_grad():
    y = seg(torch.zeros(5, 1, 256), torch.zeros(1296, 1, 256), torch.zeros(1, 256, 288, 288), torch.zeros(1, 256, 144, 144))
print("pixel_embeds", tuple(y.shape))
export_dynamo_opset17(seg, (torch.zeros(5, 1, 256), torch.zeros(1296, 1, 256), torch.zeros(1, 256, 288, 288), torch.zeros(1, 256, 144, 144)),
                      os.path.join(ROOT, "models", "st_seg.onnx"), input_names=["prompt", "ehs", "fpn0", "fpn1"],
                      output_names=["pixel_embeds"])
fold(os.path.join(ROOT, "models", "st_seg.onnx"), os.path.join(ROOT, "models", "st_seg.onnx"), scale_attn=False)
