#!/usr/bin/env python3
"""Export the transformer decoder alone (timing probe), same call as GroundingWrapper.forward
for the single-level 36x36 case: inputs memory, pos_embed, prompt -> hs[-1], ref_boxes[-1], presence.
usage: export_dec_only.py"""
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


class DecOnly(nn.Module):
    def __init__(self, m, side):
        super().__init__()
        self.dec = m.transformer.decoder
        self.register_buffer("lsi", torch.zeros(1, dtype=torch.long))
        self.register_buffer("shapes", torch.tensor([[side, side]], dtype=torch.long))
        self.register_buffer("vr", torch.ones(1, 1, 2))

    def forward(self, memory, pos_embed, prompt):
        tgt = self.dec.query_embed.weight.unsqueeze(1).repeat(1, 1, 1)
        hs, ref_boxes, pres_out, _ = self.dec(
            tgt=tgt, memory=memory, memory_key_padding_mask=None, pos=pos_embed,
            reference_boxes=None, level_start_index=self.lsi, spatial_shapes=self.shapes,
            valid_ratios=self.vr, tgt_mask=None, memory_text=prompt, text_attention_mask=None,
            apply_dac=False)
        return hs[-1], ref_boxes[-1], pres_out[:, -1]


m = build_model(os.path.join(ROOT, "weights", "efficient_sam3_efficientvit_m_geo_ft.pt"), backbone_type="efficientvit",
                model_name="b1", enable_inst_interactivity=False, exported_prefixes=("transformer.",)).eval()
dec = DecOnly(m, 36).eval()
args = (torch.zeros(1296, 1, 256), torch.zeros(1296, 1, 256), torch.zeros(5, 1, 256))
with torch.no_grad():
    y = dec(*args)
print("outputs", [tuple(t.shape) for t in y])
export_dynamo_opset17(dec, args, os.path.join(ROOT, "models", "st_decoder.onnx"),
                      input_names=["memory", "pos_embed", "prompt"], output_names=["hs", "ref_boxes", "presence"])
fold(os.path.join(ROOT, "models", "st_decoder.onnx"), os.path.join(ROOT, "models", "st_decoder.onnx"), scale_attn=False)
