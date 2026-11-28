#!/usr/bin/env python3
"""Export the image encoder of the visual-exemplar (PCS) path to ONNX, for any student backbone.

usage: export_pcs_encoder.py <backbone_type> <model_name> <checkpoint> <tag>
  -> models/pcs_encoder_<tag>.onnx

Graph: image (1,3,1008,1008) -> the 3 FPN maps (1,256,288,288), (1,256,144,144),
(1,256,72,72) [`backbone.forward_image`]. The last one is also `vision_features`.
`vision_pos_enc` is constant (no image dependence) and is not part of the graph.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(16)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))

from export_sam1 import MODELS, export_dynamo_opset17  # noqa: E402
from es3_wrappers import EXPORTED_PATH_PREFIXES, build_model  # noqa: E402

backbone, model_name, ckpt, tag = sys.argv[1:5]


class PcsImageEncoder(nn.Module):
    """image -> (vision_features, fpn0, fpn1, fpn2); calls upstream backbone.forward_image."""

    def __init__(self, sam3_model):
        super().__init__()
        self.backbone = sam3_model.backbone

    def forward(self, image):
        # vision_features is the same tensor as backbone_fpn[2] (verified on host);
        # listing a tensor twice as graph output crashes librknnrt, so return it once.
        fpn = self.backbone.forward_image(image)["backbone_fpn"]
        return fpn[0], fpn[1], fpn[2]


# Only the vision encoder runs in this graph; the interactive branch is not built.
ENC_PREFIXES = ("backbone.vision_backbone.",)
model = build_model(ckpt, backbone_type=backbone, model_name=model_name,
                    enable_inst_interactivity=False, exported_prefixes=ENC_PREFIXES)
enc = PcsImageEncoder(model).eval()

image = torch.zeros(1, 3, 1008, 1008)
t0 = time.time()
with torch.no_grad():
    outs = enc(image)
print("shapes:", [tuple(o.shape) for o in outs], f"{time.time()-t0:.1f}s")
t0 = time.time()
export_dynamo_opset17(
    enc, (image,), os.path.join(MODELS, f"pcs_encoder_{tag}.onnx"),
    input_names=["image"],
    output_names=["fpn0", "fpn1", "fpn2"],
)
print(f"export {time.time()-t0:.1f}s")
