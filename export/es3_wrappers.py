#!/usr/bin/env python3
"""Wrappers for exporting the EfficientSAM3 SAM1-task (instance interaction) path.

The wrappers call the real upstream modules (Sam3TrackerBase.forward_image /
_prepare_backbone_features / no_mem_embed, sam_prompt_encoder, sam_mask_decoder);
no upstream code is copied. Upstream refs:
  - sam3/model/sam3_image.py::predict_inst          (lines ~599-636)
  - sam3/model/sam1_task_predictor.py::_predict      (lines ~300-400)
"""
import os

import numpy as np
import torch
import torch.nn as nn

# Fixed prompt layout for the RKNN decoder (static shapes):
#   [obj token] + [box corner 0, box corner 1] + NUM_POINT_SLOTS point slots.
# Absent box corners / points use label -1, which the upstream prompt encoder
# maps to its learned `not_a_point_embed` (sam/prompt_encoder.py::_embed_points),
# the same token it emits when a prompt is absent.
NUM_POINT_SLOTS = 4
NUM_SPARSE = 1 + 2 + NUM_POINT_SLOTS
# Prompt-token counts that get their own decoder graph (obj token + box corners + points).
DECODER_NS = (2, 3, 4, 5, 6, 7, 9)


class Es3ImageEncoder(nn.Module):
    """image (1,3,1008,1008) -> image_embed, high_res_0, high_res_1."""

    def __init__(self, sam3_model):
        super().__init__()
        predictor = sam3_model.inst_interactive_predictor
        # tracker.backbone is None in this build (model_builder.build_tracker is
        # called with with_backbone=False); the vision backbone lives on the
        # image model, as used by Sam3Image.predict_inst via inference_state.
        self.image_backbone = sam3_model.backbone
        self.tracker = predictor.model  # Sam3TrackerBase
        self._bb_feat_sizes = predictor._bb_feat_sizes

    def forward(self, image):
        # mirrors Sam3TrackerBase.forward_image (sam3_tracker_base.py:445-455):
        # SAM3 backbone + precompute conv_s0/conv_s1 projections.
        backbone_out = self.image_backbone.forward_image(image)["sam2_backbone_out"]
        backbone_out["backbone_fpn"][0] = self.tracker.sam_mask_decoder.conv_s0(
            backbone_out["backbone_fpn"][0]
        )
        backbone_out["backbone_fpn"][1] = self.tracker.sam_mask_decoder.conv_s1(
            backbone_out["backbone_fpn"][1]
        )
        _, vision_feats, _, _ = self.tracker._prepare_backbone_features(backbone_out)
        vision_feats[-1] = vision_feats[-1] + self.tracker.no_mem_embed
        feats = [
            feat.permute(1, 2, 0).view(1, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], self._bb_feat_sizes[::-1])
        ][::-1]
        return feats[-1], feats[0], feats[1]


class Es3MaskDecoder(nn.Module):
    """(image_embed, high_res_0, high_res_1, sparse, dense) -> low_res_masks, iou."""

    def __init__(self, sam3_model):
        super().__init__()
        tracker = sam3_model.inst_interactive_predictor.model
        self.decoder = tracker.sam_mask_decoder
        pe = tracker.sam_prompt_encoder.get_dense_pe()
        self.register_buffer("image_pe", pe.detach().clone().contiguous())

    def forward(self, image_embed, high_res_0, high_res_1,
                sparse_prompt_embeddings, dense_prompt_embeddings):
        low_res_masks, iou_predictions, _, _ = self.decoder(
            image_embeddings=image_embed,
            image_pe=self.image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            multimask_output=True,
            repeat_image=False,
            high_res_features=[high_res_0, high_res_1],
        )
        return low_res_masks, iou_predictions


def encode_prompts(sam3_model, point_coords, point_labels, box, orig_hw=None, pad_to_fixed=True):
    """Replicates the prompt-concat logic of SAM3InteractiveImagePredictor._predict
    (sam3/model/sam1_task_predictor.py, the `if boxes is not None:` block) and calls
    the upstream sam_prompt_encoder. Coords are given in original-image pixels;
    orig_hw=(h, w) is used with normalize=True, exactly as predict_inst does.

    Returns (sparse (1,N,256) np.float32, dense (1,256,256,256) np.float32, num_sparse).
    """
    predictor = sam3_model.inst_interactive_predictor
    tracker = predictor.model
    tfm = predictor._transforms
    device = tracker.device
    concat_points = None
    if point_coords is not None:
        coords = torch.as_tensor(point_coords, dtype=torch.float, device=device)
        coords = tfm.transform_coords(coords, normalize=True, orig_hw=orig_hw)
        labels = torch.as_tensor(point_labels, dtype=torch.int, device=device)
        if coords.dim() == 2:
            coords, labels = coords[None, ...], labels[None, ...]
        concat_points = (coords, labels)
    if box is not None:
        boxes = torch.as_tensor(box, dtype=torch.float, device=device)
        if boxes.dim() == 1:
            boxes = boxes[None, :]
        boxes = tfm.transform_boxes(boxes, normalize=True, orig_hw=orig_hw)  # Bx2x2
        box_coords = boxes.reshape(-1, 2, 2)
        box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=device)
        box_labels = box_labels.repeat(boxes.size(0), 1)
        if concat_points is not None:
            concat_points = (
                torch.cat([box_coords, concat_points[0]], dim=1),
                torch.cat([box_labels, concat_points[1]], dim=1),
            )
        else:
            concat_points = (box_coords, box_labels)
    if pad_to_fixed:
        # label -1 -> not_a_point_embed upstream; coordinates are ignored there.
        concat_points = _pad_points(concat_points, 2 + NUM_POINT_SLOTS, device)

    with torch.no_grad():
        sparse, dense = tracker.sam_prompt_encoder(
            points=concat_points, boxes=None, masks=None
        )
    return (
        sparse.detach().float().cpu().numpy(),
        dense.detach().float().cpu().numpy(),
        sparse.shape[1],
    )


def prompt_for_n(model, n_tok):
    """A prompt with exactly `n_tok` sparse tokens (values only matter for export)."""
    pts = np.array([[520, 375], [560, 400], [600, 420], [640, 450], [680, 470],
                    [700, 500], [720, 520], [1125, 625]], np.float32)
    box = np.array([425, 600, 700, 875], np.float32)
    if 3 <= n_tok <= 9:  # box (2 corners) + points
        k = n_tok - 3
        return pts[:k], np.ones(k, np.int32), box
    if n_tok == 2:  # a single point
        return pts[:1], np.ones(1, np.int32), None
    raise ValueError(f"unsupported prompt-token count {n_tok}")


def _pad_points(concat_points, total, device):
    """Pad (coords, labels) with label -1 up to `total` prompt points."""
    if concat_points is None:
        coords = torch.zeros(1, 0, 2, dtype=torch.float, device=device)
        labels = torch.zeros(1, 0, dtype=torch.int, device=device)
    else:
        coords, labels = concat_points
    n = coords.shape[1]
    if n > total:
        raise ValueError(f"{n} prompt points exceed the fixed {total} slots")
    pad = total - n
    if pad == 0:
        return coords, labels
    return (
        torch.cat([coords, torch.zeros(1, pad, 2, dtype=coords.dtype, device=device)], dim=1),
        torch.cat([labels, torch.full((1, pad), -1, dtype=labels.dtype, device=device)], dim=1),
    )


# Every parameter that the exported encoder/decoder graphs execute. A checkpoint
# missing any of these would silently leave random weights in the ONNX.
EXPORTED_PATH_PREFIXES = (
    "backbone.vision_backbone.",
    "inst_interactive_predictor.model.sam_mask_decoder.",
    "inst_interactive_predictor.model.sam_prompt_encoder.",
    "inst_interactive_predictor.model.no_mem_embed",
)


def build_model(checkpoint_path, backbone_type="repvit", model_name="m1.1",
                enable_inst_interactivity=True, exported_prefixes=EXPORTED_PATH_PREFIXES):
    """build_efficientsam3_image_model for a student backbone + fail-closed weight coverage check."""
    import contextlib
    import io

    import torch.nn as nn
    from sam3.model_builder import build_efficientsam3_image_model

    missing = []
    orig = nn.Module.load_state_dict

    def spy(self, state_dict, strict=True, **kw):
        res = orig(self, state_dict, strict=strict, **kw)
        if isinstance(res, tuple) and isinstance(res[0], list):
            missing.extend(res[0])
        return res

    with contextlib.redirect_stdout(io.StringIO()):
        nn.Module.load_state_dict = spy
        try:
            model = build_efficientsam3_image_model(
                enable_inst_interactivity=enable_inst_interactivity, checkpoint_path=checkpoint_path,
                backbone_type=backbone_type, model_name=model_name, device="cpu",
            )
        finally:
            nn.Module.load_state_dict = orig
    model.eval()
    uncovered = sorted(k for k in missing if k.startswith(tuple(exported_prefixes)))
    print(f"checkpoint {os.path.basename(checkpoint_path)} [{backbone_type} {model_name}]: "
          f"missing keys total={len(missing)}, in exported path={len(uncovered)}")
    if uncovered:
        raise SystemExit(f"REFUSING TO EXPORT: {len(uncovered)} exported-path weights are random, "
                         f"e.g. {uncovered[:4]}")
    return model
