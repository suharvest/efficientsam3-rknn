"""On-device "box one exemplar -> all instances" (EfficientSAM3 visual-exemplar path).

Pipeline (host side in export/export_grounding.py):
  image -> PIL bilinear 1008x1008 -> encoder RKNN -> fpn0/1/2
  exemplar box(es) -> numpy RoIAlign on LN(fpn2) -> geo RKNN -> geo_embeds
  fpn + geo_embeds + constants ("visual" text features, pos-enc) -> grounding RKNN
  -> logits / boxes / presence / mask_embeds / pixel_embeds -> numpy: scores, masks.
"""
import os
import time

import numpy as np
from PIL import Image
from rknnlite.api import RKNNLite

from es3_rknn import logits_to_masks, preprocess, rknn_run
from grounding_numpy import (layer_norm_channels, load_constants, masks_from_embeds,
                             prepare_geo_inputs, roi_crop, scores_and_select)

GEO_INPUTS = ["roi", "boxes", "labels", "box_mask", "mem", "mem_pos"]


def _avg_pool_np(x, pool):
    """(1,C,H,W) non-overlapping average pool."""
    n, c, h, w = x.shape
    return x.reshape(n, c, h // pool, pool, w // pool, pool).mean(axis=(3, 5)).astype(np.float32)


class ExemplarSegmenter:
    def __init__(self, models_dir, platform, backbone="efficientvit", k_slots=1, timings=None,
                 variant=None):
        """variant: None -> pcs_*_k{K}_fp16_*.rknn; "p2c" -> 36x36 maskless graphs
        pcs_geo_k1_p2c / pcs_grounding_k1_p2c (no txt_mask/geo_mask inputs)."""
        self.dir, self.platform, self.k = models_dir, platform, k_slots
        self.variant = variant
        self.pool = 2 if variant and variant.startswith("p2") else 1
        self.compact = bool(variant and variant.endswith("c"))
        tag = f"_{variant}" if variant else ""
        self.const = load_constants(os.path.join(models_dir, "grounding_const.npz"))
        core = RKNNLite.NPU_CORE_0_1_2 if platform == "rk3588" else RKNNLite.NPU_CORE_0
        self.encoder = self._load(models_dir, f"pcs_encoder_{backbone}_fp16_{platform}.rknn", core)
        self.geo = self._load(models_dir, f"pcs_geo_k{k_slots}{tag}_fp16_{platform}.rknn", core)
        self.grounding = self._load(models_dir, f"pcs_grounding_k{k_slots}{tag}_fp16_{platform}.rknn", core)
        self.fpn = None
        self.orig_hw = None
        self.timings = timings if timings is not None else {}

    @staticmethod
    def _load(d, name, core):
        rk = RKNNLite()
        if rk.load_rknn(os.path.join(d, name)) != 0:
            raise RuntimeError(f"load_rknn failed: {name}")
        if rk.init_runtime(core_mask=core) != 0:
            raise RuntimeError(f"init_runtime failed: {name}")
        return rk

    def set_image(self, img):
        """img: PIL RGB or uint8 HxWx3. Returns self; features cached for select()."""
        h, w = (img.shape[:2] if isinstance(img, np.ndarray) else (img.size[1], img.size[0]))
        self.orig_hw = (h, w)
        t0 = time.perf_counter()
        self.fpn = list(rknn_run(self.encoder, [preprocess(img)]))
        self.timings["set_image_ms"] = (time.perf_counter() - t0) * 1e3
        return self

    def select(self, boxes_xyxy, labels=None, threshold=0.3):
        """boxes_xyxy: list of exemplar boxes in original-image pixels (positive unless labels given).
        Returns dict(boxes (N,4) xyxy px, scores (N,), masks (N,H,W) bool, probs (200,))."""
        if self.fpn is None:
            raise RuntimeError("call set_image() first")
        boxes = np.asarray(boxes_xyxy, np.float32).reshape(-1, 4)
        if len(boxes) != self.k:
            raise ValueError(f"{len(boxes)} exemplar boxes, model has {self.k} slot(s)")
        labels = np.ones(len(boxes), np.int64) if labels is None else np.asarray(labels, np.int64)
        h, w = self.orig_hw
        cxcywh = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2 / w, (boxes[:, 1] + boxes[:, 3]) / 2 / h,
                           (boxes[:, 2] - boxes[:, 0]) / w, (boxes[:, 3] - boxes[:, 1]) / h], 1).astype(np.float32)
        t0 = time.perf_counter()
        gi = prepare_geo_inputs(cxcywh, labels, self.fpn[2], self.const, self.k)
        if self.pool > 1:
            # reference RoIAlign runs on the pooled LN(fpn2) map (mem is pooled in-graph)
            pooled_ln = layer_norm_channels(_avg_pool_np(self.fpn[2], self.pool),
                                            self.const["geo_ln_weight"], self.const["geo_ln_bias"])
            gi["roi"] = roi_crop(pooled_ln, gi["boxes"], out_size=7).astype(np.float32)
        # the toolkit drops the unused box_mask input of the compact (K=1, maskless) geo graph
        geo_names = [n for n in GEO_INPUTS if not (self.compact and self.k == 1 and n == "box_mask")]
        geo_embeds = rknn_run(self.geo, [gi[n] for n in geo_names])[0]
        c = self.const
        inputs = [self.fpn[0], self.fpn[1], self.fpn[2],
                  c["vision_pos_enc_l2"][0].reshape(256, -1).T[:, None, :]]
        if self.compact:
            inputs += [c["language_features_valid"], geo_embeds]
        else:
            geo_mask = np.concatenate([gi["box_mask"], np.zeros((1, 1), np.float32)], 1)
            inputs += [c["language_features"], c["language_mask"], geo_embeds, geo_mask]
        out = rknn_run(self.grounding, inputs)
        pred_logits, pred_boxes, presence, mask_embeds, pixel_embeds = out
        self.timings["select_ms"] = (time.perf_counter() - t0) * 1e3
        probs, keep = scores_and_select(pred_logits, presence, threshold)
        return self.postprocess(pred_boxes, probs, keep, mask_embeds, pixel_embeds)

    def postprocess(self, pred_boxes, probs, keep, mask_embeds, pixel_embeds):
        h, w = self.orig_hw
        b = pred_boxes[0]
        cx, cy, bw, bh = b[:, 0] * w, b[:, 1] * h, b[:, 2] * w, b[:, 3] * h
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        masks, low_res = None, None
        if len(keep):
            low_res = masks_from_embeds(mask_embeds[keep], pixel_embeds)  # (N,288,288) logits
            masks = logits_to_masks(low_res[None], (h, w))  # (1,N,288,288) -> (N,H,W)
        return {"boxes": xyxy[keep], "scores": probs[keep], "masks": masks, "probs": probs,
                "boxes_all": xyxy, "low_res": low_res}
