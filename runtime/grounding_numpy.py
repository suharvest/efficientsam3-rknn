#!/usr/bin/env python3
"""Pure-numpy host/board helpers for the exported grounding graphs.

  - roi_crop: numpy replica of torchvision.ops.roi_align (aligned=False,
    sampling_ratio=-1 -> ceil(bin) grid, bilinear, average over the grid) on the
    LayerNorm-ed last FPN level, exactly what SequenceGeometryEncoder._encode_boxes
    feeds to boxes_pool_project.
  - layer_norm_channels: geometry_encoder.img_pre_norm applied per spatial position.
  - masks_from_embeds: einsum("bqc,bchw->bqhw") equivalent of
    MaskPredictor.forward + sigmoid/threshold (bit-exact reordering of float ops).
Only numpy; shared by the host verifier and the board runtime.
"""
import numpy as np


def load_constants(path):
    """grounding_const.npz -> dict of float32 arrays."""
    z = np.load(path)
    return {k: z[k] for k in z.files}


def layer_norm_channels(feat, weight, bias, eps=1e-5):
    """(1,C,H,W) -> LayerNorm over C at every spatial position."""
    x = feat[0]  # (C,H,W)
    mu = x.mean(axis=0, keepdims=True)
    var = x.var(axis=0, keepdims=True)
    x = (x - mu) / np.sqrt(var + eps)
    return (x * weight[:, None, None] + bias[:, None, None])[None].astype(np.float32)


def roi_crop(feat, boxes_cxcywh, out_size=7):
    """feat (1,C,H,W) (LN-ed fpn2), boxes (K,4) normalized cxcywh
    -> (K,C,out_size,out_size), replicating torchvision roi_align defaults."""
    _, c, h, w = feat.shape
    boxes = np.asarray(boxes_cxcywh, np.float64)
    xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                     boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
    xyxy *= np.array([w, h, w, h], np.float64)
    out = np.zeros((len(boxes), c, out_size, out_size), np.float32)
    for bi, (x1, y1, x2, y2) in enumerate(xyxy):
        roi_w, roi_h = x2 - x1, y2 - y1
        bin_w, bin_h = roi_w / out_size, roi_h / out_size
        grid_w = int(np.ceil(bin_w))  # sampling_ratio=-1
        grid_h = int(np.ceil(bin_h))
        for ph in range(out_size):
            for pw in range(out_size):
                acc = np.zeros(c, np.float64)
                for iy in range(grid_h):
                    yy = y1 + ph * bin_h + (iy + 0.5) * bin_h / grid_h
                    for ix in range(grid_w):
                        xx = x1 + pw * bin_w + (ix + 0.5) * bin_w / grid_w
                        acc += _bilinear(feat[0], yy, xx)
                out[bi, :, ph, pw] = (acc / (grid_h * grid_w)).astype(np.float32)
    return out


def _bilinear(img, y, x):
    """img (C,H,W); sample at float (y,x), zero outside (roi_align semantics)."""
    h, w = img.shape[1:]
    if y < -1.0 or y > h or x < -1.0 or x > w:
        return np.zeros(img.shape[0], np.float64)
    y = max(y, 0.0)
    x = max(x, 0.0)
    y0, x0 = int(y), int(x)
    y1 = min(y0 + 1, h - 1)
    x1 = min(x0 + 1, w - 1)
    dy, dx = y - y0, x - x0
    return ((1 - dy) * (1 - dx) * img[:, y0, x0] + (1 - dy) * dx * img[:, y0, x1]
            + dy * (1 - dx) * img[:, y1, x0] + dy * dx * img[:, y1, x1])


def masks_from_embeds(mask_embeds, pixel_embeds):
    """(Q,C) x (1,C,H,W) -> (Q,H,W) mask logits (MaskPredictor einsum)."""
    return np.einsum("qc,chw->qhw", mask_embeds.astype(np.float32),
                     pixel_embeds[0].astype(np.float32))


def prepare_geo_inputs(boxes_cxcywh, labels, fpn2, const, k_slots):
    """Build geo-graph inputs for `k_slots` box slots (pad -> mask=1).

    boxes_cxcywh: (K,4) normalized; labels: (K,) 0/1; fpn2: (1,256,72,72) raw.
    Returns dict(roi, boxes, labels, box_mask, mem, mem_pos).
    """
    k = len(boxes_cxcywh)
    assert k <= k_slots
    feat_ln = layer_norm_channels(fpn2, const["geo_ln_weight"], const["geo_ln_bias"])
    pad = k_slots - k
    dummy = np.array([[0.5, 0.5, 0.1, 0.1]], np.float32)  # masked out downstream
    boxes_pad = np.concatenate([boxes_cxcywh, np.repeat(dummy, pad, 0)])
    labels_pad = np.concatenate([labels, np.zeros(pad, np.int64)]).astype(np.int64)
    box_mask = np.array([[0.0] * k + [1.0] * pad], np.float32)
    roi = roi_crop(feat_ln, boxes_pad, out_size=7)
    mem = fpn2[0].reshape(256, -1).T[:, None, :]  # (5184,1,256), flatten(2).permute(2,0,1)
    mem_pos = const["vision_pos_enc_l2"][0].reshape(256, -1).T[:, None, :]
    return dict(roi=roi.astype(np.float32), boxes=boxes_pad.astype(np.float32),
                labels=labels_pad, box_mask=box_mask, mem=mem.astype(np.float32),
                mem_pos=mem_pos.astype(np.float32))


def scores_and_select(pred_logits, presence, threshold):
    """Processor post: probs = sigmoid(logits)*sigmoid(presence); keep > threshold."""
    probs = 1 / (1 + np.exp(-pred_logits[0, :, 0])) * (1 / (1 + np.exp(-presence[0, 0])))
    keep = probs > threshold
    return probs, np.where(keep)[0]
