#!/usr/bin/env python3
"""Fixed-shape wrappers around the upstream SAM3 grounding path (EV-M geo_ft).

Replicates, for batch=1 and K box prompts (no points / no mask prompts):
  - SequenceGeometryEncoder.forward (geometry_encoders.py:744) with the RoIAlign
    crop replaced by a numpy-provided (K,256,7,7) tensor. RoIAlign always runs on
    the *last* FPN level after `img_pre_norm` LayerNorm (img_feats is reassigned
    to `cur_img_feat` before `_encode_boxes` is called), so there is no
    data-dependent level selection.
  - Sam3Image.forward_grounding (sam3_image.py:442): prompt = [text | geo],
    TransformerEncoderFusion (6 layers, num_feature_levels=1 -> only the 72x72
    level), TransformerDecoder (200 queries + presence token), DotProductScoring,
    bbox head, UniversalSegmentationHead (cross_attend_prompt + pixel decoder +
    instance_seg_head + mask_embed MLP).
Mask logits are NOT materialized: the graph returns per-query mask embeddings
(200,256) and the instance pixel embeddings (1,256,288,288); the dot product
`einsum("bqc,bchw->bqhw")` (maskformer_segmentation.py MaskPredictor) is done in
numpy, which is bit-exact reordering of the same float ops.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sam3.model.model_misc import inverse_sigmoid


def pool_seq(mem, pool):
    """(H*W, B, C) seq-first square token map -> avg_pool2d -> ((H/p)^2, B, C).

    pool=1 returns the input unchanged (bit-identical passthrough).
    """
    if pool == 1:
        return mem
    hw = mem.shape[0]
    s = math.isqrt(hw)
    x = mem.permute(1, 2, 0).reshape(mem.shape[1], -1, s, s)
    x = F.avg_pool2d(x, pool)
    return x.flatten(2).permute(2, 0, 1)


class GeoEncoderWrapper(nn.Module):
    """(roi, boxes, labels, box_mask, mem, mem_pos) -> geo_embeds (K+1,1,256).

    roi: (K,256,7,7) numpy-cropped from LN(fpn2); boxes: (K,4) cxcywh normalized;
    labels: (K,) int64 (1=positive); box_mask: (1,K) float, 1.0 = padded slot;
    mem/mem_pos: (5184,1,256) raw fpn2 / vision_pos_enc[-1], seq-first.
    """

    def __init__(self, sam3_model, pool=1, compact=False):
        super().__init__()
        self.geo = sam3_model.geometry_encoder
        self.pool = pool
        self.compact = compact  # K=1 all-valid: no tgt_key_padding_mask

    def forward(self, roi, boxes, labels, box_mask, mem, mem_pos):
        g = self.geo
        k = boxes.shape[0]
        boxes = boxes.unsqueeze(1)  # (K,1,4)
        # _encode_boxes (geometry_encoders.py:655), roi_align output precomputed.
        emb = g.boxes_direct_project(boxes)
        emb = emb + g.boxes_pool_project(roi).view(k, 1, -1)
        cx, cy, w, h = boxes.unbind(-1)
        enc = g.pos_enc.encode_boxes(cx.flatten(), cy.flatten(),
                                     w.flatten(), h.flatten()).view(k, 1, -1)
        emb = emb + g.boxes_pos_enc_project(enc)
        emb = g.label_embed(labels.long().unsqueeze(1)) + emb
        # append the CLS token (concat_padded_sequences with empty points seq)
        cls = g.cls_embed.weight.view(1, 1, -1)
        embeds = torch.cat([emb, cls], dim=0)  # (K+1,1,256)
        if self.compact and k == 1:
            mask = None  # both tokens (box + CLS) valid -> no padding mask
        else:
            mask = torch.cat([box_mask > 0.5,
                              torch.zeros(1, 1, dtype=torch.bool)], dim=1)  # (1,K+1)
        embeds = g.norm(g.final_proj(embeds))
        mem = pool_seq(mem, self.pool)
        mem_pos = pool_seq(mem_pos, self.pool)
        for lay in g.encode:
            embeds = lay(tgt=embeds, memory=mem, tgt_key_padding_mask=mask, pos=mem_pos)
        return g.encode_norm(embeds)


class GroundingWrapper(nn.Module):
    """FPN + prompt embeddings -> logits / boxes / presence / mask intermediates.

    Inputs:
      fpn0 (1,256,288,288), fpn1 (1,256,144,144), fpn2 (1,256,72,72)
      img_pos (5184,1,256): vision_pos_enc[-1] flattened (constant per size, npz)
      txt_feats (32,1,256), txt_mask (1,32) float: constant "visual" text (npz)
      geo_embeds (K+1,1,256), geo_mask (1,K+1) float
    Outputs:
      pred_logits (1,200,1), pred_boxes (1,200,4) cxcywh, presence (1,1),
      mask_embeds (200,256), pixel_embeds (1,256,288,288)
    """

    def __init__(self, sam3_model, pool=1, compact=False):
        super().__init__()
        self.enc = sam3_model.transformer.encoder
        self.dec = sam3_model.transformer.decoder
        self.seg = sam3_model.segmentation_head
        self.score = sam3_model.dot_prod_scoring
        self.pool = pool
        # compact: txt_feats is pre-sliced to the 3 valid tokens, no masks anywhere
        self.compact = compact
        assert not sam3_model.supervise_joint_box_scores
        assert self.seg.presence_head is None and not self.seg.aux_masks

    def forward(self, fpn0, fpn1, fpn2, img_pos, txt_feats, geo_embeds,
                txt_mask=None, geo_mask=None):
        side = 72 // self.pool
        if self.pool == 1:
            src = fpn2.flatten(2).permute(2, 0, 1)  # (5184,1,256)
            src_pos = img_pos
        else:
            src = F.avg_pool2d(fpn2, self.pool).flatten(2).permute(2, 0, 1)
            src_pos = pool_seq(img_pos, self.pool)
        img_feats = [src]
        prompt = torch.cat([txt_feats, geo_embeds], dim=0)
        if self.compact:
            prompt_mask = None  # all prompt tokens valid; padding slots removed
        else:
            prompt_mask = torch.cat([txt_mask > 0.5, geo_mask > 0.5], dim=1)
        memory = self.enc(src=img_feats, src_key_padding_mask=None,
                          src_pos=[src_pos], prompt=prompt,
                          prompt_pos=torch.zeros_like(prompt),
                          prompt_key_padding_mask=prompt_mask,
                          feat_sizes=[(side, side)], encoder_extra_kwargs=None)
        tgt = self.dec.query_embed.weight.unsqueeze(1).repeat(1, 1, 1)
        hs, ref_boxes, pres_out, _ = self.dec(
            tgt=tgt, memory=memory["memory"],
            memory_key_padding_mask=memory["padding_mask"], pos=memory["pos_embed"],
            reference_boxes=None, level_start_index=memory["level_start_index"],
            spatial_shapes=memory["spatial_shapes"], valid_ratios=memory["valid_ratios"],
            tgt_mask=None, memory_text=prompt, text_attention_mask=prompt_mask,
            apply_dac=False)
        hs = hs.transpose(1, 2)           # (L,1,200,256)
        ref_boxes = ref_boxes.transpose(1, 2)
        if self.compact:
            pred_logits = self._score_all_valid(hs, prompt)            # (1,200,1)
        else:
            pred_logits = self.score(hs, prompt, prompt_mask)[-1]      # (1,200,1)
        pred_boxes = (inverse_sigmoid(ref_boxes)
                      + self.dec.bbox_embed(hs)).sigmoid()[-1]       # (1,200,4)
        presence = pres_out.transpose(1, 2)[-1]                      # (1,1)
        # UniversalSegmentationHead.forward (presence_head is None)
        ehs = memory["memory"]
        t2 = self.seg.cross_attn_norm(ehs)
        t2 = self.seg.cross_attend_prompt(query=t2, key=prompt, value=prompt,
                                          key_padding_mask=prompt_mask)[0]
        ehs = t2 + ehs
        enc_vis = ehs.permute(1, 2, 0).reshape(1, 256, side, side)
        if self.pool > 1:
            enc_vis = F.interpolate(enc_vis, scale_factor=self.pool,
                                    mode="bilinear", align_corners=False)
        pixel = self.seg.pixel_decoder([fpn0, fpn1, enc_vis])
        inst = self.seg.instance_seg_head(pixel)                     # (1,256,288,288)
        mask_embeds = self.seg.mask_predictor.mask_embed(hs[-1])[0]  # (200,256)
        return pred_logits, pred_boxes, presence, mask_embeds, inst

    def _score_all_valid(self, hs, prompt):
        """DotProductScoring with every prompt token valid (no mask tensor):
        mean_pool_text((p*1).sum/seq) == p.sum/seq; identical float ops, and no
        Not/Where/Greater ops leak into the exported graph."""
        s = self.score
        p = s.prompt_mlp(prompt) if s.prompt_mlp is not None else prompt
        pooled = p.sum(dim=0) / p.shape[0]                            # (bs, 256)
        scores = torch.matmul(s.hs_proj(hs),
                              s.prompt_proj(pooled).unsqueeze(-1)) * s.scale
        if s.clamp_logits:
            scores = scores.clamp(min=-s.clamp_max_val, max=s.clamp_max_val)
        return scores[-1]
