"""Pure-numpy prompt encoder for the EfficientSAM3 SAM1-task path.

Mirrors upstream `PromptEncoder.forward/_embed_points` (sam3/sam/prompt_encoder.py)
and `SAM2Transforms.transform_coords/transform_boxes` (sam3/model/utils/sam1_utils.py)
with `masks=None`. Weights come from models/prompt_weights.npz, written on the host by
export/export_prompt_weights.py; nothing here is trained or hard-coded.
"""
import numpy as np

NEG_LABEL = 0
POS_LABEL = 1
BOX_LABELS = (2, 3)  # top-left corner, bottom-right corner


class NumpyPromptEncoder:
    def __init__(self, weights_npz):
        w = np.load(weights_npz)

        def scalar(key):  # numpy>=2 refuses int() on shape-(1,) arrays
            return int(np.asarray(w[key]).reshape(-1)[0])
        self.gaussian = w["gaussian_matrix"].astype(np.float32)      # (2, C/2)
        self.point_embed = w["point_embeddings"].astype(np.float32)  # (4, 256)
        self.no_mask_embed = w["no_mask_embed"].astype(np.float32)   # (256,)
        self.not_a_point = w["not_a_point_embed"].astype(np.float32)  # (256,)
        self.embed_dim = self.no_mask_embed.shape[0]
        self.resolution = scalar("resolution")       # SAM2Transforms.resolution (1008)
        self.pe_size = tuple(int(x) for x in np.asarray(w["pe_image_size"]).reshape(-1))
        self.embed_h, self.embed_w = (int(x) for x in np.asarray(w["embed_hw"]).reshape(-1))

    def _pe(self, coords_norm):
        # PositionEmbeddingRandom._pe_encoding: [sin, cos] of 2*pi * (2*coords-1) @ gaussian
        x = (2.0 * coords_norm.astype(np.float32) - 1.0) @ self.gaussian * (2.0 * np.pi)
        return np.concatenate([np.sin(x), np.cos(x)], axis=-1).astype(np.float32)

    def transform_coords(self, coords, orig_hw):
        """Absolute pixel coords (..., 2) -> model-input coords (resolution scale)."""
        h, w = orig_hw
        c = np.asarray(coords, np.float32).copy()
        c[..., 0] /= w
        c[..., 1] /= h
        return c * self.resolution

    def encode(self, point_coords, point_labels, box, orig_hw):
        """Return (sparse (1,N,256) float32, dense (1,256,h,w) float32).

        point_coords: (K,2) or None; point_labels: (K,) ints in {0,1}; box: (4,) xyxy or None.
        Layout follows upstream `_predict`: box corners first, then points. Without a box
        the upstream encoder appends one padding point (label -1 -> not_a_point_embed).
        """
        pts, labels = [], []
        if box is not None:
            b = np.asarray(box, np.float32).reshape(2, 2)
            pts.append(self.transform_coords(b, orig_hw))
            labels.append(np.asarray(BOX_LABELS, np.int64))
        if point_coords is not None:
            pc = np.asarray(point_coords, np.float32).reshape(-1, 2)
            pl = np.asarray(point_labels, np.int64).reshape(-1)
            if pc.shape[0] != pl.shape[0]:
                raise ValueError("point_coords / point_labels length mismatch")
            pts.append(self.transform_coords(pc, orig_hw))
            labels.append(pl)
        if not pts:
            raise ValueError("need at least one point or a box")
        coords = np.concatenate(pts, axis=0) + 0.5          # shift to pixel center
        labels = np.concatenate(labels, axis=0)
        # upstream `_predict` feeds box corners in as points with boxes=None, so the
        # encoder's pad=True branch always adds one padding point.
        if True:  # always (see above)
            coords = np.concatenate([coords, np.zeros((1, 2), np.float32)], axis=0)
            labels = np.concatenate([labels, np.array([-1], np.int64)])
        emb = self._pe(coords / np.asarray(self.pe_size, np.float32)[None, :])
        out = np.zeros_like(emb)
        valid = labels >= 0
        out[valid] = emb[valid] + self.point_embed[labels[valid]]
        out[~valid] = self.not_a_point
        sparse = out[None].astype(np.float32)
        dense = np.broadcast_to(self.no_mask_embed[None, :, None, None],
                                (1, self.embed_dim, self.embed_h, self.embed_w)).astype(np.float32)
        return sparse, dense
