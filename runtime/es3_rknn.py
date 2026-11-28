"""On-device runtime: EfficientSAM3 RV-M interactive segmentation on RKNN (rknn-toolkit-lite2).

Pipeline (see export/ for the host side):
  image (HxWx3 uint8 RGB) -> PIL bilinear 1008x1008 -> (x/255-0.5)/0.5
    -> encoder RKNN   -> image_embed (1,256,72,72), high_res_0 (1,32,288,288), high_res_1 (1,64,144,144)
  prompts (points / box, original pixels) -> numpy prompt encoder -> sparse (1,N,256), dense
    -> decoder RKNN for that N -> low_res logits (1,3,288,288), IoU scores (1,3)
    -> bilinear 288 -> 1008 -> (H,W)  -> masks = logits > 0
"""
import os

import numpy as np
from PIL import Image
from rknnlite.api import RKNNLite

from es3_prompt import NumpyPromptEncoder

RESOLUTION = 1008


def rknn_run(rk, tensors):
    """rknnlite.inference with explicit layout.

    RKNN models describe 4-D inputs as NHWC. rknnlite does no shape check and
    silently reinterprets NCHW data, producing garbage (measured: mask IoU 0.1).
    Outputs of these models come back in NCHW.
    """
    fmts = ["nchw" if getattr(t, "ndim", 0) == 4 else "nhwc" for t in tensors]  # only 4-D inputs carry a layout
    # rknnlite rewrites 4-D input buffers in place when a layout is given (measured:
    # the roi array differs after the call), so every call gets real copies.
    # np.ascontiguousarray is NOT a copy for C-contiguous inputs; np.array(copy=True) is.
    out = rk.inference(inputs=[np.array(t, copy=True, order="C") for t in tensors], data_format=fmts)
    return out if isinstance(out, (list, tuple)) else [out]


def preprocess(img):
    """PIL.Image RGB (or uint8 HxWx3 array) -> float32 (1,3,1008,1008), same as the host transform."""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    im = img.resize((RESOLUTION, RESOLUTION), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def logits_to_masks(low_res, orig_hw):
    """(1,3,288,288) logits -> (3,H,W) bool, via the two bilinear steps of upstream postprocess_masks."""
    h, w = orig_hw
    out = np.empty((low_res.shape[1], h, w), dtype=bool)
    for i, plane in enumerate(low_res[0]):
        im = Image.fromarray(plane, mode="F")
        im = im.resize((RESOLUTION, RESOLUTION), Image.BILINEAR).resize((w, h), Image.BILINEAR)
        out[i] = np.asarray(im) > 0.0
    return out


class Es3RknnSegmenter:
    def __init__(self, models_dir, platform, core_mask=None, want_n=(2, 3, 4, 5, 6, 7, 9)):
        # RK3588: three NPU cores; RK3576: one core, multi-core masks are rejected.
        if core_mask is None:
            core_mask = RKNNLite.NPU_CORE_0_1_2 if platform == "rk3588" else RKNNLite.NPU_CORE_0
        self.prompt = NumpyPromptEncoder(os.path.join(models_dir, "prompt_weights.npz"))
        self.decoders = {}
        self._load(os.path.join(models_dir, f"encoder_fp16_{platform}.rknn"), core_mask)
        self.encoder = self._loaded
        for n in want_n:
            path = os.path.join(models_dir, f"decoder_n{n}_fp16_{platform}.rknn")
            if os.path.exists(path):
                self._load(path, core_mask)
                self.decoders[n] = self._loaded
        self._loaded = None
        self.features = None
        self.orig_hw = None

    def _load(self, path, core_mask):
        rk = RKNNLite()
        if rk.load_rknn(path) != 0:
            raise RuntimeError(f"load_rknn failed: {path}")
        if rk.init_runtime(core_mask=core_mask) != 0:
            raise RuntimeError(f"init_runtime failed: {path}")
        self._loaded = rk

    def set_image(self, img):
        """Compute image features for one image (PIL RGB or uint8 HxWx3). Keeps them for predict()."""
        if isinstance(img, np.ndarray):
            h, w = img.shape[:2]
        else:
            w, h = img.size
        self.orig_hw = (h, w)
        emb, hr0, hr1 = rknn_run(self.encoder, [preprocess(img)])
        self.features = (emb, hr0, hr1)
        return self

    def predict(self, point_coords=None, point_labels=None, box=None):
        """Return (masks (3,H,W) bool, scores (3,), low_res_logits (3,288,288)) for one prompt set."""
        if self.features is None:
            raise RuntimeError("call set_image() first")
        sparse, dense = self.prompt.encode(point_coords, point_labels, box, self.orig_hw)
        n = sparse.shape[1]
        if n not in self.decoders:
            raise ValueError(f"prompt needs {n} tokens; available decoders: {sorted(self.decoders)}")
        emb, hr0, hr1 = self.features
        low_res, scores = rknn_run(self.decoders[n], [emb, hr0, hr1, sparse, dense])
        low_res = np.clip(low_res[0], -32.0, 32.0)
        scores = scores[0]
        return logits_to_masks(low_res[None], self.orig_hw), scores, low_res
