#!/usr/bin/env python3
"""Prototype consumer for an injected, persistent EfficientSAM3 backend.

The backend owns native image state and must implement set_image(image_nhwc)
-> (owned FP32 NCHW FPN2, positive generation), select_raw(generation, img_pos,
txt_feats, geo_embeds) -> five v4-order float32 ndarrays, and close(). The same
worker cannot process overlapping set/select calls. No automatic fallback.
"""

import argparse
import ctypes as ct
import importlib
import importlib.metadata
import inspect
import math
import os
import platform
from pathlib import Path
import signal
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from itertools import islice

import numpy as np


FPN2 = (1, 256, 72, 72)
IMAGE = (1, 1008, 1008, 3)
PROMPT_SHAPES = ((5184, 1, 256), (3, 1, 256), (2, 1, 256))
HEAD_SHAPES = ((1, 200, 1), (1, 200, 4), (1, 1), (200, 256), (1, 256, 288, 288))
HEAD_NAMES = ("pred_logits", "pred_boxes", "presence", "mask_embeds", "pixel_embeds")


def elapsed(start):
    return (time.perf_counter_ns() - start) / 1e6


@contextmanager
def defer_benchmark_sigint(enabled):
    if not enabled or signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        yield
        return

    interrupted = False

    def defer(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, defer)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    if interrupted:
        raise KeyboardInterrupt


def require_f32(value, shape, name, *, owned=False):
    if (not isinstance(value, np.ndarray) or value.dtype != np.float32
            or value.shape != shape or not value.flags.c_contiguous
            or (owned and not value.flags.owndata)):
        raise ValueError(f"{name} must be {'owned ' if owned else ''}contiguous float32 {shape}")
    return value


def vector_crop(features, boxes_cxcywh, fallback, out_size=7):
    """Vectorize across ROI bins, keeping scalar per-bin sampling order."""
    _, channels, height, width = features.shape
    boxes = np.asarray(boxes_cxcywh, dtype=np.float64)
    xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                     boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], axis=1)
    xyxy *= np.array([width, height, width, height], dtype=np.float64)
    if (not np.isfinite(xyxy).all() or np.any(xyxy[:, :2] < 0)
            or np.any(xyxy[:, 2:] > [width, height])
            or np.any(xyxy[:, 2:] <= xyxy[:, :2])):
        return fallback(features, boxes_cxcywh, out_size)
    output = np.empty((len(boxes), channels, out_size, out_size), dtype=np.float32)
    positions = np.arange(out_size, dtype=np.float64)
    # NumPy 1.26 and 2.x promote a scalar np.float64 weight differently.
    weight_dtype = np.result_type(np.float64(.5), features[0, :, 0, 0])
    for index, (x1, y1, x2, y2) in enumerate(xyxy):
        bin_w, bin_h = (x2 - x1) / out_size, (y2 - y1) / out_size
        grid_w, grid_h = int(np.ceil(bin_w)), int(np.ceil(bin_h))
        acc = np.zeros((channels, out_size, out_size), dtype=np.float64)
        for iy in range(grid_h):
            y = y1 + positions * bin_h + (iy + .5) * bin_h / grid_h
            y0 = y.astype(np.intp)
            y1_clamped = np.minimum(y0 + 1, height - 1)
            dy = (y - y0)[:, None]
            for ix in range(grid_w):
                x = x1 + positions * bin_w + (ix + .5) * bin_w / grid_w
                x0 = x.astype(np.intp)
                x1_clamped = np.minimum(x0 + 1, width - 1)
                dx = (x - x0)[None, :]
                samples = (((1 - dy) * (1 - dx)).astype(weight_dtype)
                           * features[0, :, y0[:, None], x0[None, :]].transpose(2, 0, 1)
                           + ((1 - dy) * dx).astype(weight_dtype)
                           * features[0, :, y0[:, None], x1_clamped[None, :]].transpose(2, 0, 1)
                           + (dy * (1 - dx)).astype(weight_dtype)
                           * features[0, :, y1_clamped[:, None], x0[None, :]].transpose(2, 0, 1)
                           + (dy * dx).astype(weight_dtype)
                           * features[0, :, y1_clamped[:, None], x1_clamped[None, :]].transpose(2, 0, 1))
                acc += samples
        output[index] = acc / (grid_w * grid_h)
    return output


def preprocess_nhwc_inplace(img):
    from PIL import Image

    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    im = img.resize((1008, 1008), Image.BILINEAR)
    values = np.asarray(im, dtype=np.float32)
    values /= 255.
    values -= .5
    values *= 2.
    return values[None]


FloatPointer = ct.POINTER(ct.c_float)


def ordered_tasks(executor, function, inputs, workers):
    """Yield results in submission order and finish all tasks before leaving."""
    source = iter(inputs)
    futures = deque()
    try:
        for value in islice(source, workers):
            futures.append(executor.submit(function, value))
        while futures:
            result = futures[0].result()
            futures.popleft()
            yield result
            for value in islice(source, 1):
                futures.append(executor.submit(function, value))
    finally:
        for future in futures:
            future.cancel()
        wait(futures)


class NativeMaskDot:
    """Exact channel-ordered dot using the supplied ARM64 CPU library."""

    def __init__(self, path):
        self._library = ct.CDLL(str(path))
        self._dot = self._library.es3_mask_dot
        self._dot.argtypes = [FloatPointer] * 3 + [ct.c_size_t] * 5
        self._dot.restype = ct.c_int

    def __call__(self, masks, pixels, executor, workers):
        limit = HEAD_SHAPES[3][0]
        _, channels, height, width = HEAD_SHAPES[4]
        if not isinstance(masks, np.ndarray) or masks.ndim != 2 or not 0 < len(masks) <= limit:
            raise ValueError(f"native mask dot requires 1..{limit} mask vectors")
        queries = len(masks)
        require_f32(masks, (queries, channels), "mask vectors")
        require_f32(pixels, HEAD_SHAPES[4], "pixel embeddings")
        if not masks.flags.aligned or not pixels.flags.aligned:
            raise ValueError("native mask dot requires aligned FP32 inputs")
        if not 1 <= workers <= 16 or (executor is None and workers != 1):
            raise ValueError("native mask dot worker/executor configuration is invalid")
        plane = height * width
        out = np.empty((queries, height, width), dtype=np.float32)
        pointers = [a.ctypes.data_as(FloatPointer) for a in (masks, pixels, out)]

        def dot_range(bounds):
            start, stop = bounds
            if not 0 <= start < stop <= plane:
                raise ValueError("invalid native mask dot range")
            status = self._dot(*pointers, queries, channels, plane, start, stop)
            if status:
                raise RuntimeError(f"es3_mask_dot failed for [{start},{stop}), status={status}")

        if executor is None:
            dot_range((0, plane))
        else:
            # Do not split a 128-pixel inner C block between workers.
            blocks_per_worker = (plane + 128 * workers - 1) // (128 * workers)
            chunk = blocks_per_worker * 128
            ranges = ((start, min(start + chunk, plane)) for start in range(0, plane, chunk))
            for _ in ordered_tasks(executor, dot_range, ranges, workers):
                pass
        return out


class NativeTiming(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in (
        "image_submit_ms", "image_run_ms", "image_outputs_ms", "fpn2_pack_sync_ms",
        "neck_input_sync_ms", "neck_run_ms", "head_input_sync_ms", "head_run_ms",
        "head_outputs_ms")]


class NativeOutputs(ct.Structure):
    _fields_ = [field for name in HEAD_NAMES
                for field in ((name, FloatPointer), (f"{name}_n", ct.c_size_t))]


class NativeBackend:
    """ctypes consumer of es3_bridge.h ABI 1. Raw outputs are reused on select."""

    def __init__(self, args):
        self._owner = threading.get_ident()
        self._handle = ct.c_void_p()
        self._lib = ct.CDLL(str(args.bridge_lib))
        lib = self._lib
        handle_ref = ct.POINTER(ct.c_void_p)
        error_args = [ct.POINTER(ct.c_char), ct.c_size_t]
        lib.es3_abi_version.argtypes = []
        lib.es3_abi_version.restype = ct.c_uint32
        version = lib.es3_abi_version()
        if version != 1:
            raise RuntimeError(f"unsupported es3 bridge ABI {version}")
        lib.es3_create.argtypes = [ct.c_char_p] * 4 + [ct.c_uint32, handle_ref, *error_args]
        lib.es3_create.restype = ct.c_int
        lib.es3_set_image.argtypes = [
            ct.c_void_p, FloatPointer, ct.c_size_t, FloatPointer, ct.c_size_t,
            ct.POINTER(ct.c_uint64), ct.POINTER(NativeTiming), *error_args]
        lib.es3_set_image.restype = ct.c_int
        lib.es3_select.argtypes = [ct.c_void_p, ct.c_uint64, FloatPointer, ct.c_size_t,
                                  FloatPointer, ct.c_size_t, FloatPointer, ct.c_size_t,
                                  ct.POINTER(NativeOutputs), ct.POINTER(NativeTiming), *error_args]
        lib.es3_select.restype = ct.c_int
        lib.es3_destroy.argtypes = [handle_ref]
        lib.es3_destroy.restype = ct.c_int
        optional_wait = getattr(lib, "es3_wait_neck", None)
        if optional_wait is not None:
            optional_wait.argtypes = [ct.c_void_p, ct.c_uint64, ct.POINTER(ct.c_double)]
            optional_wait.restype = ct.c_int
            self.wait_neck = self._wait_neck
        self._error = ct.create_string_buffer(1024)
        self.timings = {}
        self._arrays = tuple(np.empty(shape, dtype=np.float32) for shape in HEAD_SHAPES)
        self._out = NativeOutputs(*(field for array in self._arrays
                                    for field in (array.ctypes.data_as(FloatPointer), array.size)))
        paths = [os.fsencode(p) for p in (args.runtime_lib, args.encoder, args.neck, args.head)]
        try:
            self._call(lib.es3_create, *paths, args.core, ct.byref(self._handle))
            if not self._handle.value:
                raise RuntimeError("es3_create returned success without a session")
        except BaseException:
            if self._handle.value:
                lib.es3_destroy(ct.byref(self._handle))
            raise

    def _call(self, function, *args):
        self._error.value = b""
        status = function(*args, self._error, len(self._error))
        if status:
            detail = self._error.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"{function.__name__} status={status}: {detail}")

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("the es3 native session must remain on its creating thread")

    def _check_open(self):
        self._check_owner()
        if not self._handle.value:
            raise RuntimeError("the es3 native session is closed")

    def _save_timings(self, timing, fields):
        self.timings.update({name: getattr(timing, name) for name, _ in fields})

    def set_image(self, image):
        self._check_open()
        require_f32(image, IMAGE, "image")
        self.timings.clear()
        generation, timing = ct.c_uint64(0), NativeTiming()
        fpn2 = np.empty(FPN2, dtype=np.float32)
        self._call(self._lib.es3_set_image, self._handle, image.ctypes.data_as(FloatPointer),
                   image.size, fpn2.ctypes.data_as(FloatPointer), fpn2.size,
                   ct.byref(generation), ct.byref(timing))
        self._save_timings(timing, NativeTiming._fields_[:6])
        return fpn2, generation.value

    def select_raw(self, generation, img_pos, txt_feats, geo_embeds):
        self._check_open()
        if not 0 < generation <= (1 << 64) - 1:
            raise ValueError("invalid image generation")
        fields = []
        for name, tensor, shape in zip(("position", "text", "geometry"),
                                       (img_pos, txt_feats, geo_embeds), PROMPT_SHAPES, strict=True):
            require_f32(tensor, shape, name)
            fields.extend((tensor.ctypes.data_as(FloatPointer), tensor.size))
        timing = NativeTiming()
        self._call(self._lib.es3_select, self._handle, generation, *fields,
                   ct.byref(self._out), ct.byref(timing))
        self._save_timings(timing, NativeTiming._fields_[6:])
        return self._arrays

    def _wait_neck(self, generation):
        self._check_open()
        if not 0 < generation <= (1 << 64) - 1:
            raise ValueError("invalid image generation")
        wait = ct.c_double()
        status = self._lib.es3_wait_neck(self._handle, generation, ct.byref(wait))
        if status:
            raise RuntimeError(f"es3_wait_neck failed, status={status}")
        if not math.isfinite(wait.value) or wait.value < 0:
            raise ValueError("es3_wait_neck returned invalid timing")
        return wait.value

    def close(self):
        self._check_owner()
        if self._handle.value:
            status = self._lib.es3_destroy(ct.byref(self._handle))
            if status or self._handle.value:
                raise RuntimeError(f"es3_destroy failed, status={status}")


class HybridBackend(NativeBackend):
    """Diagnostic split head with FPN0 shared between neck and C suffix."""

    FILES = {
        "hybrid_a_npu": "head_A_enc_fp16_rk3576.rknn",
        "hybrid_b_cpu": "head_B_dec-deterministic.onnx",
        "hybrid_c_cpu": "prefix_add_111.onnx",
        "hybrid_c_npu": "suffix_add_111_fp16_rk3576.rknn",
    }

    def __init__(self, args):
        no_c_prefix_spinning = getattr(args, "no_c_prefix_spinning", False)
        if no_c_prefix_spinning and not args.overlap_b_c:
            raise ValueError("--no-c-prefix-spinning requires --overlap-b-c")

        import onnxruntime as ort
        import es3_exemplar
        import es3_rknn

        super().__init__(args)
        self._a = None
        self._features = None
        self._b_worker = None
        try:
            errors = [ct.POINTER(ct.c_char), ct.c_size_t]
            self._lib.es3_enable_native_suffix.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_uint32, *errors]
            self._lib.es3_enable_native_suffix.restype = ct.c_int
            self._lib.es3_read_fpn1.argtypes = [
                ct.c_void_p, ct.c_uint64, FloatPointer, ct.c_size_t, *errors]
            self._lib.es3_read_fpn1.restype = ct.c_int
            self._lib.es3_run_native_suffix.argtypes = [
                ct.c_void_p, ct.c_uint64, FloatPointer, ct.c_size_t, FloatPointer, ct.c_size_t, *errors]
            self._lib.es3_run_native_suffix.restype = ct.c_int
            self._fpn1 = np.empty((1, 256, 144, 144), dtype=np.float32)
            paths = {k: args.hybrid_dir / v for k, v in self.FILES.items()}
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = args.ort_threads
            opts.inter_op_num_threads = 1
            c_opts = opts
            if no_c_prefix_spinning:
                c_opts = ort.SessionOptions()
                c_opts.intra_op_num_threads = opts.intra_op_num_threads
                c_opts.inter_op_num_threads = opts.inter_op_num_threads
                c_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._b = ort.InferenceSession(str(paths["hybrid_b_cpu"]), sess_options=opts,
                                           providers=["CPUExecutionProvider"])
            self._c_prefix = ort.InferenceSession(str(paths["hybrid_c_cpu"]), sess_options=c_opts,
                                                   providers=["CPUExecutionProvider"])
            self._contract(self._b, ("transpose_87", "transpose_88", "cat"), HEAD_NAMES[:4])
            self._contract(self._c_prefix, ("cat", "transpose_87", "fpn1"), ("add_111",))
            p = paths["hybrid_a_npu"]
            self._a = es3_exemplar.ExemplarSegmenter._load(str(p.parent), p.name, args.core)
            p = paths["hybrid_c_npu"]
            self._call(self._lib.es3_enable_native_suffix, self._handle, os.fsencode(p), args.core)
            self._infer = es3_rknn.rknn_run
            if args.overlap_b_c:
                self._b_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="es3-head-b")
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup:
                error.add_note(f"hybrid initialization cleanup failed: {cleanup!r}")
            raise

    @staticmethod
    def _contract(session, input_names, output_names):
        if (tuple(x.name for x in session.get_inputs()) != input_names
                or tuple(x.name for x in session.get_outputs()) != output_names):
            raise ValueError("hybrid ORT model tensor names/order mismatch")

    def set_image(self, image):
        self._features = None
        fpn2, generation = super().set_image(image)
        t0 = time.perf_counter_ns()
        self._call(self._lib.es3_read_fpn1, self._handle, generation,
                   self._fpn1.ctypes.data_as(FloatPointer), self._fpn1.size)
        self.timings["fpn1_pack_readback_ms"] = elapsed(t0)
        self._features = (generation, fpn2)
        return fpn2, generation

    def select_raw(self, generation, img_pos, txt_feats, geo_embeds):
        self._check_open()
        if self._features is None or generation != self._features[0]:
            raise ValueError("stale hybrid image generation")
        fpn2 = self._features[1]

        t0 = time.perf_counter_ns()
        memory, pos, prompt = self._infer(self._a, [fpn2, img_pos, txt_feats, geo_embeds])
        self.timings["head_a_npu_ms"] = elapsed(t0)
        for name, array, shape in (
                ("memory", memory, (1296, 1, 256)),
                ("position", pos, (1296, 1, 256)),
                ("prompt", prompt, (5, 1, 256))):
            require_f32(array, shape, name)

        branches_start = time.perf_counter_ns()
        if self._b_worker is None:
            outputs, latency = self._run_b(memory, pos, prompt)
            self.timings["head_b_cpu_ms"] = latency
            pixels = self._run_c(generation, memory, prompt)
        else:
            b = None
            try:
                b = self._b_worker.submit(self._run_b, memory, pos, prompt)
                pixels = self._run_c(generation, memory, prompt)
                wait_start = time.perf_counter_ns()
                outputs, latency = self._join_b(b)
            except BaseException as error:
                if b is not None:
                    try:
                        self._join_b(b)
                    except BaseException as b_error:
                        if b_error is not error:
                            error.add_note(f"head B also failed: {b_error!r}")
                raise
            self.timings["head_b_join_wait_ms"] = elapsed(wait_start)
            self.timings["head_b_cpu_ms"] = latency
        self.timings["head_bc_wall_ms"] = elapsed(branches_start)
        logits, boxes, presence, masks = outputs
        return logits, boxes, presence, masks, pixels

    def _run_b(self, memory, pos, prompt):
        t0 = time.perf_counter_ns()
        logits, boxes, presence, masks = self._b.run(
            None, {"transpose_87": memory, "transpose_88": pos, "cat": prompt})
        return (logits, boxes, presence, masks), elapsed(t0)

    @staticmethod
    def _join_b(future):
        # A signal can interrupt the owner before the worker finishes reading A outputs.
        interruption = None
        while True:
            try:
                if not future.done():
                    future.exception()
                break
            except BaseException as error:
                if interruption is None:
                    interruption = error
        if interruption is not None:
            raise interruption
        return future.result()

    def _run_c(self, generation, memory, prompt):
        t0 = time.perf_counter_ns()
        (seam,) = self._c_prefix.run(None, {"cat": prompt, "transpose_87": memory, "fpn1": self._fpn1})
        self.timings["head_c_cpu_prefix_ms"] = elapsed(t0)
        require_f32(seam, (1, 256, 144, 144), "C add_111 seam")

        t0 = time.perf_counter_ns()
        pixels = self._arrays[4]
        self._call(self._lib.es3_run_native_suffix, self._handle, generation,
                   seam.ctypes.data_as(FloatPointer), seam.size,
                   pixels.ctypes.data_as(FloatPointer), pixels.size)
        self.timings["head_c_npu_suffix_ms"] = elapsed(t0)
        return pixels

    def close(self):
        self._check_owner()
        self._features = None
        try:
            if self._b_worker is not None:
                self._b_worker.shutdown(wait=True)
                self._b_worker = None
        finally:
            try:
                if self._a is not None:
                    self._a.release()
                    self._a = None
            finally:
                super().close()


class BridgeSegmenter:
    """Single-example p2c pipeline with persistent native encoder/head data."""

    def __init__(self, backend, geo, constants, *, vector_roi=False, parallel_masks=1,
                 inplace_image=False, mask_dot_lib=None):
        import es3_exemplar as exemplar
        import es3_rknn as image_ops
        import grounding_numpy as geometry

        self._runtime = exemplar
        self._image_ops = image_ops
        self._geometry = geometry
        self._backend = backend
        self._geo = geo
        self._constants = constants
        self._pooled_roi_supported = ("roi_features" in
                                      inspect.signature(geometry.prepare_geo_inputs).parameters)
        self._vector_roi = vector_roi
        self._inplace_image = inplace_image
        self._wait_neck = getattr(backend, "wait_neck", None)
        self._native_mask_dot = NativeMaskDot(mask_dot_lib) if mask_dot_lib is not None else None
        self._mask_workers = parallel_masks
        self._lock = threading.Lock()
        self._closed = False
        self._last_generation = 0
        self._generation = None
        self._fpn2 = None
        self.orig_hw = None
        self.timings = {}
        self._pos = np.ascontiguousarray(
            constants["vision_pos_enc_l2"][0].reshape(256, -1).T[:, None, :], np.float32)
        self._text = np.ascontiguousarray(constants["language_features_valid"], np.float32)
        require_f32(self._pos, (5184, 1, 256), "position")
        require_f32(self._text, (3, 1, 256), "text")
        self._mask_executor = (ThreadPoolExecutor(max_workers=parallel_masks, thread_name_prefix="es3-mask")
                               if parallel_masks > 1 else None)

    @property
    def generation(self):
        return self._generation

    def _clear(self):
        self._generation = None
        self._fpn2 = None
        self.orig_hw = None

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("segmenter is closed")

    def set_image(self, img):
        with self._lock:
            self._ensure_open()
            self._clear()
            self.timings.clear()
            start = time.perf_counter_ns()
            if isinstance(img, np.ndarray):
                if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
                    raise ValueError("image array must be HWC RGB uint8")
                h, w = img.shape[:2]
            else:
                w, h = img.size
            if h <= 0 or w <= 0:
                raise ValueError("empty image")
            if self._inplace_image:
                nhwc = preprocess_nhwc_inplace(img)
            else:
                nhwc = np.ascontiguousarray(self._image_ops.preprocess(img).transpose(0, 2, 3, 1))
            require_f32(nhwc, IMAGE, "preprocessed image")
            tick = time.perf_counter_ns()
            fpn2, generation = self._backend.set_image(nhwc)
            native_ms = elapsed(tick)
            require_f32(fpn2, FPN2, "FPN2", owned=True)
            if not np.isfinite(fpn2).all():
                raise ValueError("FPN2 contains nonfinite values")
            if (isinstance(generation, (bool, np.bool_)) or not isinstance(generation, (int, np.integer))
                    or generation <= self._last_generation or generation > np.iinfo(np.uint64).max):
                raise RuntimeError("backend returned a stale or invalid generation")
            self._fpn2 = fpn2
            self.orig_hw = (h, w)
            self._generation = self._last_generation = int(generation)
            self.timings.update(set_image_ms=elapsed(start), native_set_image_ms=native_ms)
            self.timings.update(getattr(self._backend, "timings", {}))
            return self

    def _geo_inputs(self, boxes, labels):
        runtime = self._runtime
        h, w = self.orig_hw
        prompt = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2 / w,
                           (boxes[:, 1] + boxes[:, 3]) / 2 / h,
                           (boxes[:, 2] - boxes[:, 0]) / w,
                           (boxes[:, 3] - boxes[:, 1]) / h], axis=1).astype(np.float32)
        pooled = runtime._avg_pool_np(self._fpn2, 2)
        if self._vector_roi:
            norm = self._geometry.layer_norm_channels(
                pooled, self._constants["geo_ln_weight"], self._constants["geo_ln_bias"])
            # Compact K=1 uses no padding or mask; memory remains the unpooled FPN2.
            gi = {"roi": vector_crop(norm, prompt, self._geometry.roi_crop),
                  "boxes": prompt, "labels": labels,
                  "mem": self._fpn2[0].reshape(256, -1).T[:, None, :], "mem_pos": self._pos}
        elif self._pooled_roi_supported:
            gi = self._geometry.prepare_geo_inputs(prompt, labels, self._fpn2, self._constants, 1,
                                                   roi_features=pooled)
        else:
            # Older helper builds full-grid ROI first, then p2c replaces it.
            gi = self._geometry.prepare_geo_inputs(prompt, labels, self._fpn2, self._constants, 1)
            pooled_ln = self._geometry.layer_norm_channels(
                pooled, self._constants["geo_ln_weight"], self._constants["geo_ln_bias"])
            gi["roi"] = self._geometry.roi_crop(pooled_ln, gi["boxes"], out_size=7).astype(np.float32)
        names = [key for key in runtime.GEO_INPUTS if key != "box_mask"]
        return [gi[key] for key in names]

    def _postprocess(self, raw_boxes, probabilities, keep, embeds, pixels):
        runtime = self._runtime
        self.timings.pop("mask_dot_ms", None)
        self.timings.pop("mask_resize_ms", None)
        if not len(keep) or (self._native_mask_dot is None
                             and (self._mask_executor is None or len(keep) < 2)):
            return runtime.ExemplarSegmenter.postprocess(self, raw_boxes, probabilities, keep, embeds, pixels)

        result = runtime.ExemplarSegmenter.postprocess(
            self, raw_boxes, probabilities, keep[:0], embeds, pixels)
        tick = time.perf_counter_ns()
        selected = embeds[keep]
        if self._native_mask_dot:
            low_res = self._native_mask_dot(selected, pixels, self._mask_executor, self._mask_workers)
        else:
            low_res = self._geometry.masks_from_embeds(selected, pixels)
        self.timings["mask_dot_ms"] = elapsed(tick)
        tick = time.perf_counter_ns()
        image_size = self.orig_hw
        if self._mask_executor is not None and len(keep) > 1:
            masks = np.empty((len(keep), *image_size), dtype=np.bool_)

            def resize(plane):
                return self._image_ops.logits_to_masks(plane[None, None], image_size)[0]

            with closing(ordered_tasks(self._mask_executor, resize, low_res, self._mask_workers)) as tiles:
                for index, mask in enumerate(tiles):
                    masks[index] = mask
        else:
            masks = self._image_ops.logits_to_masks(low_res[None], image_size)
        self.timings["mask_resize_ms"] = elapsed(tick)
        result.update(boxes=result["boxes_all"][keep], scores=probabilities[keep],
                      masks=masks, low_res=low_res)
        return result

    def select(self, boxes_xyxy, labels=None, threshold=0.3, *, expected_generation=None):
        with self._lock:
            self._ensure_open()
            if self._generation is None:
                raise RuntimeError("call set_image() successfully first")
            if expected_generation is not None and expected_generation != self._generation:
                raise RuntimeError("stale image generation")
            start = time.perf_counter_ns()
            boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
            if boxes.shape != (1, 4) or not np.isfinite(boxes).all():
                raise ValueError("one finite xyxy exemplar box is required")
            labels = np.ones(1, np.int64) if labels is None else np.asarray(labels, np.int64)
            if labels.shape != (1,) or labels[0] not in (0, 1):
                raise ValueError("one label (0 or 1) is required")
            tick = time.perf_counter_ns()
            geo_inputs = self._geo_inputs(boxes, labels)
            geo_prep_ms = elapsed(tick)
            try:
                if self._wait_neck is not None:
                    self.timings["neck_wait_ms"] = self._wait_neck(self._generation)
                tick = time.perf_counter_ns()
                embedding, = self._image_ops.rknn_run(self._geo, geo_inputs)
                geo_npu_ms = elapsed(tick)
                embedding = np.ascontiguousarray(embedding, np.float32)
                require_f32(embedding, PROMPT_SHAPES[2], "geometry embedding")
                tick = time.perf_counter_ns()
                outputs = self._backend.select_raw(self._generation, self._pos, self._text, embedding)
                native_ms = elapsed(tick)
                for i, (array, shape) in enumerate(zip(outputs, HEAD_SHAPES, strict=True)):
                    require_f32(array, shape, f"raw output {i}")
                logits, raw_boxes, presence, embeds, pixels = outputs
            except Exception:
                self._clear()
                raise
            probabilities, keep = self._geometry.scores_and_select(logits, presence, threshold)
            tick = time.perf_counter_ns()
            result = self._postprocess(raw_boxes, probabilities, keep, embeds, pixels)
            self.timings.update(select_ms=elapsed(start), geo_ms=geo_prep_ms + geo_npu_ms,
                                geo_prepare_ms=geo_prep_ms, geo_npu_ms=geo_npu_ms,
                                native_select_ms=native_ms, postprocess_ms=elapsed(tick))
            self.timings.update(getattr(self._backend, "timings", {}))
            return result

    def close(self):
        with self._lock:
            if not self._closed:
                self._clear()
                try:
                    self._backend.close()
                    self._closed = True
                finally:
                    if self._mask_executor is not None:
                        self._mask_executor.shutdown(wait=True, cancel_futures=True)
                        self._mask_executor = None


def load_factory(qualified):
    module, separator, factory = qualified.partition(":")
    if not separator or not module or not factory:
        raise ValueError("--backend-factory must be module:function")
    return getattr(importlib.import_module(module), factory)


def make_legacy(args, exemplar):
    class LegacyV4(exemplar.ExemplarSegmenter):
        @staticmethod
        def _load(directory, filename, _core):
            selected = args.head if filename.startswith("pcs_grounding_k1_p2c_") else Path(directory) / filename
            return exemplar.ExemplarSegmenter._load(str(selected.parent), selected.name, args.core)

    return LegacyV4(str(args.models), "rk3576", backbone=args.backbone, variant="p2c")


def run(args, *, cli=False):
    no_c_prefix_spinning = getattr(args, "no_c_prefix_spinning", False)
    if no_c_prefix_spinning and (not args.overlap_b_c or args.hybrid_dir is None):
        raise ValueError("--no-c-prefix-spinning requires hybrid --overlap-b-c mode")

    from PIL import Image, __version__ as pillow_version
    import bench_exemplar_rk3576 as benchmark
    import es3_exemplar as exemplar
    import es3_rknn
    import grounding_numpy

    pins = benchmark.cases(args.manifest, args.images, Image)
    models = {
        "head": args.head,
        "encoder": args.encoder if not args.legacy else (
            args.models / f"pcs_encoder_{args.backbone}_fp16_rk3576.rknn"),
        "geo": args.models / "pcs_geo_k1_p2c_fp16_rk3576.rknn",
        "constants": args.models / "grounding_const.npz",
    }
    if not args.legacy:
        models["neck"] = args.neck
    if args.bridge_lib:
        models["bridge_lib"] = args.bridge_lib
    if args.native_mask_dot_lib:
        models["native_mask_dot_lib"] = args.native_mask_dot_lib
    if args.hybrid_dir is not None:
        models.update({k: args.hybrid_dir / v for k, v in HybridBackend.FILES.items()})
    identities = {name: benchmark.identity(path.resolve(strict=True)) for name, path in models.items()}
    sources = {module.__name__: benchmark.identity(Path(module.__file__).resolve(strict=True))
               for module in (benchmark, exemplar, es3_rknn, grounding_numpy)}
    sources["bridge_adapter"] = benchmark.identity(Path(__file__).resolve(strict=True))
    environment = {
        "host": platform.node(), "platform": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__, "pillow": pillow_version,
        "rknn_lite": importlib.metadata.version("rknn-toolkit-lite2"), "core": args.core,
    }
    if args.hybrid_dir is not None:
        environment["onnxruntime"] = importlib.metadata.version("onnxruntime")
    manifest_id = benchmark.identity(args.manifest.resolve(strict=True))
    for destination in (args.report, args.masks):
        if destination is not None and os.path.lexists(destination):
            raise FileExistsError(f"output would overwrite an existing path: {destination}")

    with benchmark.staged_archive(args.masks) as mask_temporary:
        started = time.perf_counter_ns()
        backend = None
        geo = None
        if args.legacy:
            segmenter = make_legacy(args, exemplar)
        else:
            constants = grounding_numpy.load_constants(models["constants"])
            geo = exemplar.ExemplarSegmenter._load(str(args.models), models["geo"].name, args.core)
            try:
                factory = HybridBackend if args.hybrid_dir is not None else (
                    NativeBackend if args.bridge_lib else load_factory(args.backend_factory))
                backend = factory(args)
                segmenter = BridgeSegmenter(
                    backend, geo, constants, vector_roi=args.vector_roi,
                    parallel_masks=args.parallel_masks, inplace_image=args.inplace_image,
                    mask_dot_lib=args.native_mask_dot_lib)
            except BaseException:
                try:
                    if backend is not None:
                        backend.close()
                finally:
                    geo.release()
                raise
        init_ms = elapsed(started)

        def run_once(image, box):
            start = time.perf_counter_ns()
            segmenter.set_image(image)
            image_ms = elapsed(start)
            with defer_benchmark_sigint(cli and args.overlap_b_c):
                result = segmenter.select([box], threshold=args.threshold)
            total_ms = elapsed(start)
            boxes, scores, masks = result["boxes"], result["scores"], result["masks"]
            if masks is None:
                masks = np.empty((0, image.height, image.width), dtype=np.bool_)
            if (boxes.shape != (len(boxes), 4) or scores.shape != (len(boxes),)
                    or masks.shape != (len(boxes), image.height, image.width) or masks.dtype != np.bool_
                    or not all(np.isfinite(result[k]).all() for k in ("scores", "boxes", "probs"))
                    or (len(boxes) and (result["low_res"] is None or not np.isfinite(result["low_res"]).all()))):
                raise ValueError("invalid segmentation outputs")
            arrays = {"boxes": boxes, "scores": scores, "masks": masks}
            return {"total_ms": total_ms, "set_image_ms": image_ms, "select_ms": total_ms - image_ms,
                    "instances": len(boxes),
                    "content_sha256": {name: benchmark.array_content(array, np) for name, array in arrays.items()},
                    "details": dict(segmenter.timings)}, arrays

        try:
            reports = benchmark.record_cases(args, pins, run_once, mask_temporary, np)
        finally:
            if args.legacy:
                for model in (segmenter.encoder, segmenter.geo, segmenter.grounding):
                    model.release()
            else:
                try:
                    segmenter.close()
                finally:
                    geo.release()
        measured = []
        for report in reports.values():
            suite = [o["total_ms"] for o in report["samples"]]
            report["p95_ms"] = benchmark.nearest_rank_p95(suite)
            measured.extend(suite)
        output = {
            "head": "v4", "mode": "native_hybrid_dma_suffix" if args.hybrid_dir is not None else ("legacy_v4" if args.legacy else "native_bridge"),
            "runtime_lib": None if args.legacy else args.runtime_lib, "core": args.core,
            "vector_roi": args.vector_roi, "parallel_masks": args.parallel_masks,
            "inplace_image": args.inplace_image,
            "overlap_b_c": args.overlap_b_c,
            "no_c_prefix_spinning": no_c_prefix_spinning,
            "ort_threads": args.ort_threads if args.hybrid_dir is not None else None,
            "native_mask_dot": args.native_mask_dot_lib is not None,
            "async_neck_wait": callable(getattr(backend, "wait_neck", None)),
            "threshold": args.threshold, "warmup_passes": args.warmups, "passes": args.passes,
            "num_samples": len(measured), "p95_method": "nearest_rank",
            "p95_ms": benchmark.nearest_rank_p95(measured), "init_ms": init_ms,
            "first_inference_ms": next(iter(reports.values()))["warmups"][0]["total_ms"],
            "manifest": manifest_id, "artifacts": identities, "runtime_sources": sources,
            "environment": environment, "cases": reports,
        }
        if args.all_masks:
            output["mask_archive"] = {"mode": "all_measured", "sha256": benchmark.sha256(mask_temporary)}
        benchmark.publish(args.report, output, args.masks, mask_temporary)
    print(f"{output['mode']}: n={len(measured)} p95={output['p95_ms']:.1f}ms -> {args.report}")
    return output


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("report", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backend-factory", help="Python module:function accepting parsed args")
    mode.add_argument("--bridge-lib", type=Path, help="ABI-1 libes3_bridge.so")
    parser.add_argument("--runtime-lib", default="librknnrt.so", help="RKNN runtime passed to ABI bridge")
    mode.add_argument("--legacy", action="store_true", help="explicitly use old v4 runtime")
    parser.add_argument("--hybrid-dir", type=Path, help="diagnostic hybrid head artifact directory")
    parser.add_argument("--ort-threads", type=int, default=4)
    parser.add_argument("--overlap-b-c", action="store_true",
                        help="run hybrid head B on a persistent CPU worker alongside head C")
    parser.add_argument("--no-c-prefix-spinning", action="store_true",
                        help="disable ORT intra-op spinning for head C prefix during B/C overlap")
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--neck", type=Path)
    parser.add_argument("--backbone", default="efficientvit")
    parser.add_argument("--core", type=lambda raw: int(raw, 0), default=1)
    parser.add_argument("--threshold", type=float, default=.3)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--all-masks", action="store_true")
    parser.add_argument("--vector-roi", action="store_true", help="vectorize interior pooled ROI")
    parser.add_argument("--parallel-masks", type=int, default=1, metavar="N",
                        help="run per-instance Pillow resizing in a persistent thread pool")
    parser.add_argument("--inplace-image", action="store_true",
                        help="normalize the resized RGB image in place in NHWC")
    parser.add_argument("--native-mask-dot-lib", type=Path,
                        help="use the exact native FP32 mask dot library in bridge mode")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--passes", type=int, default=5)
    args = parser.parse_args()
    if args.hybrid_dir is not None and args.bridge_lib is None:
        parser.error("--hybrid-dir requires --bridge-lib")
    if args.overlap_b_c and args.hybrid_dir is None:
        parser.error("--overlap-b-c requires --hybrid-dir")
    if args.no_c_prefix_spinning and not args.overlap_b_c:
        parser.error("--no-c-prefix-spinning requires --overlap-b-c")
    if not 1 <= args.ort_threads <= 16:
        parser.error("--ort-threads must be between 1 and 16")
    if args.warmups < 2 or args.passes < 1 or not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        parser.error("require at least two warmups, one measured pass, and threshold in [0, 1]")
    if not args.legacy and (args.encoder is None or args.neck is None):
        parser.error("bridge mode requires --encoder and --neck")
    if not 0 <= args.core <= (1 << 32) - 1:
        parser.error("--core must fit uint32")
    if args.all_masks and args.masks is None:
        parser.error("--all-masks requires --masks")
    if args.masks is not None and (args.masks.suffix != ".npz" or args.masks.resolve() == args.report.resolve()):
        parser.error("--masks must end in .npz and differ from report")
    if args.legacy and (args.encoder is not None or args.neck is not None):
        parser.error("--legacy uses its standard encoder and does not accept --encoder or --neck")
    if not 1 <= args.parallel_masks <= 16:
        parser.error("--parallel-masks must be between 1 and 16")
    if args.legacy and (args.vector_roi or args.parallel_masks != 1 or args.inplace_image
                        or args.native_mask_dot_lib is not None):
        parser.error("the ROI, mask-thread, native mask dot and image options require bridge mode")
    return args


if __name__ == "__main__":
    run(arguments(), cli=True)
