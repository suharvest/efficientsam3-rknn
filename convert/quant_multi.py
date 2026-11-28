#!/usr/bin/env python3
"""Quantize a multi-input graph (RKNN INT8 w8a8, or weight-only w4a16 on RK3576).

usage: quant_multi.py <onnx under models/> <platform> <w4a16|w8a8> <dataset.txt> <out_name>
dataset.txt: one line per calibration sample = paths of the .npy inputs in graph-input order.
"""
import os
import sys

import onnx

from rknn.api import RKNN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


def ret(x):
    """RKNN calls return either an int or (ret, msg)."""
    return x[0] if isinstance(x, tuple) else x


def main():
    src, platform, dtype, dataset, name = sys.argv[1:6]
    path = os.path.join(MODELS, src)
    m = onnx.load(path, load_external_data=False)
    sizes = [[d.dim_value for d in i.type.tensor_type.shape.dim] for i in m.graph.input]
    inputs = [i.name for i in m.graph.input]
    rk = RKNN()
    cfg = rk.config(mean_values=None, std_values=None, target_platform=platform, optimization_level=3,
                    quantized_dtype=dtype)
    load = rk.load_onnx(model=path, inputs=None, input_size_list=sizes)
    n = sum(1 for _ in open(dataset))
    print(f"config ret={ret(cfg)} load ret={ret(load)} inputs={inputs} sizes={sizes} calib samples={n}", flush=True)
    if ret(load) != 0:
        raise SystemExit("load failed")
    b = rk.build(do_quantization=True, dataset=dataset)
    print(f"build ({dtype}) ret={ret(b)} {b[1] if ret(b) else ''}", flush=True)
    if ret(b) != 0:
        raise SystemExit("build failed")
    dst = os.path.join(MODELS, f"{name}_{dtype}_{platform}.rknn")
    e = rk.export_rknn(dst)
    print(f"export ret={ret(e)} -> {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)" if ret(e) == 0 else f"export failed {e}")
    rk.release()


if __name__ == "__main__":
    main()
