#!/usr/bin/env python3
"""Convert the two exported ONNX graphs to RKNN.

usage:
  uv run python convert/convert.py --platform rk3588 [--quantize encoder] [--jobs]

Input shapes are read from the ONNX graphs, so this script has no hard-coded
feature-map sizes. Inputs are already normalized upstream, so no mean/std is set.
"""
import argparse
import os
import sys

import onnx
from rknn.api import RKNN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")

# One decoder graph per prompt-token count (see export/es3_wrappers.py::DECODER_NS).
DECODER_NS = (2, 3, 4, 5, 6, 7, 9)
GRAPHS = {
    "encoder": "es3_rvm_encoder_1008.onnx",
    "decoder": "es3_rvm_decoder_n{n}.onnx",
}


def onnx_inputs(path):
    m = onnx.load(path, load_external_data=False)
    out = []
    for i in m.graph.input:
        dims = [d.dim_value if d.dim_value else d.dim_param for d in i.type.tensor_type.shape.dim]
        out.append((i.name, dims))
    return out


def convert(kind, platform, quantize, src_name, out_name, cpu_ops=(), target=None, disable_rules=(),
             scale_attn=True):
    src = os.path.join(MODELS, src_name)
    # rknn-toolkit2 2.3.2 (arm64, py3.12) fails with KeyError 'Constant' when the
    # graph still has Constant nodes; fold them into initializers first.
    sys.path.insert(0, os.path.join(ROOT, "export"))
    from fold_constants import fold

    folded = os.path.join(MODELS, "rk_" + src_name.replace("es3_rvm_", ""))
    fold(src, folded, scale_attn=scale_attn)
    src = folded
    inputs = onnx_inputs(src)
    print(f"[{kind}] inputs: {inputs}")
    size_list = []
    for _, dims in inputs:
        if not all(isinstance(d, int) for d in dims):
            raise SystemExit(f"dynamic shape in {src}: {dims}; fix it at export time")
        size_list.append(dims)

    rknn = RKNN(verbose=False)
    # rknn.config returns (ret, msg) tuples; fail closed on any non-zero status.
    steps = []
    extra = {}
    if cpu_ops:  # run these ONNX node types on the CPU: op_target={node_index_in_onnx: 'cpu'}
        onnx_m = onnx.load(src, load_external_data=False)
        ids = [str(i) for i, n in enumerate(onnx_m.graph.node) if n.op_type in cpu_ops]
        if not ids:
            raise SystemExit(f"no ONNX nodes of type {cpu_ops} in {src}")
        print(f"[{kind}] {len(ids)} ONNX nodes ({sorted(cpu_ops)}) -> CPU, indices {ids[:8]}...")
        extra["op_target"] = {i: "cpu" for i in ids}
    if target:
        extra["target_platform"] = target
    if disable_rules:
        extra["disable_rules"] = list(disable_rules)
    steps.append(rknn.config(mean_values=None, std_values=None, target_platform=platform,
                             optimization_level=3, float_dtype="float16", **extra))
    steps.append(rknn.load_onnx(model=src, inputs=None, input_size_list=size_list))
    dataset = None
    if quantize:
        dataset = os.path.join(MODELS, "calib_images.txt")
        if not os.path.exists(dataset):
            raise SystemExit(f"quantization requested but {dataset} is missing")
    steps.append(rknn.build(do_quantization=bool(quantize), dataset=dataset))
    dst = os.path.join(MODELS, f"{out_name}_{platform}.rknn")
    steps.append(rknn.export_rknn(dst))
    try:
        for op, res in zip(("config", "load_onnx", "build", "export_rknn"), steps):
            ret, msg = res if isinstance(res, tuple) else (res, "")
            print(f"  {op:12s} ret={ret} {msg}")
            if ret != 0:
                raise SystemExit(f"{kind}: {op} failed")
    finally:
        rknn.release()
    print(f"[{kind}] wrote {dst} ({os.path.getsize(dst)/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="rk3588", choices=["rk3588", "rk3576"])
    ap.add_argument("--graphs", nargs="+", default=["encoder", "decoder"], choices=list(GRAPHS))
    ap.add_argument("--quantize", nargs="*", default=[], help="graphs to quantize to int8")
    ap.add_argument("--onnx", help="convert one arbitrary ONNX under models/ (overrides --graphs)")
    ap.add_argument("--cpu-ops", default="", help="comma list of ONNX op types (e.g. MatMul) to run on CPU")
    ap.add_argument("--disable-rules", default="", help="comma list of toolkit fusion rules to disable")
    ap.add_argument("--no-scale-attn", action="store_true",
                    help="graphs other than the EfficientViT image encoder (no ReLU linear attention)")
    ap.add_argument("--name", help="output base name for --onnx (default: file stem)")
    args = ap.parse_args()
    tag = "int8" if args.quantize else "fp16"
    if args.onnx:
        name = args.name or os.path.splitext(os.path.basename(args.onnx))[0]
        convert(args.onnx, args.platform, False, os.path.basename(args.onnx), name,
                cpu_ops=tuple(x for x in args.cpu_ops.split(",") if x),
                disable_rules=tuple(x for x in args.disable_rules.split(",") if x),
                scale_attn=not args.no_scale_attn)
        return 0
    for kind in args.graphs:
        variants = [("", GRAPHS[kind])] if kind == "encoder" else \
            [(f"_n{n}", GRAPHS[kind].format(n=n)) for n in DECODER_NS]
        for suffix, path in variants:
            convert(kind, args.platform, kind in args.quantize, path, f"{kind}{suffix}_{tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
