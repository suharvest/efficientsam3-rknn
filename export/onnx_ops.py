#!/usr/bin/env python3
"""Print op histograms, parameter counts, file sizes and I/O signatures of the
exported ONNX models; write the report to models/onnx_ops.txt (files: argv, default the SAM1 encoder)."""
import collections
import os

import onnx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
import sys

FILES = [os.path.basename(f) for f in sys.argv[1:]] or ["es3_rvm_encoder_1008.onnx"]


def shape_str(vi):
    dims = []
    for d in vi.type.tensor_type.shape.dim:
        dims.append(d.dim_param or (str(d.dim_value) if d.HasField("dim_value") else "?"))
    return "(" + ", ".join(dims) + ")"


lines = []
for fname in FILES:
    path = os.path.join(MODELS, fname)
    model = onnx.load(path)
    g = model.graph
    hist = collections.Counter(n.op_type for n in g.node)
    init_bytes = sum(len(i.raw_data) + 4 * len(i.float_data)
                     for i in g.initializer)
    n_params = sum(i.ByteSize() for i in g.initializer)  # bytes incl. overhead
    n_elems = 0
    for i in g.initializer:
        n = 1
        for d in i.dims:
            n *= d
        n_elems += n
    init_names = {i.name for i in g.initializer}
    size = os.path.getsize(path)
    lines.append(f"== {fname}")
    lines.append(f"  file size: {size/1e6:.1f} MB")
    lines.append(f"  initializers: {len(g.initializer)} tensors, "
                 f"{n_elems/1e6:.2f}M params, {init_bytes/1e6:.1f} MB raw")
    lines.append(f"  nodes: {len(g.node)}")
    lines.append(f"  opset: {[(o.domain or 'ai.onnx', o.version) for o in model.opset_import]}")
    lines.append(f"  op histogram: {dict(hist.most_common())}")
    lines.append("  inputs (non-constant):")
    for vi in g.input:
        if vi.name not in init_names:
            lines.append(f"    {vi.name}: {shape_str(vi)}")
    lines.append("  outputs:")
    for vi in g.output:
        lines.append(f"    {vi.name}: {shape_str(vi)}")
    lines.append("")

report = "\n".join(lines)
out_path = os.path.join(MODELS, "onnx_ops.txt")
with open(out_path, "w") as f:
    f.write(report + "\n")
print(report)
print(f"written to {out_path}")
