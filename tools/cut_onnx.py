#!/usr/bin/env python3
"""Truncate an ONNX graph so that the given tensor names become the outputs.
usage: cut_onnx.py <in.onnx> <out.onnx> <tensor>[,<tensor>...]   (profiling aid only)"""
import sys

import onnx
from onnx import shape_inference, helper

src, dst, names = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
m = onnx.load(src)
inf = shape_inference.infer_shapes(m)
vi = {v.name: v for v in list(inf.graph.value_info) + list(m.graph.input)}
keep, needed = [], set(names)
for n in reversed(m.graph.node):
    if any(o in needed for o in n.output):
        keep.append(n)
        needed.update(i for i in n.input if i)
keep.reverse()
del m.graph.node[:]
m.graph.node.extend(keep)
del m.graph.output[:]
for nm in names:
    v = vi[nm]
    m.graph.output.append(helper.make_tensor_value_info(nm, v.type.tensor_type.elem_type,
                                                        [d.dim_value for d in v.type.tensor_type.shape.dim]))
live = {i for n in m.graph.node for i in n.input}
del m.graph.initializer[:]
m.graph.initializer.extend(t for t in inf.graph.initializer if t.name in live)
onnx.save(m, dst)
print(dst, len(keep), "nodes")
