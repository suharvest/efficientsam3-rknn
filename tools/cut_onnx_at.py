#!/usr/bin/env python3
"""Cut an ONNX graph at a node index: every tensor produced before `idx` and consumed at
or after it becomes a graph output; later nodes are dropped. Profiling aid only.
usage: cut_onnx_at.py <in.onnx> <out.onnx> <node_idx>
       cut_onnx_at.py <in.onnx> first-consumer-of:<tensor>   (prints the node index)"""
import sys

import onnx
from onnx import TensorProto, helper, shape_inference

src, dst, what = sys.argv[1:4]
m = onnx.load(src)
g = m.graph
if what.startswith("first-consumer-of:"):
    name = what.split(":", 1)[1]
    idx = next(i for i, n in enumerate(g.node) if name in n.input)
    print(idx)
    sys.exit(0)
idx = int(what)
inf = shape_inference.infer_shapes(onnx.load(src))
vi = {v.name: v for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
out_names, ins = [], set(i.name for i in g.input)
for j, n in enumerate(g.node):
    if j >= idx:
        continue
    for o in n.output:
        if o and any(o in later.input for later in g.node[idx:]) and o not in out_names:
            out_names.append(o)
keep = list(g.node[:idx])
del g.node[:]
g.node.extend(keep)
del g.output[:]
for nm in out_names:
    et = vi[nm].type.tensor_type.elem_type if nm in vi else TensorProto.FLOAT
    dims = [d.dim_value or d.dim_param for d in vi[nm].type.tensor_type.shape.dim] if nm in vi else None
    g.output.append(helper.make_tensor_value_info(nm, et, dims))
live = {i for n in g.node for i in n.input}
del g.initializer[:]
g.initializer.extend(t for t in inf.graph.initializer if t.name in live)
onnx.save(m, dst)
print(dst, len(keep), "nodes; outputs:", [(nm, [d.dim_value or "?" for d in vi[nm].type.tensor_type.shape.dim]) for nm in out_names])
