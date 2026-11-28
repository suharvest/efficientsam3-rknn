#!/usr/bin/env python3
"""Fold every Constant node into a graph initializer (same output name).

Two rknn-toolkit2 / librknnrt 2.3.2 workarounds:
  1. Constant nodes -> initializers (IRGraph.convert_to_fp32 raises KeyError 'Constant').
  2. CastLike -> removed when source and target are both float (identity), else a
     Cast to the target type. The toolkit maps CastLike to a CPU op that
     librknnrt.so 2.3.2 does not implement (segfault in init_runtime on RK3588).
Usage: fold_constants.py <in.onnx> <out.onnx>
"""
import sys

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, numpy_helper, shape_inference


def drop_castlike(m):
    """Rewire CastLike nodes; returns the number of nodes removed/replaced."""
    inferred = shape_inference.infer_shapes(m)
    g = m.graph
    types = {}
    all_vi = list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)
    for vi in all_vi:
        types[vi.name] = vi.type.tensor_type.elem_type
    for t in g.initializer:
        types[t.name] = t.data_type
    keep, remap, n_id, n_cast = [], {}, 0, 0
    for node in g.node:
        if node.op_type == "CastLike" and len(node.input) == 2:
            src, to = types.get(node.input[0]), types.get(node.input[1])
            if to == 0:
                raise SystemExit(f"CastLike {node.name}: target type unknown")
            if src == 0:
                raise SystemExit(f"CastLike {node.name}: source type unknown")
            if src == to:
                remap[node.output[0]] = node.input[0]
                n_id += 1
                continue
            node.CopyFrom(onnx.helper.make_node("Cast", [node.input[0]], list(node.output),
                                                to=to, name=node.name))
            n_cast += 1
        keep.append(node)
    if n_id:
        del g.node[:]
        g.node.extend(keep)
        for node in g.node:
            for i, name in enumerate(node.input):
                if name in remap:
                    node.input[i] = remap[name]
        for out in g.output:
            if out.name in remap:
                out.name = remap[out.name]
    return n_id, n_cast


def fold(src, dst):
    m = onnx.load(src)
    n_id, n_cast = drop_castlike(m)
    g = m.graph
    keep, added = [], []
    for n in g.node:
        if n.op_type == "Constant" and len(n.output) == 1:
            a = n.attribute[0]
            if a.type == AttributeProto.TENSOR:
                t = onnx.TensorProto(); t.CopyFrom(a.t)
            elif a.type == AttributeProto.INTS:  # value_ints (Constant infers int64)
                t = numpy_helper.from_array(np.asarray(a.ints, np.int64))
            elif a.type == AttributeProto.FLOATS:
                t = numpy_helper.from_array(np.asarray(a.floats, np.float32))
            elif a.type == AttributeProto.FLOAT:
                t = numpy_helper.from_array(np.asarray(a.f, np.float32))
            elif a.type == AttributeProto.INT:
                t = numpy_helper.from_array(np.asarray(a.i, np.int64))
            else:
                raise SystemExit(f"unsupported Constant attribute {a.name} ({a.type})")
            t.name = n.output[0]
            added.append(t)
            continue
        keep.append(n)
    del g.node[:]
    g.node.extend(keep)
    g.initializer.extend(added)
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"{dst}: folded {len(added)} Constant nodes -> initializers, removed {n_id} CastLike "
          f"(identity) / replaced {n_cast} with Cast, {len(keep)} nodes left")


if __name__ == "__main__":
    fold(sys.argv[1], sys.argv[2])
