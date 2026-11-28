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
from onnx import AttributeProto, TensorProto, helper, numpy_helper, shape_inference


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


def clamp_open_slices(m):
    """Slice ends of INT64_MAX (torch `x[..., 1:]`) overflow in fp16 -> inf.
    Replace them with the real length of the sliced axis (shape inference)."""
    inferred = shape_inference.infer_shapes(m)
    g = m.graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(inferred.graph.value_info) + list(g.input) if v.type.tensor_type.HasField("shape")}
    inits = {t.name: t for t in g.initializer}
    prod = {o: n for n in g.node for o in n.output}

    def const_ints(name):  # initializer, or Cast/Reshape of one (shape not needed)
        if name in inits:
            return numpy_helper.to_array(inits[name]).astype(np.int64)
        p = prod.get(name)
        if p is not None and p.op_type in ("Cast", "Reshape"):
            return const_ints(p.input[0])
        return None

    n_fixed = 0
    for node in g.node:
        if node.op_type != "Slice" or len(node.input) < 4:
            continue
        starts, ends, axes = (np.atleast_1d(v) if v is not None else None for v in (const_ints(i) for i in node.input[1:4]))
        if ends is None or not (np.abs(ends.astype(object)) > 2**31).any():
            continue
        dims = shapes.get(node.input[0])
        if dims is None or axes is None:
            raise SystemExit(f"cannot clamp open-ended Slice {node.name}: shape/axes unknown")
        ends = ends.copy()
        for k, ax in enumerate(axes):
            if abs(int(ends[k])) > 2**31:
                ends[k] = dims[int(ax)]  # negative steps are not used by this exporter
        new = node.input[2] + f"_clamp{n_fixed}"
        g.initializer.append(numpy_helper.from_array(ends.astype(np.int64), new))
        node.input[2] = new
        n_fixed += 1
    return n_fixed


def scale_linear_attention(m, k=4):
    """EfficientViT ReLU-linear attention: `pad(q) @ relu(k)^T` sums K >= 1024
    products per element (K = H*W of the 63x63 level), overflowing fp16 on the NPU.
    Scaling both MatMul inputs by 2^-k keeps the accumulator in range; the
    downstream normalisation (Div by the padded "ones" row of the same product)
    carries the same 2^-2k and cancels it exactly. Only the K-reducing MatMul is
    touched (the following a @ relu(v) has K = 16). Returns the number scaled.
    """
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    inferred = shape_inference.infer_shapes(m)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(inferred.graph.value_info) + list(g.input)}

    def through(name):
        while name in prod and prod[name].op_type in ("Transpose", "Pad", "Reshape", "Identity", "Cast", "Slice"):
            name = prod[name].input[0]
        return name

    c, pre = 0, {}
    for n in g.node:
        if n.op_type != "MatMul":
            continue
        dims = shapes.get(n.input[0])
        if not dims or len(dims) < 2 or dims[-1] < 1024:
            continue
        ends = [through(i) for i in n.input[:2]]
        if not any(e in prod and prod[e].op_type == "Relu" for e in ends):
            continue
        for j, src in enumerate(n.input[:2]):
            nm = f"{n.output[0]}_scale{j}"
            g.initializer.append(numpy_helper.from_array(np.array(2.0 ** -k, np.float32), nm + "_c"))
            pre.setdefault(id(n), []).append(helper.make_node("Mul", [src, nm + "_c"], [nm], name=nm))
            n.input[j] = nm
            c += 1
    if c:  # insert each Mul directly before the MatMul it feeds (topological order)
        nodes = []
        for n in g.node:
            nodes.extend(pre.get(id(n), []))
            nodes.append(n)
        del g.node[:]
        g.node.extend(nodes)
    return c


def fold(src, dst):
    m = onnx.load(src)
    n_id, n_cast = drop_castlike(m)
    n_attn = scale_linear_attention(m)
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
    n_slice = clamp_open_slices(m)  # after folding: Slice bounds must be initializers
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"{dst}: folded {len(added)} Constant nodes -> initializers, removed {n_id} CastLike "
          f"(identity) / replaced {n_cast} with Cast, clamped {n_slice} open Slice ends, "
          f"scaled {n_attn // 2} linear-attention MatMuls (x2^-4), {len(keep)} nodes left")


if __name__ == "__main__":
    fold(sys.argv[1], sys.argv[2])
