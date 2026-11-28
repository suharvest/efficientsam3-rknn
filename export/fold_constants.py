#!/usr/bin/env python3
"""Fold every Constant node into a graph initializer (same output name).

rknn-toolkit2 2.3.2 (arm64, py3.12) fails in IRGraph.convert_to_fp32 with
KeyError: 'Constant' on graphs that contain Constant nodes. Initializers carry
the same tensors and load fine. Usage: fold_constants.py <in.onnx> <out.onnx>
"""
import sys

import numpy as np
import onnx
from onnx import AttributeProto, numpy_helper


def fold(src, dst):
    m = onnx.load(src)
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
    print(f"{dst}: folded {len(added)} Constant nodes -> initializers, {len(keep)} nodes left")


if __name__ == "__main__":
    fold(sys.argv[1], sys.argv[2])
