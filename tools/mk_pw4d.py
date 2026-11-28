#!/usr/bin/env python3
"""Pointwise MLP on a (1,200,36,2) tensor written 4-D (as the exporter emits) vs 3-D (1,7200,2).
usage: mk_pw4d.py <out_prefix> <4d|3d>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out, mode = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
d = rng.normal(0, 0.05, (1, 200, 36, 2)).astype(np.float32)
W1 = rng.normal(0, 0.06, (2, 256)).astype(np.float32); B1 = rng.normal(0, 0.5, 256).astype(np.float32)
W2 = rng.normal(0, 0.06, (256, 8)).astype(np.float32); B2 = rng.normal(0, 0.5, 8).astype(np.float32)
n = helper.make_node
if mode == "4d":
    xshape, nodes = [1, 200, 36, 2], [n("MatMul", ["x", "W1"], ["h"]), n("Add", ["h", "B1"], ["a"]), n("Relu", ["a"], ["r"]), n("MatMul", ["r", "W2"], ["h2"]), n("Add", ["h2", "B2"], ["y"])]
else:
    xshape, nodes = [1, 7200, 2], [n("MatMul", ["x", "W1"], ["h"]), n("Add", ["h", "B1"], ["a"]), n("Relu", ["a"], ["r"]), n("MatMul", ["r", "W2"], ["h2"]), n("Add", ["h2", "B2"], ["y"]), n("Reshape", ["y", "sh"], ["z"])]
    nodes[-1].output[0] = "y"
init = [numpy_helper.from_array(W1, "W1"), numpy_helper.from_array(B1, "B1"), numpy_helper.from_array(W2, "W2"), numpy_helper.from_array(B2, "B2")]
if mode == "3d":
    init.append(numpy_helper.from_array(np.array([1, 200, 36, 8], np.int64), "sh"))
g = helper.make_graph(nodes, "pw", [helper.make_tensor_value_info("x", TensorProto.FLOAT, xshape)], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 200, 36, 8])], initializer=init)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, out + ".onnx")
h = np.maximum(d @ W1 + B1, 0) @ W2 + B2
np.savez(out + "_ref.npz", x=d, y=h.astype(np.float32)); print(out)
