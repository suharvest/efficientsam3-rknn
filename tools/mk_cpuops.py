#!/usr/bin/env python3
"""Cost of CPU-resident ops in an RKNN graph: N alternating Sin/Cos on a small tensor,
then one MatMul. usage: mk_cpuops.py <out_prefix> <N>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out, N = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(0)
x = rng.normal(0, 1, (201, 1, 256)).astype(np.float32)
W = rng.normal(0, 0.06, (256, 256)).astype(np.float32)
nodes = [helper.make_node("Split", ["x", "ax"], ["a", "b"], axis=2, name="split")]  # opset 17: lengths input
cur = "a"
for i in range(N):
    o = f"t{i}"
    nodes.append(helper.make_node("Sin" if i % 2 == 0 else "Cos", [cur], [o], name=f"op{i}")); cur = o
nodes += [helper.make_node("Concat", ["b", cur], ["c"], axis=2, name="cat"), helper.make_node("MatMul", ["c", "W"], ["y"], name="mm")]
g = helper.make_graph(nodes, "cpuops", [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
                      [helper.make_tensor_value_info("y", TensorProto.FLOAT, [201, 1, 256])],
                      initializer=[numpy_helper.from_array(np.array([128, 128], np.int64), "ax"), numpy_helper.from_array(W, "W")])

m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, out + ".onnx")
np.savez(out + "_ref.npz", x=x); print(out, "N =", N)
