#!/usr/bin/env python3
"""fp16-friendly symlog micro-benchmark: sign(d)*log2(|d|+1) via  ln(1+t) = 2*atanh(t/(t+2)),
atanh series to u^11. usage: mk_symlog_c.py <out_prefix>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
rng = np.random.default_rng(0)
d = (rng.normal(0, 0.03, (1, 200, 36, 2)) * np.exp(rng.uniform(-3, 0, (1, 200, 36, 2)))).astype(np.float32)
n = helper.make_node
nodes = [n("Abs", ["d"], ["a"]), n("Add", ["a", "two"], ["a2"]), n("Div", ["a", "a2"], ["u"]),
         n("Mul", ["u", "u"], ["u2"]), n("Mul", ["u2", "u"], ["u3"]), n("Mul", ["u3", "u2"], ["u5"]), n("Mul", ["u5", "u2"], ["u7"]),
         n("Mul", ["u7", "u2"], ["u9"]), n("Mul", ["u9", "u2"], ["u11"]),
         n("Div", ["u3", "c3"], ["t3"]), n("Div", ["u5", "c5"], ["t5"]), n("Div", ["u7", "c7"], ["t7"]), n("Div", ["u9", "c9"], ["t9"]), n("Div", ["u11", "c11"], ["t11"]),
         n("Add", ["u", "t3"], ["s1"]), n("Add", ["s1", "t5"], ["s2"]), n("Add", ["s2", "t7"], ["s3"]), n("Add", ["s3", "t9"], ["s4"]), n("Add", ["s4", "t11"], ["s5"]),
         n("Mul", ["s5", "two"], ["l"]), n("Div", ["l", "ln2"], ["l2"]),
         n("Add", ["a", "eps"], ["ae"]), n("Div", ["d", "ae"], ["s"]), n("Clip", ["s", "lo", "hi"], ["sc"]), n("Mul", ["sc", "l2"], ["y"])]
init = [numpy_helper.from_array(np.array(v, np.float32), nm) for v, nm in
        ((2.0, "two"), (0.6931471805599453, "ln2"), (1e-6, "eps"), (-1.0, "lo"), (1.0, "hi"), (3.0, "c3"), (5.0, "c5"), (7.0, "c7"), (9.0, "c9"), (11.0, "c11"))]
g = helper.make_graph(nodes, "symlogC", [helper.make_tensor_value_info("d", TensorProto.FLOAT, list(d.shape))],
                      [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(d.shape))], initializer=init)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, out + ".onnx")
np.savez(out + "_ref.npz", d=d, y=(np.sign(d) * np.log2(np.abs(d) + 1.0)).astype(np.float32))
print(out, "|d| median", float(np.median(np.abs(d))), "max", float(np.abs(d).max()))
