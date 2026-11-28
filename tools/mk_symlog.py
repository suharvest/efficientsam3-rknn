#!/usr/bin/env python3
"""symlog(d) = sign(d)*log2(|d|+1) as exported (Sign lowered to Clip(x/(|x|+eps)), Log/Div),
in float32 tensors (A) and with the chain cast to double (B) to probe fp32/64 execution on the NPU board.
usage: mk_symlog.py <out A|B>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
rng = np.random.default_rng(0)
d = (rng.normal(0, 0.03, (1, 200, 36, 2)) * np.exp(rng.uniform(-3, 0, (1, 200, 36, 2)))).astype(np.float32)
if not out.endswith("C"):
  nodes = [helper.make_node("Abs", ["d"], ["a"]), helper.make_node("Add", ["a", "one"], ["a1"]),
         helper.make_node("Log", ["a1"], ["l"]), helper.make_node("Div", ["l", "ln2"], ["l2"]),
         helper.make_node("Add", ["a", "eps"], ["ae"]), helper.make_node("Div", ["d", "ae"], ["s"]),
         helper.make_node("Clip", ["s", "lo", "hi"], ["sc"]), helper.make_node("Mul", ["sc", "l2"], ["y0"])]
  init = [numpy_helper.from_array(np.array(1.0, np.float32), "one"), numpy_helper.from_array(np.array(0.6931472, np.float32), "ln2"),
        numpy_helper.from_array(np.array(1e-6, np.float32), "eps"), numpy_helper.from_array(np.array(-1.0, np.float32), "lo"),
        numpy_helper.from_array(np.array(1.0, np.float32), "hi")]
nodes[-1].output[0] = "y"
g = helper.make_graph(nodes, "symlog", [helper.make_tensor_value_info("d", TensorProto.FLOAT, list(d.shape))],
                      [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(d.shape))], initializer=init)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, out + ".onnx")
ref = np.sign(d) * np.log2(np.abs(d) + 1.0)
np.savez(out + "_ref.npz", d=d, y=ref.astype(np.float32)); print(out, "|d| median", float(np.median(np.abs(d))))
