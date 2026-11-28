#!/usr/bin/env python3
"""One attention layer, optional key-padding mask (as an additive -1e4 bias, the way upstream
nn.MultiheadAttention applies it). usage: mk_attn_mask.py <out> <Nq> <Nk> <none|allvalid|padding>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out, NQ, NK, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
D, H = 256, 8
rng = np.random.default_rng(0)
Q = rng.normal(0, 1, (1, NQ, D)).astype(np.float32)
K, V = (rng.normal(0, 1, (1, NK, D)).astype(np.float32) for _ in range(2))
pad = np.zeros((1, NK), np.float32)
if mode == "padding":  # first 3 keys valid, rest padded (the "visual" text pattern), unless NK small
    pad[0, 3:] = 1.0
ins = {"Q": Q, "K": K, "V": V}
init = [numpy_helper.from_array(np.array([1, NQ, H, D // H], np.int64), "shq"),
        numpy_helper.from_array(np.array([1, NK, H, D // H], np.int64), "shk"),
        numpy_helper.from_array(np.array([1, NQ, D], np.int64), "sx"),
        numpy_helper.from_array(np.array((D // H) ** -0.5, np.float32), "scale")]
nodes = [helper.make_node("Reshape", ["Q", "shq"], ["Qh"]), helper.make_node("Transpose", ["Qh"], ["Qt"], perm=[0, 2, 1, 3]),
         helper.make_node("Reshape", ["K", "shk"], ["Kh"]), helper.make_node("Transpose", ["Kh"], ["Kt"], perm=[0, 2, 3, 1]),
         helper.make_node("Reshape", ["V", "shk"], ["Vh"]), helper.make_node("Transpose", ["Vh"], ["Vt"], perm=[0, 2, 1, 3]),
         helper.make_node("MatMul", ["Qt", "Kt"], ["S0"]), helper.make_node("Mul", ["S0", "scale"], ["S"])]
last = "S"
if mode != "none":
    ins["M"] = pad
    init += [numpy_helper.from_array(np.array([1e4], np.float32), "big"), numpy_helper.from_array(np.array([1.0], np.float32), "one")]
    nodes += [helper.make_node("Sub", ["one", "M"], ["Minv"]), helper.make_node("Mul", ["Minv", "big"], ["Mb"]),  # 0 valid, 1e4 padded
              helper.make_node("Unsqueeze", ["Mb", "ax12"], ["Mb4"]), helper.make_node("Add", ["S", "Mb4"], ["Sm"])]
    init += [numpy_helper.from_array(np.array([1, 2], np.int64), "ax12")]
    last = "Sm"
nodes += [helper.make_node("Softmax", [last], ["P"], axis=-1), helper.make_node("MatMul", ["P", "Vt"], ["O"]),
          helper.make_node("Transpose", ["O"], ["Ot"], perm=[0, 2, 1, 3]), helper.make_node("Reshape", ["Ot", "sx"], ["Y"])]
g = helper.make_graph(nodes, "attn", [helper.make_tensor_value_info(n, TensorProto.FLOAT, list(v.shape)) for n, v in ins.items()],
                      [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, NQ, D])], initializer=init)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, out + ".onnx")
q = Q.reshape(NQ, H, D // H).transpose(1, 0, 2); k, v = (t.reshape(NK, H, D // H).transpose(1, 0, 2) for t in (K, V))
s = q @ k.transpose(0, 2, 1) * (D // H) ** -0.5 - pad[0][None, None, :] * 1e4
p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
np.savez(out + "_ref.npz", **ins, Y=(p @ v).transpose(1, 0, 2).reshape(1, NQ, D).astype(np.float32))
print(out, NQ, NK, mode)
