#!/usr/bin/env python3
"""Micro-benchmark graphs for one transformer layer on the NPU (profiling aid).
usage: mk_attn_bench.py <out_prefix> <tokens>
Writes <out>_attn.onnx (Q,K,V -> MHA out), <out>_ffn.onnx (x -> FFN out), <out>_ref.npz"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out, N = sys.argv[1], int(sys.argv[2])
NQ = int(sys.argv[3]) if len(sys.argv) > 3 else N  # query rows may differ from key rows
D, H, F = 256, 8, 2048
rng = np.random.default_rng(0)
W1 = rng.normal(0, 0.04, (D, F)).astype(np.float32); B1 = rng.normal(0, 0.02, F).astype(np.float32)
W2 = rng.normal(0, 0.02, (F, D)).astype(np.float32); B2 = rng.normal(0, 0.02, D).astype(np.float32)
Q = rng.normal(0, 1, (1, NQ, D)).astype(np.float32)
K, V = (rng.normal(0, 1, (1, N, D)).astype(np.float32) for _ in range(2))
x = rng.normal(0, 1, (1, NQ, D)).astype(np.float32)

# attention: (1,N,D) -> heads (H,N,dh) ; scores = Q K^T / sqrt(dh) ; softmax over keys ; out
att = [
    helper.make_node("Reshape", ["Q", "sh"], ["Qh"]), helper.make_node("Transpose", ["Qh"], ["Qt"], perm=[0, 2, 1, 3]),
    helper.make_node("Reshape", ["K", "shk"], ["Kh"]), helper.make_node("Transpose", ["Kh"], ["Kt"], perm=[0, 2, 1, 3]),
    helper.make_node("Reshape", ["V", "shk"], ["Vh"]), helper.make_node("Transpose", ["Vh"], ["Vt"], perm=[0, 2, 1, 3]),
    helper.make_node("Transpose", ["Kt"], ["Ktt"], perm=[0, 1, 3, 2]),
    helper.make_node("MatMul", ["Qt", "Ktt"], ["S"]), helper.make_node("Mul", ["S", "scale"], ["Ss"]),
    helper.make_node("Softmax", ["Ss"], ["P"], axis=-1), helper.make_node("MatMul", ["P", "Vt"], ["O"]),
    helper.make_node("Transpose", ["O"], ["Ot"], perm=[0, 2, 1, 3]), helper.make_node("Reshape", ["Ot", "sx"], ["Y"]),
]
g = helper.make_graph(att, "attn", [helper.make_tensor_value_info("Q", TensorProto.FLOAT, [1, NQ, D])] + [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, N, D]) for n in ("K", "V")],
                      [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, NQ, D])],
                      initializer=[numpy_helper.from_array(np.array([1, NQ, H, D // H], np.int64), "sh"), numpy_helper.from_array(np.array([1, N, H, D // H], np.int64), "shk"),
                                   numpy_helper.from_array(np.array([1, NQ, D], np.int64), "sx"),
                                   numpy_helper.from_array(np.array((D // H) ** -0.5, np.float32), "scale")])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, out + "_attn.onnx")
# ffn
ff = [helper.make_node("MatMul", ["X", "W1"], ["H1"]), helper.make_node("Add", ["H1", "B1"], ["A1"]),
      helper.make_node("Relu", ["A1"], ["R1"]), helper.make_node("MatMul", ["R1", "W2"], ["H2"]), helper.make_node("Add", ["H2", "B2"], ["Y"])]
g = helper.make_graph(ff, "ffn", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, NQ, D])],
                      [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, NQ, D])],
                      initializer=[numpy_helper.from_array(W1, "W1"), numpy_helper.from_array(B1, "B1"),
                                   numpy_helper.from_array(W2, "W2"), numpy_helper.from_array(B2, "B2")])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, out + "_ffn.onnx")
# numpy references
q = Q.reshape(1, NQ, H, D // H).transpose(0, 2, 1, 3)
k, v = (t.reshape(1, N, H, D // H).transpose(0, 2, 1, 3) for t in (K, V))
s = q @ k.transpose(0, 1, 3, 2) * (D // H) ** -0.5
p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
o = (p @ v).transpose(0, 2, 1, 3).reshape(1, NQ, D)
np.savez(out + "_ref.npz", Q=Q, K=K, V=V, X=x, Y_attn=o.astype(np.float32), Y_ffn=(np.maximum(x @ W1 + B1, 0) @ W2 + B2).astype(np.float32),
         gm_attn=float(2 * 2 * H * NQ * N * (D // H) / 1e9), gm_ffn=float(2 * NQ * D * F / 1e9))
print(out, "queries", NQ, "keys", N, f"attn {2 * 2 * H * NQ * N * (D // H) / 1e9:.2f} GMAC")
