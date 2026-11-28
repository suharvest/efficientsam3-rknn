#!/usr/bin/env python3
"""Key-chunked attention micro-benchmark: softmax over keys computed as per-chunk
(exp, max, sum) + exact combine, so no kernel ever sees > chunk keys.
usage: mk_attn_chunked.py <out_prefix> <Nq> <Nk> <chunk>"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out, NQ, NK, C = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
D, H = 256, 8
rng = np.random.default_rng(0)
Q = rng.normal(0, 1, (1, NQ, D)).astype(np.float32)
K, V = (rng.normal(0, 1, (1, NK, D)).astype(np.float32) for _ in range(2))
nodes, init = [], [
    numpy_helper.from_array(np.array([1, NQ, H, D // H], np.int64), "shq"),
    numpy_helper.from_array(np.array([1, NK, H, D // H], np.int64), "skv"),  # (1,NK,H,dh), token-major
    numpy_helper.from_array(np.array([1, NQ, D], np.int64), "sx"),
    numpy_helper.from_array(np.array((D // H) ** -0.5, np.float32), "scale"),
    numpy_helper.from_array(np.array([3], np.int64), "ax3"),  # ReduceSum takes axes as an input (opset 13+)
]
nodes += [helper.make_node("Reshape", ["Q", "shq"], ["Qh"]), helper.make_node("Transpose", ["Qh"], ["Qt"], perm=[0, 2, 1, 3]),
          helper.make_node("Reshape", ["K", "skv"], ["Kh"]), helper.make_node("Transpose", ["Kh"], ["Kt"], perm=[0, 2, 3, 1]),  # (1,H,dh,NK)
          helper.make_node("Transpose", ["Kh"], ["Vt"], perm=[0, 2, 1, 3])]  # (1,H,NK,dh)
chunks = [(i, min(i + C, NK)) for i in range(0, NK, C)]
init.append(numpy_helper.from_array(np.array([3], np.int64), "ax"))
init.append(numpy_helper.from_array(np.array([1], np.int64), "axr"))
init.append(numpy_helper.from_array(np.array([H, D // H, C], np.int64), "kshp"))
ms, Os, ls = [], [], []
for ci, (a, b) in enumerate(chunks):
    n = b - a
    init.append(numpy_helper.from_array(np.array([a], np.int64), f"st{ci}"))
    init.append(numpy_helper.from_array(np.array([b], np.int64), f"en{ci}"))
    nodes += [helper.make_node("Slice", ["Kt", f"st{ci}", f"en{ci}", "ax"], [f"Kc{ci}"]),
              helper.make_node("Slice", ["Vt", f"st{ci}", f"en{ci}", "ax2"], [f"Vc{ci}"]),
              helper.make_node("MatMul", ["Qt", f"Kc{ci}"], [f"S{ci}"]), helper.make_node("Mul", [f"S{ci}", "scale"], [f"Ss{ci}"]),
              helper.make_node("ReduceMax", [f"Ss{ci}"], [f"m{ci}"], axes=[3], keepdims=1),
              helper.make_node("Sub", [f"Ss{ci}", f"m{ci}"], [f"d{ci}"]), helper.make_node("Exp", [f"d{ci}"], [f"e{ci}"]),
              helper.make_node("ReduceSum", [f"e{ci}", "ax3"], [f"l{ci}"], keepdims=1),
              helper.make_node("MatMul", [f"e{ci}", f"Vc{ci}"], [f"Oc{ci}"])]
    ms.append(f"m{ci}"); Os.append(f"Oc{ci}"); ls.append(f"l{ci}")
# combine: m = max_c m_c ; w_c = exp(m_c - m) ; O = sum w_c O_c ; l = sum w_c l_c ; out = O / l
nodes.append(helper.make_node("Concat", ms, ["Mall"], axis=3)); nodes.append(helper.make_node("ReduceMax", ["Mall"], ["M"], axes=[3], keepdims=1))
wo, wl = [], []
for ci in range(len(chunks)):
    nodes += [helper.make_node("Sub", [f"m{ci}", "M"], [f"dm{ci}"]), helper.make_node("Exp", [f"dm{ci}"], [f"w{ci}"]),
              helper.make_node("Mul", [f"w{ci}", f"Oc{ci}"], [f"Ow{ci}"]), helper.make_node("Mul", [f"w{ci}", f"l{ci}"], [f"lw{ci}"])]
    wo.append(f"Ow{ci}"); wl.append(f"lw{ci}")
def add_chain(names, out):
    acc = names[0]
    for i, nm in enumerate(names[1:]):
        o = f"{out}_{i}" if i < len(names) - 2 else out
        nodes.append(helper.make_node("Add", [acc, nm], [o]))
        acc = o
    if len(names) == 1:
        nodes.append(helper.make_node("Identity", [names[0]], [out]))
    return out


add_chain(wo, "O"); add_chain(wl, "L")
nodes += [helper.make_node("Div", ["O", "L"], ["Yh"]), helper.make_node("Transpose", ["Yh"], ["Yt"], perm=[0, 2, 1, 3]),
          helper.make_node("Reshape", ["Yt", "sx"], ["Y"])]
g = helper.make_graph(nodes, "attn_chunked", [helper.make_tensor_value_info("Q", TensorProto.FLOAT, [1, NQ, D])] + [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, NK, D]) for n in ("K", "V")],
                      [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, NQ, D])], initializer=init)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, out + "_attn.onnx")
q = Q.reshape(1, NQ, H, D // H).transpose(0, 2, 1, 3); k, v = (t.reshape(1, NK, H, D // H).transpose(0, 2, 1, 3) for t in (K, V))
s = q @ k.transpose(0, 1, 3, 2) * (D // H) ** -0.5
p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
np.savez(out + "_ref.npz", Q=Q, K=K, V=V, Y_attn=(p @ v).transpose(0, 2, 1, 3).reshape(1, NQ, D).astype(np.float32), gm_attn=float(2 * 2 * H * NQ * NK * (D // H) / 1e9))
print(out, f"queries {NQ} keys {NK} chunk {C} -> {len(chunks)} chunks")
