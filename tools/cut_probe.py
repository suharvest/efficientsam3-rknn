#!/usr/bin/env python3
"""Build a prefix probe graph by backward slicing (no dangling nodes, topologically ordered).

usage: cut_probe.py <in.onnx> <out.onnx> <cut_node_idx|--before-consumer-of TENSOR>
The probe computes every tensor produced before the cut and consumed at/after it.
Also writes <out>_ref_<case>.npz for each <inputs_prefix>_<case>.npz (ORT, fp32) and
<out>_inputs.txt listing the graph-input names (the toolkit may drop unused inputs).
"""
import glob
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, shape_inference


def boundary(model, idx):
    g = model.graph
    outs = []
    for j, n in enumerate(g.node):
        if j >= idx:
            continue
        for o in n.output:
            if o and any(o in later.input for later in g.node[idx:]) and o not in outs:
                outs.append(o)
    return outs


def slice_backward(model, wanted):
    """Keep only nodes needed to produce `wanted` from the graph inputs."""
    g = model.graph
    needed = set(wanted)
    keep = []
    for n in reversed(list(g.node)):
        if any(o in needed for o in n.output):
            keep.append(n)
            needed.update(i for i in n.input if i)
    keep.reverse()
    del g.node[:]
    g.node.extend(keep)
    live = {i for n in g.node for i in n.input}
    del g.initializer[:]
    g.initializer.extend(t for t in model.graph.initializer if False)  # placeholder (replaced below)
    return keep


def main():
    src, dst, what = sys.argv[1:4]
    only = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else None  # restrict boundary outputs by name
    model = onnx.load(src)
    inf = shape_inference.infer_shapes(model)
    vi = {v.name: v for v in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output)}
    inits = {t.name: t for t in inf.graph.initializer}
    g = model.graph
    if what.startswith("--before-consumer-of:"):
        name = what.split(":", 1)[1]
        idx = next(i for i, n in enumerate(g.node) if name in n.input)
    else:
        idx = int(what)
    outs = boundary(model, idx)
    if len(sys.argv) > 5:  # --extra interior tensors to expose as outputs as well
        outs += [t for t in sys.argv[5].split(",") if t not in outs]
    if only:
        outs = [o for o in outs if any(o == x or o.startswith(x + "_") or (x.endswith("*") and o.startswith(x[:-1])) for x in only)]
    # keep nodes needed for the boundary outputs, original order (topological)
    needed = set(outs)
    keep = []
    for n in reversed(list(g.node)):
        if any(o in needed for o in n.output):
            keep.append(n)
            needed.update(i for i in n.input if i)
    keep.reverse()
    del g.node[:]
    g.node.extend(keep)
    used_inputs = [i for i in g.input if any(i.name in n.input for n in g.node)]
    del g.input[:]
    g.input.extend(used_inputs)
    del g.output[:]
    for o in outs:
        v = vi[o]
        dims = [d.dim_value if d.dim_value else d.dim_param or "?" for d in v.type.tensor_type.shape.dim]
        g.output.append(helper.make_tensor_value_info(o, v.type.tensor_type.elem_type, dims))
    live = {i for n in g.node for i in n.input}
    del g.initializer[:]
    g.initializer.extend(t for k, t in inits.items() if k in live)
    # optional reductions of 4-D tensors to 3-D probes (4-D outputs are not faithfully
    # exported by the toolkit): --reduce TENSOR  adds <TENSOR>_rmax/_rsum over the last axis
    reds = sys.argv[sys.argv.index("--reduce") + 1].split(",") if "--reduce" in sys.argv else []
    for t in reds:
        for kind, op in (("rmax", "ReduceMax"), ("rsum", "ReduceSum")):
            nm = f"{t}_{kind}"
            if op == "ReduceMax":
                g.node.append(helper.make_node(op, [t], [nm], axes=[-1], keepdims=0, name=nm))
            else:
                g.node.append(helper.make_node(op, [t, nm + "_ax"], [nm], keepdims=0, name=nm))
                g.initializer.append(helper.make_tensor(nm + "_ax", TensorProto.INT64, [1], [-1]))
            g.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, [d for d in [vi[t].type.tensor_type.shape.dim[i].dim_value for i in range(3)]]))
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    names_in = [i.name for i in g.input]
    open(dst.replace(".onnx", "_inputs.txt"), "w").write(",".join(names_in))
    print(f"{dst}: {len(g.node)} nodes, inputs={names_in}, outputs={[(o, [d.dim_value for d in vi[o].type.tensor_type.shape.dim]) for o in outs]}")
    sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    onames = [o.name for o in sess.get_outputs()]
    for f in sorted(glob.glob(dst.replace(".onnx", "").rsplit("/", 1)[0] + "/p2c_inputs_*.npz")):
        case = os.path.basename(f)[len("p2c_inputs_"):-4]
        allinp = dict(np.load(f))
        try:
            out = sess.run(None, {k: allinp[k] for k in names_in})
        except KeyError as e:
            print("  skip", case, "missing input", e)
            continue
        np.savez(dst.replace(".onnx", f"_ref_{case}.npz"), names=np.array(onames), **{f"o{i}": v.astype(np.float32) for i, v in enumerate(out)})
    print("  refs written for inputs", names_in)


if __name__ == "__main__":
    main()
