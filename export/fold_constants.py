#!/usr/bin/env python3
"""Fold every Constant node into a graph initializer (same output name).

Two rknn-toolkit2 / librknnrt 2.3.2 workarounds:
  1. Constant nodes -> initializers (IRGraph.convert_to_fp32 raises KeyError 'Constant').
  2. CastLike -> removed when source and target are both float (identity), else a
     Cast to the target type. The toolkit maps CastLike to a CPU op that
     librknnrt.so 2.3.2 does not implement (segfault in init_runtime on RK3588).
Usage: fold_constants.py <in.onnx> <out.onnx>
"""
import os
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


def split_k_matmul(m, max_chunk=128):
    """Split the K reduction of the long-attention MatMuls into n chunks.

    The RK3588 NPU accumulates fp16 MatMuls in fp16; summing K=3969 products gives
    ~sqrt(K)*2^-11 relative error (measured 2-8% at the FPN outputs). With chunks of
    <= max_chunk terms the partial sums stay accurate; the partials are then added.
    Mathematically exact. Requires equal batch dims on both inputs, e.g.
    A[1,16,17,K] @ B[1,16,K,16]. Returns the number of MatMuls split.
    """
    g = m.graph
    inferred = shape_inference.infer_shapes(m)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(inferred.graph.value_info) + list(g.input)}
    done = 0
    for n in list(g.node):
        if n.op_type != "MatMul" or n.input[0] not in shapes or n.input[1] not in shapes:
            continue
        sa, sb = shapes[n.input[0]], shapes[n.input[1]]
        if len(sa) < 2 or len(sb) != len(sa) or sa[-1] < 1024 or sb[-2] != sa[-1] or sb[:-2] != sa[:-2]:
            continue
        K, M = sa[-1], sb[-1]
        nchunk = next((k for k in range(1, K + 1) if K % k == 0 and K // k <= max_chunk), None)
        if not nchunk:
            continue
        c = K // nchunk
        batch, d = sa[:-2], sa[-2]
        tag = n.output[0]
        cons = [u for u in g.node if tag in u.input]
        A2, B2, O2, tmp = f"{tag}_A2", f"{tag}_B2", f"{tag}_O2", f"{tag}_sum"
        new = [
            helper.make_node("Reshape", [n.input[0], f"{tag}_shA"], [A2], name=f"{tag}_rA"),
            helper.make_node("Reshape", [n.input[1], f"{tag}_shB"], [B2], name=f"{tag}_rB"),
            helper.make_node("Transpose", [A2], [f"{tag}_A3"], perm=[*range(len(batch)), len(batch) + 1, len(batch), len(batch) + 2], name=f"{tag}_tA"),
            helper.make_node("MatMul", [f"{tag}_A3", B2], [O2], name=f"{tag}_mm"),
        ]
        g.initializer.append(numpy_helper.from_array(np.array(batch + [d, nchunk, c], np.int64), f"{tag}_shA"))
        g.initializer.append(numpy_helper.from_array(np.array(batch + [nchunk, c, M], np.int64), f"{tag}_shB"))
        # O2: batch + [nchunk, d, M] -> reduce axis len(batch) with an add tree
        nodes = list(g.node)
        pos = nodes.index(n)
        body = []
        del nodes[pos]
        # Gather each chunk (drops the nchunk axis), then an add tree
        level = []
        for i in range(nchunk):
            g.initializer.append(numpy_helper.from_array(np.array(i, np.int64), f"{tag}_ax{i}"))  # scalar: axis is dropped
            body.append(helper.make_node("Gather", [O2, f"{tag}_ax{i}"], [f"{tag}_g{i}"], axis=len(batch), name=f"{tag}_g{i}"))
            level.append(f"{tag}_g{i}")
        k = 0
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level), 2):
                if i + 1 == len(level):
                    nxt.append(level[i])
                else:
                    o = f"{tag}_s{k}"; k += 1
                    body.append(helper.make_node("Add", [level[i], level[i + 1]], [o], name=o))
                    nxt.append(o)
            level = nxt
        # the final tensor carries the graph name of the original MatMul output
        body.append(helper.make_node("Identity", [level[0]], [tag], name=f"{tag}_id"))
        nodes[pos:pos] = new + body
        del g.node[:]
        g.node.extend(nodes)
        done += 1
    return done


def _clip_node(x, outs, name, lo, hi, g):
    """Clip(x, min, max) in the opset-13 form (bounds as scalar float inputs)."""
    ins = [x]  # Clip inputs are positional: (x, min, max); keep the slots
    for tag, v in (("lo", lo), ("hi", hi)):
        if v is not None:
            nm = f"{name}_{tag}"
            g.initializer.append(numpy_helper.from_array(np.array(v, np.float32), nm))
            ins.append(nm)
        elif tag == "lo" and hi is not None:
            ins.append("")
    return helper.make_node("Clip", ins, outs, name=name)


def minmax_to_clip(m):
    """`Max(x, c)` / `Min(x, c)` with a scalar c -> `Clip(x, min=c)` / `Clip(x, max=c)`;
    consecutive Clips are merged. The toolkit's fuse pass crashes in infer_shapes on
    the exporter's Max+Min+Clip form of torch.clamp (KeyError on the Max output)."""
    g = m.graph
    inits = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    bounds = {}  # output name -> (min, max)

    prod = {o: n for n in g.node for o in n.output}

    def scalar(name):  # scalar initializer, or a Cast of one (dynamo emits Cast(eps))
        if name in inits:
            return float(inits[name].reshape(-1)[0])
        p = prod.get(name)
        if p is not None and p.op_type == "Cast" and p.input[0] in inits:
            return float(inits[p.input[0]].reshape(-1)[0])
        return None

    nodes, n_fix = [], 0
    for n in g.node:
        if n.op_type in ("Max", "Min") and len(n.input) == 2:
            c = next((scalar(i) for i in n.input if scalar(i) is not None), None)
            if c is not None:
                x = next(i for i in n.input if scalar(i) is None)
                lo, hi = (c, None) if n.op_type == "Max" else (None, c)
                nodes.append(_clip_node(x, list(n.output), n.name, lo, hi, g))
                n_fix += 1
                continue
        nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    return n_fix


def lower_sign(m, eps=1e-6):
    """Sign(x) -> Clip(x / (|x| + eps), -1, 1).

    librknnrt 2.3.2 has no CPU implementation of Sign (segfault at init_runtime).
    Upstream uses it only in the symmetric-log box-delta transform
    (decoder.py:372: sign(d) * log2(|d| + 1)), where |d| < eps makes the log term
    ~0, so the epsilon is immaterial. Returns the number of nodes rewritten."""
    g = m.graph
    nodes, c = [], 0
    for n in g.node:
        if n.op_type == "Sign":
            x, out = n.input[0], n.output[0]
            e = f"{n.name}_eps"; a = f"{n.name}_abs"; d = f"{n.name}_div"
            g.initializer.append(numpy_helper.from_array(np.array(eps, np.float32), e))
            g.initializer.append(numpy_helper.from_array(np.array(-1.0, np.float32), d + "_lo"))
            g.initializer.append(numpy_helper.from_array(np.array(1.0, np.float32), d + "_hi"))
            nodes += [helper.make_node("Abs", [x], [a], name=a),
                      helper.make_node("Add", [a, e], [a + "_e"], name=a + "_e"),
                      helper.make_node("Div", [x, a + "_e"], [d], name=d),
                      helper.make_node("Clip", [d, d + "_lo", d + "_hi"], [out], name=n.name)]
            c += 1
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    return c


def deimage_attention(m):
    """Reshape the attention score/softmax/PV chain from image-like (1,H,Q,K) to 3-D (H,Q,K).

    The toolkit lays 4-D tensors out as NCHW images; an additive bias of shape
    (1,8,201,1296) added to the QK^T result was not applied correctly on the board
    (measured: row sums of the scores off by 100% while the max matched). With 3-D
    (8,201,1296) tensors no image layout is involved. Applies to Softmax nodes with a
    single MatMul consumer. Returns the number of blocks rewritten."""
    g = m.graph
    inferred = shape_inference.infer_shapes(m)
    shp = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
           for v in list(inferred.graph.value_info) + list(g.input) + list(g.output)}
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    blocks = {}  # id(softmax node) / id(matmul node) -> plan
    for n in g.node:
        if n.op_type != "Softmax":
            continue
        S = n.input[0]; p = n.output[0]; us = users.get(p, [])
        if S not in shp or len(shp[S]) != 4 or shp[S][0] not in (0, 1) or min(shp[S][1:]) <= 0:  # 0 = unknown
            continue
        if len(us) != 1 or us[0].op_type != "MatMul" or us[0].input[0] != p:
            continue
        mm = us[0]; V = mm.input[1]; O = mm.output[0]
        if (V not in shp or len(shp[V]) != 4 or shp[V][0] != 1 or min(shp[V][1:]) <= 0
                or shp[V][1] != shp[S][1] or O not in shp):
            continue
        k = n.name or n.output[0]
        plan = dict(S=S, V=V, O=O, s3=shp[S][1:], v3=shp[V][1:],
                    o4=(1, shp[S][1], shp[S][2], shp[V][3]),
                    S3=k + "_s3", P3=k + "_p3", V3=k + "_v3", O3=k + "_o3",
                    shS=k + "_shS", shV=k + "_shV", shO=k + "_shO")
        g.initializer.append(numpy_helper.from_array(np.array(plan["s3"], np.int64), plan["shS"]))
        g.initializer.append(numpy_helper.from_array(np.array(plan["v3"], np.int64), plan["shV"]))
        g.initializer.append(numpy_helper.from_array(np.array(plan["o4"], np.int64), plan["shO"]))
        blocks[id(n)] = plan; blocks[id(mm)] = plan
    nodes = []
    for n in g.node:
        pl = blocks.get(id(n))
        if pl is not None and n.op_type == "Softmax":
            nodes.append(helper.make_node("Reshape", [pl["S"], pl["shS"]], [pl["S3"]], name=n.name + "_rs"))
            nodes.append(helper.make_node("Softmax", [pl["S3"]], [pl["P3"]], axis=-1, name=n.name))
        elif pl is not None and n.op_type == "MatMul":
            nodes.append(helper.make_node("Reshape", [pl["V"], pl["shV"]], [pl["V3"]], name=n.name + "_rv"))
            nodes.append(helper.make_node("MatMul", [pl["P3"], pl["V3"]], [pl["O3"]], name=n.name))
            nodes.append(helper.make_node("Reshape", [pl["O3"], pl["shO"]], [pl["O"]], name=n.name + "_ro"))
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    return len(blocks) // 2


def lift_softmax_probabilities(m, s=64.0):
    """Softmax -> MatMul(P, V): scale P by `s` before the MatMul and undo it after.

    Peaked attention leaves most probabilities near 1e-5, i.e. fp16 subnormals; the NPU
    MatMul drops them (measured 6% error on the decoder's 201x1296 cross-attention PV
    while the softmax output itself was exact). Exact in real arithmetic.
    Returns the number of attention blocks rewritten."""
    g = m.graph
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    out_nodes, c, undo = [], 0, {}
    for n in g.node:
        out_nodes.append(n)
        if n.op_type == "Softmax":
            p = n.output[0]
            mm = [u for u in users.get(p, []) if u.op_type == "MatMul" and u.input[0] == p]
            if len(mm) == 1 and len(users[p]) == 1:
                mm = mm[0]
                ps = f"{p}_lifted"
                g.initializer.append(numpy_helper.from_array(np.array(s, np.float32), ps + "_c"))
                out_nodes.append(helper.make_node("Mul", [p, ps + "_c"], [ps], name=ps))
                mm.input[0] = ps
                orig = mm.output[0]
                mm.output[0] = orig + "_lifted"
                undo[id(mm)] = (orig, mm.output[0])
                c += 1
        if id(n) in undo:  # right after the MatMul: undo the scale under the original name
            orig, lifted = undo[id(n)]
            inv = orig + "_invscale"
            g.initializer.append(numpy_helper.from_array(np.array(1.0 / s, np.float32), inv + "_c"))
            out_nodes.append(helper.make_node("Mul", [lifted, inv + "_c"], [orig], name=inv))
    del g.node[:]
    g.node.extend(out_nodes)
    return c


def defer_softmax_norm(m):
    """Softmax(S) -> [lift] -> MatMul(P, V)  ==>  E=exp(S-max S); U=E@V; out=U/sum(E).

    Materialising P in fp16 truncates the many small probabilities of a 1296-way
    softmax (measured 10.8% rel. error on the board with an exact input). E stays
    in [0,1] with the same small values, but they are never the final output: the
    normalisation moves after the MatMul. Exact in real arithmetic.
    Returns the number of blocks rewritten."""
    g = m.graph
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    nodes, c, drop = [], 0, set()
    for n in g.node:
        if n.op_type != "Softmax":
            if id(n) not in drop:
                nodes.append(n)
            continue
        p = n.output[0]
        us = users.get(p, [])
        if len(us) == 1 and us[0].op_type == "Mul" and us[0].output[0].endswith("_lifted"):
            lift = us[0]; p = lift.output[0]; us = users.get(p, [])
        else:
            lift = None
        if len(us) != 1 or us[0].op_type != "MatMul" or us[0].input[0] != p:
            nodes.append(n)
            continue
        if lift is not None:
            drop.add(id(lift))
        mm = us[0]; S = n.input[0]; axis = next((a.i for a in n.attribute if a.name == "axis"), -1)
        drop.add(id(mm))  # replaced by the E@V MatMul
        for u in users.get(mm.output[0], []):
            if u.op_type == "Mul" and u.output[0].endswith("_invscale"):
                drop.add(id(u)); mm.output[0] = u.output[0]
        rk_ = axis  # ONNX ReduceMax/ReduceSum accept negative axes like Softmax
        tag = mm.output[0]
        init = lambda nm, arr: g.initializer.append(numpy_helper.from_array(np.asarray(arr), nm))  # noqa: E731
        nm = lambda x: f"{tag}_{x}"  # noqa: E731
        init(nm("ax"), np.array([rk_], np.int64))
        nodes += [helper.make_node("ReduceMax", [S], [nm("m")], axes=[rk_], keepdims=1, name=nm("max")),  # opset 17: axes attr
                  helper.make_node("Sub", [S, nm("m")], [nm("d")], name=nm("sub")),
                  helper.make_node("Exp", [nm("d")], [nm("e")], name=nm("exp")),
                  helper.make_node("MatMul", [nm("e"), mm.input[1]], [nm("u")], name=tag + "_unnorm"),
                  helper.make_node("ReduceSum", [nm("e"), nm("ax")], [nm("l")], keepdims=1, name=nm("sum")),
                  helper.make_node("Div", [nm("u"), nm("l")], [tag], name=tag + "_norm")]
        c += 1
    del g.node[:]
    g.node.extend(nodes)
    return c


def fold_constant_subgraphs(m):
    """Replace nodes whose inputs are all constants (transitively) by initializers, evaluated with ORT."""
    import onnxruntime as ort
    g = m.graph
    const = {t.name for t in g.initializer}  # graph inputs are NOT constants
    cnodes = []
    for n in g.node:  # original order is topological
        if all((i in const) for i in n.input if i):
            cnodes.append(n)
            const.update(o for o in n.output if o)
    if not cnodes:
        return 0, 0
    names = [o for n in cnodes for o in n.output if o]
    sub = helper.make_graph(cnodes, "consts", [], [helper.make_empty_tensor_value_info(o) for o in names])
    sub.initializer.extend(t for t in g.initializer)
    sm = helper.make_model(sub, opset_imports=list(m.opset_import)); sm.ir_version = m.ir_version
    onnx.save(sm, "/tmp/_consts.onnx")
    vals = zip(names, ort.InferenceSession("/tmp/_consts.onnx", providers=["CPUExecutionProvider"]).run(None, {}))
    drop = {id(n) for n in cnodes}
    nodes = [n for n in g.node if id(n) not in drop]
    del g.node[:]
    g.node.extend(nodes)
    used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    for name, v in vals:
        if name in used:
            g.initializer.append(numpy_helper.from_array(np.asarray(v), name))
    return len(cnodes), 0


def fold(src, dst, scale_attn=True):
    m = onnx.load(src)
    n_id, n_cast = drop_castlike(m)
    # Only the PCS *encoder* (EfficientViT ReLU linear attention) needs the 2^-4
    # input scaling; on softmax-attention graphs it misfires on FFN linear2
    # (K=2048 MatMul fed by Relu) and corrupts numerics.
    n_attn = scale_linear_attention(m) if scale_attn else 0
    # split-K did not change the RK3588 error (the NPU exMatMul is the limit); off by default
    n_split = split_k_matmul(m) if os.environ.get("ES3_SPLIT_K", "0") == "1" else 0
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
    n_clip = minmax_to_clip(m)
    n_sign = lower_sign(m)
    n_const, _ = fold_constant_subgraphs(m)
    # defer_softmax_norm (E=exp(S-max); U=E@V; U/sum(E)) was tried and is worse on RK3576:
    # 2.4x slower and less accurate (Exp/Reduce ops run in fp16). Keep the lift.
    n_deim = deimage_attention(m)
    n_lift = lift_softmax_probabilities(m)
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"{dst}: folded {len(added)} Constant nodes -> initializers, removed {n_id} CastLike "
          f"(identity) / replaced {n_cast} with Cast, clamped {n_slice} open Slice ends, "
          f"scaled {n_attn // 2} linear-attention MatMuls (x2^-4), split-K on {n_split}, "
          f"rewrote {n_clip} Min/Max/Clip bounds, lowered {n_sign} Sign, const-folded {n_const} nodes, de-imaged {n_deim} attention blocks, lifted {n_lift} softmax->MatMul, "
          f"{len(keep)} nodes left")


if __name__ == "__main__":
    fold(sys.argv[1], sys.argv[2])
