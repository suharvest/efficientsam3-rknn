#!/usr/bin/env python3
"""Export the SAM1-task encoder and mask decoder of EfficientSAM3 RV-M to ONNX (opset 17).

torch.onnx.export(dynamo=True) produces opset-18 graphs and its built-in version
converter fails on this model (Resize-18 has no adapter to 17). So we:
  1. run the dynamo exporter core (torch 2.9) at its native opset 18,
  2. run ONNX optimization (constant folding),
  3. drop the dead torch_lib helper functions (Rank/IsScalar; never called),
  3b. inline the torch_lib functions the graph calls (TinyViT / EfficientViT),
  3c. lower SplitToSequence/SequenceAt (torch split_with_sizes) to Slice,
  4. manually downgrade 18->17: Resize (drop antialias=0 / keep_aspect_ratio_policy)
     and Reduce* (fold constant axes input into the `axes` attribute),
  5. set opset 17 and run onnx.checker.
"""
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(16)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "upstream", "sam3"))
sys.path.insert(0, os.path.join(ROOT, "export"))

import onnx  # noqa: E402
from onnx import numpy_helper  # noqa: E402
from es3_wrappers import (  # noqa: E402
    NUM_SPARSE, DECODER_NS, Es3ImageEncoder, Es3MaskDecoder, build_model, encode_prompts,
    prompt_for_n,
)

MODELS = os.path.join(ROOT, "models")
os.makedirs(MODELS, exist_ok=True)
# Stage-1 merged checkpoint (1698 keys): student RepViT-M1.1 encoder, geometry
# fine-tuned, plus the original SAM3 prompt encoder / mask decoder.
CKPT = os.environ.get("ES3_CKPT", os.path.join(ROOT, "weights", "efficient_sam3_repvit_m_geo_ft.pt"))


def inline_local_functions(proto, _counter=[0]):
    """Inline calls to local functions (domain pkg.onnxscript.torch_lib) in place.

    onnx 1.16 / onnxscript 0.5 in this environment ship no public inliner.
    Attribute parameters of the function are bound to the call site's
    attributes. Returns the number of call sites expanded.
    """
    funcs = {(f.domain, f.name): f for f in proto.functions}

    def expand(graph):
        n_done = 0
        out_nodes = []
        for node in graph.node:
            key = (node.domain, node.op_type)
            if key not in funcs or key[1] in ("aten_split_with_sizes", "aten_getitem"):
                out_nodes.append(node)
                continue
            f = funcs[key]
            call_attrs = {a.name: a for a in node.attribute}
            _counter[0] += 1
            pfx = f"_inl{_counter[0]}_"
            ren = {p: node.input[i] for i, p in enumerate(f.input)}
            ren.update({p: node.output[i] for i, p in enumerate(f.output)})
            for b in f.node:
                nb = onnx.NodeProto()
                nb.CopyFrom(b)
                nb.name = pfx + (b.name or b.op_type)
                for i, a in enumerate(nb.attribute):
                    ref = a.ref_attr_name
                    if ref:  # function attribute parameter -> call-site attribute
                        if ref not in call_attrs:
                            raise SystemExit(f"{node.op_type}: missing attribute {ref}")
                        val = onnx.AttributeProto()
                        val.CopyFrom(call_attrs[ref])
                        val.name = a.name  # keep body attr name (e.g. axis), value from call site
                        nb.attribute[i].CopyFrom(val)
                for i, name in enumerate(nb.input):
                    nb.input[i] = ren.get(name, pfx + name)
                for i, name in enumerate(nb.output):
                    nb.output[i] = ren.get(name, pfx + name)
                out_nodes.append(nb)
            n_done += 1
        del graph.node[:]
        graph.node.extend(out_nodes)
        return n_done

    total = expand(proto.graph)
    del proto.functions[:]
    return total


TORCHLIB = "pkg.onnxscript.torch_lib"


def lower_split_getitem(proto):
    """Rewrite torch.chunk-style `aten_split_with_sizes` + `aten_getitem(seq, i)` calls
    (exported as SplitToSequence + SequenceAt, which no NPU toolchain supports)
    into one Slice per used chunk. Only the chunks that are actually read are produced.
    """
    const = {}
    for n in proto.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name in ("value", "value_ints", "value_int"):
                    const[n.output[0]] = numpy_helper.to_array(
                        a.t if a.name == "value" else onnx.helper.make_tensor(
                            "t", onnx.TensorProto.INT64, [len(a.ints)] if a.name == "value_ints" else [],
                            a.ints if a.name == "value_ints" else [a.i]))
    inits = {i.name: numpy_helper.to_array(i) for i in proto.graph.initializer}
    seqs, takes, drop = {}, {}, set()
    for n in proto.graph.node:
        if n.domain == TORCHLIB and n.op_type == "aten_split_with_sizes":
            dim = next((a.i for a in n.attribute if a.name == "dim"), 0)
            seqs[n.output[0]] = (n.input[0], [int(v) for v in np.atleast_1d(const[n.input[1]])], dim)
            drop.add(id(n))
        elif n.op_type == "SplitToSequence":  # inlined torch_lib aten_split
            dim = next((a.i for a in n.attribute if a.name == "axis"), 0)
            assert not any(a.name == "keepdims" and a.i == 0 for a in n.attribute)
            split = np.atleast_1d(const.get(n.input[1], inits.get(n.input[1]))) if len(n.input) > 1 and n.input[1] else None
            if split is None:  # split_size omitted -> halves; not expected here
                raise SystemExit(f"SplitToSequence without split sizes: {n.name}")
            if split.size == 1:
                length = inits[n.input[0]].shape[dim]
                reps, rem = divmod(int(length), int(split[0]))
                sizes = [int(split[0])] * reps + ([rem] if rem else [])
            else:
                sizes = [int(v) for v in split]
            seqs[n.output[0]] = (n.input[0], sizes, dim)
            drop.add(id(n))
        elif n.domain == TORCHLIB and n.op_type == "aten_getitem" and n.input[0] in seqs:
            takes.setdefault(n.input[0], []).append((int(np.asarray(const[n.input[1]]).reshape(-1)[0]), n.output[0]))
            drop.add(id(n))
    if not seqs:
        return 0
    nodes = []
    for n in proto.graph.node:
        if n.output and n.output[0] in seqs:
            x, sizes, dim = seqs[n.output[0]]
            offs = np.concatenate([[0], np.cumsum(sizes)])
            for idx, out in takes.get(n.output[0], []):
                st, en = int(offs[idx]), int(offs[idx + 1])
                ins = []
                for suffix, val in (("s", st), ("e", en), ("a", dim)):
                    nm = f"{out}_{suffix}"
                    proto.graph.initializer.append(onnx.helper.make_tensor(
                        nm, onnx.TensorProto.INT64, [1], [val]))
                    ins.append(nm)
                nodes.append(onnx.helper.make_node("Slice", [x] + ins, [out], name=f"{out}_slice"))
        elif id(n) not in drop:
            nodes.append(n)
    del proto.graph.node[:]
    proto.graph.node.extend(nodes)
    return len(seqs)


def export_dynamo_opset17(module, args, path, input_names, output_names,
                          dynamic_shapes=None):
    """Export with the dynamo exporter, then downgrade to opset 17 (see header)."""
    from torch.onnx._internal.exporter import _core, _registration, _constants

    registry = _registration.ONNXRegistry().from_torchlib(
        opset_version=_constants.TORCHLIB_OPSET
    )
    with torch.no_grad():
        prog = _core.export(
            module, args, {}, registry=registry, dynamic_shapes=dynamic_shapes,
            input_names=input_names, output_names=output_names,
        )
    # NOTE: prog.optimize() is intentionally NOT used: its pattern rewrite rules
    # change numerics on this model (measured max abs err ~2.9 on image_embed).
    model_ir = prog.model
    # The exporter emits torch_lib functions. Inline whatever the graph calls
    # (TinyViT/EfficientViT use aten_split_with_sizes / aten_getitem) into standard
    # ONNX ops; unused helpers disappear with the function table.
    prog.model = model_ir
    prog.save(path)

    # NOTE: prog.save may write external data (.onnx + .data sidecar); reload
    # WITH external data, otherwise initializers would be silently dropped.
    proto = onnx.load(path, load_external_data=True)
    if len(proto.functions):
        n_calls = inline_local_functions(proto)
        print(f"  inlined {n_calls} torch_lib function calls")
    inits = {i.name: numpy_helper.to_array(i) for i in proto.graph.initializer}
    prod = {}
    for n in proto.graph.node:
        for o in n.output:
            prod[o] = n

    def const_value(name, depth=0):
        """Evaluate a statically-known tensor (Constant/initializer through
        Reshape/Cast/Unsqueeze/Squeeze/Concat/Identity chains)."""
        if depth > 20 or name is None:
            return None
        if name in inits:
            return inits[name]
        n = prod.get(name)
        if n is None:
            return None
        vals = [const_value(i, depth + 1) for i in n.input if i]
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    return numpy_helper.to_array(a.t)
                if a.name == "value_ints":
                    return np.array(a.ints, dtype=np.int64)
                if a.name == "value_int":
                    return np.array(a.i, dtype=np.int64)
                if a.name == "value_float":
                    return np.array([a.f], dtype=np.float32)
            return None
        if any(v is None for v in vals):
            return None
        if n.op_type in ("Identity",):
            return vals[0]
        if n.op_type == "Cast":
            return vals[0]
        if n.op_type == "Reshape":
            return np.reshape(vals[0], vals[1])
        if n.op_type == "Unsqueeze":
            return np.expand_dims(vals[0], tuple(int(x) for x in np.atleast_1d(vals[1])))
        if n.op_type == "Squeeze":
            return np.squeeze(vals[0])
        if n.op_type == "Concat":
            axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
            return np.concatenate(vals, axis=axis)
        return None

    lower_split_getitem(proto)

    for n in proto.graph.node:
        if n.op_type == "Resize":  # 18 -> 13: drop attrs that are new in 18
            keep = [a for a in n.attribute
                    if a.name not in ("antialias", "keep_aspect_ratio_policy")]
            assert all(a.name != "antialias" or a.i == 0 for a in n.attribute)
            del n.attribute[:]
            n.attribute.extend(keep)
        elif n.op_type.startswith("Reduce") and len(n.input) > 1 and n.input[1]:
            # 18: axes as input; 13 (opset 17): axes as attribute -- but only for
            # ops whose v13 schema still has the attribute (ReduceSum in this onnx
            # build accepts axes only as an input; leave those nodes unchanged).
            if "axes" not in onnx.defs.get_schema(n.op_type, 17, "").attributes:
                continue
            axes = const_value(n.input[1])
            assert axes is not None, f"non-constant axes on {n.name}"
            keep = [a for a in n.attribute
                    if a.name not in ("noop_with_empty_axes", "axes")]
            del n.attribute[:]
            n.attribute.extend(keep)
            n.attribute.append(onnx.helper.make_attribute(
                "axes", [int(x) for x in np.atleast_1d(axes)]))
            del n.input[1]
    del proto.opset_import[:]
    op = proto.opset_import.add()
    op.domain = ""
    op.version = 17

    # dead-code elimination from graph outputs (drops unused initializers of
    # branches the exporter retained, e.g. the SAM3-text-neck path and the
    # precomputed position-encoding cache)
    needed = {o.name for o in proto.graph.output}
    changed = True
    while changed:
        changed = False
        for n in proto.graph.node:
            if any(o in needed for o in n.output):
                for i in n.input:
                    if i and i not in needed:
                        needed.add(i)
                        changed = True
    live_nodes = [n for n in proto.graph.node if any(o in needed for o in n.output)]
    del proto.graph.node[:]
    proto.graph.node.extend(live_nodes)
    live_inits = [i for i in proto.graph.initializer if i.name in needed]
    dropped = sum(len(i.raw_data) for i in proto.graph.initializer) - \
        sum(len(i.raw_data) for i in live_inits)
    del proto.graph.initializer[:]
    proto.graph.initializer.extend(live_inits)
    print(f"  DCE: {len(live_nodes)} nodes, dropped {dropped/1e6:.1f} MB dead initializers")

    onnx.checker.check_model(proto)
    onnx.save_model(proto, path, save_as_external_data=False,
                    all_tensors_to_one_file=True)
    sidecar = path + ".data"
    if os.path.exists(sidecar):
        os.remove(sidecar)
    print(f"saved {path} ({os.path.getsize(path)/1e6:.1f} MB), onnx.checker OK")


def main():
    # The interactive branch (sam_prompt_encoder / sam_mask_decoder / no_mem_embed)
    # only exists in the Stage-1 merged checkpoints; build_model() refuses to
    # export when any exported-path weight is missing.
    torch.manual_seed(0)
    np.random.seed(0)
    model = build_model(CKPT)

    # NOTE: do NOT physically strip unused submodules (language_backbone etc.)
    # before export: replacing them changes the strict=False torch.export
    # tracing and silently corrupts numerics. DCE below removes their
    # initializers from the ONNX anyway (drops ~1.6 GB -> ~100 MB).
    enc = Es3ImageEncoder(model).eval()
    dec = Es3MaskDecoder(model).eval()

    image = torch.zeros(1, 3, 1008, 1008)
    t0 = time.time()
    with torch.no_grad():
        image_embed, hr0, hr1 = enc(image)
    print(f"encoder fwd {time.time()-t0:.1f}s image_embed{tuple(image_embed.shape)} "
          f"high_res_0{tuple(hr0.shape)} high_res_1{tuple(hr1.shape)}")

    prompt = prompt_for_n(model, 2)
    sparse, dense, n = encode_prompts(model, *prompt, orig_hw=(1200, 1800), pad_to_fixed=False)
    assert n == 2, n
    dense = torch.from_numpy(dense)
    print(f"prompt dense{tuple(dense.shape)}")

    t0 = time.time()
    export_dynamo_opset17(
        enc, (image,), os.path.join(MODELS, "es3_rvm_encoder_1008.onnx"),
        input_names=["image"],
        output_names=["image_embed", "high_res_0", "high_res_1"],
    )
    print(f"encoder export {time.time()-t0:.1f}s")

    # One decoder per prompt-token count: the upstream attention has no key mask,
    # so padded slots would change the result (measured: mask IoU 0.80-0.93 vs
    # unpadded). Exact-size graphs keep ONNX == PyTorch.
    for n_tok in DECODER_NS:
        t0 = time.time()
        prompt = prompt_for_n(model, n_tok)
        sparse, dense, n = encode_prompts(
            model, *prompt, orig_hw=(1200, 1800), pad_to_fixed=False)
        assert n == n_tok, (n, n_tok)
        export_dynamo_opset17(
            dec, (image_embed, hr0, hr1, torch.from_numpy(sparse), torch.from_numpy(dense)),
            os.path.join(MODELS, f"es3_rvm_decoder_n{n_tok}.onnx"),
            input_names=["image_embed", "high_res_0", "high_res_1",
                         "sparse_prompt_embeddings", "dense_prompt_embeddings"],
            output_names=["low_res_masks", "iou_predictions"],
        )
        print(f"decoder n={n_tok} export {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
