#!/usr/bin/env python3
"""Build (fp16, verbose) and print the toolkit's final operator table: which ops run on
CPU vs NPU, with dtypes. Diagnostics only.

usage: op_table.py <onnx under models/> <platform> [--no-scale-attn]
"""
import collections
import os
import re
import sys
import tempfile

import onnx

from rknn.api import RKNN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "export"))
from fold_constants import fold  # noqa: E402

src, platform = sys.argv[1], sys.argv[2]
path = os.path.join(ROOT, "models", src)
folded = os.path.join(ROOT, "models", "rk_" + os.path.basename(src))
fold(path, folded, scale_attn="--no-scale-attn" not in sys.argv)
m = onnx.load(folded, load_external_data=False)
sizes = [[d.dim_value for d in i.type.tensor_type.shape.dim] for i in m.graph.input]
rk = RKNN(verbose=True)
rk.config(mean_values=None, std_values=None, target_platform=platform, optimization_level=3, float_dtype="float16")
assert rk.load_onnx(model=folded, inputs=None, input_size_list=sizes) == 0
log = tempfile.NamedTemporaryFile("r", delete=False, suffix=".log")
saved = (os.dup(1), os.dup(2))
os.dup2(log.fileno(), 1)
os.dup2(log.fileno(), 2)
try:
    assert rk.build(do_quantization=False) == 0
finally:
    os.dup2(saved[0], 1)
    os.dup2(saved[1], 2)
text = open(log.name, errors="ignore").read()
rows = re.findall(r"^(?:[A-Z] RKNN: \[[\d:.]+\] )?\s*(?P<idx>\d+)\s+(?P<op>\w+)\s+(?P<dt>\w+)\s+(?P<tg>CPU|NPU|GPU)\s+(?P<tin>.*?)\s{2,}(?P<tout>\S+)\s", text, re.M)
rows = [dict(zip(("idx", "op", "dt", "tg", "tin", "tout"), r)) for r in rows]
c = collections.Counter((r["tg"], r["op"], r["dt"]) for r in rows)
print(f"{src} on {platform}: {len(rows)} ops; by target: {dict(collections.Counter(r['tg'] for r in rows))}")
for key in ("context", "Context", "subgraph", "SubGraph", "total size", "weight size", "internal memory", "Internal", "SRAM", "DDR", "memory size", "MEM"):
    hits = [l.strip()[:160] for l in text.splitlines() if key in l]
    if hits:
        print(f"--- {key}: {len(hits)} lines"); print("\n".join(hits[:6]))
for (tg, op, dt), n in sorted(c.items(), key=lambda x: (x[0][0] != "CPU", -x[1])):
    print(f"  {tg:4s} {op:22s} {dt:10s} x{n}")
print("--- ops on CPU:")
for r in rows:
    if r["tg"] == "CPU":
        print(f"  id={r['idx']:>4s} {r['op']:16s} {r['dt']:8s} in={r['tin'][:80]:80s} out={r['tout'][:30]}")
cpu_rows = [r for r in rows if r[4] == "CPU" and r[1] not in ("InputOperator", "OutputOperator")]
print("--- CPU ops (first 40):")
for r in cpu_rows[:40]:
    print(f"  id={r[0]:>4s} {r[1]:16s} {r[2]:8s} in={r[5][:70]:70s} out={r[6][:28]}")
