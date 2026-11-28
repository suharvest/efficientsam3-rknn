#!/usr/bin/env python3
"""Parallel range downloader with per-chunk Content-Range verification.

usage: prange_dl.py <url> <out> <total_bytes> <workers>
Retries a chunk from scratch (no partial resume) until its byte count matches.
"""
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

url, out, total, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
tmp = out + ".parts"
os.makedirs(tmp, exist_ok=True)
chunk = 20 * 1024 * 1024
ranges = [(s, min(s + chunk, total) - 1) for s in range(0, total, chunk)]


def fetch(i):
    s, e = ranges[i]
    want = e - s + 1
    path = os.path.join(tmp, f"{i:04d}")
    if os.path.exists(path) and os.path.getsize(path) == want:
        return i, "cached"
    for attempt in range(200):
        try:
            have = os.path.getsize(path + ".tmp") if os.path.exists(path + ".tmp") else 0
            if have > want:
                os.remove(path + ".tmp")
                have = 0
            if have == want:
                os.replace(path + ".tmp", path)
                return i, f"ok attempt={attempt}"
            req = urllib.request.Request(url, headers={"Range": f"bytes={s + have}-{e}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                cr = r.headers.get("Content-Range", "")
                if r.status != 206 or not cr.startswith(f"bytes {s + have}-{e}/"):
                    raise RuntimeError(f"bad range resp status={r.status} cr={cr!r}")
                with open(path + ".tmp", "ab") as f:
                    n = have
                    while True:
                        b = r.read(1 << 16)
                        if not b:
                            break
                        n += len(b)
                        f.write(b)
            if n != want:
                raise RuntimeError(f"short read {n}/{want}")
            os.replace(path + ".tmp", path)
            return i, f"ok attempt={attempt}"
        except Exception as ex:  # noqa: BLE001
            err = ex
            time.sleep(2)
    return i, f"FAIL {err}"


t0 = time.time()
import threading

def _prog():
    while True:
        time.sleep(30)
        done = sum(os.path.getsize(os.path.join(tmp, f)) for f in os.listdir(tmp))
        print(f"progress {done/total*100:.1f}% {done/1e6:.0f}MB", flush=True)

threading.Thread(target=_prog, daemon=True).start()
with ThreadPoolExecutor(workers) as ex:
    res = list(ex.map(fetch, range(len(ranges))))
bad = [r for r in res if r[1].startswith("FAIL")]
for i, st in res:
    if st.startswith("FAIL"):
        print(i, st, flush=True)
if bad:
    print(f"FAILED {len(bad)}/{len(ranges)} chunks in {time.time()-t0:.0f}s", flush=True)
    sys.exit(1)
with open(out + ".tmp", "wb") as f:
    for i in range(len(ranges)):
        with open(os.path.join(tmp, f"{i:04d}"), "rb") as p:
            while True:
                b = p.read(1 << 20)
                if not b:
                    break
                f.write(b)
os.replace(out + ".tmp", out)
assert os.path.getsize(out) == total
import shutil

shutil.rmtree(tmp)
print(f"OK {total} bytes in {time.time()-t0:.0f}s", flush=True)
