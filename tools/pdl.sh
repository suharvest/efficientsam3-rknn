#!/usr/bin/env bash
# Parallel range downloader for a single HTTP URL (no global config changes).
# usage: pdl.sh <url> <out> <total_bytes> <connections>
set -euo pipefail
url="$1"; out="$2"; total="$3"; n="${4:-16}"
chunk=$(( (total + n - 1) / n ))
pids=()
for ((i=0;i<n;i++)); do
  s=$((i*chunk)); e=$((s+chunk-1)); (( e >= total )) && e=$((total-1))
  (( s > e )) && break
  part="$out.part$i"
  want=$((e-s+1))
  (
    for try in 1 2 3 4 5 6; do
      have=0; [[ -f "$part" ]] && have=$(stat -c %s "$part")
      (( have >= want )) && break
      curl -sL --retry 3 -m 7200 -C - -o "$part" -r "$s-$e" "$url" || true
    done
  ) &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
for ((i=0;i<n;i++)); do
  s=$((i*chunk)); e=$((s+chunk-1)); (( e >= total )) && e=$((total-1))
  (( s > e )) && break
  part="$out.part$i"; want=$((e-s+1))
  if [[ ! -f "$part" || $(stat -c %s "$part") -ne $want ]]; then echo "INCOMPLETE $part"; fail=1; fi
done
(( fail )) && { echo "FAILED"; exit 1; }
cat "$out".part* > "$out" && rm -f "$out".part*
echo "OK $(stat -c %s "$out") bytes"
