# EfficientSAM3 on Rockchip RKNN

Run EfficientSAM3 exemplar segmentation on Rockchip RK3576 and RK3588 with RKNN. Give it an image and one example box to find matching instances and return boxes, scores, and full-size masks.

The LubanCat-3 hybrid benchmark reached **1.976 s P95 across 50 runs**. The ROCK 5T affinity benchmark reached **1.886 s P95 across 40 pinned runs**. Both benchmarks preprocess and encode each image again at 1008×1008 and construct every returned mask.

## Board results

| Board | Configuration | Measured status |
| --- | --- | --- |
| EmbedFire LubanCat-3 (RK3576) | Default `rk3576-hybrid-dma` | **1.976 s P95** and **1.987 s max** across two batches with five fixtures, including one empty-image control. The same-day serial control was 2.318 s P95. [Results](results/rk3576/es3_latency/b_c_overlap.json) · [Build and verify](runtime/deployment/README.md#rk3576-hybrid-dma-diagnostic) |
| Radxa ROCK 5T (RK3588) | `rk3588-legacy-v4` | Original pipeline, exercised as the explicit rollback profile. |
| Radxa ROCK 5T (RK3588) | Default `rk3588-fp16-r1` pinned to CPUs 4–7 | **1.886 s P95**, versus 2.062 s unpinned in a serial ABBA experiment on four fixtures. Earlier runs recorded a pooled P95 of 1.94 s and a 2.18 s persistent-bundle serial replay. [Affinity results](results/rk3588/es3_latency/cpu_affinity_abba.json) |
| EmbedFire LubanCat-3 (RK3576) | `rk3576-v4-recovery` | Runnable EV-M recovery baseline. Its 25-run persistent replay measured 2.08 s P95 and showed output variation against a repeat of the same configuration. |

The RK3576 hybrid profile overlaps CPU decoding with NPU segmentation, preallocates FP32 readback, and binds native FP16 DMA for encoder input. Its boxes, scores, and masks matched the serial control bit-for-bit on all 50 runs. Against the independent FP32 reference, every instance matched and the minimum mask IoU was 0.989. The empty-image control returned zero instances.

## Run an existing bundle

Download `efficientsam3-rknn-models-audit-candidate.tar.gz` from the [rk-models-v1 release](https://github.com/suharvest/efficientsam3-rknn/releases/tag/rk-models-v1) and extract it on the target board. The archive includes both default profiles, the model graphs, bridge libraries and the benchmark fixture manifest. The included script fetches and verifies the three upstream JPEGs. Use Python 3.11 or later with the installed RKNN runtime and board dependencies listed in [deployment](runtime/deployment/README.md).

```sh
profiles_dir=$(mktemp -d)
results_dir=$(mktemp -d)
tar -xzf efficientsam3-rknn-models-audit-candidate.tar.gz -C "$profiles_dir"
"$profiles_dir/tools/fetch-benchmark-fixtures.sh" "$profiles_dir"
python3 -B -m runtime.deployment benchmark --profiles-dir "$profiles_dir" \
    --report "$results_dir/run.json" --masks "$results_dir/run.npz"
```

Run from the repository root. The launcher selects the profile from the board's device tree and verifies its files before running. It reports initialization and first inference separately from measured repetitions. Use fresh output paths and run benchmarks serially on each board.

For rollback, pass the older bundle's `profile.json` explicitly. Its local archive can be verified against [SHA256SUMS](runtime/deployment/profiles/SHA256SUMS) and extracted to a separate directory. Raw benchmark outputs and experimental data are retained in the maintainer's local archive.

## Repository layout

- `export/` exports and checks ONNX graphs.
- `convert/` builds RKNN models. The host conversion environment uses Python 3.12, `uv.lock`, and the local AArch64 wheels named in `pyproject.toml`.
- `runtime/` contains the inference runtime, deployment launcher and benchmark comparison.
- `results/` contains the RK3576 and RK3588 benchmark summaries.

```sh
uv run --no-project python -B -m unittest -v runtime.deployment.test_deployment
```

## Licensing

Project-owned source is under [Apache-2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream components and artifact terms.
