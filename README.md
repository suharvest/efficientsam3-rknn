# EfficientSAM3 on Rockchip RKNN

Run EfficientSAM3 exemplar segmentation on Rockchip RK3576 and RK3588 with RKNN. Give it an image and one example box to find matching instances and return boxes, scores, and full-size masks.

## Run the default bundle

[Download the default RK3576 and RK3588 bundle](https://github.com/suharvest/efficientsam3-rknn/releases/download/rk-models-v2/efficientsam3-rknn-defaults-v2.tar). It contains both tested configurations and a launcher that identifies your SoC, verifies the corresponding board archive, and downloads the pinned benchmark fixtures.

On the target board, use Python 3.11, RKNN Lite2 2.3.2, the RKNPU driver, `librknnrt.so`, NumPy, Pillow and `uv`. RK3576 also uses ONNX Runtime 1.24.4. See the [deployment guide](runtime/deployment/README.md).

```sh
(
set -e
archive=efficientsam3-rknn-defaults-v2.tar
printf '%s  %s\n' 0cc944b5e5f26294538b8272e673f5f784f8c917303ce57b874aed5251ef305c "$archive" | sha256sum -c -
bundle=$(mktemp -d)
tar -xf "$archive" -C "$bundle"
cd "$bundle"
bash reproduce.sh
)
```

The entry point prints the selected board package and the result directory containing `report.json`, `masks.npz` and benchmark logs. It uses an isolated directory and preserves existing board installations. For offline fixture setup and independent FP32 quality checks, see the [deployment guide](runtime/deployment/README.md).

## Board results

| Board | Default v2 configuration | Final board archive replay |
| --- | --- | --- |
| LubanCat-3 (RK3576) | Attention B6, split-core scheduling and native FP16 mask features | **1.753–1.829 s P95** across two 25-run batches. Full outputs matched byte-for-byte across both batches and the empty-image control returned zero instances. |
| ROCK 5T (RK3588) | Split segmentation head, three native DMA connections and CPU affinity 4–7 | **1.384 s P95** across 20 runs. Boxes, scores and full masks passed strict quality comparison. |

Timings include preprocessing, a fresh 1008×1008 encode, exemplar selection and construction of all returned masks. The board profiles use different inference graphs and fixture counts.

## Previous profiles and rollback

The [`rk-models-v1` release](https://github.com/suharvest/efficientsam3-rknn/releases/tag/rk-models-v1) remains available for rollback. Extract it separately and follow the [v1 reproduction commands](runtime/deployment/README.md#run-the-v1-bundle).

| Board | Configuration | Public v1 benchmark |
| --- | --- | --- |
| EmbedFire LubanCat-3 (RK3576) | Public profile `rk3576-hybrid-dma` | **1.976 s P95** and **1.987 s max** across two batches with five fixtures, including one empty-image control. The same-day serial control was 2.318 s P95. [Results](results/rk3576/es3_latency/b_c_overlap.json) · [Build and verify](runtime/deployment/README.md#rk3576-hybrid-dma-diagnostic) |
| Radxa ROCK 5T (RK3588) | `rk3588-legacy-v4` | Original pipeline, exercised as the explicit rollback profile. |
| Radxa ROCK 5T (RK3588) | Public profile `rk3588-fp16-r1` pinned to CPUs 4–7 | **1.886 s P95**, versus 2.062 s unpinned in a serial ABBA experiment on four fixtures. Earlier runs recorded a pooled P95 of 1.94 s and a 2.18 s persistent-bundle serial replay. [Affinity results](results/rk3588/es3_latency/cpu_affinity_abba.json) |
| EmbedFire LubanCat-3 (RK3576) | `rk3576-v4-recovery` | Runnable EV-M recovery baseline. Its 25-run persistent replay measured 2.08 s P95 and showed output variation against a repeat of the same configuration. |

The RK3576 hybrid profile overlaps CPU decoding with NPU segmentation, preallocates FP32 readback, and binds native FP16 DMA for encoder input. Its boxes, scores, and masks matched the serial control bit-for-bit on all 50 runs. Against the independent FP32 reference, every instance matched and the minimum mask IoU was 0.989. The empty-image control returned zero instances.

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
