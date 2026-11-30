# Frozen deployment bundles

## Run the default v2 bundle

Follow the [default bundle download and quickstart](../../README.md#run-the-default-bundle). Run `bash reproduce.sh` from the extracted outer bundle. It verifies and extracts the archive for the board's SoC, checks the full profile after fetching fixtures, and uses that profile's pinned runtime arguments. On ROCK 5T the implicit selector binds the benchmark to CPUs 4–7.

The entry point prints both the selected package directory and the result directory. To compare a replay with the bundled board baseline and independent FP32 reference, run `bash /path/to/selected-package/verify-quality.sh /path/to/results`. This command uses `uv`, NumPy and SciPy.

For offline reproduction, set `ES3_FIXTURES_DIR` to an existing directory containing the three pinned JPEGs. The board package's fixture fetcher checks those files against the same hashes as the online download. Set `ES3_PYTHON` to an installed interpreter with the board dependencies if they are unavailable in the system Python.

## Run the v1 bundle

Download `efficientsam3-rknn-models-audit-candidate.tar.gz` from the [rk-models-v1 release](https://github.com/suharvest/efficientsam3-rknn/releases/tag/rk-models-v1). Extract it to a new directory on the board. The archive root contains the two default profile directories and the SAM license notice. It includes the model graphs, native bridges, local Python code and the benchmark fixture manifest. The included script fetches and verifies the three upstream JPEGs. Install the board's RKNN Lite2 2.3.2 and system `librknnrt.so` separately. The benchmark Python environment also needs NumPy and Pillow. The RK3576 hybrid profile additionally uses ONNX Runtime 1.24.4.

Run from the repository root. Omit the profile path to select the default for the detected SoC. The launcher looks under `~/es3rk/profiles` unless `--profiles-dir` specifies the parent directory of the extracted bundles.

```sh
profiles_dir=$(mktemp -d)
results_dir=$(mktemp -d)
tar -xzf efficientsam3-rknn-models-audit-candidate.tar.gz -C "$profiles_dir"
"$profiles_dir/tools/fetch-benchmark-fixtures.sh" "$profiles_dir"
python3 -B -m runtime.deployment verify --profiles-dir "$profiles_dir"
python3 -B -m runtime.deployment benchmark --profiles-dir "$profiles_dir" \
    --report "$results_dir/run.json" --masks "$results_dir/run.npz"
```

Keep each bundle in its own directory and write benchmark outputs outside it. Pass a profile path explicitly to select a different bundle or to use its original launch behavior.

```sh
python -B -m runtime.deployment verify /path/to/bundle/profile.json
python -B -m runtime.deployment benchmark /path/to/bundle/profile.json \
    --report /path/to/results/run.json --masks /path/to/results/run.npz
```

Supply `--masks` when the profile includes `{masks}`. The launcher rechecks the board and all file hashes before each benchmark. Output directories must support hard links for publication without overwriting an existing result. To switch back, pass the previous bundle's profile to the same command with fresh output paths. A previous legacy bundle pins its own explicit legacy arguments.

## Profile version 1

The JSON profile lives directly inside the bundle directory. Refer to the bundle directory by its own name. Use a profile and bundle from a trusted source and keep their contents fixed throughout verification and execution.

| Field | Required value |
| --- | --- |
| `schema_version` | Integer `1` |
| `target` | `rk3576` or `rk3588`, checked against the corresponding exact entry in `/proc/device-tree/compatible` |
| `files` | Map of bundle-relative file paths to lowercase SHA-256 digests. List every bundle file except the profile itself, including the benchmark entrypoint, local imports, model and native artifacts, and input fixtures. The bundle supports regular files and directories. |
| `benchmark.entrypoint` | A Python file listed in `files` |
| `benchmark.argv` | Tokenized arguments in the measured order. Use `{bundle}/relative/path` for a bundle file or directory, `{report}` once, and `{masks}` once if the run exports masks. |

The benchmark uses the launcher's Python interpreter, its installed dependencies, and the benchmark's selected system runtime libraries. Record the measured host environment alongside the verification results. System dependencies are outside the bundle hash inventory.

## Board profiles

The table describes v1 and its rollback profiles. The v2 archive uses the same canonical directory names inside its isolated package. Its manifests pin the new files and scheduling.

| Board | Bundle under `~/es3rk/profiles` | Purpose |
| --- | --- | --- |
| Radxa ROCK 5T (RK3588) | `rk3588-fp16-r1` | Default. RepViT split encoder, independent GELU in the neck, and key-major grounding attention. NPU mask `7`. |
| Radxa ROCK 5T (RK3588) | `rk3588-legacy-v4` | Explicit rollback to the original RepViT encoder and grounding head. NPU mask `7`. |
| EmbedFire LubanCat-3 (RK3576) | `rk3576-hybrid-dma` | Default. Concurrent CPU decoder, native FP16 DMA input and preallocated FP32 readback. NPU mask `3`. |
| EmbedFire LubanCat-3 (RK3576) | `rk3576-v4-recovery` | EV-M split encoder and original v4 grounding head. NPU mask `3`. Recovery baseline for the RK3576 latency work. |

The files in `profiles/` are the manifests for these exact bundles. If the launcher is installed under `~/es3rk/launcher`, use that as the working directory. For example, run the following to choose the RK3588 profile explicitly.

```sh
cd ~/es3rk/launcher
profile=~/es3rk/profiles/rk3588-fp16-r1/profile.json
/usr/bin/python3 -B -m runtime.deployment verify "$profile"
/usr/bin/python3 -B -m runtime.deployment benchmark "$profile" \
    --report ~/es3rk/profile-results/run.json --masks ~/es3rk/profile-results/run.npz
```

Run latency comparisons serially on each board. The timed interval includes image preprocessing, a fresh image encode, exemplar selection, and construction of all returned masks. The profiles use 1008×1008 FP16 models. The RK3588 latency run measures four fixed image/prompt pairs five times each after two warmups. RK3576 also includes an empty-image control, for 25 measured samples. Cold initialization and first inference are reported separately.

For a same-model optimization on either board, archive every measured mask and use `runtime/compare_exemplar_rk3576.py --strict-parity` with the matching independent FP32 reference. The candidate-to-serial comparison requires a one-to-one instance match, box and mask IoU of at least 0.95, and matched score differences of at most 0.05 in every measured pass. The independent FP32 comparison tracks instance retention and extra detections separately. Include an empty-image control and check for zero detections before enabling a candidate.

On the tested ROCK 5T, CPUs 4–7 are the four Cortex-A76 cores. Running the benchmark and its child on these cores reduced pooled P95 from 2.06 to 1.89 seconds in a serial ABBA test. All 40 pinned samples finished below two seconds and passed the full-output quality comparison. The default benchmark applies this affinity on a board that identifies as `radxa,rock-5t` and has those CPUs available. Other RK3588 boards use the profile with their existing CPU affinity. To reproduce the pinned launch with an explicit profile path, use `taskset` as shown below.

```sh
taskset -c 4-7 /usr/bin/python3 -B -m runtime.deployment benchmark "$profile" \
    --report ~/es3rk/profile-results/run-pinned.json --masks ~/es3rk/profile-results/run-pinned.npz
```

[ROCK 5T CPU affinity measurements](../../results/rk3588/es3_latency/cpu_affinity_abba.json)

The measured toolchain uses RKNN Toolkit2 and Lite2 2.3.2. Both boards use Python 3.11.2 and the system `librknnrt.so` with SHA-256 `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`. The ROCK 5T run used kernel `6.1.84-8-rk2410`, NumPy 2.4.6 and Pillow 13.0.0. The LubanCat-3 run used kernel `6.1.99-rk3576`, NumPy 2.4.4 and Pillow 9.4.0.

The optimized RK3588 models use Toolkit2 optimization level 3 with FP16 and quantization disabled. The neck disables `swap_exgelu_reshape` and `swap_reshape_exgelu` to preserve the independent GELU. The head originates from `rk_pcs_grounding_k1_p2c_v4.onnx` with SHA-256 `a964a956c062d5094da25742be9bd0871455110516554e81afbcaf6e59dcf831`. Its transformed ONNX has SHA-256 `721c4cc5eb7415209881710940c85a9694e68a7a8da09344cf071cacd762bf97`. Artifact verification uses the pinned binaries, whose hashes are in the profile. The experimental graph reconstruction scripts are outside the deployment launcher.

## RK3576 hybrid DMA diagnostic

The default `rk3576-hybrid-dma` bundle uses the LubanCat-3 recovery bundle's image encoder, neck, prompt encoder, runtime helpers, and five benchmark fixtures. It runs the CPU decoder concurrently with the segmentation branch and keeps RKNN calls on the thread that owns the bridge. The bridge converts the encoder input into a bound FP16 DMA buffer, shares the native FPN0 buffer, and reads back segmentation output into a preallocated FP32 buffer.

The two 25-run batches measured 1.981 s and 1.971 s P95, with a pooled P95 of 1.976 s. Initialization took 3.39–3.51 s and first inference took 2.10–2.14 s. The measurements apply to the five fixed fixtures on the tested LubanCat-3. [Timing summary](../../results/rk3576/es3_latency/b_c_overlap.json)

### Build and run manually

The release already includes the tested bridge and graphs. Use the steps below to rebuild the bridge or run the adapter manually.

Use the [diagnostic sources](../diagnostics/rk3576_hybrid) and the RKNN SDK 2.3.2 `rknn_api.h` header. The tested header SHA-256 is `c48e11a6f41b451a5fd1e4ad774ea60252d3d94f78bee9b21ea3d21b21deba9a`. Set `RKNN_SDK_INCLUDE` to the directory containing that header and run this build from the repository root with an AArch64 cross compiler.

```sh
src=runtime/diagnostics/rk3576_hybrid
aarch64-linux-gnu-gcc -O3 -fPIC -fvisibility=hidden -Wall -Wextra -Werror \
    -shared -I"$RKNN_SDK_INCLUDE" "$src/es3_bridge_nc1.c" \
    -o libes3_cat_native_suffix_dma_image.so -ldl -lm
```

For a manual run using the original recovery bundle, place the rebuilt bridge on the board and set `bridge` to its absolute path. Set `hybrid_models` to the directory in the released RK3576 profile containing the following four graphs. Use the hashes in the [profile manifest](profiles/rk3576-hybrid-dma.json) to verify the models.

- `head_A_enc_fp16_rk3576.rknn`
- `head_B_dec-deterministic.onnx`
- `prefix_add_111.onnx`
- `suffix_add_111_fp16_rk3576.rknn`

Run from the repository root on the board with RKNN Lite2 2.3.2 and ONNX Runtime 1.24.4 in the benchmark Python environment. Keep the diagnostic library, model directory, and benchmark outputs outside the frozen recovery bundle.

```sh
(
set -e
b="$HOME/es3rk/profiles/rk3576-v4-recovery"
bridge=/absolute/path/to/libes3_cat_native_suffix_dma_image.so
hybrid_models=/absolute/path/to/hybrid-models
run_dir=$(mktemp -d)
python3 -B -m runtime.deployment verify "$b/profile.json"
for run in first repeat; do
    PYTHONPATH="$b/runtime" python3 -B runtime/diagnostics/rk3576_hybrid/hybrid_bridge_adapter.py \
        "$b/models" "$b/images" "$b/cases.json" "$run_dir/$run.json" \
        --bridge-lib "$bridge" --hybrid-dir "$hybrid_models" \
        --head "$b/models/pcs_grounding_k1_p2c_fp16_rk3576.rknn" \
        --encoder "$b/models/encoder.rknn" --neck "$b/models/neck.rknn" \
        --core 3 --ort-threads 4 --overlap-b-c --no-c-prefix-spinning \
        --vector-roi --parallel-masks 6 --inplace-image \
        --native-mask-dot-lib "$b/runtime/maskdot.so" \
        --warmups 2 --passes 5 --masks "$run_dir/$run.npz" --all-masks
done
printf 'Reports and masks saved in %s\n' "$run_dir"
)
```

### Verify the outputs

Use a Python environment with NumPy and SciPy. Supply complete mask archives
from the serial and candidate runs and a matching independent FP32 reference.
The original measured archives are retained locally.

```sh
python3 -B -m runtime.compare_exemplar_rk3576 \
    /path/to/serial.json /path/to/serial.npz \
    /path/to/candidate.json /path/to/candidate.npz \
    --reference-report /path/to/fp32.json \
    --reference-npz /path/to/fp32.npz --strict-parity
```
