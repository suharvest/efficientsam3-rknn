#!/usr/bin/env python3
r"""Measure one fresh process of the complete RK3576 visual-exemplar path.

Examples (run separately for each process in a mirrored comparison)::

    python runtime/bench_exemplar_rk3576.py models images cases.json v4.json
    python runtime/bench_exemplar_rk3576.py models images cases.json candidate.json \
        --grounding candidate_fp16_rk3576.rknn --masks candidate.npz --all-masks

Artifact overrides are absolute paths or relative to models. The manifest is a
mapping of case names to {"image": "filename", "box": [x1, y1, x2, y2]}.
Input images are decoded before timing. The JSON maps cases to NPZ prefixes.
The optional NPZ saves full-resolution masks, boxes and scores from the last
measured pass. Mask counts and content hashes for every pass appear in the JSON.
With --all-masks, each measured pass is streamed to the NPZ after timing.
Initialization is measured after artifact hashing, with a potentially warm
filesystem page cache. Output paths must not exist.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import resource
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--head", choices=("v4",), default="v4")
    parser.add_argument("--backbone", default="efficientvit")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--grounding", type=Path, help="override the v4 grounding artifact")
    parser.add_argument("--core-mask", type=lambda value: int(value, 0))
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--all-masks", action="store_true",
                        help="archive every measured output instead of only the final pass")
    parser.add_argument("--warmups", type=int, default=2, help="full passes over all cases")
    parser.add_argument("--passes", type=int, default=10, help="measured passes over all cases")
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    if args.warmups < 2 or args.passes < 1:
        parser.error("--warmups must be >= 2 and --passes must be >= 1")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    if args.masks is not None and args.masks.suffix != ".npz":
        parser.error("--masks must end in .npz")
    if args.all_masks and args.masks is None:
        parser.error("--all-masks requires --masks")
    if args.masks is not None and args.report.resolve() == args.masks.resolve():
        parser.error("report and mask output paths must be different")
    return args


def sha256(path):
    with path.open("rb") as stream:
        for_digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            for_digest.update(chunk)
    return for_digest.hexdigest()


def identity(path):
    return {"path": str(path), "sha256": sha256(path)}


def array_content(array, np):
    digest = hashlib.sha256()
    digest.update(repr((array.shape, array.dtype.str)).encode())
    digest.update(memoryview(np.ascontiguousarray(array).reshape(-1)).cast("B"))
    return digest.hexdigest()


def measured_mask_prefix(case_prefix, ordinal):
    return f"{case_prefix}_pass_{ordinal:04d}"


@contextmanager
def staged_archive(path):
    if path is None:
        yield None
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
    finally:
        temporary.unlink()


def archive_arrays(archive, prefix, arrays, np):
    for name, array in arrays.items():
        with archive.open(f"{prefix}_{name}.npy", "w", force_zip64=True) as entry:
            np.lib.format.write_array(entry, array, allow_pickle=False)


def publish(report_path, report, mask_path, mask_temporary):
    """Commit the completed archive and then its report without overwriting."""
    published = []
    report_temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=report_path.parent,
                                         delete=False) as stream:
            report_temporary = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if mask_path is not None:
            os.link(mask_temporary, mask_path)
            published.append(mask_path)
        os.link(report_temporary, report_path)
    except BaseException:
        for destination in published:
            destination.unlink()
        raise
    finally:
        if report_temporary is not None:
            report_temporary.unlink()


def artifacts(args):
    """Bind the compact geo filename independently of the grounding head."""
    encoder = f"pcs_encoder_{args.backbone}_fp16_rk3576.rknn"
    geo = "pcs_geo_k1_p2c_fp16_rk3576.rknn"
    selected = {
        encoder: ("encoder", args.encoder or encoder),
        geo: ("geo", geo),
        "pcs_grounding_k1_p2c_fp16_rk3576.rknn": (
            "grounding", args.grounding or "pcs_grounding_k1_p2c_v4_fp16_rk3576.rknn"
        ),
    }
    return {filename: (stage, (args.models / path).resolve(strict=True))
            for filename, (stage, path) in selected.items()}


def nearest_rank_p95(samples):
    ordered = sorted(samples)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def cases(manifest, images, image_type):
    payload = json.loads(manifest.read_text())
    if not isinstance(payload, dict) or not payload:
        raise ValueError("manifest must be a nonempty case mapping")
    result = {}
    for index, (key, row) in enumerate(payload.items()):
        path = (images / row["image"]).resolve(strict=True)
        with image_type.open(path) as loaded:
            image = loaded.convert("RGB")
        box = tuple(map(float, row["box"]))
        if len(box) != 4 or not all(map(math.isfinite, box)):
            raise ValueError(f"invalid exemplar box for {key}")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError(f"exemplar box outside image for {key}")
        result[key] = (image, box, {
            "image": identity(path), "box": box, "prefix": f"case_{index:04d}",
        })
    return result


def record_cases(args, manifest_cases, run_once, mask_temporary, np):
    reports = {key: {"fixture": fixture, "warmups": [], "samples": []}
               for key, (_, _, fixture) in manifest_cases.items()}
    archive_context = (ZipFile(mask_temporary, "w", compression=ZIP_DEFLATED)
                       if mask_temporary is not None else nullcontext())
    with archive_context as archive:
        for pass_idx in range(args.warmups + args.passes):
            ordinal = pass_idx - args.warmups + 1
            warmup = ordinal <= 0
            for key, (image, box, fixture) in manifest_cases.items():
                sample, arrays = run_once(image, box)
                reports[key]["warmups" if warmup else "samples"].append(sample)
                if args.all_masks and not warmup:
                    prefix = measured_mask_prefix(fixture["prefix"], ordinal)
                    sample.update(ordinal=ordinal, mask_prefix=prefix)
                    archive_arrays(archive, prefix, arrays, np)
                elif archive is not None and ordinal == args.passes:
                    archive_arrays(archive, fixture["prefix"], arrays, np)
    return reports


def benchmark(args):
    import numpy as np
    from PIL import Image, __version__ as pillow_version

    import es3_exemplar as exemplar
    import es3_rknn
    import grounding_numpy

    selected = artifacts(args)
    artifact_ids = {stage: identity(path) for stage, path in selected.values()}
    artifact_ids["constants"] = identity((args.models / "grounding_const.npz").resolve(strict=True))
    manifest_cases = cases(args.manifest, args.images, Image)
    source_ids = {
        module.__name__: identity(Path(module.__file__).resolve(strict=True))
        for module in (exemplar, es3_rknn, grounding_numpy)
    }
    source_ids["benchmark"] = identity(Path(__file__).resolve(strict=True))
    manifest_id = identity(args.manifest.resolve())
    input_paths = {entry["path"] for entry in (*artifact_ids.values(), *source_ids.values(),
                                             *(f["image"] for _, _, f in manifest_cases.values()),
                                             manifest_id)}
    for destination in (args.report, args.masks):
        if destination is not None and (str(destination.resolve()) in input_paths
                                        or os.path.lexists(destination)):
            raise FileExistsError(f"output would overwrite an existing path: {destination}")
    model_stages = {}
    inference_ms = {}
    expected_stages = {stage for stage, _ in selected.values()}
    core_mask = (exemplar.RKNNLite.NPU_CORE_0 if args.core_mask is None else args.core_mask)

    class Segmenter(exemplar.ExemplarSegmenter):
        @staticmethod
        def _load(_directory, filename, _core):
            stage, path = selected[filename]
            model = exemplar.ExemplarSegmenter._load(str(path.parent), path.name, core_mask)
            model_stages[id(model)] = stage
            return model

    start = time.perf_counter_ns()
    segmenter = Segmenter(str(args.models), "rk3576", backbone=args.backbone, variant="p2c")
    init_ms = (time.perf_counter_ns() - start) / 1e6
    if len(model_stages) != len(selected):
        raise RuntimeError("runtime did not load every requested stage")

    native_run = exemplar.rknn_run

    def timed_run(model, tensors):
        stage = model_stages[id(model)]
        if stage in inference_ms:
            raise RuntimeError(f"runtime called stage {stage} more than once in one inference")
        start = time.perf_counter_ns()
        output = native_run(model, tensors)
        inference_ms[stage] = (time.perf_counter_ns() - start) / 1e6
        return output

    def run_once(image, box):
        inference_ms.clear()
        start = time.perf_counter_ns()
        segmenter.set_image(image)
        encoded = time.perf_counter_ns()
        result = segmenter.select([box], threshold=args.threshold)
        done = time.perf_counter_ns()  # public select eagerly constructs full-size bool masks
        if inference_ms.keys() != expected_stages:
            raise RuntimeError(f"missing RKNN stages: {expected_stages - inference_ms.keys()}")
        masks = result["masks"]
        if masks is None:
            masks = np.empty((0, image.height, image.width), dtype=np.bool_)
        mask_pixels = int(np.count_nonzero(masks))
        boxes, scores = result["boxes"], result["scores"]
        num = len(boxes)
        if (boxes.shape != (num, 4) or scores.shape != (num,)
                or masks.shape != (num, image.height, image.width) or masks.dtype != np.bool_
                or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
                or not np.isfinite(result["probs"]).all()):
            raise RuntimeError("invalid boxes, scores or full-resolution masks")
        if num:
            logits = result["low_res"]
            if (logits is None or logits.ndim != 3 or logits.shape[0] != num
                    or not np.isfinite(logits).all()):
                raise RuntimeError("invalid low-resolution mask logits")
        arrays = {"boxes": boxes, "scores": scores, "masks": masks}
        return {
            "total_ms": (done - start) / 1e6,
            "set_image_ms": (encoded - start) / 1e6,
            "select_ms": (done - encoded) / 1e6,
            "rknn_ms": dict(inference_ms),
            "instances": num,
            "positive_mask_pixels": mask_pixels,
            "content_sha256": {name: array_content(array, np) for name, array in arrays.items()},
        }, arrays

    with staged_archive(args.masks) as mask_temporary:
        exemplar.rknn_run = timed_run
        try:
            reports = record_cases(args, manifest_cases, run_once, mask_temporary, np)
        finally:
            exemplar.rknn_run = native_run
        pooled = []
        for case in reports.values():
            times = [sample["total_ms"] for sample in case["samples"]]
            case["p95_ms"] = nearest_rank_p95(times)
            pooled.extend(times)
        first = next(iter(reports.values()))["warmups"][0]
        report = {
            "head": args.head, "threshold": args.threshold, "init_ms": init_ms,
            "init_file_cache": "artifact hashes read before timing, page cache may be warm",
            "first_inference_ms": first["total_ms"],
            "p95_ms": nearest_rank_p95(pooled), "num_samples": len(pooled),
            "p95_method": "nearest_rank", "passes": args.passes, "warmup_passes": args.warmups,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "artifacts": artifact_ids, "runtime_sources": source_ids, "manifest": manifest_id,
            "environment": {
                "host": platform.node(), "platform": platform.platform(),
                "python": platform.python_version(), "numpy": np.__version__,
                "pillow": pillow_version,
                "rknn_lite": importlib.metadata.version("rknn-toolkit-lite2"),
                "core": int(core_mask),
                "threads": {name: os.environ.get(name) for name in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"
                )},
            },
            "cases": reports,
        }
        if args.all_masks:
            report["mask_archive"] = {"mode": "all_measured", "sha256": sha256(mask_temporary)}
        publish(args.report, report, args.masks, mask_temporary)
    print(f"{args.head}: n={len(pooled)} p95={report['p95_ms']:.1f}ms -> {args.report}")


if __name__ == "__main__":
    benchmark(arguments())
