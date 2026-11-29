#!/usr/bin/env python3
r"""Check instance and mask parity against v4 and an independent CPU reference.

Example::

    python runtime/compare_exemplar_rk3576.py v4.json v4.npz split.json split.npz \
        --reference-report host.json --reference-npz host.npz --output quality.json

The host report uses the benchmark's case fixture schema (image hash, exemplar
box, NPZ prefix) and full-size binary masks. It does not need timing samples.
Board reports and exports must come from the same benchmark process. Without
an independent host reference the gate stays incomplete. With two --all-masks
archives, compare every measured pair by case and ordinal. Legacy final-pass
archives provide incomplete evidence when their outputs vary between passes.
Strict parity requires both runs to archive every measured pass and compares
matched probabilities as well as instance presence and mask geometry.
"""

import argparse
import json
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

if __package__:
    from .bench_exemplar_rk3576 import array_content, measured_mask_prefix, sha256
else:
    from bench_exemplar_rk3576 import array_content, measured_mask_prefix, sha256


MATCH_IOU = 0.5
PARITY_IOU = 0.95
PARITY_MAX_ABS_SCORE_DELTA = 0.05
ARRAY_NAMES = ("boxes", "scores", "masks")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("baseline_report", "baseline_npz", "candidate_report", "candidate_npz"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--reference-npz", type=Path)
    parser.add_argument("--strict-parity", action="store_true",
                        help="require all measured masks, one-to-one instances, and matched score delta <= 0.05")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.reference_report is None) != (args.reference_npz is None):
        parser.error("--reference-report and --reference-npz must be supplied together")
    return args


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def checked_fixture(fixture):
    prefix = fixture["prefix"]
    image_sha = fixture["image"]["sha256"]
    if (not isinstance(prefix, str) or not re.fullmatch(r"case_[0-9]{4,}", prefix)
            or not is_digest(image_sha)):
        raise ValueError(f"invalid NPZ prefix or image SHA-256: {fixture}")
    raw = np.asarray(fixture["box"], dtype=np.float64)
    if raw.shape != (4,) or not np.isfinite(raw).all() or not (raw[:2] < raw[2:]).all():
        raise ValueError(f"invalid exemplar box: {fixture}")
    return (image_sha, tuple(raw)), prefix


def checked_arrays(arrays):
    boxes, scores, masks = (arrays[name] for name in ARRAY_NAMES)
    if (boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),)
            or boxes.dtype.kind not in "fiu" or scores.dtype.kind not in "fiu"
            or masks.ndim != 3 or masks.shape[0] != len(boxes)
            or min(masks.shape[1:]) < 1 or masks.dtype != np.bool_):
        raise ValueError("invalid boxes, scores or full-size binary mask shape or dtype")
    if (not np.isfinite(boxes).all() or not np.isfinite(scores).all()
            or (boxes[:, :2] > boxes[:, 2:]).any()):
        raise ValueError("invalid box coordinates or scores")


def check_repeated_outputs(report, case):
    phases = {}
    counts = {"warmups": report["warmup_passes"], "samples": report["passes"]}
    for phase, count in counts.items():
        samples = case[phase]
        minimum = 2 if phase == "warmups" else 1
        if type(count) is not int or count < minimum or len(samples) != count:
            raise ValueError(f"{phase} length disagrees with its report count")
    final = case["samples"][-1]
    for phase in counts:
        changed = []
        distinct = set()
        for index, sample in enumerate(case[phase]):
            record = sample["content_sha256"]
            if (not isinstance(record, dict) or set(record) != set(ARRAY_NAMES)
                    or not all(map(is_digest, record.values()))
                    or type(sample["instances"]) is not int or sample["instances"] < 0):
                raise ValueError(f"invalid content hashes or instance count in {phase} #{index}")
            distinct.add(tuple(record[name] for name in ARRAY_NAMES))
            different = [name for name in ARRAY_NAMES if record[name] != final["content_sha256"][name]]
            if sample["instances"] != final["instances"]:
                different.append("instances")
            if different:
                changed.append({"pass": index + 1, "changed": different,
                                "instances": sample["instances"]})
        phases[phase] = {"num_passes": counts[phase], "distinct_output_hashes": len(distinct),
                         "changed_passes": changed}
    phases["pass"] = all(not phases[name]["changed_passes"] for name in counts)
    return phases


def read_input(report_path, npz_path, stack, check_samples):
    report = json.loads(report_path.read_text())
    cases = report["cases"]
    if not isinstance(cases, dict) or not cases:
        raise ValueError("report must contain a nonempty cases mapping")
    capture = report.get("mask_archive")
    all_measured = capture is not None
    if all_measured:
        if not check_samples or capture["mode"] != "all_measured" or not is_digest(capture["sha256"]):
            raise ValueError(f"{report_path}: invalid mask archive contract")
        if capture["sha256"] != sha256(npz_path):
            raise ValueError(f"{npz_path}: archive SHA-256 mismatch")
    npz = stack.enter_context(np.load(npz_path, allow_pickle=False))
    outputs, case_prefixes, prefixes = {}, set(), set()
    for key, case in cases.items():
        try:
            fixture, prefix = checked_fixture(case["fixture"])
            if prefix in case_prefixes:
                raise ValueError(f"duplicate NPZ prefix {prefix}")
            case_prefixes.add(prefix)
            repetition = check_repeated_outputs(report, case) if check_samples else None
            records = []
            if all_measured:
                for ordinal, sample in enumerate(case["samples"], start=1):
                    expected = measured_mask_prefix(prefix, ordinal)
                    if (type(sample["ordinal"]) is not int or sample["ordinal"] != ordinal
                            or sample["mask_prefix"] != expected):
                        raise ValueError(f"invalid archive ordinal or prefix for measured pass {ordinal}")
                    records.append((ordinal, expected, sample))
            elif check_samples:
                records.append((report["passes"], prefix, case["samples"][-1]))
            else:
                records.append((None, prefix, None))
            prefixes.update(record[1] for record in records)
            outputs[key] = {"fixture": fixture, "records": records, "repetition": repetition}
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{report_path}: case {key}: {error}") from error
    expected_keys = {f"{prefix}_{name}" for prefix in prefixes for name in ARRAY_NAMES}
    if len(npz.files) != len(expected_keys) or set(npz.files) != expected_keys:
        raise ValueError(f"{npz_path}: unexpected, missing or duplicate NPZ arrays")
    if check_samples and report["num_samples"] != len(cases) * report["passes"]:
        raise ValueError(f"{report_path}: num_samples disagrees with per-case sample counts")
    return report, outputs, npz, all_measured


def read_arrays(npz, record, label):
    _, prefix, sample = record
    arrays = {name: npz[f"{prefix}_{name}"] for name in ARRAY_NAMES}
    checked_arrays(arrays)
    if sample is not None:
        actual = {name: array_content(arrays[name], np) for name in ARRAY_NAMES}
        if actual != sample["content_sha256"] or len(arrays["boxes"]) != sample["instances"]:
            raise ValueError(f"{label}: NPZ content does not match the measured pass")
    return arrays


def box_iou_matrix(left, right):
    left = left.astype(np.float64, copy=False)
    right = right.astype(np.float64, copy=False)
    extent = np.maximum(np.minimum(left[:, None, 2:], right[None, :, 2:])
                        - np.maximum(left[:, None, :2], right[None, :, :2]), 0)
    overlap = np.prod(extent, axis=-1)
    union = (np.prod(left[:, 2:] - left[:, :2], axis=-1)[:, None]
             + np.prod(right[:, 2:] - right[:, :2], axis=-1)[None, :] - overlap)
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def assign(left, right):
    """Maximize match count, then box IoU, over the original row/column order."""
    from scipy.optimize import linear_sum_assignment

    iou = box_iou_matrix(left, right)
    if not iou.size:
        return []
    eligible = iou >= MATCH_IOU
    # One eligible edge's bonus exceeds any possible aggregate change in IoU.
    score = np.where(eligible, iou + min(iou.shape) + 1, 0)
    rows, columns = linear_sum_assignment(score, maximize=True)
    return [(int(row), int(col), float(iou[row, col]))
            for row, col in zip(rows, columns) if eligible[row, col]]


def mask_iou(left, right):
    overlap = np.count_nonzero(left & right)
    union = np.count_nonzero(left) + np.count_nonzero(right) - overlap
    return float(overlap / union) if union else 1.0


def describe_matches(left, right):
    pairs = assign(left["boxes"], right["boxes"])
    left_indices = {i for i, _, _ in pairs}
    right_indices = {j for _, j, _ in pairs}
    return {
        "left_instances": len(left["boxes"]),
        "right_instances": len(right["boxes"]),
        "pairs": [
            {"left": i, "right": j, "box_iou": iou,
             "mask_iou": mask_iou(left["masks"][i], right["masks"][j])}
            for i, j, iou in pairs
        ],
        "unmatched_left": [i for i in range(len(left["boxes"])) if i not in left_indices],
        "unmatched_right": [j for j in range(len(right["boxes"])) if j not in right_indices],
    }


def reference_metrics(left, right):
    matches = describe_matches(left, right)
    size = len(right["boxes"])
    matches.update(
        matches=len(matches["pairs"]), reference_instances=size,
        recall=len(matches["pairs"]) / size if size else None,
        extras=len(matches["unmatched_left"]),
    )
    return matches


def compare_pair(baseline, candidate, host, *, strict_parity=False):
    parity = describe_matches(baseline, candidate)
    issues = []
    if parity["unmatched_right"]:
        issues.append("candidate has predictions unmatched to v4")
    if any(min(pair["box_iou"], pair["mask_iou"]) < PARITY_IOU for pair in parity["pairs"]):
        issues.append(f"candidate-v4 pair box or mask IoU is below {PARITY_IOU}")
    if strict_parity:
        if parity["unmatched_left"]:
            issues.append("candidate is missing instances present in v4")
        for output in (baseline, candidate):
            scores = output["scores"]
            if ((scores < 0) | (scores > 1)).any():
                raise ValueError("strict parity requires detection probabilities in [0, 1]")
        for pair in parity["pairs"]:
            pair["abs_score_delta"] = abs(float(baseline["scores"][pair["left"]])
                                          - float(candidate["scores"][pair["right"]]))
        maximum = max((pair["abs_score_delta"] for pair in parity["pairs"]), default=None)
        parity["max_abs_score_delta"] = maximum
        if maximum is not None and maximum > PARITY_MAX_ABS_SCORE_DELTA:
            issues.append(f"candidate-v4 pair score delta exceeds {PARITY_MAX_ABS_SCORE_DELTA}")
    result = {"candidate_vs_v4": parity, "issues": issues}
    if host is not None:
        v4_ref = reference_metrics(baseline, host)
        candidate_ref = reference_metrics(candidate, host)
        retained_v4 = {pair["left"] for pair in parity["pairs"]}
        matched_v4 = {pair["left"] for pair in v4_ref["pairs"]}
        lost_v4 = sorted(matched_v4 - retained_v4)
        lost_ref = sorted({pair["right"] for pair in v4_ref["pairs"]}
                          - {pair["right"] for pair in candidate_ref["pairs"]})
        if lost_v4 or lost_ref:
            issues.append("candidate lost instances matched by v4 to the independent reference")
        if candidate_ref["extras"] > v4_ref["extras"]:
            issues.append("candidate has more unmatched predictions than v4 against reference")
        if not len(host["boxes"]) and len(candidate["boxes"]):
            issues.append("candidate predicted instances in a reference no-match case")
        result.update(v4_vs_reference=v4_ref, candidate_vs_reference=candidate_ref,
                      lost_v4_instances=lost_v4, lost_reference_instances=lost_ref)
    result["evaluated_outputs_pass"] = not issues
    return result


def compare_case(name, before, after, reference, npzs, all_measured, *, strict_parity=False):
    runs = (before, after) if reference is None else (before, after, reference)
    if len({run["fixture"] for run in runs}) != 1:
        raise ValueError(f"{name}: image hash or exemplar box differs across reports")
    base_npz, cand_npz, host_npz = npzs
    host = read_arrays(host_npz, reference["records"][0],
                       f"{name} reference") if reference is not None else None
    mask_size = host["masks"].shape[1:] if host is not None else None
    paired = []
    for base_record, cand_record in zip(before["records"], after["records"], strict=True):
        ordinal = base_record[0]
        if all_measured and ordinal != cand_record[0]:
            raise ValueError(f"{name}: mismatched measured ordinals")
        baseline = read_arrays(base_npz, base_record, f"{name} v4 pass {ordinal}")
        candidate = read_arrays(cand_npz, cand_record, f"{name} candidate pass {cand_record[0]}")
        if mask_size is None:
            mask_size = baseline["masks"].shape[1:]
        if baseline["masks"].shape[1:] != mask_size or candidate["masks"].shape[1:] != mask_size:
            raise ValueError(f"{name}: full-size mask dimensions differ across reports or passes")
        pair = compare_pair(baseline, candidate, host, strict_parity=strict_parity)
        pair["ordinal"] = ordinal
        paired.append(pair)
        del baseline, candidate

    evidence_gaps = []
    for run_name, run in (("baseline", before), ("candidate", after)):
        repeat = run["repetition"]
        repeat["npz_matches_final_pass"] = True
        if all_measured:
            repeat["verified_measured_passes"] = len(run["records"])
        elif not repeat["pass"]:
            evidence_gaps.append(f"{run_name} output hashes varied; only the final pass is exported")
    result = {
        **{key: value for key, value in paired[-1].items() if key != "ordinal"},
        "fixture": {"image_sha256": before["fixture"][0], "box": before["fixture"][1]},
        "baseline_repetition": before["repetition"], "candidate_repetition": after["repetition"],
        "evidence_gaps": evidence_gaps,
        "quality_evidence_complete": reference is not None and not evidence_gaps,
    }
    if all_measured:
        result["samples"] = paired
        result["evaluated_outputs_pass"] = all(pair["evaluated_outputs_pass"] for pair in paired)
        result["issues"] = [f"pass {pair['ordinal']}: {issue}"
                            for pair in paired for issue in pair["issues"]]
    return result


def compare_open(args, stack):
    baseline_report, baseline, base_npz, all_base = read_input(
        args.baseline_report, args.baseline_npz, stack, True)
    candidate_report, candidate, cand_npz, all_cand = read_input(
        args.candidate_report, args.candidate_npz, stack, True)
    if all_base != all_cand:
        raise ValueError("both runs must use the same mask archive mode")
    strict_parity = getattr(args, "strict_parity", False)
    if strict_parity and not all_base:
        raise ValueError("strict parity requires both runs to use --all-masks")
    if all_base:
        base_manifest = baseline_report["manifest"]["sha256"]
        cand_manifest = candidate_report["manifest"]["sha256"]
        if not is_digest(base_manifest) or not is_digest(cand_manifest) or base_manifest != cand_manifest:
            raise ValueError("valid and equal manifest SHA-256 values are required for all-sample archives")
        if list(baseline) != list(candidate):
            raise ValueError("ordered case names differ between all-sample archives")
        if baseline_report["warmup_passes"] != candidate_report["warmup_passes"]:
            raise ValueError("warmup pass counts differ between all-sample archives")
        if baseline_report["passes"] != candidate_report["passes"]:
            raise ValueError("measured pass counts differ between all-sample archives")
    if baseline_report.get("head") != "v4":
        raise ValueError("baseline report must identify the v4 head")
    if baseline_report["threshold"] != candidate_report["threshold"]:
        raise ValueError("score thresholds differ across the board reports")
    reference, host_npz = None, None
    if args.reference_report is not None:
        reference_report, reference, host_npz, _ = read_input(
            args.reference_report, args.reference_npz, stack, False)
        if reference_report.get("threshold", baseline_report["threshold"]) != baseline_report["threshold"]:
            raise ValueError("score threshold differs from the reference report")
    if baseline.keys() != candidate.keys() or (reference is not None and baseline.keys() != reference.keys()):
        raise ValueError("case names differ across reports")
    cases = {
        key: compare_case(key, base, candidate[key], None if reference is None else reference[key],
                          (base_npz, cand_npz, host_npz), all_base, strict_parity=strict_parity)
        for key, base in baseline.items()
    }
    checked = all(case["evaluated_outputs_pass"] for case in cases.values())
    complete = all(case["quality_evidence_complete"] for case in cases.values())
    status = "incomplete"
    if not checked:
        status = "failed"
    elif complete:
        status = "pass"
    result = {
        "status": status,
        "mask_archive_mode": "all_measured" if all_base else "last",
        "independent_reference_present": reference is not None,
        "quality_evidence_complete": complete,
        "quality_pass": status == "pass",
        "diagnostic_checks_pass": checked, "box_match_iou": MATCH_IOU,
        "v4_pair_iou": PARITY_IOU, "cases": cases,
    }
    if strict_parity:
        deltas = (sample["candidate_vs_v4"]["max_abs_score_delta"]
                  for case in cases.values() for sample in case["samples"])
        result["strict_parity"] = {
            "one_to_one_instances_required": True,
            "max_allowed_abs_matched_score_delta": PARITY_MAX_ABS_SCORE_DELTA,
            "max_observed_abs_matched_score_delta": max((delta for delta in deltas if delta is not None),
                                                        default=None),
        }
    return result


def compare(args):
    with ExitStack() as stack:
        return compare_open(args, stack)


def main():
    args = arguments()
    try:
        result = compare(args)
    except (KeyError, TypeError, ValueError, OSError, EOFError, BadZipFile) as error:
        result = {"status": "invalid", "quality_pass": False, "error": str(error)}
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        try:
            with args.output.open("x") as stream:
                stream.write(output + "\n")
        except OSError as error:
            print(error, file=sys.stderr)
            return 2
    else:
        print(output)
    return {"pass": 0, "failed": 1, "incomplete": 2, "invalid": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
