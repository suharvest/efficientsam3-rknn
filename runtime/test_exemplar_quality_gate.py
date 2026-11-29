import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from runtime import bench_exemplar_rk3576 as benchmark
from runtime import compare_exemplar_rk3576 as quality


FIXTURE = {"prefix": "case_0000", "image": {"sha256": "1" * 64}, "box": [0, 0, 2, 2]}


def prediction(*scores):
    return {
        "boxes": np.array([[0, 0, 2, 2], [2, 2, 4, 4]], dtype=np.float32)[:len(scores)],
        "scores": np.array(scores, dtype=np.float32),
        "masks": np.array(
            [[[True, False], [False, False]], [[False, False], [False, True]]],
        )[:len(scores)],
    }


def archive(root, name, outputs, *, all_measured=True, reference=False):
    report_path = root / f"{name}.json"
    npz_path = root / f"{name}.npz"
    arrays, samples = {}, []
    for ordinal, output in enumerate(outputs, 1):
        prefix = (benchmark.measured_mask_prefix(FIXTURE["prefix"], ordinal)
                  if all_measured and not reference else FIXTURE["prefix"])
        arrays.update({f"{prefix}_{key}": value for key, value in output.items()})
        samples.append({
            "ordinal": ordinal,
            "mask_prefix": prefix,
            "instances": len(output["boxes"]),
            "content_sha256": {key: benchmark.array_content(value, np) for key, value in output.items()},
        })
    np.savez(npz_path, **arrays)
    case = {"fixture": FIXTURE}
    report = {"cases": {"fixture": case}, "head": "v4", "threshold": 0.3}
    if not reference:
        case.update(samples=samples, warmups=[samples[-1], samples[-1]])
        report.update(passes=len(samples), warmup_passes=2, num_samples=len(samples),
                      manifest={"sha256": "2" * 64})
        if all_measured:
            report["mask_archive"] = {"mode": "all_measured", "sha256": benchmark.sha256(npz_path)}
    report_path.write_text(json.dumps(report))
    return report_path, npz_path


class StrictQualityGateTests(unittest.TestCase):
    def compare(self, baseline, candidate, *, strict=True, all_measured=True, reference=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before = archive(root, "baseline", baseline, all_measured=all_measured)
            after = archive(root, "candidate", candidate, all_measured=all_measured)
            host = (archive(root, "host", [prediction(0.75)], reference=True)
                    if reference else (None, None))
            args = argparse.Namespace(
                baseline_report=before[0], baseline_npz=before[1],
                candidate_report=after[0], candidate_npz=after[1],
                reference_report=host[0], reference_npz=host[1], strict_parity=strict,
            )
            return quality.compare(args)

    def test_missing_baseline_instance_even_when_reference_omits_it(self):
        baseline, candidate = [prediction(0.75, 0.5)], [prediction(0.75)]
        report = self.compare(baseline, candidate)
        self.assertFalse(report["quality_pass"])
        self.assertEqual(report["cases"]["fixture"]["issues"],
                         ["pass 1: candidate is missing instances present in v4"])
        legacy = self.compare(baseline, candidate, strict=False)
        self.assertTrue(legacy["quality_pass"])
        self.assertNotIn("strict_parity", legacy)

    def test_score_budget_checks_nonfinal_pass(self):
        report = self.compare([prediction(0.75), prediction(0.75)],
                              [prediction(0.625), prediction(0.765625)])
        self.assertFalse(report["quality_pass"])
        self.assertEqual(report["strict_parity"]["max_observed_abs_matched_score_delta"], 0.125)
        case = report["cases"]["fixture"]
        self.assertEqual(case["issues"], ["pass 1: candidate-v4 pair score delta exceeds 0.05"])
        self.assertTrue(case["samples"][1]["evaluated_outputs_pass"])

    def test_reordered_predictions_match_by_box(self):
        baseline = prediction(0.75, 0.5)
        candidate = {key: value[::-1] for key, value in prediction(0.765625, 0.515625).items()}
        report = self.compare([baseline], [candidate])
        self.assertTrue(report["quality_pass"])
        self.assertEqual(report["strict_parity"]["max_observed_abs_matched_score_delta"], 0.015625)

    def test_final_pass_archive_is_invalid_even_when_hashes_match(self):
        with self.assertRaisesRegex(ValueError, "both runs to use --all-masks"):
            self.compare([prediction(0.75)], [prediction(0.75)], all_measured=False)

    def test_matching_pass_without_host_is_incomplete(self):
        report = self.compare([prediction(0.75)], [prediction(0.75)], reference=False)
        self.assertEqual(report["status"], "incomplete")
        self.assertFalse(report["quality_pass"])
        self.assertFalse(report["quality_evidence_complete"])
        self.assertTrue(report["diagnostic_checks_pass"])

    def test_strict_rejects_out_of_range_probabilities(self):
        with self.assertRaisesRegex(ValueError, r"probabilities in \[0, 1\]"):
            self.compare([prediction(0.75)], [prediction(1.125)])


if __name__ == "__main__":
    unittest.main()
