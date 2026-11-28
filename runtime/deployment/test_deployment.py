import contextlib
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

from runtime.deployment import __main__ as deployment


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        compatible = self.directory / "compatible"
        compatible.write_bytes(b"board,vendor\0rockchip,rk3588\0")
        self.enterContext(patch.object(deployment, "DEVICE_TREE", compatible))
        self.profile = self.make_bundle("current", "current artifact")

    def make_bundle(self, name, contents):
        root = self.directory / name
        root.mkdir()
        files = {
            "launcher.py": (
                "import pathlib, sys\n"
                "assert sys.dont_write_bytecode\n"
                "pathlib.Path(sys.argv[2]).write_text(pathlib.Path(sys.argv[1]).read_text())\n"
                "if len(sys.argv) == 5:\n"
                "    assert sys.argv[3] == '--masks'\n"
                "    pathlib.Path(sys.argv[4]).write_bytes(b'mask fixture')\n"
            ),
            "model.rknn": contents,
        }
        for filename, data in files.items():
            (root / filename).write_text(data)
        profile = root / "profile.json"
        profile.write_text(json.dumps({
            "schema_version": 1,
            "target": "rk3588",
            "files": {filename: hashlib.sha256(data.encode()).hexdigest() for filename, data in files.items()},
            "benchmark": {"entrypoint": "launcher.py", "argv": ["{bundle}/model.rknn", "{report}"]},
        }))
        return profile

    def test_verified_bundle_and_explicit_rollback_use_same_launcher(self):
        previous = self.make_bundle("previous", "previous artifact")
        for profile, content in ((self.profile, "current artifact"), (previous, "previous artifact")):
            report = self.directory / f"{profile.parent.name}.out"
            self.assertEqual(deployment.main(["benchmark", str(profile), "--report", str(report)]), 0)
            self.assertEqual(report.read_text(), content)
        self.assertEqual(deployment.verify(self.profile)[1], "rk3588")
        self.assertEqual(deployment.verify(previous)[-1], 2)

    def test_tampered_or_unlisted_inputs_never_start_benchmark(self):
        root = self.profile.parent
        report = self.directory / "report.json"
        extra = root / "unlisted.so"
        extra.touch()
        for cause in ("unlisted", "SHA256 mismatch"):
            output = io.StringIO()
            with contextlib.redirect_stderr(output), patch.object(deployment.subprocess, "run") as run:
                self.assertEqual(deployment.main(["benchmark", str(self.profile), "--report", str(report)]), 1)
                self.assertIn(cause, output.getvalue())
                run.assert_not_called()
            self.assertFalse(report.exists())
            if cause == "unlisted":
                extra.unlink()
                (root / "model.rknn").write_text("tampered artifact")

    def test_wrong_board_and_symlink_rejected(self):
        deployment.DEVICE_TREE.write_bytes(b"board,vendor\0rockchip,rk3576\0")
        with self.assertRaisesRegex(ValueError, "does not identify rk3588"):
            deployment.verify(self.profile)
        deployment.DEVICE_TREE.write_bytes(b"board,vendor\0rockchip,rk3588\0")
        (self.profile.parent / "alias").symlink_to("launcher.py")
        with self.assertRaisesRegex(ValueError, "symlink or special file: alias"):
            deployment.verify(self.profile)

    def test_duplicate_key_and_escaping_reference_rejected(self):
        original = self.profile.read_text()
        self.profile.write_text(original.replace('"schema_version": 1', '"schema_version": 1, "target": "rk3576"'))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key: target"):
            deployment.verify(self.profile)
        self.profile.write_text(original.replace("{bundle}/model.rknn", "{bundle}/../model.rknn"))
        with self.assertRaisesRegex(ValueError, "invalid bundle path"):
            deployment.verify(self.profile)

    def test_output_cannot_modify_bundle_or_overwrite_report(self):
        outside = self.directory / "existing.json"
        outside.write_text("retained report")
        for report in (outside, self.profile.parent / "report.json"):
            with contextlib.redirect_stderr(io.StringIO()), patch.object(deployment.subprocess, "run") as run:
                self.assertEqual(deployment.main(["benchmark", str(self.profile), "--report", str(report)]), 1)
                run.assert_not_called()
        self.assertEqual(outside.read_text(), "retained report")

    def test_mask_destination_must_match_profile(self):
        report = self.directory / "report.json"
        masks = self.directory / "masks.npz"
        arguments = ["benchmark", str(self.profile), "--report", str(report)]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(deployment.main([*arguments, "--masks", str(masks)]), 1)
        profile = json.loads(self.profile.read_text())
        profile["benchmark"]["argv"].extend(["--masks", "{masks}"])
        self.profile.write_text(json.dumps(profile))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(deployment.main(arguments), 1)
        self.assertFalse(report.exists())
        self.assertFalse(masks.exists())
        self.assertEqual(deployment.main([*arguments, "--masks", str(masks)]), 0)
        self.assertEqual(masks.read_bytes(), b"mask fixture")

    def test_root_alias_rejected_and_ancestor_alias_allowed(self):
        alias = self.directory / "alias"
        alias.symlink_to(self.profile.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "bundle root must be a directory"):
            deployment.verify(alias / self.profile.name)
        ancestor_alias = self.directory / "ancestor-alias"
        ancestor_alias.symlink_to(self.directory, target_is_directory=True)
        self.assertEqual(deployment.verify(ancestor_alias / "current" / self.profile.name)[0], self.profile.parent)

    def test_concurrent_children_publish_only_the_winning_run(self):
        previous = self.make_bundle("previous", "previous artifact")
        report_path = self.directory / "shared.json"
        barrier = Barrier(2)
        child = deployment.subprocess.run

        def run_child(*args, **kwargs):
            result = child(*args, **kwargs)
            barrier.wait(timeout=5)
            return result

        def benchmark(profile):
            root, _, script, template, _ = deployment.verify(profile)
            outputs = {"{report}": report_path, "{masks}": self.directory / f"{root.name}.npz"}
            try:
                return deployment.run_benchmark(root, script, [*template, "--masks", "{masks}"], outputs)
            except FileExistsError:
                return 1

        with patch.object(deployment.subprocess, "run", side_effect=run_child), ThreadPoolExecutor(2) as workers:
            current = workers.submit(benchmark, self.profile)
            old = workers.submit(benchmark, previous)
            self.assertEqual(sorted([current.result(), old.result()]), [0, 1])
        winner = "current" if current.result() == 0 else "previous"
        self.assertEqual(report_path.read_text(), f"{winner} artifact")
        self.assertEqual(sorted(p.name for p in self.directory.glob("*.npz")), [f"{winner}.npz"])
        self.assertEqual(list(self.directory.glob(".es3-benchmark-*")), [])

    def test_missing_child_output_never_publishes_partial_result(self):
        root, _, script, template, _ = deployment.verify(self.profile)
        outputs = {"{report}": self.directory / "report.json", "{masks}": self.directory / "masks.npz"}
        with self.assertRaisesRegex(ValueError, "benchmark did not produce.*masks"):
            deployment.run_benchmark(root, script, template, outputs)
        self.assertFalse(outputs["{report}"].exists())
        self.assertEqual(list(self.directory.glob(".es3-benchmark-*")), [])

    def test_cleanup_failure_rolls_back_published_files(self):
        report = self.directory / "report.json"
        masks = self.directory / "masks.npz"
        profile = json.loads(self.profile.read_text())
        profile["benchmark"]["argv"].extend(["--masks", "{masks}"])
        self.profile.write_text(json.dumps(profile))

        class CleanupFailure(tempfile.TemporaryDirectory):
            def cleanup(directory):
                super().cleanup()
                self.assertEqual(report.read_text(), "current artifact")
                self.assertEqual(masks.read_bytes(), b"mask fixture")
                raise OSError("injected cleanup failure")

        stderr = io.StringIO()
        with (patch.object(deployment, "TemporaryDirectory", CleanupFailure),
              contextlib.redirect_stderr(stderr)):
            self.assertEqual(deployment.main(["benchmark", str(self.profile), "--report", str(report),
                                              "--masks", str(masks)]), 1)
        self.assertIn("injected cleanup failure", stderr.getvalue())
        self.assertFalse(report.exists())
        self.assertFalse(masks.exists())
        self.assertEqual(list(self.directory.glob(".es3-benchmark-*")), [])


if __name__ == "__main__":
    unittest.main()
