import ctypes as ct
import signal
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hybrid_bridge_adapter import HybridBackend, NativeBackend, arguments, defer_benchmark_sigint


class HeadTests(unittest.TestCase):
    def backend(self, overlap):
        backend = HybridBackend.__new__(HybridBackend)
        backend._owner = threading.get_ident()
        backend._handle = ct.c_void_p(1)
        backend._a = None
        backend._features = (1, object())
        backend._fpn1 = object()
        backend._arrays = (*range(4), np.empty(1, np.float32))
        backend._lib = SimpleNamespace(es3_run_native_suffix=object())
        backend._infer = lambda *_: tuple(np.empty(shape, np.float32) for shape in (
            (1296, 1, 256), (1296, 1, 256), (5, 1, 256)))
        backend.timings = {}
        backend._b_worker = ThreadPoolExecutor(max_workers=1) if overlap else None
        if backend._b_worker is not None:
            self.addCleanup(backend._b_worker.shutdown)
        return backend

    def wire(self, backend, b, c):
        backend._b = SimpleNamespace(run=b)
        backend._c_prefix = SimpleNamespace(run=c)
        backend._call = lambda *_: self.assertEqual(threading.get_ident(), backend._owner)

    def select(self, backend):
        return backend.select_raw(1, None, None, None)

    def test_serial_order_and_output(self):
        backend = self.backend(False)
        events = []

        def b(*_):
            self.assertEqual(threading.get_ident(), backend._owner)
            events.append("b")
            return (1, 2, 3, 4)

        def c(*_):
            events.append("c")
            return (np.empty((1, 256, 144, 144), np.float32),)

        self.wire(backend, b, c)
        result = self.select(backend)
        self.assertEqual(events, ["b", "c"])
        self.assertEqual(result[:4], (1, 2, 3, 4))
        self.assertIs(result[4], backend._arrays[4])
        self.assertNotIn("head_b_join_wait_ms", backend.timings)

    def test_worker_overlaps_native_suffix_and_is_reused(self):
        backend = self.backend(True)
        b_start, suffix_done = threading.Event(), threading.Event()
        worker_threads = []

        def b(*_):
            worker_threads.append(threading.get_ident())
            b_start.set()
            self.assertTrue(suffix_done.wait(2))
            return (1, 2, 3, 4)

        def c(*_):
            self.assertEqual(threading.get_ident(), backend._owner)
            self.assertTrue(b_start.wait(2))
            return (np.empty((1, 256, 144, 144), np.float32),)

        def suffix(*_):
            self.assertEqual(threading.get_ident(), backend._owner)
            self.assertFalse(suffix_done.is_set())
            suffix_done.set()

        self.wire(backend, b, c)
        backend._call = suffix
        for _ in range(2):
            b_start.clear()
            suffix_done.clear()
            self.assertEqual(self.select(backend)[:4], (1, 2, 3, 4))
        self.assertEqual(worker_threads[0], worker_threads[1])
        self.assertNotEqual(worker_threads[0], backend._owner)
        self.assertGreaterEqual(backend.timings["head_b_join_wait_ms"], 0)
        self.assertGreaterEqual(backend.timings["head_bc_wall_ms"], backend.timings["head_b_cpu_ms"])

    def test_c_base_exception_wins_after_joining_failed_b(self):
        backend = self.backend(True)
        c_failed, b_finished = threading.Event(), threading.Event()
        c_error = KeyboardInterrupt("C")

        def b(*_):
            self.assertTrue(c_failed.wait(2))
            b_finished.set()
            raise SystemExit("B")

        def c(*_):
            c_failed.set()
            raise c_error

        self.wire(backend, b, c)
        with self.assertRaises(KeyboardInterrupt) as failure:
            self.select(backend)
        self.assertIs(failure.exception, c_error)
        self.assertTrue(b_finished.is_set())
        self.assertIn("SystemExit('B')", failure.exception.__notes__[0])

    def test_b_failure_is_propagated_after_c_suffix(self):
        backend = self.backend(True)

        def b(*_):
            raise ValueError("B failed")

        self.wire(backend, b, lambda *_: (np.empty((1, 256, 144, 144), np.float32),))
        with self.assertRaisesRegex(ValueError, "B failed"):
            self.select(backend)
        self.assertIn("head_c_npu_suffix_ms", backend.timings)

    def test_interrupted_join_waits_for_worker_then_raises(self):
        release, finished = threading.Event(), threading.Event()
        interrupted = KeyboardInterrupt("join interrupted")

        def run_b():
            self.assertTrue(release.wait(2))
            finished.set()

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(run_b)
            original_exception = future.exception

            def interrupt_then_wait():
                if not release.is_set():
                    release.set()
                    raise interrupted
                return original_exception()

            with patch.object(future, "exception", interrupt_then_wait):
                with self.assertRaises(KeyboardInterrupt) as failure:
                    HybridBackend._join_b(future)
            self.assertIs(failure.exception, interrupted)
            self.assertTrue(finished.is_set())

    def test_cli_sigint_waits_for_b_and_restores_handler(self):
        backend = self.backend(True)
        suffix_done, b_finished = threading.Event(), threading.Event()
        sigint_handler = signal.getsignal(signal.SIGINT)

        def b(*_):
            self.assertTrue(suffix_done.wait(2))
            b_finished.set()
            return (1, 2, 3, 4)

        def c(*_):
            signal.raise_signal(signal.SIGINT)
            return (np.empty((1, 256, 144, 144), np.float32),)

        self.wire(backend, b, c)
        backend._call = lambda *_: suffix_done.set()
        with self.assertRaises(KeyboardInterrupt):
            with defer_benchmark_sigint(True):
                self.select(backend)
        self.assertTrue(b_finished.is_set())
        self.assertIs(signal.getsignal(signal.SIGINT), sigint_handler)

    def test_worker_init_failure_releases_a_and_destroys_handle(self):
        events = []
        startup_failure = RuntimeError("worker init")

        def native_init(backend, _):
            backend._owner = threading.get_ident()
            backend._handle = ct.c_void_p(1)
            backend._lib = SimpleNamespace(es3_enable_native_suffix=lambda: None,
                                           es3_read_fpn1=lambda: None,
                                           es3_run_native_suffix=lambda: None)

        def native_close(backend):
            events.append("destroy")
            backend._handle.value = None

        a = SimpleNamespace(release=lambda: events.append("release"))
        modules = {
            "onnxruntime": SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=lambda *_a, **_k: object()),
            "es3_exemplar": SimpleNamespace(ExemplarSegmenter=SimpleNamespace(_load=lambda *_: a)),
            "es3_rknn": SimpleNamespace(rknn_run=lambda: None),
        }
        args = SimpleNamespace(hybrid_dir=Path("."), core=1, ort_threads=1, overlap_b_c=True)
        with (patch.dict("sys.modules", modules), patch.object(NativeBackend, "__init__", native_init),
              patch.object(NativeBackend, "close", native_close),
              patch.object(HybridBackend, "_contract"), patch.object(HybridBackend, "_call"),
              patch("hybrid_bridge_adapter.ThreadPoolExecutor", side_effect=startup_failure)):
            with self.assertRaises(RuntimeError) as failure:
                HybridBackend(args)
        self.assertIs(failure.exception, startup_failure)
        self.assertEqual(events, ["release", "destroy"])

    def test_wrong_thread_close_leaves_resources_owned(self):
        backend = self.backend(True)
        runtime_events = []
        backend._a = SimpleNamespace(release=lambda: runtime_events.append("release"))
        worker = backend._b_worker
        with ThreadPoolExecutor(max_workers=1) as caller:
            with self.assertRaisesRegex(RuntimeError, "creating thread"):
                caller.submit(backend.close).result()
        self.assertEqual(runtime_events, [])
        self.assertIs(backend._b_worker, worker)
        self.assertIsNotNone(backend._features)
        with patch.object(NativeBackend, "close", lambda _: runtime_events.append("destroy")):
            backend.close()
        self.assertEqual(runtime_events, ["release", "destroy"])
        self.assertIsNone(backend._b_worker)
        with self.assertRaisesRegex(RuntimeError, "shutdown"):
            worker.submit(lambda: None)

    def test_cli_default_and_hybrid_requirement(self):
        cli = ["tool", "models", "images", "manifest", "report", "--bridge-lib", "bridge.so",
               "--head", "head", "--encoder", "encoder", "--neck", "neck"]
        with patch("sys.argv", cli):
            self.assertFalse(arguments().overlap_b_c)
        with patch("sys.argv", cli + ["--overlap-b-c"]), self.assertRaises(SystemExit):
            arguments()
        with patch("sys.argv", cli + ["--overlap-b-c", "--hybrid-dir", "hybrid"]):
            self.assertTrue(arguments().overlap_b_c)


if __name__ == "__main__":
    unittest.main()
