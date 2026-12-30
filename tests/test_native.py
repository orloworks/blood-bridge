from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np
from blood_bridge import AbiError, Mismatch, Unsupported, dispatch
from blood_bridge.adapters.dot import Dot
from blood_bridge.adapters.stats import Stats
from blood_bridge.adapters.nanuquant import NanuQuant


def library(name):
    return Path("build") / (name + (".dylib" if sys.platform == "darwin" else ".so"))


class Native(unittest.TestCase):
    def test_contract_mismatch(self):
        with self.assertRaises(AbiError):
            Dot(library("stats"))

        class Wrong(Dot):
            _contract = {**Dot._contract, "abi": ["dot_abi", 2]}

        with self.assertRaises(AbiError):
            Wrong(library("dot"))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "wrong.h"
            f.write_text(
                Path("build/stats.h")
                .read_text()
                .replace("uint32_t width", "double width")
            )
            with self.assertRaisesRegex(AbiError, "bs_rolling"):
                Stats(library("stats"), header=f)

    def test_borrow_snapshot_scratch_and_lifetime(self):
        s = Stats(library("stats"))
        a = np.arange(10, dtype=np.float64)
        snapshot = s.prepare(a[::-2])
        self.assertFalse(snapshot.flags.writeable)
        a.fill(0)
        old = s.rolling(snapshot, np.uint64(3))
        s.rolling(np.arange(100000.0), 2)
        s.dispose()
        np.testing.assert_equal(old, [[7, 4], [5, 4], [3, 4]])
        self.assertEqual(s.variance(snapshot), 10)
        self.assertEqual(s.variance(a), 0)
        self.assertEqual(s.quantile([4], 0.5), 4)
        self.assertEqual(s.normal_ppf([]).size, 0)
        # Deliberately unaligned input.
        buf = np.ndarray((4,), dtype=np.float64, buffer=bytearray(33), offset=1)
        buf[:] = [0, 1, 2, 3]
        self.assertEqual(s.quantile(buf, 0.5), 1.5)

    def test_signed_values_and_fallback(self):
        d = Dot(library("dot"))
        self.assertEqual(d.product([1, 1], [0, -2]), -2)
        with self.assertRaises(Unsupported):
            d.product([], [])
        ref = Mock(return_value=0)
        d = Dot(library("dot"), mode="hybrid", references={"product": ref})
        self.assertEqual(d.product([1], [3]), 3)
        with self.assertRaises(ValueError):
            d.product([1, 2], [3])
        ref.assert_not_called()
        self.assertEqual(d.product([], []), 0)
        ref.assert_called_once_with([], [])
        with self.assertRaises(Unsupported):
            Dot(library("dot"), mode="hybrid").product([], [])

    def test_reference_boundaries(self):
        s = Stats(
            library("stats"),
            mode="audit",
            references={"variance": lambda x: np.var(x, ddof=1)},
        )
        self.assertEqual(s.variance([1, 2, 3]), 1)
        with self.assertRaises(Unsupported):
            s.describe([1, 2, 3])
        with self.assertRaises(ValueError):
            s.variance([np.inf, 0])
        with self.assertRaises(ValueError):
            s.variance([1 + 1j, 3])
        with self.assertRaises(ValueError):
            Stats(library("stats"), references={"var": np.var})
        with self.assertRaises(ValueError):
            Stats(library("stats"), mode="other")
        with self.assertRaises(ValueError):
            Stats(library("stats"), rtol=float("inf"))

    def test_audit_catches_drift(self):
        s = Stats(library("stats"), mode="audit", references={"variance": np.var})
        with self.assertRaisesRegex(Mismatch, "variance"):
            s.variance([1, 2, 3])
        for actual, ref in [
            ([1], [1, 2]),
            ([1], 1),
            ({"x": 1}, {"y": 1}),
            (np.nan, np.nan),
            (np.inf, np.inf),
            ({"x": [[1]]}, {"x": [1]}),
        ]:
            with self.assertRaises(Mismatch):
                dispatch(lambda: actual, lambda: ref, mode="audit")
        self.assertEqual(
            dispatch(lambda: 1.0, lambda: 1.01, mode="audit", atol=0.05), 1.0
        )
        with self.assertRaises(ZeroDivisionError):
            dispatch(lambda: 1 / 0, lambda: 0, mode="hybrid")

    def test_nanuquant_declines(self):
        nq = NanuQuant(library("nanuquant"))
        for data in ([], [0] * 30, [1, -1, 2, 3], [1, np.nan, -0.1, 1]):
            with self.assertRaises(Unsupported):
                nq.report24(data)
        ref = Mock(return_value={"fallback": True})
        nq = NanuQuant(
            library("nanuquant"), mode="hybrid", references={"report24": ref}
        )
        self.assertEqual(nq.report24([0] * 10), {"fallback": True})
        ref.assert_called_once()

    def test_shared_instance_across_threads(self):
        s = Stats(library("stats"))

        def check(i):
            vals = np.linspace(i, 2 * i, 2000 + i)
            for _ in range(10):
                self.assertEqual(s.quantile(vals, 0.5), i * 1.5)
            s.dispose()

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check, range(1, 25)))


class NumpyExample(unittest.TestCase):
    def test_native_only_for_sample_variance(self):
        from examples.numpy_variance import var

        s = Stats(library("stats"))
        x = np.array([1.0, 2.0, 3.0])
        self.assertEqual(var(s, x, ddof=1, mode="audit"), 1)
        self.assertEqual(var(s, x), np.var(x))
        self.assertEqual(var(s, x, ddof=0), np.var(x))
        self.assertTrue(np.isnan(var(s, np.array([1.0, np.nan]), ddof=1)))
        with self.assertRaises(Unsupported):
            var(s, x, mode="strict")
        matrix = np.vstack([x, x])
        np.testing.assert_array_equal(var(s, matrix, axis=1), np.var(matrix, axis=1))


class BufferLayouts(unittest.TestCase):
    def test_registry_and_batch(self):
        nq = NanuQuant(library("nanuquant"))
        x = np.array([0.1, -0.2, 0.02, 0.08])
        pack = nq.metrics(x, 2, 0, dict(length=10, capacity=10))
        self.assertEqual(pack["status"], 1)
        self.assertEqual(pack["values"].shape, (10,))
        np.testing.assert_allclose(
            pack["values"][::5], x.reshape(2, -1).std(axis=1, ddof=1) * np.sqrt(252)
        )
        one = nq.compute(x, [], 6, 252, 0, 0, dict(length=1, capacity=11))
        self.assertAlmostEqual(one["values"][0], np.prod(1 + x) - 1)
        rows = nq.compute(
            [0.0, 1.0, 3.0, 100.0], [], 135, 252, 0, 0, dict(row_width=1, capacity=11)
        )
        self.assertGreater(rows["status"], 0)
        self.assertEqual(len(rows["values"]), rows["status"] - 1)
        for layout in [
            dict(length=3, capacity=2),
            dict(row_width=0, capacity=1),
            dict(length=1, capacity=-1),
            dict(capacity=1),
            dict(capacity=1, length=1, row_width=1),
        ]:
            with self.assertRaises(ValueError):
                nq.metrics(x, 2, 0, layout)
        with self.assertRaises(ValueError):
            nq.metrics(x, 2**53, 0, dict(length=10, capacity=10))

    def test_comparison_kernels(self):
        s = Stats(library("stats"))
        self.assertEqual(s.variance_two_pass([1, 2, 3]), 1)
        np.testing.assert_allclose(s.tails_sort([1, 2, 3]), [1.1, 2.9])
