"""Check the compiled adapter against the original ctypes implementation."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from blood_bridge import AbiError, Mismatch, Unsupported
from blood_bridge.accelerate import generate
from blood_bridge.adapters.dot import Dot
from blood_bridge.adapters.stats import Stats
from blood_bridge.adapters.nanuquant import NanuQuant

EXT = ".dylib" if sys.platform == "darwin" else ".so"


def bits(value):
    if isinstance(value, dict):
        return [(k, bits(v)) for k, v in value.items()]
    x = np.asarray(value)
    return type(value), x.dtype, x.shape, x.tobytes()


class Accelerated(unittest.TestCase):
    def test_all_result_layouts(self):
        rng = np.random.default_rng(37)
        x = rng.uniform(-0.03, 0.03, size=128)
        y = x[::-1].copy()
        x.flags.writeable = False
        empty = np.empty(0)
        for cls, library, cases in (
            (Dot, "dot", {"product": (x, y)}),
            (
                Stats,
                "stats",
                {
                    "variance": (x,),
                    "variance_two_pass": (x,),
                    "tails": (x,),
                    "tails_sort": (x,),
                    "quantile": (x, 0.37),
                    "normal_cdf": (-1.0,),
                    "normal_ppf": (x + 0.5,),
                    "rolling": (x, 11),
                    "pair": (x, y),
                    "describe": (x,),
                },
            ),
            (
                NanuQuant,
                "nanuquant",
                {
                    "metrics": (x, 64, 0, dict(length=10, capacity=10)),
                    "compute": (x, empty, 6, 252, 0.0, 0, dict(length=1, capacity=11)),
                    "report24": (x,),
                },
            ),
        ):
            path = Path("build") / (library + EXT)
            fast = cls(path, accelerated=True)
            slow = cls(path, accelerated=False)
            self.assertEqual(set(fast._fast), set(cases))
            self.assertFalse(slow._fast)
            with patch.object(
                fast, "_portable", side_effect=AssertionError("Missed native path")
            ):
                for name, args in cases.items():
                    with self.subTest(name=name):
                        expected = getattr(slow, name)(*args)
                        got = getattr(fast, name)(*args)
                        fast.dispose()
                        self.assertEqual(bits(got), bits(expected))
                if cls is NanuQuant:
                    args = (
                        np.array([0.0, 1.0, 3.0, 100.0]),
                        empty,
                        135,
                        252,
                        0,
                        0,
                        dict(row_width=1, capacity=11),
                    )
                    self.assertEqual(
                        bits(fast.compute(*args)), bits(slow.compute(*args))
                    )
                    with self.assertRaises(Unsupported):
                        fast.report24(np.zeros(30))
                    with self.assertRaises(ValueError):
                        slow.metrics(x, True, 0, dict(capacity=10, length=10))

    def test_conversion_policy_and_concurrency(self):
        path = Path("build") / ("stats" + EXT)
        fast, slow = Stats(path), Stats(path, accelerated=False)
        x = np.arange(5000.0)
        for a in (x[::2], x.astype(">f8"), x.astype(int), x.tolist()):
            self.assertEqual(bits(fast.variance(a)), bits(slow.variance(a)))
        for invalid in (False, -1, 2**32):
            with self.assertRaises(ValueError):
                fast.rolling(x, invalid)
        self.assertIs(fast._fast["rolling"](x, np.uint32(3)), NotImplemented)
        with patch.dict("os.environ", BLOOD_BRIDGE_DISABLE_FAST="1"):
            self.assertFalse(Stats(path)._fast)
        with self.assertRaises(Mismatch):
            Stats(path, mode="audit", references={"variance": lambda a: -1}).variance(x)
        hybrid = Dot(
            Path("build") / ("dot" + EXT),
            mode="hybrid",
            references={"product": lambda x, y: 17},
        )
        self.assertEqual(hybrid.product(x[:0], x[:0]), 17)
        with ThreadPoolExecutor(4) as pool:
            outputs = list(pool.map(lambda _: fast.rolling(x, 20), range(16)))
        expected = bits(slow.rolling(x, 20))
        self.assertTrue(all(bits(v) == expected and v.flags.owndata for v in outputs))
        outputs[0].fill(1)
        self.assertEqual(bits(outputs[1]), expected)

    def test_traps_and_bad_buffer_status(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / ("fixture" + EXT)
            src = Path(d) / "fixture.c"
            src.write_text("""
#include <stdint.h>
#include <stddef.h>
static int trap;
int32_t blood_last_trap_code(void) { return trap; }
int32_t metrics(const double *a, size_t n, uint64_t width, uint32_t mode, double *out, size_t capacity) {
    trap = mode == 3 ? 9 : 0;
    if (capacity) out[0] = 2;
    return mode;
}
int32_t nq(const double *a, size_t n, const double *b, size_t m, uint32_t op, double p, double q, double r, double *out, size_t size) { return 0; }
int32_t nq_report24(const double *a, size_t n, double *out, size_t size) { return 0; }
""")
            subprocess.run(
                ["cc", "-shared", "-fPIC", str(src), "-o", str(path)], check=True
            )
            bridge = NanuQuant(path, header=Path("build/nanuquant.h"))
            x = np.arange(8.0)
            layout = dict(length=3, capacity=3)
            with self.assertRaisesRegex(RuntimeError, "Blood trap 9"):
                bridge.metrics(x, 8, 3, layout)
            with self.assertRaises(AbiError):
                bridge.metrics(x, 8, 2, layout)
            with self.assertRaises(AbiError):
                bridge.metrics(x, 8, 5, dict(row_width=2, capacity=3))
            self.assertEqual(
                bridge.metrics(x, 8, 1, layout)["values"].tolist(), [2, 0, 0]
            )

    def test_array_dispatch(self):
        bridge = Dot(Path("build") / ("dot" + EXT))
        dispatch = bridge._extension.dispatch_array

        def declined(*args):
            return NotImplemented

        x = np.arange(4.0)
        self.assertEqual(dispatch(bridge._fast["product"], self.fail, x, x), 14)
        self.assertEqual(dispatch(declined, pow, 3, 2), 9)
        self.assertEqual(dispatch(self.fail, pow, 3, exp=2), 9)
        with self.assertRaises(TypeError):
            dispatch(declined)
        with self.assertRaises(ZeroDivisionError):
            dispatch(lambda: 1 / 0, self.fail)

    def test_library_guard(self):
        bridge = Dot(Path("build") / ("dot" + EXT))
        x = np.arange(4.0)
        key = "BLOOD_BRIDGE_TEST_OVERRIDE"

        def bind(*guard):
            return bridge._extension.bind(
                os.fsencode(bridge.library._name),
                bridge._token,
                False,
                self.fail,
                key,
                *guard,
            )["product"]

        with patch.dict(os.environ):
            os.environ.pop(key, None)
            for guard in ((), (os.environb._data,)):
                first = bind(*guard)
                self.assertEqual(first(x, x), 14)
                os.environ[key] = "first"
                second = bind(*guard)
                self.assertIs(first(x, x), NotImplemented)
                os.environb[os.fsencode(key)] = b"second"
                self.assertIs(second(x, x), NotImplemented)
                os.environ[key] = "first"
                self.assertEqual(second(x, x), 14)
                del os.environ[key]
                self.assertIs(second(x, x), NotImplemented)
                self.assertEqual(first(x, x), 14)

    def test_invalid_output_declarations(self):
        view = {"method": "metrics", "output": "scalar.x", "out": True}
        for layout, reuse in (("scalar.x", True), ("like.x", "yes")):
            with self.assertRaises(ValueError):
                generate(
                    [NanuQuant._contract],
                    {"NanuQuant": {"batch": dict(view, output=layout, out=reuse)}},
                )

    def test_unrecognized_contract_remains_portable(self):
        class Renamed(Dot):
            _contract = {**Dot._contract, "name": "Different"}

        renamed = Renamed(Path("build") / ("dot" + EXT))
        self.assertFalse(renamed._fast)
        self.assertEqual(renamed.product(np.ones(2), np.ones(2)), 2)
        with self.assertRaises(ValueError):
            generate(
                [Dot._contract],
                {"Dot": {"dot": {"method": "product", "output": "like.x"}}},
            )
        with self.assertRaises(ValueError):
            generate(
                [NanuQuant._contract],
                {
                    "NanuQuant": {
                        "batch": {
                            "method": "metrics",
                            "derive": {"mode": "x.foo()"},
                            "output": "like.x",
                        }
                    }
                },
            )
