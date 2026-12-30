"""Measure the native call boundary on the same finite vector as the Wasm run."""

import ctypes as ct
import json
import platform
import statistics
import sys
import time
from pathlib import Path
import numpy as np
from blood_bridge import dispatch
from blood_bridge.adapters.stats import Stats

build = Path("build")
lib = build / ("stats.dylib" if sys.platform == "darwin" else "stats.so")
bridge = Stats(lib)
raw = ct.CDLL(str(lib.resolve()))
raw.variance_fast.argtypes = [ct.c_void_p, ct.c_size_t]
raw.variance_fast.restype = ct.c_double
raw.blood_last_trap_code.argtypes = []


def direct(ptr, n):
    value = raw.variance_fast(ptr, n)
    if raw.blood_last_trap_code():
        raise RuntimeError("Blood trap")
    return value


def measure(n):
    x = np.arange(n, dtype=np.float64)
    source = x.tolist()
    prepared = bridge.prepare(x)
    target = np.empty_like(x)
    ptr = prepared.ctypes.data
    expected = n * (n + 1) / 12

    def transfer():
        np.copyto(target, x)
        return target[-1]

    def constant():
        return 1

    variants = [
        ("dispatch", lambda: dispatch(constant), 1),
        ("allocate", lambda: np.empty(n).size, n),
        ("copy", transfer, n - 1),
        ("convert", lambda: np.asarray(source, dtype=np.float64)[-1], n - 1),
        ("raw", lambda: direct(ptr, n), expected),
        ("prepared", lambda: bridge.variance(prepared), expected),
        ("array", lambda: bridge.variance(x), expected),
        ("list", lambda: bridge.variance(source), expected),
    ]
    samples = {k: [] for k, _, _ in variants}
    reps = max(3, 100000 // n)
    for r in range(13):
        start = r % len(variants)
        for key, fn, want in variants[start:] + variants[:start]:
            t = time.perf_counter_ns()
            for _ in range(reps):
                value = fn()
            ns = (time.perf_counter_ns() - t) / reps
            if abs(value - want) > 1e-10 * abs(want) or not np.isfinite(value):
                raise ValueError((key, value, want))
            if r >= 2:
                samples[key].append(ns)
    return dict(
        n=n,
        repetitions=reps,
        samples_ns=samples,
        median_ns={k: statistics.median(v) for k, v in samples.items()},
    )


data = dict(
    runtime=sys.version,
    platform=platform.platform(),
    numpy=np.__version__,
    compiler=(build / "compiler.txt").read_text().strip(),
    rows=[measure(n) for n in (252, 2520, 100000)],
)
(build / "native-timings.json").write_text(
    json.dumps(data, indent=2, allow_nan=False) + "\n"
)
