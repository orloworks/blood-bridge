"""Audit the same BML calls in native Python and Node against installed oracles."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge

from blood_bridge.adapters.bml import BML
from blood_bridge.contract import camel


def describe(x, ddof):
    return dict(
        count=x.size,
        mean=x.mean(),
        variance=x.var(ddof=ddof),
        std=x.std(ddof=ddof),
        min=x.min(),
        q1=np.quantile(x, 0.25),
        median=np.median(x),
        q3=np.quantile(x, 0.75),
        max=x.max(),
    )


def cases():
    rng = np.random.default_rng(1703)
    for n in (0, 1, 3, 4, 7, 8, 17, 127, 1024, 4097, 65536):
        x, y = rng.uniform(-1, 1, (2, n))
        yield "dot", (x, y), x @ y
        yield "norm", (x,), np.linalg.norm(x)
        yield "sum", (x,), x.sum()
        yield "exp", (x,), np.exp(x)
        if n:
            for q in (0.0, 0.25, 0.51, 1.0):
                yield "quantile", (x, q), np.quantile(x, q)
            for ddof in range(min(2, n)):
                yield "describe", (x, ddof), describe(x, ddof)
    for m, k, n in (
        (1, 1, 1),
        (1, 5, 3),
        (3, 1, 4),
        (5, 7, 1),
        (6, 8, 9),
        (17, 31, 12),
        (129, 257, 67),
    ):
        a = rng.integers(-64, 65, (m, k)) / 64
        b = rng.integers(-64, 65, (k, n)) / 64
        v = b[:, 0].copy()
        yield "matmul", (a.ravel(), b.ravel(), k), (a @ b).ravel()
        yield "matvec", (a.ravel(), k, v), a @ v
        yield "transpose", (a.ravel(), k), a.T.ravel()
    for rows, cols, alpha in (
        (20, 1, 0.0),
        (32, 5, 0.25),
        (8, 13, 2.0),
        (200, 17, 1.0),
    ):
        train = rng.normal(size=(rows, cols))
        target = train @ rng.normal(size=cols) + 7.5
        query = rng.normal(size=(11, cols))
        ref = Ridge(alpha=alpha, solver="svd").fit(train, target).predict(query)
        yield "ridge_predict", (query.ravel(), cols, train.ravel(), target, alpha), ref

    # Fixed split of scikit-learn's bundled data. No network or external weights.
    x, y = load_diabetes(return_X_y=True)
    train, query = np.ascontiguousarray(x[:360]), np.ascontiguousarray(x[360:])
    target = np.ascontiguousarray(y[:360])
    ref = Ridge(alpha=1.0, solver="svd").fit(train, target).predict(query)
    yield "ridge_predict", (query.ravel(), x.shape[1], train.ravel(), target, 1.0), ref


def values(result):
    if isinstance(result, dict):
        result = list(result.values())
    return np.asarray(result, dtype=np.float64)


def invalid(b):
    big = np.zeros(16384)
    x = np.ones(3)
    for fn, args in (
        (b.matmul, (big, big, 1)),
        (b.matmul, (x, x, 0)),
        (b.matmul, (x, x[:2], 3)),
        (b.matmul, (x, x, 2)),
        (b.matvec, (x, 2, x)),
        (b.matvec, (x, 3, x[:2])),
        (b.dot, (x, x[:2])),
        (b.transpose, (x, 0)),
        (b.dot, (x, x * np.nan)),
        (b.exp, (np.array([1000.0]),)),
        (b.describe, (x, 3)),
        (b.quantile, (x, 1.2)),
        (b.ridge_predict, (x, 1, x, x[:2], 1.0)),
        (b.ridge_predict, (x, 1, x, x, -1.0)),
        (b.ridge_predict, (x, 1, x, x, float("nan"))),
    ):
        with np.testing.assert_raises(ValueError):
            fn(*args)
    assert b.dot(x, x) == 3


def main():
    lib = Path("build/bml.dylib" if sys.platform == "darwin" else "build/bml.so")
    methods = BML._contract["methods"]
    refs = dict.fromkeys(methods, lambda *args: expected)
    fast, portable = [
        BML(lib, accelerated=f, mode="audit", references=refs, atol=1e-10, rtol=1e-10)
        for f in (True, False)
    ]
    assert set(fast._fast) == set(methods) and not portable._fast

    def unexpected_fallback(name, _):
        raise AssertionError(f"Expected the compiled adapter for {name}")

    fast._portable = unexpected_fallback
    wasm = []
    exact = 0
    errors = {}
    for name, args, expected in cases():
        a = getattr(fast, name)(*args)
        b = getattr(portable, name)(*args)
        assert values(a).tobytes() == values(b).tobytes(), name
        equal = values(a).tobytes() == values(expected).tobytes()
        error = float(np.max(np.abs(values(a) - values(expected)), initial=0))
        errors[name] = max(errors.get(name, 0), error)
        exact += equal
        if name in ("matmul", "matvec", "transpose"):
            assert equal
        wasm.append(dict(name=camel(name), args=args, expected=expected))
    assert {row["name"] for row in wasm} == {camel(k) for k in methods}
    fast.dispose()
    portable.dispose()
    for accelerated in (True, False):
        bridge = BML(lib, accelerated=accelerated)
        invalid(bridge)
        saved = bridge.matmul([1, 2, 3, 4], bridge.prepare([1.0, -1.0]), 2)
        bridge.exp(np.arange(20.0))
        np.testing.assert_array_equal(saved, [-1.0, -1.0])
        bridge.dispose()
    result = subprocess.run(
        ["node", "tests/bml.mjs"],
        input=json.dumps(wasm, default=lambda x: x.tolist(), allow_nan=False),
        capture_output=True,
        text=True,
    )
    if result.returncode:
        sys.exit(result.stderr)
    report = dict(
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        methods=len(methods),
        native_cases=len(wasm),
        native_exact=exact,
        native_max_abs=errors,
        **json.loads(result.stdout),
    )
    assert report["wasm_cases"] == len(wasm)
    print(report)
    Path("build/bml-results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
