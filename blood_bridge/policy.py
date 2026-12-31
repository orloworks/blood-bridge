"""Selection and numerical parity, independent of the native loader."""

from collections.abc import Mapping
import math
import numpy as np


class Unsupported(RuntimeError):
    """The adapter explicitly declined this particular call."""


class Mismatch(AssertionError):
    """An audit did not reproduce the reference output."""


def settings(mode, rtol, atol):
    if mode not in ("strict", "hybrid", "audit"):
        raise ValueError(f"Unknown execution mode {mode!r}")
    if not all(
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
        and v >= 0
        for v in (rtol, atol)
    ):
        raise ValueError("Expected finite, nonnegative tolerances")


def compare(actual, expected, rtol, atol, path):
    if isinstance(actual, Mapping) or isinstance(expected, Mapping):
        if not (
            isinstance(actual, Mapping)
            and isinstance(expected, Mapping)
            and actual.keys() == expected.keys()
        ):
            raise Mismatch(f"{path}: different record fields")
        for key in actual:
            compare(actual[key], expected[key], rtol, atol, f"{path}.{key}")
        return
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or a.dtype.kind not in "fiub" or b.dtype.kind not in "fiub":
        raise Mismatch(f"{path}: expected equally shaped numeric results")
    if a.dtype.kind == "b" or b.dtype.kind == "b":
        if not np.array_equal(a, b):
            raise Mismatch(f"{path}: different mask values")
        return
    # Restrict audits to finite outputs. An infinity or NaN can hide overflow.
    with np.errstate(over="ignore", invalid="ignore"):
        a = a.astype(np.float64, copy=False)
        b = b.astype(np.float64, copy=False)
        limit = atol + rtol * np.abs(b)
        good = (
            np.isfinite(a)
            & np.isfinite(b)
            & np.isfinite(limit)
            & (np.abs(a - b) <= limit)
        )
    if not np.all(good):
        index = int(np.argmin(good))
        raise Mismatch(
            f"{path}[{index}]: got {a.flat[index]!r}, expected {b.flat[index]!r}"
        )


def dispatch(
    kernel, reference=None, *, mode="strict", rtol=1e-9, atol=1e-12, name="result"
):
    """Call synchronous zero-argument providers. Only Unsupported enables fallback."""
    settings(mode, rtol, atol)
    if mode == "audit" and not callable(reference):
        raise Unsupported(f"{name}: audit requires a reference")
    try:
        value = kernel()
    except Unsupported:
        if mode != "hybrid" or not callable(reference):
            raise
        return reference()
    if mode == "audit":
        compare(value, reference(), rtol, atol, name)
    return value
