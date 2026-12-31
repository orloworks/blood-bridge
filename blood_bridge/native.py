"""Native Blood slice calls. The header must be from the same trusted build."""

import ctypes as ct
from functools import partial, update_wrapper
from importlib import import_module
import os
from types import SimpleNamespace
from numbers import Real
from pathlib import Path
import re
from threading import local
import numpy as np

from .contract import DIRECT, fingerprint, validate
from .policy import Unsupported, dispatch, settings


class AbiError(RuntimeError):
    """An export, signature, or ABI probe does not match the contract."""


_TYPES = {
    "vector": (("const double *", ct.c_void_p), ("size_t", ct.c_size_t)),
    "f64": (("double", ct.c_double),),
    "u64": (("uint64_t", ct.c_uint64),),
    "u32": (("uint32_t", ct.c_uint32),),
    "mask": (("uint8_t *", ct.c_void_p), ("size_t", ct.c_size_t)),
    "output": (("double *", ct.c_void_p), ("size_t", ct.c_size_t)),
}


def _declaration(header, symbol, kinds, floating=False):
    args = [item for kind in kinds for item in _TYPES[kind]]
    ret = "double" if floating else "int32_t"
    params = (
        ", ".join(
            re.escape(t) + ("" if t.endswith("*") else " ") + r"\w+" for t, _ in args
        )
        or "void"
    )
    if not re.search(rf"^extern {ret} {symbol}\({params}\);$", header, re.M):
        raise AbiError(f"Missing or incompatible declaration for {symbol}")
    return args


def _signature(op):
    kinds = [kind for _, kind in op["args"]]
    direct = op["result"] in DIRECT
    if not direct:
        kinds.append("mask" if op["result"] == "mask" else "output")
    return op["symbol"], kinds, direct


def check_header(header, spec, *, native):
    """Validate the contract against Blood's declarations without loading code."""
    if native:
        _declaration(header, "blood_last_trap_code", [])
    if "abi" in spec:
        _declaration(header, spec["abi"][0], [])
    for op in spec["methods"].values():
        _declaration(header, *_signature(op))


def _bind(lib, header, symbol, kinds, floating=False):
    args = _declaration(header, symbol, kinds, floating)
    try:
        fn = getattr(lib, symbol)
    except AttributeError as exc:
        raise AbiError(f"Missing symbol {symbol}") from exc
    fn.argtypes = [t for _, t in args]
    fn.restype = ct.c_double if floating else ct.c_int32
    return fn


def _vector(x):
    a = np.asarray(x)
    if a.ndim != 1 or a.dtype.kind not in "fiu":
        raise ValueError("Expected a one-dimensional real vector")
    if a.dtype == np.float64 and a.flags.c_contiguous and a.flags.aligned:
        return a
    return np.require(a, dtype=np.float64, requirements=["C", "A"])


def _buffer(layout):
    if not isinstance(layout, dict) or set(layout) not in (
        {"capacity", "length"},
        {"capacity", "row_width"},
    ):
        raise ValueError("Expected capacity and either length or row_width")
    if any(type(i) is not int or not 0 <= i < 2**28 for i in layout.values()):
        raise ValueError("Invalid buffer dimension")
    size = layout["capacity"]
    if not size or layout.get("length", 0) > size or layout.get("row_width") == 0:
        raise ValueError("Invalid output layout")
    return layout.get("length"), size, layout.get("row_width")


def _layout(op, args):
    kind = op["result"]
    if kind in DIRECT:
        return 0, 0
    if kind == "windows":
        n, width = args[0].size, args[1]
        if not 2 <= width <= n:
            raise ValueError("Invalid window")
        count = 2 * (n - width + 1)
    elif kind in ("rows", "matmul"):
        width = args[1] if kind == "rows" else args[2]
        n = args[0].size
        if not width or not n or n % width:
            raise ValueError("Invalid matrix dimensions")
        count = n // width
        if kind == "matmul":
            if not args[1].size or args[1].size % width:
                raise ValueError("Invalid matrix dimensions")
            count *= args[1].size // width
        if count >= 2**28:
            raise ValueError("Matrix result too large")
    elif kind == "length":
        count = args[0].size
    elif kind == "scalar":
        count = 1
    elif isinstance(kind, list):
        count = len(kind)
    else:
        count = kind
    size = max(count, args[0].size) if op.get("scratch") else count
    return count, size


def _decode(kind, work, count):
    if kind == "scalar":
        return float(work[0])
    if isinstance(kind, list):
        return dict(zip(kind, work[:count].tolist()))
    result = work[:count].copy()
    return result.reshape(-1, 2) if kind == "windows" else result


def _failure(methods, name, status, reason=None):
    if reason:
        raise AbiError(f"{name}: {reason}")
    op = methods[name]
    if status == 0 and op.get("declines"):
        raise Unsupported(f"{name}: kernel declined input")
    if status in (-1, -2, -3):
        raise ValueError(f"{name}: invalid length, range or domain (status {status})")
    raise RuntimeError(f"{name}: unexpected status {status}")


def _accelerator():
    module = __package__ + "._accelerated"
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise
        return None


class _ArrayFunction(partial):
    """Pickle a public module function by name, never its native handle."""

    def __reduce__(self):
        return self.__qualname__


class _ArrayViews(SimpleNamespace):
    def _wrap(self, function):
        """Use a matching view for positional calls, preserving the Python API."""
        view = getattr(self, function.__name__)
        return update_wrapper(_ArrayFunction(self._dispatch, view, function), function)


class NativeBridge:
    """Base class for generated bindings. A work array is retained per thread."""

    def __init__(
        self,
        library,
        *,
        header=None,
        accelerated=None,
        mode="strict",
        references=None,
        rtol=1e-9,
        atol=1e-12,
    ):
        settings(mode, rtol, atol)
        spec = validate(self._contract)
        self._mode = mode
        self._refs = dict(references or {})
        if any(
            k not in spec["methods"] or not callable(fn) for k, fn in self._refs.items()
        ):
            raise ValueError("Expected references keyed by method name")
        self._rtol, self._atol = rtol, atol
        self._buffers = local()
        path = Path(library).resolve()
        source = (
            Path(header) if header is not None else path.with_suffix(".h")
        ).read_text()
        lib = self.library = ct.CDLL(str(path))
        self._trap = _bind(lib, source, "blood_last_trap_code", [])
        if "abi" in spec:
            symbol, version = spec["abi"]
            value = _bind(lib, source, symbol, [])()
            if self._trap() or value != version:
                raise AbiError(f"{symbol} returned {value}, expected {version}")
        self._ops = {}
        for key, op in spec["methods"].items():
            _bind(lib, source, *_signature(op))
            self._ops[key] = (op, [kind for _, kind in op["args"]])

        # Bind only after all symbols, signatures and the ABI probe pass.
        self._fast = {}
        if accelerated is None:
            accelerated = os.environ.get("BLOOD_BRIDGE_DISABLE_FAST") != "1"
        self._extension = _accelerator() if accelerated else None
        if self._extension:
            self._token = fingerprint(spec)
            self._fast = self._extension.bind(
                os.fsencode(path),
                self._token,
                False,
                partial(_failure, spec["methods"]),
                None,
            )

    def _array_views(self, on_error, *, environment=None):
        """Bind opt-in strict array signatures generated with this contract."""
        if not self._fast or self._mode != "strict":
            return None
        # CPython on POSIX stores os.environ and os.environb in the same
        # bytes dictionary. Avoid a linear getenv scan on every array call.
        data = getattr(os.environ, "_data", None)
        guard = ()
        if (
            environment
            and environment.isascii()
            and type(data) is dict
            and data is getattr(getattr(os, "environb", None), "_data", None)
        ):
            guard = (data,)
        methods = self._extension.bind(
            os.fsencode(self.library._name),
            self._token,
            True,
            on_error,
            environment,
            *guard,
        )
        if methods:
            return _ArrayViews(
                __file__=self._extension.__file__,
                _dispatch=self._extension.dispatch_array,
                **methods,
            )
        return None

    @staticmethod
    def prepare(values):
        """Make an independent, contiguous snapshot. Plain aligned f64 inputs are borrowed."""
        a = _vector(values).copy()
        a.flags.writeable = False
        return a

    def dispose(self):
        """Release retained scratch for the calling thread. The bridge remains usable."""
        self._buffers.work = None

    def _call(self, name, args):
        if self._mode == "strict":
            return self._invoke(name, args)
        ref = self._refs.get(name)
        return dispatch(
            lambda: self._invoke(name, args),
            (lambda: ref(*args)) if ref is not None else None,
            mode=self._mode,
            name=name,
            rtol=self._rtol,
            atol=self._atol,
        )

    def _invoke(self, name, values):
        if self._fast:
            result = self._fast[name](*values)
            if result is not NotImplemented:
                return result
        return self._portable(name, values)

    def _portable(self, name, values):
        op, kinds = self._ops[name]
        fn = getattr(self.library, op["symbol"])
        # Keep strong references to converted temporaries until the foreign call returns.
        args = list(values)
        raw = []
        for i, kind in enumerate(kinds):
            x = args[i]
            if kind == "vector":
                a = args[i] = _vector(x)
                raw.extend((a.ctypes.data, a.size))
            elif kind in ("u32", "u64"):
                if (
                    not isinstance(x, (int, np.integer))
                    or isinstance(x, bool)
                    or not 0 <= int(x) < (2**32 if kind == "u32" else 2**53)
                ):
                    raise ValueError(
                        f"Expected a nonnegative, exactly representable {kind}"
                    )
                args[i] = int(x)
                raw.append(args[i])
            else:
                if not isinstance(x, Real) or isinstance(x, bool):
                    raise TypeError("Expected a real number")
                raw.append(float(x))

        kind = op["result"]
        if kind == "mask":
            work = np.empty(args[0].size, dtype=np.bool_)
            raw.extend((work.ctypes.data, work.size))
        elif kind not in DIRECT:
            if kind == "buffer":
                count, size, stride = _buffer(args[-1])
            else:
                count, size = _layout(op, args)
            work = getattr(self._buffers, "work", None)
            if work is None or work.size < size:
                work = self._buffers.work = np.empty(max(1, size), dtype=np.float64)
            if kind == "buffer":
                work[: size if count is None else count].fill(0)
            raw.extend((work.ctypes.data, size))
        status = fn(*raw)
        trap = self._trap()
        if trap:
            raise RuntimeError(f"{name}: Blood trap {trap}")
        if kind == "buffer":
            if status <= 0:
                count = 0
            elif count is None:
                count = (status - 1) * stride
            elif status != 1:
                raise AbiError(f"{name}: expected a single fixed-length result")
            if count > size:
                raise AbiError(f"{name}: output exceeds declared capacity")
            return {"status": status, "values": work[:count].copy()}
        if kind == "f64" or (kind == "nonnegative" and status >= 0):
            return status
        if status != 1 or kind in DIRECT:
            _failure(self._contract["methods"], name, status)
        return work if kind == "mask" else _decode(kind, work, count)
