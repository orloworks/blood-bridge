"""The v1 interface description is data, with no expressions or code snippets."""

import hashlib
import json
import keyword
import re

DIRECT = ("f64", "nonnegative")
RESERVED = set(
    """
self library packed prepare dispose constructor prototype then arguments eval class delete do
else export extends false finally for function if import in instanceof new
null return super switch this throw true try typeof var void while with yield
let static await enum implements interface package private protected public
break case catch const continue debugger default of
""".split()
)


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON key")
    return obj


def camel(name):
    first, *rest = name.split("_")
    return first + "".join(s.capitalize() for s in rest)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def identifier(name):
    require(
        isinstance(name, str)
        and re.fullmatch("[a-z][a-z0-9]*(_[a-z0-9]+)*", name)
        and not keyword.iskeyword(name)
        and name not in RESERVED,
        f"Invalid name {name!r}",
    )


def validate(spec):
    require(
        isinstance(spec, dict)
        and set(spec) <= {"version", "name", "abi", "methods"}
        and type(spec.get("version")) is int
        and spec["version"] == 1,
        "Expected a v1 contract",
    )
    name = spec.get("name")
    require(
        isinstance(name, str)
        and re.fullmatch("[A-Z][A-Za-z0-9]*", name)
        and name
        not in {
            "NativeBridge",
            "WasmBridge",
            "Options",
            "Vector",
            "Prepared",
            "Reference",
            "Array",
            "Object",
            "Float64Array",
            "Uint8Array",
            "WebAssembly",
        },
        "Expected a distinct PascalCase class name",
    )
    symbols = set()
    if "abi" in spec:
        abi = spec["abi"]
        require(
            isinstance(abi, list)
            and len(abi) == 2
            and type(abi[1]) is int
            and 0 <= abi[1] < 2**31,
            "Invalid ABI probe",
        )
        identifier(abi[0])
        symbols.add(abi[0])
    methods = spec.get("methods")
    require(isinstance(methods, dict) and methods, "No methods")
    names = set()
    for method, op in methods.items():
        identifier(method)
        require(camel(method) not in names, "Duplicate JS name")
        names.add(camel(method))
        require(
            isinstance(op, dict)
            and {"symbol", "args", "result"}
            <= set(op)
            <= {"symbol", "args", "result", "scratch", "declines"},
            f"Invalid operation {method}",
        )
        symbol = op["symbol"]
        identifier(symbol)
        require(
            symbol not in symbols
            and not symbol.startswith("blood_")
            and symbol != "memory",
            f"Invalid or repeated symbol {symbol}",
        )
        symbols.add(symbol)
        args = op["args"]
        require(isinstance(args, list) and args, "Expected an argument list")
        seen = set()
        kinds = []
        for arg in args:
            require(isinstance(arg, list) and len(arg) == 2, "Expected [name, type]")
            key, kind = arg
            identifier(key)
            require(
                key not in seen and kind in ("vector", "u32", "u64", "f64"),
                f"Invalid parameter {arg}",
            )
            seen.add(key)
            kinds.append(kind)
        result = op["result"]
        if isinstance(result, list):
            require(result, "Empty record")
            for field in result:
                require(
                    isinstance(field, str) and re.fullmatch("[a-z][a-z0-9_]*", field),
                    "Invalid field name",
                )
            require(len(set(result)) == len(result), "Duplicate field")
        else:
            require(
                (type(result) is int and 1 <= result < 2**28)
                or result
                in (
                    *DIRECT,
                    "scalar",
                    "length",
                    "mask",
                    "windows",
                    "buffer",
                    "rows",
                    "matmul",
                ),
                "Invalid result",
            )
        for flag in ("scratch", "declines"):
            require(type(op.get(flag, False)) is bool, f"Invalid flag {flag}")
        if result == "buffer":
            require(
                "layout" not in seen
                and not op.get("scratch")
                and not op.get("declines"),
                "Buffered calls reserve layout and supply their own status and capacity",
            )
        if result in DIRECT:
            require(
                not op.get("scratch") and not op.get("declines"),
                "Direct results cannot use status flags",
            )
        if result == "mask":
            require(not op.get("scratch"), "Masks cannot use double scratch storage")
        if op.get("scratch") or result in ("length", "mask"):
            require(
                kinds[0] == "vector", "Input-sized storage requires a leading vector"
            )
        if result == "rows":
            require(
                kinds[:2] == ["vector", "u32"] and not op.get("scratch"),
                "Expected a leading matrix and column count",
            )
        if result == "matmul":
            require(
                kinds == ["vector", "vector", "u32"] and not op.get("scratch"),
                "Expected two matrices and an inner dimension",
            )
        if result == "windows":
            require(
                kinds == ["vector", "u32"] and not op.get("scratch"),
                "Expected a vector and window width",
            )
    return spec


def fingerprint(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
