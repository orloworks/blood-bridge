"""Generate typed CPython call sites for validated contracts. No compilation on import."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig

from .contract import DIRECT, fingerprint, identifier, validate

TYPES = {
    "vector": ("const double *, size_t", "v"),
    "u32": ("uint32_t", "i"),
    "u64": ("uint64_t", "l"),
    "f64": ("double", "d"),
}


def call_site(index, op, view):
    """Resolve a restricted array layout to C arguments. No free-form expressions."""
    args = dict(op["args"])
    derive = view.get("derive", {})
    arrays = view.get("arrays", {})
    if view:
        if op["result"] not in ("buffer", "mask") or set(view) - {
            "method",
            "derive",
            "arrays",
            "output",
            "scalar_types",
            "out",
        }:
            raise ValueError("Array views require buffered methods")
        if not set(derive) <= args.keys() or not set(arrays) <= args.keys():
            raise ValueError("Unknown view argument")
        if any(args[k] != "vector" for k in arrays):
            raise ValueError("Expected vector inputs")
    positions = {k: i for i, k in enumerate(k for k in args if k not in derive)}
    if len(positions) > 32:
        raise ValueError("Compiled adapters support up to 32 inputs")
    types, params, kinds = [], [], []
    for name, kind in args.items():
        ctype, code = TYPES[kind]
        types.append(ctype)
        if name in derive:
            value = derive[name]
            if kind != "u32":
                raise ValueError("Only u32 parameters can be derived")
            if type(value) is int and 0 <= value < 2**32:
                params.append(f"{value}u")
            else:
                key, _, field = str(value).partition(".")
                if args.get(key) != "vector" or field not in ("cols", "length"):
                    raise ValueError("Expected vector.cols or vector.length")
                params.append(f"(uint32_t)a[{positions[key]}].{field}")
            continue
        var = f"a[{positions[name]}]"
        if kind == "vector":
            params.extend([f"{var}.data", f"{var}.length"])
            if view:
                code = {"array": "a", "same": "s", "vector": "v", "rows": "r"}[
                    arrays.get(name, "array")
                ]
        else:
            params.append(f"{var}.{code}")
        kinds.append(code)
    direct = op["result"] in DIRECT
    if not direct:
        types.append(
            "uint8_t *, size_t" if op["result"] == "mask" else "double *, size_t"
        )
        params.extend(["out", "capacity"])
    ret = "double" if direct else "int32_t"
    code = f"""static double call_{index}(void *fn, const Arg *a, void *out, size_t capacity) {{
    typedef {ret} (*Kernel)({", ".join(types)});
    (void)out; (void)capacity;
    return ((Kernel)fn)({", ".join(params)});
}}"""
    source = 0
    layout = op["result"]
    fields = "NULL"
    size = 0
    if view:
        output, _, key = view["output"].partition(".")
        if args.get(key) != "vector" or arrays.get(key) == "same":
            raise ValueError("Output requires a source vector")
        source = positions[key]
        result = {"like": "LIKE", "flat": "FLAT", "scalar": "REDUCE"}[output]
        if layout == "mask":
            if source != 0 or result != "LIKE":
                raise ValueError("A mask must preserve the first vector's shape")
            result = "MASK"
    elif isinstance(layout, list):
        size = len(layout)
        fields = "(const char*[]){" + ",".join(map(json.dumps, layout)) + "}"
        result = "RECORD"
    elif type(layout) is int:
        result, size = "FIXED", layout
    else:
        result = layout.upper()
    reusable = view.get("out", False)
    if type(reusable) is not bool or (
        reusable and (result != "LIKE" or op.get("scratch"))
    ):
        raise ValueError("Reusable outputs require a like-shaped, fully written result")
    dtype = "NULL"
    if "scalar_types" in view:
        config = view["scalar_types"]
        key = config["argument"]
        if result != "REDUCE" or args.get(key) != "u32":
            raise ValueError("A scalar type selector requires a u32 input")
        if key in positions:
            selector = f"a[{positions[key]}].i"
        elif type(derive[key]) is int:
            selector = f"{derive[key]}u"
        else:
            raise ValueError("Expected an explicit or constant scalar type selector")
        dtype = f"dtype_{index}"
        code += (
            f"\nstatic int {dtype}(const Arg *a) {{ (void)a; switch ({selector}) {{\n"
        )
        seen = set()
        for label, typ in [("index", "NPY_INTP"), ("bool", "NPY_BOOL")]:
            for value in config.get(label, []):
                if type(value) is not int or not 0 <= value < 2**32 or value in seen:
                    raise ValueError("Expected unique u32 selector values")
                seen.add(value)
                code += f"case {value}u: return {typ};\n"
        code += "default: return NPY_DOUBLE; } }"
    return (
        code,
        f'"{"".join(kinds)}", R_{result}, {size}, {source}, {int(op.get("scratch", False))}, {int(reusable)}, {fields}, call_{index}, {dtype}',
    )


def generate(contracts, views=None):
    if set(views or {}) - {spec["name"] for spec in contracts}:
        raise ValueError("Unknown array view contract")
    definitions, rows = [], []
    for contract in contracts:
        spec = validate(contract)
        token = fingerprint(spec)
        for compact, methods in [
            (False, spec["methods"]),
            (True, (views or {}).get(spec["name"], {})),
        ]:
            for name, rule in methods.items():
                identifier(name)
                method = rule["method"] if compact else name
                op = spec["methods"][method]
                code, info = call_site(len(rows), op, rule if compact else {})
                definitions.append(code)
                rows.append(
                    f'    {{"{token}", "{name}", "{method}", "{op["symbol"]}", {int(compact)}, {info}}},'
                )
    if not rows:
        raise ValueError("No compiled operations")
    template = Path(__file__).with_name("_runtime.c").read_text()
    return template.replace("/* CALL_SITES */", "\n".join(definitions)).replace(
        "/* METHODS */", "\n".join(rows)
    )


def compile_native(directory):
    import numpy as np

    flags = (
        ["-bundle", "-undefined", "dynamic_lookup"]
        if sys.platform == "darwin"
        else ["-shared", "-ldl"]
    )
    target = directory / ("_accelerated" + sysconfig.get_config_var("EXT_SUFFIX"))
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    try:
        subprocess.run(
            [
                *shlex.split(os.environ.get("CC", "cc")),
                "-O3",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-I" + sysconfig.get_path("include"),
                "-I" + np.get_include(),
                str(directory / "_accelerated.c"),
                *flags,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contracts", nargs="+", type=Path)
    parser.add_argument("--views", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    views = json.loads(args.views.read_text()) if args.views else {}
    args.out.mkdir(exist_ok=True, parents=True)
    specs = [json.loads(path.read_text()) for path in args.contracts]
    (args.out / "_accelerated.c").write_text(generate(specs, views))
    if args.compile:
        compile_native(args.out)


if __name__ == "__main__":
    main()
