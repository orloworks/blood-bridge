"""Infer a v1 contract from Blood's checked signatures and exported definitions."""

import json
import keyword
from pathlib import Path
import re

from .contract import unique, validate


def _definitions(package):
    # Let Blood scope the map to the package, including all its namespaces.
    data = package.query("map", "--sig", package.name)
    if data.get("skipped") != 0 or not isinstance(data.get("sigs"), list):
        raise ValueError("Incomplete Blood signature map")
    functions = {}
    for entry in data["sigs"]:
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str)
            for key in ("kind", "visibility", "name", "file")
        ):
            raise ValueError("Invalid Blood signature map entry")
        if entry["kind"] != "fn" or entry["visibility"] != "pub":
            continue
        path = Path(entry["file"])
        if path.is_absolute() or ".." in path.parts or ".blood" in path.parts:
            continue
        name = entry["name"]
        if name in functions:
            raise ValueError(f"Ambiguous Blood function {name}")
        if not isinstance(entry.get("sig"), str):
            raise ValueError(f"Missing Blood signature for {name}")
        functions[name] = entry["sig"]

    # show returns one compiler-rendered definition per symbol, including
    # @export and doc comments. Do not scan files or evaluate a library.
    names = sorted(functions)
    for start in range(0, len(names), 64):
        batch = names[start : start + 64]
        reply = package.query("show", *batch)
        items = reply.get("items", [reply])
        if (
            not reply.get("ok")
            or not isinstance(items, list)
            or not all(
                isinstance(item, dict)
                and isinstance(item.get("text"), str)
                and isinstance(item.get("name"), str)
                for item in items
            )
            or sorted(item["name"] for item in items) != batch
        ):
            raise ValueError("Incomplete Blood definitions")
        for item in items:
            name = item["name"]
            yield name, functions[name], item["text"]


def _arguments(signature, metadata):
    match = re.fullmatch(
        r"pub\s+fn\s+[\w.]+\s*\(([^()]*)\)\s*->\s*(f64|i32)", signature
    )
    if not match:
        raise ValueError(f"Unsupported signature {signature}")
    params, ret = match.groups()
    args = []
    kinds = {"[f64]": "vector", "f64": "f64", "u32": "u32", "u64": "u64"}
    params = params.strip().removesuffix(",")
    fields = [part.strip() for part in params.split(",")] if params else []
    output = fields and re.fullmatch(r"mut\s+\w+\s*:\s*\[\s*(f64|u8)\s*\]", fields[-1])
    if ret == "i32" and output:
        fields.pop()
        if "result" not in metadata:
            raise ValueError('Output layout required. Add /// @bridge {"result":"..."}')
        if (output[1] == "u8") != (metadata["result"] == "mask"):
            raise ValueError("Only a byte output can use result mask")
        if metadata["result"] in ("f64", "nonnegative"):
            raise ValueError("A status return needs an output layout")
    elif ret == "f64":
        metadata.setdefault("result", "f64")
        if metadata["result"] not in ("f64", "nonnegative"):
            raise ValueError("Direct f64 results require f64 or nonnegative")
    else:
        raise ValueError(f"Unsupported status signature {signature}")
    for field in fields:
        key, _, kind = field.partition(":")
        key = key.strip()
        kind = "".join(kind.split())
        if kind not in kinds or not re.fullmatch(r"\w+", key):
            raise ValueError(f"Unsupported input {field}")
        args.append([key, kinds[kind]])
    return args


def discover_interfaces(package, class_name=None):
    """Read all interfaces in one pass and share the package ABI probe."""
    groups = {}
    abi = None
    errors = []
    for qualified, signature, source in _definitions(package):
        # Blood retains formatting and documentation in show output. Restrict
        # directives to the preamble, including attributes on the fn line.
        start = re.search(r"^(?![ \t]*//).*?\b(pub\s+fn\s+)", source, re.M)
        if not start:
            raise ValueError(f"Cannot locate public declaration for {qualified}")
        prefix = source[: start.start(1)]
        hints = re.findall(r"^[ \t]*///[ \t]*@bridge\b([^\n]*)", prefix, re.M)
        attrs = re.sub(r"//[^\n]*", "", prefix)
        if not hints and "@export" not in attrs:
            continue
        exports = re.findall(r'@export\s*\(\s*"([^"]+)"\s*\)', attrs)
        name = qualified.rpartition(".")[2]
        try:
            if len(exports) != 1 or len(hints) > 1:
                raise ValueError(
                    "Expected one @export and at most one @bridge directive"
                )
            symbol = exports[0]
            hint = hints[0].strip() if hints else "{}"
            if hint == "skip":
                continue
            if name in ("abi", "abi_version") and re.search(
                r"\(\s*\)\s*->\s*i32$", signature
            ):
                literal = re.fullmatch(
                    r"\w+\s*\(\s*\)\s*->\s*i32\s*\{\s*([0-9]+)\s*\}\s*",
                    source[start.end() :],
                )
                if abi or hints or not literal:
                    raise ValueError("Expected a single literal ABI version")
                abi = [symbol, int(literal[1])]
                continue
            metadata = json.loads(hint, object_pairs_hook=unique)
            if not isinstance(metadata, dict) or set(metadata) - {
                "result",
                "scratch",
                "declines",
                "name",
                "rename",
                "interface",
            }:
                raise ValueError("Expected @bridge metadata with supported keys")
            if "interface" in metadata and not isinstance(metadata["interface"], str):
                raise ValueError("Expected a PascalCase interface")
            group = metadata.pop("interface", None)
            methods = groups.setdefault(group, {})
            name = metadata.pop("name", name)
            if not isinstance(name, str) or name in methods:
                raise ValueError(f"Invalid or duplicate host method {name}")
            args = _arguments(signature, metadata)
            aliases = metadata.pop("rename", {})
            if not isinstance(aliases, dict) or aliases.keys() - {
                key for key, _ in args
            }:
                raise ValueError("rename must map declared input names to host names")
            args = [[aliases.get(key, key), kind] for key, kind in args]
            methods[name] = {"symbol": symbol, "args": args, **metadata}
        except ValueError as exc:
            errors.append(f"{qualified}: {exc}")
    if errors:
        raise ValueError(
            "\n".join(errors) + "\nUse build --contract FILE for a custom API."
        )
    if not groups:
        raise ValueError("No public @export methods found for this package")
    if None in groups and len(groups) > 1:
        raise ValueError("Specify interface on all methods or none")
    if class_name is not None and len(groups) > 1:
        raise ValueError("Select an interface with --interface instead of --name")
    result = {}
    for group, methods in groups.items():
        name = class_name if class_name is not None else group
        stem, spec = _contract(package.name, name, abi, methods)
        result[spec["name"]] = (stem, spec)
    return result


def discover(package, class_name=None, interface=None):
    interfaces = discover_interfaces(package, class_name)
    if interface is None and len(interfaces) == 1:
        return next(iter(interfaces.values()))
    if interface not in interfaces:
        raise ValueError("Select --interface from " + ", ".join(sorted(interfaces)))
    return interfaces[interface]


def _contract(package_name, class_name, abi, methods):
    if class_name is not None:
        stem = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", class_name).lower()
    else:
        stem = re.sub(r"[.-]", "_", package_name).lower()
        class_name = "".join(part.capitalize() for part in stem.split("_"))
    if not re.fullmatch("[a-z][a-z0-9_]*", stem) or keyword.iskeyword(stem):
        raise ValueError("Specify a PascalCase --name for this package")
    spec = {"version": 1, "name": class_name}
    if abi:
        spec["abi"] = abi
    spec["methods"] = methods
    return stem, validate(spec)
