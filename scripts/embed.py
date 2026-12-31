"""Stage a relocatable runtime, generated bindings and optional CPython adapter."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from blood_bridge.__main__ import generate, unique  # noqa: E402
from blood_bridge import accelerate  # noqa: E402
from blood_bridge.contract import identifier, validate  # noqa: E402
from blood_bridge.build import BloodPackage  # noqa: E402
from blood_bridge.discovery import discover_interfaces  # noqa: E402
from blood_bridge.native import AbiError, check_header  # noqa: E402


def source(name):
    path = Path(name)
    if path.suffix == ".json":
        return path.resolve()
    identifier(name)
    return root / "contracts" / (name + ".json")


def embed(spec, py, js, module):
    for suffix, text in generate(spec).items():
        text = text.replace(
            "from blood_bridge import NativeBridge", "from . import NativeBridge"
        )
        text = text.replace('"@orloworks/blood-bridge"', '"./index.mjs"')
        target = py if suffix == ".py" else js
        (target / (module + suffix)).write_text(text)
    (py / (module + ".json")).write_text(json.dumps(spec, indent=2) + "\n")


def contracts(args):
    names = [args.name] + ([args.also] if args.also else [])
    if args.discover:
        package = BloodPackage(args.discover, args.package, offline=True)
        package.check()
        found = discover_interfaces(package, None if args.also else args.name)
        if len(found) != len(names) or set(found) != set(names):
            raise ValueError(f"Expected interfaces {names}, discovered {sorted(found)}")
        return [
            (args.module if i == 0 else found[name][0], found[name][1])
            for i, name in enumerate(names)
        ]
    if args.package:
        raise ValueError("--package requires --discover")
    result = []
    for i, name in enumerate(names):
        path = source(name)
        spec = validate(json.loads(path.read_text(), object_pairs_hook=unique))
        result.append((args.module if i == 0 else path.stem, spec))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name", help="Discovered class name, bundled contract name or JSON file"
    )
    parser.add_argument(
        "--discover",
        type=Path,
        help="Discover checked exports from this offline package or workspace",
    )
    parser.add_argument("--package", help="Workspace member for discovery")
    parser.add_argument("--header", type=Path, help="Check the native C header")
    parser.add_argument("--wasm-header", type=Path, help="Check the Wasm C header")
    parser.add_argument("out", type=Path)
    parser.add_argument("--js-out", type=Path)
    parser.add_argument("--module", default="adapter")
    parser.add_argument("--also")
    parser.add_argument("--views", type=Path)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    try:
        adapters = contracts(args)
        if len({module for module, _ in adapters}) != len(adapters):
            raise ValueError("Choose different module names for the two contracts")
        for module, _ in adapters:
            identifier(module)
            if module in {"native", "contract", "policy", "index"}:
                raise ValueError(f"Module shadows the embedded runtime: {module}")
        specs = [spec for _, spec in adapters]
        for path, native in [(args.header, True), (args.wasm_header, False)]:
            if path:
                header = path.read_text()
                for spec in specs:
                    check_header(header, spec, native=native)
        views = (
            json.loads(args.views.read_text(), object_pairs_hook=unique)
            if args.views
            else {}
        )
        accelerated = accelerate.generate(specs, views)
    except (OSError, ValueError, AbiError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    py, js = args.out, args.js_out or args.out
    for target in {py, js}:
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "LICENSE", target / "LICENSE")
    for file in ("__init__.py", "native.py", "contract.py", "policy.py"):
        shutil.copyfile(root / "blood_bridge" / file, py / file)
    for file in ("index.mjs", "index.d.mts", "policy.mjs"):
        shutil.copyfile(root / "js" / file, js / file)
    for module, spec in adapters:
        embed(spec, py, js, module)
    (py / "_accelerated.c").write_text(accelerated)
    if args.compile:
        accelerate.compile_native(py)


if __name__ == "__main__":
    main()
