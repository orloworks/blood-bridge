"""Stage a relocatable runtime, generated bindings and optional CPython adapter."""

import argparse
import json
from pathlib import Path
import shutil
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from blood_bridge.__main__ import generate, unique  # noqa: E402
from blood_bridge import accelerate  # noqa: E402
from blood_bridge.contract import identifier  # noqa: E402


def source(name):
    path = Path(name)
    if path.suffix == ".json":
        return path.resolve()
    identifier(name)
    return root / "contracts" / (name + ".json")


def embed(path, py, js, module):
    identifier(module)
    if module in {"native", "contract", "policy", "index"}:
        raise ValueError(f"Module shadows the embedded runtime: {module}")
    spec = json.loads(path.read_text(), object_pairs_hook=unique)
    for suffix, text in generate(spec).items():
        text = text.replace(
            "from blood_bridge import NativeBridge", "from . import NativeBridge"
        )
        text = text.replace('"@orloworks/blood-bridge"', '"./index.mjs"')
        target = py if suffix == ".py" else js
        (target / (module + suffix)).write_text(text)
    shutil.copyfile(path, py / (module + ".json"))
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", type=source, help="Bundled contract name or JSON file")
    parser.add_argument("out", type=Path)
    parser.add_argument("--js-out", type=Path)
    parser.add_argument("--module", default="adapter")
    parser.add_argument("--also", type=source)
    parser.add_argument("--views", type=Path)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if args.also and args.also.stem == args.module:
        parser.error("Choose different module names for the two contracts")
    py, js = args.out, args.js_out or args.out
    for target in {py, js}:
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "LICENSE", target / "LICENSE")
    for file in ("__init__.py", "native.py", "contract.py", "policy.py"):
        shutil.copyfile(root / "blood_bridge" / file, py / file)
    for file in ("index.mjs", "index.d.mts", "policy.mjs"):
        shutil.copyfile(root / "js" / file, js / file)
    specs = [embed(args.name, py, js, args.module)]
    if args.also:
        specs.append(embed(args.also, py, js, args.also.stem))
    views = (
        json.loads(args.views.read_text(), object_pairs_hook=unique)
        if args.views
        else {}
    )
    (py / "_accelerated.c").write_text(accelerate.generate(specs, views))
    if args.compile:
        accelerate.compile_native(py)


if __name__ == "__main__":
    main()
