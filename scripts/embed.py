"""Stage a relocatable runtime plus one generated adapter for an offline consumer."""

import argparse
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]


def embed(name, out, module="adapter"):
    src = root / "blood_bridge"
    adapter = src / "adapters" / name
    out.mkdir(parents=True, exist_ok=True)
    for file in ("__init__.py", "native.py", "contract.py", "policy.py"):
        shutil.copyfile(src / file, out / file)
    for file in ("index.mjs", "index.d.mts", "policy.mjs"):
        shutil.copyfile(root / "js" / file, out / file)
    for suffix in (".py", ".mjs", ".d.mts"):
        text = adapter.with_suffix(suffix).read_text()
        text = text.replace(
            "from blood_bridge import NativeBridge", "from . import NativeBridge"
        )
        text = text.replace('"@orloworks/blood-bridge"', '"./index.mjs"')
        (out / (module + suffix)).write_text(text)
    shutil.copyfile(root / "LICENSE", out / "LICENSE")
    shutil.copyfile(root / "contracts" / (name + ".json"), out / (module + ".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name", choices=[p.stem for p in (root / "contracts").glob("*.json")]
    )
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--also", choices=[p.stem for p in (root / "contracts").glob("*.json")]
    )
    args = parser.parse_args()
    embed(args.name, args.out)
    if args.also:
        embed(args.also, args.out, args.also)
