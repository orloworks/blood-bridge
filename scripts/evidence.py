"""Write one compiler's observed report values and check them against its reference."""

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy

build = Path("build")


def read(name):
    return json.loads((build / name).read_text())


def sha(path):
    with (build / path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


ref = read("reports.json")
targets = {k: read(f"{k}-results.json") for k in ("native", "wasm")}
names = read("nanuquant/scale24/metrics.json")
if len(names) != 24 or any(v.keys() != ref.keys() for v in targets.values()):
    raise ValueError("Incomplete results")
output = {
    "compiler": (build / "compiler.txt").read_text().strip(),
    "platform": platform.platform(),
    "node": subprocess.check_output(["node", "--version"], text=True).strip(),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "artifacts": {
        k: sha(k)
        for k in (
            "nanuquant.wasm",
            "nanuquant.dylib" if sys.platform == "darwin" else "nanuquant.so",
            "finance.py",
        )
    },
    "rtol": 1e-9,
    "atol": 1e-12,
    "cases": {},
}
for size, values in ref.items():
    if set(values) != set(names):
        raise ValueError("Invalid reference")
    case = {"input_sha256": sha(f"returns-{size}.bin"), "metrics": {}}
    for name in names:
        expected = values[name]
        row = {"reference": expected}
        for k, v in targets.items():
            if list(v[size]) != names:
                raise ValueError("Metric order changed")
            actual = v[size][name]
            if abs(actual - expected) > output["atol"] + output["rtol"] * abs(expected):
                raise ValueError((size, name, k))
            row[k] = actual
        case["metrics"][name] = row
    output["cases"][size] = case

print(json.dumps(output, indent=2, allow_nan=False))
