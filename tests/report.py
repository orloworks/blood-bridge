"""Run from the repository root after build/finance.py has generated the fixtures."""

import json
from pathlib import Path
import sys
import numpy as np
from blood_bridge.adapters.nanuquant import NanuQuant

root = Path("build")
names = json.loads((root / "nanuquant/scale24/metrics.json").read_text())
oracle = json.loads((root / "reports.json").read_text())
assert len(names) == 24 and all(set(ref) == set(names) for ref in oracle.values())
library = root / ("nanuquant.dylib" if sys.platform == "darwin" else "nanuquant.so")


def reference(x):
    return oracle[str(len(x))]


nq = NanuQuant(library, mode="audit", references={"report24": reference})
outputs = {}
for key in oracle:
    x = np.fromfile(root / f"returns-{key}.bin", dtype="<f8")
    assert x.size == int(key)
    before = x.copy()
    report = nq.report24(x)
    assert list(report) == names
    assert report == nq.report24(nq.prepare(x))
    np.testing.assert_array_equal(x, before)
    outputs[key] = report
    print(
        "Native NanuQuant",
        key,
        "returns, 24 fields passed on plain and prepared inputs",
    )
(root / "native-results.json").write_text(
    json.dumps(outputs, indent=2, allow_nan=False)
)
