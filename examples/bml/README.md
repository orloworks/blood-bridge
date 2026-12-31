# BML from Python and WebAssembly

Bridge discovers the [contract](../../contracts/bml.json) from the exports and
output layouts in this [Blood adapter](lib.blood). The adapter calls the public APIs of
[BML at 0164e8d](https://github.com/mozayed007/BML/tree/0164e8d3e80f4091c5175f47373b0d965da44281).
Matrix multiplication, vector dot and Euclidean norm use BML's pure Blood
`SimdBlas` provider. Ridge fits a real `bml.ml.Ridge` model inside each call.

## Build and verify

From the Blood Bridge checkout, follow the [toolchain setup](../../README.md#try-the-complete-example).
Use Blood 0.0.26. The first build downloads a checksum-pinned BML source archive
and uses its unmodified package lock. Compilation requires network access to
fetch any missing dependencies. The two runtime targets need no network access.

```sh
python3 -m pip install -r requirements.txt
scripts/build.sh bml
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 tests/bml.py
```

The pinned BML revision uses relative paths between sibling packages.
Blood 0.0.26 rejects those paths when loading a Git dependency from a
separate project. The example script stages the original libraries with
the export adapter in a temporary workspace under `build/bml-src`. The
adapter uses the same package command as other Bridge consumers. To
rebuild from that workspace and cached dependencies, run

```sh
blood-bridge discover build/bml-src --package bridge_bml --name BML --offline --out contracts/bml.json --check
blood-bridge build build/bml-src --package bridge_bml --name BML --out build --offline --test
```

The Python test checks both native paths and calls Node to replay the same
inputs in Wasm. NumPy and scikit-learn supply independent reference values.
The tests include an SVD reference for Ridge on synthetic inputs and 82
held-out rows from scikit-learn's bundled diabetes dataset. They record exact
matches and maximum absolute errors in `build/bml-results.json`. Audit uses
`atol=rtol=1e-10`. The matrix tests use binary fractions small enough for
exact dot products and require bitwise agreement. Treat all other results as
floating-point approximations.

## Run a prediction

Training inputs and queries are flat row-major vectors. The number of
features is shared between them. The following examples predict two rows
using the same three training observations. The predictions are 8/3 and 4.

```python
import sys
from blood_bridge.adapters.bml import BML

bml = BML("build/bml.dylib" if sys.platform == "darwin" else "build/bml.so")
try:
    print(bml.ridge_predict([1, 2], 1, [1, 2, 3], [2, 4, 6], 1.0))
    print(bml.matmul([1, 2, 3, 4], [1, 2], 2))  # [5, 11]
finally:
    bml.dispose()
```

```js
import { readFileSync } from "node:fs";
import { createBML } from "@orloworks/blood-bridge/bml";

const module = new WebAssembly.Module(readFileSync("build/bml.wasm"));
const bml = createBML(module);
try {
  const train = bml.prepare([1, 2, 3]);
  console.log(bml.ridgePredict([1, 2], 1, train, [2, 4, 6], 1));
  console.log(bml.describe(train, 0).median); // 2
} finally {
  bml.dispose();
}
```

A prepared input stays in Wasm memory until released. Every result belongs
to the caller. In Python keep the generated `build/bml.h` next to the
shared library. Browser and Worker runtimes have not been tested.

## Supported calls

| Python call | Result |
| --- | --- |
| `dot(x, y)` | Inner product of equal-length vectors |
| `norm(x)` | Euclidean norm |
| `sum(x)` | Sum |
| `exp(x)` | Elementwise exponential |
| `matmul(a, b, inner)` | Flat product of m×inner and inner×n matrices |
| `matvec(a, cols, x)` | Product with a length-cols vector |
| `transpose(a, cols)` | Flat transpose |
| `quantile(x, q)` | Linear interpolation for one probability in [0, 1] |
| `describe(x, ddof)` | Count, mean, variance, std, min, q1, median, q3 and max |
| `ridge_predict(query, cols, train, target, alpha)` | One prediction per query row. JS uses `ridgePredict` |

Only finite real float64 inputs and results are supported. Empty vectors are
allowed for dot, norm, sum and exp. Matrices require positive dimensions and
complete rows. The adapter rejects invalid shapes, nonfinite results, invalid
degrees of freedom and BML domain errors. There is no automatic Python fallback.

Ridge fits an intercept and accepts one target per row and finite alpha ≥ 0.
It returns predictions only. The fitted model does not persist. The adapter
limits feature count to 4,096 since two dense square float64 work arrays at
that width already consume 256 MiB. Available memory can impose a lower limit.
