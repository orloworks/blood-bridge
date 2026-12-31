# Blood Bridge

[![Bridge](https://github.com/orloworks/blood-bridge/actions/workflows/check.yml/badge.svg)](https://github.com/orloworks/blood-bridge/actions/workflows/check.yml)

Build native Python and typed JavaScript/WebAssembly bindings for a
[Blood](https://github.com/anomalyco/blood) package. Blood's package manager
resolves dependencies. Bridge discovers a numerical [contract](CONTRACT.md)
from checked exports and generates host bindings. Both runtimes support
reusable inputs, explicit fallback and checks against a numerical reference.

**Experimental.** This source distribution targets Blood 0.0.25 and 0.0.26.
Pin your compiler, generated files and kernel together. The runtime packages
contain adapters, not compiled kernels. Build the binaries from trusted sources.

| Integration | What runs |
| --- | --- |
| [Dot product](examples/dot/lib.blood) | A complete small Blood package with a signed result and an explicit fallback |
| [BML](examples/bml/) | Ten float64 methods covering matrix products, descriptive statistics and Ridge training with prediction |
| [Blood Stats](contracts/stats.json) | Ten methods including quantiles, rolling windows and normal probabilities |
| [Learning](contracts/learning.json) | Dense transforms, row normalization, linear prediction and regression scores |
| [NanuQuant](contracts/nanuquant.json) | Batch metrics, the operation registry and a fused report with 24 daily metrics |

[Inspect all 24 results](evidence/) from the native and Wasm adapters on
up to 10 million synthetic returns, alongside NumPy and SciPy.

## Build a package

Install the Python project and put Blood on PATH, or set `BLOOD` to a compiler
executable. For Wasm, install a linker as described [below](#try-the-complete-example).
From this checkout, try a package with no external dependencies.

```sh
python3 -m pip install .
blood-bridge discover examples/dot
blood-bridge build examples/dot --test
```

Inside a standalone package, run `blood-bridge build`. It builds both targets
and saves the discovered contract alongside the bindings in `./build/bindings`.
Use `--out DIR` to change the build directory. Paths are relative to the caller.
For a workspace, pass its root and select a member with `--package NAME`.

`discover` prints JSON to stdout without compiling a shared library or running
the exports. To save a contract and check it for drift in CI, run

```sh
blood-bridge discover examples/dot --out api/dot.json
blood-bridge discover examples/dot --out api/dot.json --check
```

Bridge reads public `@export` functions. It infers scalar returns and input
types. For a status code and an output slice, declare the layout in a
[`/// @bridge` comment](CONTRACT.md#discovery). Use `--name BML` to override
the inferred class name and module stem. To supply a custom interface,
run `blood-bridge build examples/dot --package dot --contract contracts/dot.json`.
This skips export discovery and uses the JSON filename as the output stem.

Manage dependencies and grants with `blood pkg add` and `blood pkg lock`.
Bridge calls `blood pkg fetch` when a lock exists. Use `--offline` to require
cached dependencies. Checks, tests and compilation run with `--frozen`.
With `--test`, the selected package’s Blood tests run before compilation.

| Target | Outputs for the Dot contract |
| --- | --- |
| `--target native` | `dot.h`, `dot.dylib` on macOS or `dot.so` on Linux, and `bindings/dot.py` |
| `--target wasm` | `dot.wasm`, `bindings/dot.mjs` and `bindings/dot.d.mts` |
| `--target both` (default) | Both sets in the output directory |

Bridge checks the generated header for each requested target before replacing any existing artifacts.
A failed compilation or signature check leaves previous outputs in place.
Building just one target leaves the other target’s files untouched.
The runtime checks the ABI probe and Wasm imports when loading. In Python,
import `Dot` from `build.bindings.dot` and pass the shared library path.
For JavaScript, install the local package with `npm install /path/to/blood-bridge`
and import `createDot` from `./build/bindings/dot.mjs`. Custom Python bindings
use ctypes unless a [matching accelerator](#accelerate-python-calls) is installed.

A public Blood function still needs an `@export` compatible with the contract.
For a library that exposes Blood types such as vectors or models, write a
small Blood adapter in a consumer package. The upstream library stays free
of host dependencies. A new adapter needs no entry in the Bridge CLI.
The [BML adapter](examples/bml/lib.blood) shows how to keep a model within
one call and return predictions as a float64 vector.

### Use a Git dependency

The [simulation example](examples/simulation/) uses Blood 0.0.26 and the original
`bml.core` via its [pinned Git source](examples/simulation/package.blood).
Blood resolves the package. The local adapter exposes one seeded sample
without a Bridge dependency in BML or a BML-specific build rule.

```sh
blood-bridge build examples/simulation
```

The [full BML example](examples/bml/) also calls the array, scientific and
ML packages. These require a staged workspace at the pinned revision due to
[BML issue #6](https://github.com/mozayed007/BML/issues/6).

## Try the complete example

Use macOS arm64 or Linux x86-64 with Python 3.13, Node 24, Clang with
wasm32 support and wasm-ld. Set `BLOOD_WASM_LD` to an absolute path if
needed. The build downloads a checksum-verified compiler into `.toolchains/`.
It leaves the system default alone. An absolute `BLOOD` path overrides it.

```sh
git clone https://github.com/orloworks/blood-bridge.git
cd blood-bridge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
scripts/build.sh dot
```

### Python

```python
import sys
import numpy as np
from build.bindings.dot import Dot

path = "build/dot.dylib" if sys.platform == "darwin" else "build/dot.so"
dot = Dot(path, mode="audit", references={"product": np.dot})
x = dot.prepare([2, 3])
print(dot.product(x, [1, -1]))  # -1.0
dot.dispose()
```

The native loader checks the adjacent C header. Keep it with its matching
library. Aligned contiguous NumPy float64 inputs are borrowed for a call.
Use `prepare` for a private read-only snapshot.

### JavaScript and TypeScript

Run this as an ES module in the checkout. Node resolves the package by its
own name. The runtime itself needs only a compiled `WebAssembly.Module`.

```js
import { readFileSync } from "node:fs";
import { createDot } from "./build/bindings/dot.mjs";

const module = new WebAssembly.Module(readFileSync("build/dot.wasm"));
const dot = createDot(module);
const x = dot.prepare([2, 3]);
try {
  console.log(dot.product(x, [1, -1])); // -1
} finally {
  dot.dispose();
}
```

Prepared vectors stay in Wasm memory across calls. Release each handle
with `x.dispose()` or release all of an instance's buffers with `dot.dispose()`.
Results are owned by the caller. See [buffer lifetimes](CONTRACT.md#memory).

## Call BML

Run `scripts/build.sh bml` with Blood 0.0.26. This builds a pinned BML
checkout with its own locked dependencies into a native library and an
import-free Wasm module. Use `blood_bridge.adapters.bml.BML` from Python
or `createBML` from `@orloworks/blood-bridge/bml` in JavaScript.
[Run a prediction and verify the results against NumPy and scikit-learn](examples/bml/).

## Generate bindings for another kernel

Start with [dot.json](contracts/dot.json). Each method specifies the exported
symbol, ordered input types and output layout. The [contract guide](CONTRACT.md)
describes status codes, buffer sizing and the compiler interface.

```sh
blood-bridge contracts/dot.json --out generated
blood-bridge contracts/dot.json --out generated --check
```

The command creates `dot.py`, `dot.mjs` and `dot.d.mts`. Commit them with the
contract and use `--check` in CI. When consuming the bindings elsewhere,
install the Python project with `python -m pip install /path/to/blood-bridge`
or the JS package with `npm install /path/to/blood-bridge`. Neither requires a
registry release. Build your kernel as a Blood cdylib for the host with
`--emit-header` and for `wasm32-unknown-unknown`, as in [build.sh](scripts/build.sh).

### Package an offline adapter

Run `python3 scripts/embed.py stats build/_blood_bridge` to stage the
runtime, license, contract, and one relocatable adapter. Python consumers
can import `_blood_bridge.adapter` and JavaScript consumers can import
`./_blood_bridge/adapter.mjs`. Include the entire directory and the matching
kernel in your package. Add `--also learning` for a second module.

### Accelerate Python calls

The Python build can compile adapters for the bundled contracts. Embedded
packages can generate their own extension with the same code. Use the target
CPython interpreter with NumPy, Python development headers and a C compiler.

```sh
python3 scripts/embed.py stats build/_blood_bridge --also learning --compile
python3 scripts/embed.py ../blood-math/dense.json build/_bridge --module dense \
  --views ../blood-math/array_views.json --js-out build/js --compile
```

Ship compiled extensions in wheels tagged for the matching Python ABI and
platform. A package that ships just the Python adapter and native kernel
uses ctypes. The JavaScript and Wasm path is independent of this extension.

The bridge checks the generated header, symbols and any ABI probe before
binding a matching contract. Plain aligned, contiguous, native-endian NumPy
float64 vectors can pass through the compiled adapter without an input copy.
Other inputs retain the Python conversions. Set `BLOOD_BRIDGE_DISABLE_FAST=1`
before constructing a bridge or pass `accelerated=False` to use ctypes.
The same strict, hybrid and audit policies apply to generated methods.

For a package with existing build flags or custom filenames, pass
`--discover ROOT` to `scripts/embed.py`. The first argument is the class
name. Discovery runs offline. Supply both compiler headers to verify the
ABI before generating either adapter. For example, the Stats workspace
has two [named interfaces](CONTRACT.md#discovery) sharing one library.

```sh
python3 scripts/embed.py Stats generated --discover ../blood-stats --package bridge \
  --also Learning --header stats.h --wasm-header stats.wasm.h --compile
```

Blood Math, Blood Stats and NanuQuant use a checksum-pinned source archive
without bundled JSON contracts. To update their copies together, run the following
from a tested Bridge checkout, then rebuild each consumer.

```sh
python3 scripts/snapshot.py --discovery-only ../blood-math ../blood-stats ../nanuquant-blood
```

With the sibling projects built for the same Python, run
`PYTHONPATH=. python3 benchmarks/consumers.py build/shared-1.json`.
Repeat with a new output path and `--seed 2944 --reverse`. This compares
compiled and ctypes calls to the same kernels and checks the returned bytes
after every timed batch. Add `--before-nanuquant /path/to/old/dist` to measure
public calls against an older NanuQuant adapter using the same library.

For a caller that already has record labels, `bridge.packed("report24", x)`
returns an owned Float64Array in contract field order. This shortcut is
available only in strict mode. An existing, initialized Wasm instance can
be attached without rerunning its constructors. Python exposes the same
checked function signatures on `bridge.library` for specialized callers.
Those direct calls own status and trap handling and bypass reference dispatch.

## Decide when Blood runs

| Mode | Successful call | Explicitly unsupported call |
| --- | --- | --- |
| `strict` (default) | Return the Blood result | Raise `Unsupported` |
| `hybrid` | Return the Blood result | Call the supplied reference, or raise if absent |
| `audit` | Compare against the reference, then return the Blood result | Raise `Unsupported` |

A trap, signature mismatch or invalid input is an error in every mode.
Pass synchronous reference functions keyed by the public method name.
Audit requires a reference for the invoked method and checks shape, keys
and finite values. Tolerances default to `atol=1e-12` and `rtol=1e-9`.

Library adapters own details like missing data, defaults and output types.
The [NumPy variance example](examples/numpy_variance.py) uses the standalone
`dispatch` helper to accelerate an explicit `ddof=1` request. Default population
variance and axis reductions stay with NumPy in hybrid mode. This project
does not implement NumPy, SciPy or scikit-learn as a whole.

## Reproduce the integration tests

Add TypeScript 5.9 to PATH. The full build downloads pinned copies of the
consumer projects and the independent financial reference. It writes
only into the checkout's ignored build and toolchain directories.

```sh
python -m pip install -r requirements.txt
VERSION=0.0.25 scripts/check.sh
VERSION=0.0.26 PROFILE=large scripts/check.sh
scripts/package-check.sh
scripts/bench.sh
```

- **Blood Stats** runs its [upstream checks](https://github.com/orloworks/blood-stats/tree/e113df29843a9e4b70e14839df7603bd235ad82c/tests) unchanged in a temporary source copy with generated bindings substituted. The suite makes 639 comparisons per target including 10,002 inverse CDF inputs.
- **NanuQuant** builds the [fused report](https://github.com/orloworks/nanuquant-blood/blob/70586b5467a0f0887749b3395a48aaf207bc7918/library/report24.blood) and checks every field against the [NumPy and SciPy reference](https://github.com/orloworks/blood-analytics-benchmarks/blob/773e054639644513d5c1fbee93bc3fb61259e956/workloads/finance.py). The default profile reaches 100,000 returns. The large profile reaches 10 million and requires extra memory. This exercises the raw kernel through Bridge, independent of the installed NanuQuant packages.
- **Packages** builds and installs a wheel and npm tarball outside the checkout, generates another adapter and type-checks its consumer.
- **Measurements** record allocation, copying, conversion, dispatch and end-to-end latency separately. See the [benchmark protocol](benchmarks/README.md).

[CI artifacts](https://github.com/orloworks/blood-bridge/actions) include
actual native and Wasm report values, reference values, raw timing samples
and the compiler identity on Linux. The Wasm tests run in Node. Browser and
Cloudflare Workers deployment remain unverified.

MIT licensed. See [NOTICE](NOTICE) for source origins.
