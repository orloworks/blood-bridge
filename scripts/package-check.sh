#!/usr/bin/env bash
# Exercise installed packages and a new consumer outside the source tree.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
staging=$(mktemp -d)
trap 'rm -rf "$staging"' EXIT
python3 -m pip wheel --disable-pip-version-check --no-deps -w "$staging" .
npm pack --silent --pack-destination "$staging"
cd "$staging"
python3 -m pip install --disable-pip-version-check --no-index --no-deps --target python ./*.whl
npm install --ignore-scripts --no-audit --no-fund --offline ./*.tgz
export PYTHONPATH="$staging/python"
export KERNELS="$root/build"
export BLOOD_TOOLCHAIN=local VERSION="${VERSION:-0.0.26}"
export BLOOD="${BLOOD:-$("$root/scripts/compiler.sh" "$VERSION")}"
"$staging/python/bin/blood-bridge" build "$root/examples/dot" \
  --out generated --test --offline
"$staging/python/bin/blood-bridge" discover "$root/examples/dot" --offline \
  --out "$root/contracts/dot.json" --check
python3 -m blood_bridge "$root/contracts/dot.json" --out generated/bindings --check
if [[ $VERSION == 0.0.26 ]]; then
  # An ordinary package from a Git lock, with no bundled Bridge adapter.
  sample="$root/examples/simulation"
  shasum -a 256 "$sample"/package.{blood,lock} > inputs.sha256
  # Resolve from a cold cache, then build the other target entirely offline.
  export BLOOD_PKG_CACHE="$staging/cache"
  demo=("$staging/python/bin/blood-bridge" build "$sample" --out generated)
  "${demo[@]}" --target native
  "${demo[@]}" --target wasm --offline
  "$staging/python/bin/blood-bridge" discover "$sample" --offline --out "$sample/simulation.json" --check
  shasum -a 256 -c inputs.sha256
fi
python3 - <<'PY'
import sys
import os
from pathlib import Path
from blood_bridge.adapters.bml import BML
from blood_bridge.adapters.stats import Stats
from blood_bridge.adapters.nanuquant import NanuQuant
from generated.bindings.dot import Dot
ext=".dylib" if sys.platform=="darwin" else ".so"
root=Path(os.environ["KERNELS"])
import numpy as np
if os.environ["VERSION"] == "0.0.26":
    from generated.bindings.simulation import Simulation
    assert Simulation(Path("generated")/("simulation"+ext)).sample(0)==0.8833108082136426
if (root/("bml"+ext)).exists():
    bml=BML(root/("bml"+ext))
    assert set(bml._fast)==set(bml._ops)
    np.testing.assert_allclose(bml.ridge_predict([1,2],1,[1,2,3],[2,4,6],1),[8/3,4])
stats=Stats(root/("stats"+ext))
assert set(stats._fast)==set(stats._ops)
assert stats.variance(np.array([1.,2.,3.]))==1
assert len(NanuQuant(root/("nanuquant"+ext)).report24([.01,-.03,.04,-.01]))==24
assert Dot(Path("generated")/("dot"+ext)).product([1,2],[1,-1])==-1
PY
node --input-type=module <<'JS'
import {strict as assert} from "node:assert";
import {existsSync, readFileSync} from "node:fs";
import {createBML} from "@orloworks/blood-bridge/bml";
import {createDot} from "./generated/bindings/dot.mjs";
import {createStats} from "@orloworks/blood-bridge/stats";
import {createNanuQuant} from "@orloworks/blood-bridge/nanuquant";
const mod = name=>new WebAssembly.Module(readFileSync(process.env.KERNELS+"/"+name+".wasm"));
if (process.env.VERSION === "0.0.26") {
  const {createSimulation} = await import("./generated/bindings/simulation.mjs");
  const sim = createSimulation(new WebAssembly.Module(readFileSync("generated/simulation.wasm")));
  assert.equal(sim.sample(0), 0.8833108082136426);
  sim.dispose();
}
if (existsSync(process.env.KERNELS+"/bml.wasm")) {
  const bml = createBML(mod("bml"));
  assert.deepEqual(bml.matmul([1,2,3,4],[1,2],2),new Float64Array([5,11]));
  bml.dispose();
}
assert.equal(createDot(new WebAssembly.Module(readFileSync("generated/dot.wasm"))).product([1,2],[1,-1]),-1);
assert.equal(createStats(mod("stats")).variance([1,2,3]),1);
assert.equal(Object.keys(createNanuQuant(mod("nanuquant")).report24([.01,-.03,.04,-.01])).length,24);
JS
cp "$root/tests/types.mts" .
tsc --noEmit --strict --target es2022 --module nodenext types.mts generated/bindings/*.d.mts
echo "Installed wheel, npm tarball and newly generated consumer passed"
python3 "$root/scripts/embed.py" dot _blood_bridge --also learning --compile
python3 - <<'PY'
from _blood_bridge.adapter import Dot
from _blood_bridge.learning import Learning
assert hasattr(Learning, "linear")
import os,sys
from pathlib import Path
lib=Path(os.environ["KERNELS"])/("dot.dylib" if sys.platform=="darwin" else "dot.so")
import numpy as np
dot=Dot(lib)
assert dot._fast and dot.product(np.array([2.,3.]),np.array([1.,-1.]))==-1
PY
node --input-type=module <<'JS'
import {readFileSync} from 'node:fs';
import {strict as assert} from 'node:assert';
import {createDot} from './_blood_bridge/adapter.mjs';
import {createLearning} from './_blood_bridge/learning.mjs';
assert.equal(typeof createLearning, 'function');
const dot=createDot(new WebAssembly.Module(readFileSync(process.env.KERNELS+'/dot.wasm')));
assert.equal(dot.product([2,3],[1,-1]),-1);
JS
