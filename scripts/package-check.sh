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
python3 -m blood_bridge "$root/contracts/dot.json" --out generated
python3 - <<'PY'
import sys
import os
from pathlib import Path
from blood_bridge.adapters.stats import Stats
from blood_bridge.adapters.nanuquant import NanuQuant
from generated.dot import Dot
ext=".dylib" if sys.platform=="darwin" else ".so"
root=Path(os.environ["KERNELS"])
import numpy as np
stats=Stats(root/("stats"+ext))
assert set(stats._fast)==set(stats._ops)
assert stats.variance(np.array([1.,2.,3.]))==1
assert len(NanuQuant(root/("nanuquant"+ext)).report24([.01,-.03,.04,-.01]))==24
assert Dot(root/("dot"+ext)).product([1,2],[1,-1])==-1
PY
node --input-type=module <<'JS'
import {strict as assert} from "node:assert";
import {readFileSync} from "node:fs";
import {createDot} from "./generated/dot.mjs";
import {createStats} from "@orloworks/blood-bridge/stats";
import {createNanuQuant} from "@orloworks/blood-bridge/nanuquant";
const mod = name=>new WebAssembly.Module(readFileSync(process.env.KERNELS+"/"+name+".wasm"));
assert.equal(createDot(mod("dot")).product([1,2],[1,-1]),-1);
assert.equal(createStats(mod("stats")).variance([1,2,3]),1);
assert.equal(Object.keys(createNanuQuant(mod("nanuquant")).report24([.01,-.03,.04,-.01])).length,24);
JS
cp "$root/tests/types.mts" .
tsc --noEmit --strict --target es2022 --module nodenext types.mts generated/dot.d.mts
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
