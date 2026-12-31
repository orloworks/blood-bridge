#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" BLOOD_TOOLCHAIN=local
compiler=${BLOOD:-$(scripts/compiler.sh "${VERSION:-0.0.26}")}
export BLOOD="$compiler"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m blood_bridge contracts/*.json --out blood_bridge/adapters --check
scripts/build.sh
if [[ ${VERSION:-0.0.26} == 0.0.26 ]]; then
  scripts/build.sh bml
  python3 -m blood_bridge discover build/bml-src --package bridge_bml --name BML --offline --out contracts/bml.json --check
  python3 tests/bml.py
fi
python3 -m unittest discover -s tests -v
node --test tests/wasm.test.mjs
tsc --noEmit --strict --target es2022 --module nodenext tests/types.mts
# Exercise the unchanged upstream suite with only the binding files replaced.
cp blood_bridge/adapters/stats.py build/stats-src/bindings/blood_stats.py
cp blood_bridge/adapters/stats.mjs build/stats-src/bindings/stats.mjs
(cd build/stats-src && python3 tests/check.py ..)
python3 build/finance.py "${PROFILE:-quick}"
python3 tests/report.py
node tests/report.mjs
