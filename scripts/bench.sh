#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. python3 benchmarks/native.py
node benchmarks/wasm.mjs
echo "Wrote build/native-timings.json and build/wasm-timings.json"
