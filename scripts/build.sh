#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BLOOD_TOOLCHAIN=local
compiler=${BLOOD:-$(scripts/compiler.sh "${VERSION:-0.0.26}")}
root="$PWD/build"
mkdir -p "$root"
python3 -m blood_bridge.accelerate contracts/*.json --out blood_bridge --compile
"$compiler" --version | tee "$root/compiler.txt"
compile() {
  BLOOD="$compiler" python3 -m blood_bridge build "$1" --package "$2" \
    --out "$root" "${@:3}"
}

# Fetch only pinned, checksum-verified integration fixtures.
fetch() {
  if [[ ! -f "build/$1" ]]; then
    curl --retry 3 -fsSL "$2" -o "build/$1.part"
    mv "build/$1.part" "build/$1"
  fi
  echo "$3  build/$1" | shasum -a 256 -c -
}
if [[ ${1:-all} == bml ]]; then
  # Use the official .Blood providers resolved by BML, with no source edits.
  pin=0164e8d3e80f4091c5175f47373b0d965da44281
  fetch "bml-$pin.tar.gz" "https://codeload.github.com/mozayed007/BML/tar.gz/$pin" 8832de71676821720ed61a4caf9fd34ca281e1ae5968e676cddc87020d7ef546
  src="$root/bml-src"
  rm -rf "$src"
  mkdir -p "$src"
  tar -xzf "$root/bml-$pin.tar.gz" --strip-components=1 -C "$src" \
    "BML-$pin"/{package.lock,LICENSE,packages/{core,array,linalg,sci,ml}}
  cp -R examples/bml "$src/packages/"
  echo 'Workspace { members: ["packages/*"] }' > "$src/workspace.blood"
  compile "$src" bridge_bml --name BML --test
  exit 0
fi

compile examples/dot dot --test
if [[ ${1:-all} == dot ]]; then exit 0; fi
fetch stats.tar.gz https://codeload.github.com/orloworks/blood-stats/tar.gz/e113df29843a9e4b70e14839df7603bd235ad82c 22405a1c48b73487d3b68f889f62b92950560f64f4607702e36ffc4de6129ad5
fetch nanuquant.tar.gz https://codeload.github.com/orloworks/nanuquant-blood/tar.gz/70586b5467a0f0887749b3395a48aaf207bc7918 088f302c8cd5017566da975b465df4c5d5149be558b7cc223ae26c3b7388926b
fetch finance.py https://raw.githubusercontent.com/orloworks/blood-analytics-benchmarks/773e054639644513d5c1fbee93bc3fb61259e956/workloads/finance.py 32db357de22dcd517544ec4cbeb1b894f26dc2f27f40db6200e8e1fbee276e9a
rm -rf build/{stats-src,nanuquant,risk}
mkdir -p build/{stats-src,nanuquant,risk}
tar -xzf build/stats.tar.gz --strip-components=1 -C build/stats-src
tar -xzf build/nanuquant.tar.gz --strip-components=1 -C build/nanuquant
cp build/nanuquant/library/*.blood build/nanuquant/risk/lib.blood build/risk/
# The Stats unit tests live in a sibling of its export package.
(cd build/stats-src && "$compiler" test stats --release --frozen)
compile build/stats-src bridge --contract contracts/stats.json
compile build/risk risk --contract contracts/nanuquant.json --test
