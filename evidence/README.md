# NanuQuant verification

[Observed values](m1-pro.json) come from a local Apple M1 Pro run with
Blood 0.0.26. For each of five input lengths the file records the input
hash and all 24 reference, native and Wasm values. They come from calls
through the new generated adapters. Each test also repeats the call with
a prepared input. The data are deterministic synthetic returns.

The largest absolute difference across 240 comparisons was about 1.03e-12
for kurtosis on ten million returns. The absolute tolerance is 1e-12 plus
1e-9 times the magnitude of the reference. Each comparison passed.
This fixture covers the default daily report only.

To reproduce after installing the development prerequisites, run the
following commands from the project root.

```sh
VERSION=0.0.26 PROFILE=large scripts/check.sh
python3 scripts/evidence.py > build/observations.json
```

Use the input hashes to check for matching data before comparing runs.
Toolchains, platform math libraries and build paths can change binary hashes
or floating-point rounding. The two Linux CI jobs use the smaller profile.
