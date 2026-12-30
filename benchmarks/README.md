# Measuring bridge overhead

After a full build, run `scripts/bench.sh`. Read `build/native-timings.json`
and `build/wasm-timings.json`. Each file records two warmups followed by
11 measured rounds for 252, 2,520 and 100,000 values. Only the measured
rounds are saved. The order rotates by round. Times are nanoseconds per
call averaged within each round, then summarized by the median.

| Method | Work inside the timed loop |
| --- | --- |
| dispatch | Standalone strict policy helper with a constant callback |
| allocate | NumPy empty array or a Wasm allocation and free |
| copy | Transfer a typed vector into existing storage |
| convert | Convert a host list to a float64 array using the host library |
| raw | Direct variance export on resident data, including native trap check |
| prepared | Generated variance method on a previously prepared input |
| array | Generated method on NumPy float64 or JS Float64Array |
| list | Generated method including list validation and conversion |

The workload uses integers 0 through n − 1. Each timed batch checks the
last result against the known sample variance n(n + 1)/12 or the expected
buffer value. Preparation happens outside the timer. Conversion and
allocation are independent probes of host costs. The probes do not sum to
the full method time. Native borrowing and Wasm copies differ. Compare
methods on the same runtime and machine. Very short calls are sensitive
to timer resolution, JIT warmup, allocation behavior and system load.
CI checks correctness without imposing timing thresholds.
