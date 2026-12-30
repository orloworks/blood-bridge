import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { dispatch } from "@orloworks/blood-bridge";
import { createStats } from "@orloworks/blood-bridge/stats";
const m = new WebAssembly.Module(readFileSync("build/stats.wasm"));
const s = createStats(m);
const e = new WebAssembly.Instance(m).exports;
e.__wasm_call_ctors();
function alloc(bytes) {
  const p = e.blood_alloc(bytes, 16) >>> 0;
  assert(p);
  return p;
}
function measure(n) {
  const x = Float64Array.from({ length: n }, (_, i) => i);
  const list = Array.from(x),
    prepared = s.prepare(x),
    expected = (n * (n + 1)) / 12;
  const bytes = x.byteLength,
    ptr = alloc(bytes);
  let target = new Float64Array(e.memory.buffer, ptr, n);
  target.set(x);
  function copy() {
    if (target.buffer !== e.memory.buffer)
      target = new Float64Array(e.memory.buffer, ptr, n);
    target.set(x);
    return target[n - 1];
  }
  const constant = () => 1;
  const variants = [
    ["dispatch", () => dispatch(constant), 1],
    [
      "allocate",
      () => {
        const p = alloc(bytes);
        e.blood_free(p, bytes);
        return n;
      },
      n,
    ],
    ["copy", copy, n - 1],
    ["convert", () => Float64Array.from(list)[n - 1], n - 1],
    ["raw", () => e.variance_fast(ptr, n), expected],
    ["prepared", () => s.variance(prepared), expected],
    ["array", () => s.variance(x), expected],
    ["list", () => s.variance(list), expected],
  ];
  const samples_ns = Object.fromEntries(variants.map(([key]) => [key, []]));
  const repetitions = Math.max(3, Math.floor(100000 / n));
  for (let r = 0; r < 13; r++) {
    const start = r % variants.length;
    for (const [key, fn, want] of variants
      .slice(start)
      .concat(variants.slice(0, start))) {
      let result;
      const t = process.hrtime.bigint();
      for (let i = 0; i < repetitions; i++) result = fn();
      const ns = Number(process.hrtime.bigint() - t) / repetitions;
      assert(Math.abs(result - want) <= 1e-10 * Math.abs(want));
      if (r >= 2) samples_ns[key].push(ns);
    }
  }
  prepared.dispose();
  e.blood_free(ptr, bytes);
  const median_ns = Object.fromEntries(
    Object.entries(samples_ns).map(([k, v]) => [
      k,
      v.slice().sort((a, b) => a - b)[5],
    ]),
  );
  return { n, repetitions, samples_ns, median_ns };
}
const data = {
  runtime: process.version,
  platform: process.platform,
  arch: process.arch,
  compiler: readFileSync("build/compiler.txt", "utf8").trim(),
  rows: [252, 2520, 100000].map(measure),
};
s.dispose();
writeFileSync("build/wasm-timings.json", JSON.stringify(data, null, 2) + "\n");
