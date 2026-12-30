import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  AbiError,
  Mismatch,
  Unsupported,
  dispatch,
} from "@orloworks/blood-bridge";
import { createStats } from "@orloworks/blood-bridge/stats";
import { createDot } from "@orloworks/blood-bridge/dot";
import { createNanuQuant } from "@orloworks/blood-bridge/nanuquant";
const load = (name) =>
  new WebAssembly.Module(readFileSync("build/" + name + ".wasm"));
const stats = load("stats"),
  dot = load("dot"),
  nq = load("nanuquant");

test("Wrong ABI or policy is caught at load time", () => {
  assert.throws(() => createStats(dot), AbiError);
  assert.throws(() => createNanuQuant(stats), AbiError);
  assert.throws(
    () => createStats(stats, { references: { noMethod: () => 0 } }),
    TypeError,
  );
  assert.throws(() => createStats(stats, { rtol: NaN }), RangeError);
  assert.throws(() => createStats(stats, { mode: "anything" }), TypeError);
});

test("Prepared data survives input mutation, memory growth and scratch reuse", () => {
  const s = createStats(stats);
  const raw = Float64Array.of(1, 2, 3);
  const p = s.prepare(raw);
  raw.fill(10);
  const out = s.rolling(p, 2);
  const big = s.prepare(new Float64Array(500000));
  assert.equal(s.variance(big), 0);
  assert.equal(s.variance(p), 1);
  assert.equal(s.pair(p, [3, 2, 1])[0], -1);
  assert.equal(s.pair([3, 2, 1], p)[0], -1);
  assert.equal(s.pair(p, p)[0], 1);
  assert.equal(s.rolling(big, 2).length, 999998);
  assert.deepEqual(out, Float64Array.of(1.5, 0.5, 2.5, 0.5));
  assert.throws(() => createStats(stats).variance(p), TypeError);
  p.dispose();
  p.dispose();
  assert.throws(() => s.variance(p), TypeError);
  s.dispose();
  s.dispose();
  assert.throws(() => s.variance(big), TypeError);
  assert.equal(s.variance([1, 2, 3]), 1);
  assert.equal(s.normalPpf([]).length, 0);
  s.dispose();
});

test("Strict and hybrid distinguish refusal, negative output and invalid inputs", () => {
  const strict = createDot(dot);
  assert.equal(strict.product([1], [-2]), -2);
  assert.throws(() => strict.product([], []), Unsupported);
  let calls = 0;
  const d = createDot(dot, {
    mode: "hybrid",
    references: {
      product: (x, y) => {
        calls++;
        assert.equal(x.length + y.length, 0);
        return 0;
      },
    },
  });
  assert.equal(d.product([2], [3]), 6);
  assert.throws(() => d.product([], [1]), RangeError);
  assert.throws(() => d.product([2], [null]), TypeError);
  assert.equal(calls, 0);
  assert.equal(d.product(d.prepare([]), []), 0);
  assert.equal(calls, 1);
  d.dispose();
  strict.dispose();
});

test("Audit checks references, shapes, nonfinite numbers and tolerance", () => {
  const s = createStats(stats, {
    mode: "audit",
    references: { variance: (x) => (x[0] === 1 ? 1 : 0) },
  });
  assert.equal(s.variance(s.prepare([1, 2, 3])), 1);
  assert.throws(() => s.variance([2, 3, 4]), Mismatch);
  assert.throws(() => s.normalCdf(1), Unsupported);
  assert.throws(() => s.rolling([1, 2], 2 ** 32 + 2), Unsupported);
  assert.throws(
    () => createStats(stats).rolling([1, 2], 2 ** 32 + 2),
    RangeError,
  );
  for (const [a, b] of [
    [1, [1]],
    [[1], [1, 2]],
    [NaN, NaN],
    [Infinity, Infinity],
    [{ x: 2 }, { y: 2 }],
    [{ x: [1] }, { x: [2] }],
  ]) {
    assert.throws(
      () =>
        dispatch(
          () => a,
          () => b,
          { mode: "audit" },
        ),
      Mismatch,
    );
  }
  assert.equal(
    dispatch(
      () => 1,
      () => 1.01,
      { mode: "audit", atol: 0.05 },
    ),
    1,
  );
  assert.throws(
    () =>
      dispatch(
        () => {
          throw new WebAssembly.RuntimeError("trap");
        },
        () => 0,
        { mode: "hybrid" },
      ),
    WebAssembly.RuntimeError,
  );
  s.dispose();
});

test("NanuQuant falls back only on status zero and snapshots prepared data for the reference", () => {
  const strict = createNanuQuant(nq);
  for (const x of [[], [0, 0, 0, 0], [1, -1, 2, 3], [1, NaN, -0.1, 1]])
    assert.throws(() => strict.report24(x), Unsupported);
  const hybrid = createNanuQuant(nq, {
    mode: "hybrid",
    references: {
      report24: (x) => {
        assert.deepEqual(x, new Float64Array(8));
        x.fill(1);
        return { fallback: true };
      },
    },
  });
  const p = hybrid.prepare(new Float64Array(8));
  for (let i = 0; i < 2; i++)
    assert.deepEqual(hybrid.report24(p), { fallback: true });
  hybrid.dispose();
  strict.dispose();
});

test("Explicit layout, shared instance and comparison kernels", () => {
  const instance = new WebAssembly.Instance(nq);
  instance.exports.__wasm_call_ctors();
  const n = createNanuQuant(instance);
  const x = n.prepare([0.1, -0.2, 0.02, 0.08]);
  const result = n.metrics(x, 2, 0, { capacity: 10, length: 10 });
  assert.equal(result.status, 1);
  assert.equal(result.values.length, 10);
  const rows = n.compute([0, 1, 3, 100], [], 135, 252, 0, 0, {
    capacity: 11,
    rowWidth: 1,
  });
  assert.ok(rows.status > 0);
  assert.equal(rows.values.length, rows.status - 1);
  assert.throws(
    () => n.metrics(x, 2 ** 53, 0, { capacity: 10, length: 10 }),
    RangeError,
  );
  for (const layout of [
    { length: 3, capacity: 2 },
    { rowWidth: 0, capacity: 1 },
    { length: 1, capacity: -1 },
    { capacity: 1 },
    { capacity: 1, length: 1, rowWidth: 1 },
  ])
    assert.throws(() => n.metrics(x, 2, 0, layout), RangeError);
  n.dispose();
  const s = createStats(stats);
  assert.equal(s.varianceTwoPass([1, 2, 3]), 1);
  assert.deepEqual(s.tailsSort([1, 2, 3]), s.tails([1, 2, 3]));
  s.dispose();
});

test("Packed records use the same field order and cannot skip an audit", () => {
  const x = [0.01, -0.02, 0.04, 0.01];
  const api = createNanuQuant(nq);
  assert.deepEqual(
    Array.from(api.packed("report24", x)),
    Object.values(api.report24(x)),
  );
  assert.throws(() => api.packed("compute", x), TypeError);
  assert.throws(
    () => createNanuQuant(nq, { mode: "audit" }).packed("report24", x),
    TypeError,
  );
  api.dispose();
});
