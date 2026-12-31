import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createBML } from "@orloworks/blood-bridge/bml";

const module = new WebAssembly.Module(readFileSync("build/bml.wasm"));
assert.deepEqual(WebAssembly.Module.imports(module), []);
const cases = JSON.parse(readFileSync(0, "utf8"));
let expected;
const references = Object.fromEntries(cases.map(({ name }) => [name, () => expected]));
const b = createBML(module, { mode: "audit", references, atol: 1e-10, rtol: 1e-10 });
let exact = 0;
const errors = {};
for (const c of cases) {
  expected = c.expected;
  const result = b[c.name](...c.args);
  if (Array.isArray(expected)) {
    assert(result instanceof Float64Array);
    expected = Float64Array.from(expected);
  }
  const same = typeof expected === "number"
    ? Object.is(result, expected)
    : Object.keys(expected).every(k => Object.is(result[k], expected[k]));
  if (["matmul", "matvec", "transpose"].includes(c.name)) assert(same, c.name);
  exact += Number(same);
  let error = 0;
  if (typeof expected === "number") error = Math.abs(result - expected);
  else for (const key of Object.keys(expected))
    error = Math.max(error, Math.abs(result[key] - expected[key]));
  errors[c.name] = Math.max(errors[c.name] ?? 0, error);
}
b.dispose();

const strict = createBML(module);
const big = new Float64Array(16384);
const x = [1, 2, 3];
for (const call of [
  () => strict.matmul(big, big, 1),
  () => strict.matmul(x, x, 0),
  () => strict.matmul(x, [1, 2], 3),
  () => strict.matmul(x, x, 2),
  () => strict.matvec(x, 2, x),
  () => strict.matvec(x, 3, [1]),
  () => strict.dot(x, [1]),
  () => strict.dot(x, [1, NaN, 3]),
  () => strict.transpose(x, 0),
  () => strict.exp([1000]),
  () => strict.describe(x, 3),
  () => strict.quantile(x, 1.2),
  () => strict.ridgePredict(x, 1, x, [1], 1),
  () => strict.ridgePredict(x, 1, x, x, -1),
  () => strict.ridgePredict(x, 1, x, x, NaN),
]) assert.throws(call, RangeError);
const v = strict.prepare([1, -1]);
const saved = strict.matmul([1, 2, 3, 4], v, 2);
strict.exp(new Float64Array(100000));
assert.deepEqual(saved, new Float64Array([-1, -1]));
assert.equal(strict.dot(v, v), 2);
v.dispose();
assert.throws(() => strict.dot(v, v), TypeError);
strict.dispose();
console.log(JSON.stringify({ wasm_cases: cases.length, wasm_exact: exact, wasm_max_abs: errors }));
