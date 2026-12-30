import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { createNanuQuant } from "@orloworks/blood-bridge/nanuquant";
const read = (name) => JSON.parse(readFileSync("build/" + name + ".json"));
const oracle = read("reports"),
  names = read("nanuquant/scale24/metrics");
const mod = new WebAssembly.Module(readFileSync("build/nanuquant.wasm"));
const nq = createNanuQuant(mod, {
  mode: "audit",
  references: { report24: (x) => oracle[x.length] },
});
const outputs = {};
for (const key of Object.keys(oracle)) {
  const raw = readFileSync("build/returns-" + key + ".bin");
  const x = new Float64Array(raw.buffer, raw.byteOffset, Number(key));
  const before = x.slice(),
    prepared = nq.prepare(x);
  const y = nq.report24(x);
  assert.deepEqual(Object.keys(y), names);
  assert.deepEqual(y, nq.report24(prepared));
  assert.deepEqual(x, before);
  prepared.dispose();
  outputs[key] = y;
  console.log(
    "Wasm NanuQuant",
    key,
    "returns, 24 fields passed on plain and prepared inputs",
  );
}
nq.dispose();
writeFileSync("build/wasm-results.json", JSON.stringify(outputs, null, 2));
