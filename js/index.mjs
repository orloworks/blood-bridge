import { dispatch, settings, Unsupported } from "./policy.mjs";
export { dispatch, Unsupported, Mismatch } from "./policy.mjs";

export class AbiError extends Error {}

function vector(x) {
  if (x instanceof Float64Array) return x;
  if (!Array.isArray(x))
    throw TypeError(
      "Expected a number array, Float64Array or live prepared input from this bridge",
    );
  const result = new Float64Array(x.length);
  for (let i = 0; i < result.length; i++) {
    const value = x[i];
    if (typeof value !== "number") throw TypeError("Expected numbers");
    result[i] = value;
  }
  return result;
}

function bytes(n) {
  const size = Math.max(1, n) * 8;
  if (!Number.isSafeInteger(size) || size >= 2 ** 31)
    throw RangeError("Wasm capacity exceeded");
  return size;
}

function outputCount(kind, n, width) {
  if (kind === "windows") {
    if (width < 2 || width > n) throw RangeError("Invalid window");
    return 2 * (n - width + 1);
  }
  if (kind === "length") return n;
  if (kind === "scalar") return 1;
  if (Array.isArray(kind)) return kind.length;
  return kind;
}

function decode(kind, view) {
  if (kind === "scalar") return view[0];
  if (Array.isArray(kind))
    return Object.fromEntries(kind.map((key, i) => [key, view[i]]));
  return view.slice();
}

// Called by generated modules. Each instance owns its memory and all prepared inputs.
export function createBridge(module, contract, options = {}) {
  const policy = settings(options);
  const refs = { ...options.references };
  for (const [name, ref] of Object.entries(refs)) {
    if (!Object.hasOwn(contract.methods, name) || typeof ref !== "function")
      throw TypeError("Invalid reference " + name);
  }
  if (contract.version !== 1 || WebAssembly.Module.imports(module).length)
    throw new AbiError("Expected a v1 contract and an import-free module");
  const e = new WebAssembly.Instance(module).exports;
  function check(name, arity) {
    if (typeof e[name] !== "function" || e[name].length !== arity)
      throw new AbiError("Missing or incompatible export " + name);
  }
  if (!(e.memory instanceof WebAssembly.Memory))
    throw new AbiError("Missing memory");
  check("blood_alloc", 2);
  check("blood_free", 2);
  check("__wasm_call_ctors", 0);
  e.__wasm_call_ctors();
  if (contract.abi) {
    const [name, version] = contract.abi;
    check(name, 0);
    if (e[name]() !== version) throw new AbiError("Incompatible " + name);
  }
  let poisoned = false;
  function guard(fn, ...args) {
    if (poisoned) throw Error("Wasm instance trapped. Create a new bridge.");
    try {
      return fn(...args);
    } catch (error) {
      poisoned = true;
      throw error;
    }
  }
  function allocate(size) {
    const ptr = guard(e.blood_alloc, size, 16) >>> 0;
    if (!ptr || ptr % 16 || ptr + size > e.memory.buffer.byteLength)
      throw RangeError("Blood allocation failed");
    return ptr;
  }
  const live = new Map();
  let scratch = 0,
    capacity = 0;
  function prepare(values) {
    const x = vector(values);
    const size = bytes(x.length);
    const ptr = allocate(size);
    new Float64Array(e.memory.buffer, ptr, x.length).set(x);
    const handle = Object.freeze({
      length: x.length,
      dispose() {
        if (live.delete(handle) && !poisoned) guard(e.blood_free, ptr, size);
      },
    });
    live.set(handle, ptr);
    return handle;
  }
  function dispose() {
    for (const handle of live.keys()) handle.dispose();
    if (scratch && !poisoned) guard(e.blood_free, scratch, capacity);
    scratch = capacity = 0;
  }
  function snapshot(x) {
    if (!live.has(x)) return x;
    return new Float64Array(e.memory.buffer, live.get(x), x.length).slice();
  }
  function invoke(name, op, direct, args) {
    if (args.length !== op.args.length)
      throw TypeError("Wrong arity for " + name);
    let temporary = 0;
    for (let i = 0; i < args.length; i++) {
      const kind = op.args[i][1],
        x = args[i];
      if (kind === "vector") {
        if (!live.has(x)) {
          args[i] = vector(x);
          temporary += args[i].length;
        }
      } else if (kind === "u32") {
        if (!Number.isInteger(x) || x < 0 || x >= 2 ** 32)
          throw RangeError("Expected an unsigned 32-bit integer");
      } else if (typeof x !== "number") throw TypeError("Expected a number");
    }
    const kind = op.result,
      n = args[0].length;
    const count = direct ? 0 : outputCount(kind, n, args[1]);
    const size = op.scratch ? Math.max(count, n) : count;
    const needed = temporary + size;
    // Never retain a typed view across an allocation or kernel. Memory may grow.
    if (
      needed ||
      !direct ||
      op.args.some(([, k], i) => k === "vector" && !live.has(args[i]))
    ) {
      const required = bytes(needed);
      if (required > capacity) {
        if (scratch) guard(e.blood_free, scratch, capacity);
        capacity = scratch = 0;
        scratch = allocate(required);
        capacity = required;
      }
    }
    let cursor = scratch;
    const raw = [];
    for (let i = 0; i < args.length; i++) {
      const x = args[i];
      if (op.args[i][1] !== "vector") raw.push(x);
      else if (live.has(x)) raw.push(live.get(x), x.length);
      else {
        if (!(x instanceof Float64Array))
          throw TypeError("Expired prepared input");
        new Float64Array(e.memory.buffer, cursor, x.length).set(x);
        raw.push(cursor, x.length);
        cursor += 8 * x.length;
      }
    }
    if (!direct) raw.push(cursor, size);
    const status = guard(e[op.symbol], ...raw);
    if (kind === "f64" || (kind === "nonnegative" && status >= 0))
      return status;
    if (status === 0 && op.declines)
      throw new Unsupported(name + ": kernel declined input");
    if ([-1, -2, -3].includes(status))
      throw RangeError(
        name + ": invalid length, range or domain (status " + status + ")",
      );
    if (status !== 1 || direct)
      throw Error(name + ": unexpected status " + status);
    return decode(kind, new Float64Array(e.memory.buffer, cursor, count));
  }
  const api = { prepare, dispose };
  for (const [name, op] of Object.entries(contract.methods)) {
    const direct = op.result === "f64" || op.result === "nonnegative";
    check(
      op.symbol,
      op.args.reduce(
        (n, [, type]) => n + (type === "vector" ? 2 : 1),
        direct ? 0 : 2,
      ),
    );
    const ref = refs[name];
    api[name] = (...args) => {
      if (policy.mode === "strict") return invoke(name, op, direct, args);
      const reference = ref ? () => ref(...args.map(snapshot)) : undefined;
      return dispatch(() => invoke(name, op, direct, args.slice()), reference, {
        ...policy,
        name,
      });
    };
  }
  return api;
}
