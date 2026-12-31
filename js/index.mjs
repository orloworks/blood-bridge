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

function outputCount(kind, n, second, inner) {
  if (kind === "rows" || kind === "matmul") {
    const width = kind === "rows" ? second : inner;
    if (!width || !n || n % width) throw RangeError("Invalid matrix dimensions");
    const rows = n / width;
    if (kind === "rows") return rows;
    if (!second.length || second.length % width)
      throw RangeError("Invalid matrix dimensions");
    return rows * (second.length / width);
  }
  if (kind === "windows") {
    const width = second;
    if (width < 2 || width > n) throw RangeError("Invalid window");
    return 2 * (n - width + 1);
  }
  if (kind === "length" || kind === "mask") return n;
  if (kind === "scalar") return 1;
  if (Array.isArray(kind)) return kind.length;
  return kind;
}

function decode(kind, view) {
  if (kind === "scalar") return view[0];
  if (Array.isArray(kind)) {
    const record = {};
    for (let i = 0; i < kind.length; i++) record[kind[i]] = view[i];
    return record;
  }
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
  const attached = module instanceof WebAssembly.Instance;
  if (
    contract.version !== 1 ||
    (!attached && WebAssembly.Module.imports(module).length)
  )
    throw new AbiError("Expected a v1 contract and an import-free module");
  const e = (attached ? module : new WebAssembly.Instance(module)).exports;
  function check(name, arity) {
    if (typeof e[name] !== "function" || e[name].length !== arity)
      throw new AbiError("Missing or incompatible export " + name);
  }
  if (!(e.memory instanceof WebAssembly.Memory))
    throw new AbiError("Missing memory");
  check("blood_alloc", 2);
  check("blood_free", 2);
  check("__wasm_call_ctors", 0);
  if (!attached) e.__wasm_call_ctors();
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
  function reserve(needed) {
    const required = bytes(needed);
    if (required > capacity) {
      if (scratch) guard(e.blood_free, scratch, capacity);
      capacity = scratch = 0;
      scratch = allocate(required);
      capacity = required;
    }
    return scratch;
  }

  function invoke(name, op, direct, args, packed = false) {
    const buffered = op.result === "buffer";
    if (args.length !== op.args.length + Number(buffered))
      throw TypeError("Wrong arity for " + name);
    let length, rowWidth, capacityHint;
    if (buffered) {
      const layout = args.pop();
      ({ length, rowWidth, capacity: capacityHint } = layout);
      if (
        Object.keys(layout).length !== 2 ||
        !Number.isSafeInteger(capacityHint) ||
        capacityHint < 1 ||
        (length === undefined) === (rowWidth === undefined) ||
        (length !== undefined &&
          (!Number.isSafeInteger(length) ||
            length < 0 ||
            length > capacityHint)) ||
        (rowWidth !== undefined &&
          (!Number.isSafeInteger(rowWidth) ||
            rowWidth < 1 ||
            rowWidth >= 2 ** 28))
      )
        throw RangeError("Invalid output layout");
    }
    let temporary = 0;
    for (let i = 0; i < args.length; i++) {
      const kind = op.args[i][1],
        x = args[i];
      if (kind === "vector") {
        if (!live.has(x)) {
          args[i] = vector(x);
          temporary += args[i].length;
        }
      } else if (kind === "u64") {
        if (!Number.isSafeInteger(x) || x < 0)
          throw RangeError("Expected a nonnegative safe integer");
        args[i] = BigInt(x);
      } else if (kind === "u32") {
        if (!Number.isInteger(x) || x < 0 || x >= 2 ** 32)
          throw RangeError("Expected an unsigned 32-bit integer");
      } else if (typeof x !== "number") throw TypeError("Expected a number");
    }
    const kind = op.result,
      n = args[0].length;
    const count = buffered
      ? capacityHint
      : direct
        ? 0
        : outputCount(kind, n, args[1], args[2]);
    const size = op.scratch ? Math.max(count, n) : count;
    // Scratch is measured in doubles, while a mask output uses one byte per lane.
    const needed = temporary + (kind === "mask" ? Math.ceil(size / 8) : size);
    // Never retain a typed view across an allocation or kernel. Memory may grow.
    if (
      needed ||
      !direct ||
      op.args.some(([, k], i) => k === "vector" && !live.has(args[i]))
    ) {
      reserve(needed);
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
    if (buffered)
      new Float64Array(e.memory.buffer, cursor, length ?? size).fill(0);
    const status = guard(e[op.symbol], ...raw);
    if (buffered) {
      if (status <= 0) length = 0;
      else if (length === undefined) length = (status - 1) * rowWidth;
      else if (status !== 1)
        throw new AbiError("Expected one fixed-length result");
      if (length > size) throw new AbiError("Output exceeds declared capacity");
      return {
        status,
        values: new Float64Array(e.memory.buffer, cursor, length).slice(),
      };
    }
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
    if (kind === "mask")
      return new Uint8Array(e.memory.buffer, cursor, count).slice();
    const view = new Float64Array(e.memory.buffer, cursor, count);
    return packed ? view.slice() : decode(kind, view);
  }
  // Some consumers already own the result names. Avoid decoding the same
  // fields twice, but never bypass reference policy on a non-strict instance.
  function packed(name, ...args) {
    const op = contract.methods[name];
    if (policy.mode !== "strict" || !Array.isArray(op?.result))
      throw TypeError("Expected a strict record method");
    return invoke(name, op, false, args, true);
  }
  const api = { prepare, dispose, packed };
  for (const [name, op] of Object.entries(contract.methods)) {
    const direct = op.result === "f64" || op.result === "nonnegative";
    check(
      op.symbol,
      op.args.reduce(
        (n, [, type]) => n + (type === "vector" ? 2 : 1),
        direct ? 0 : 2,
      ),
    );
    if (
      policy.mode === "strict" &&
      direct &&
      op.args.length === 1 &&
      op.args[0][1] === "vector"
    ) {
      const fn = e[op.symbol];
      api[name] = function (x) {
        if (arguments.length !== 1) throw TypeError("Expected a single input");
        let ptr = live.get(x);
        if (ptr === undefined) {
          x = vector(x);
          ptr = reserve(x.length);
          new Float64Array(e.memory.buffer, ptr, x.length).set(x);
        }
        const value = guard(fn, ptr, x.length);
        if (op.result === "f64" || value >= 0) return value;
        if ([-1, -2, -3].includes(value))
          throw RangeError(name + ": invalid input (status " + value + ")");
        throw Error(name + ": unexpected status " + value);
      };
      continue;
    }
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
