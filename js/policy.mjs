export class Unsupported extends Error {}
export class Mismatch extends Error {}

export function settings({ mode = "strict", rtol = 1e-9, atol = 1e-12 }) {
  if (!["strict", "hybrid", "audit"].includes(mode))
    throw TypeError("Unknown execution mode");
  if (![rtol, atol].every((x) => Number.isFinite(x) && x >= 0))
    throw RangeError("Invalid tolerances");
  return { mode, rtol, atol };
}

function compare(a, b, rtol, atol, path) {
  if (typeof a === "number" && typeof b === "number") {
    const limit = atol + rtol * Math.abs(b);
    if (
      !Number.isFinite(a) ||
      !Number.isFinite(b) ||
      !Number.isFinite(limit) ||
      Math.abs(a - b) > limit
    )
      throw new Mismatch(path + ": got " + a + ", expected " + b);
    return;
  }
  const sequence = (x) =>
    Array.isArray(x) || x instanceof Float64Array || x instanceof Uint8Array;
  if (sequence(a) && sequence(b)) {
    if (a instanceof Uint8Array || b instanceof Uint8Array) rtol = atol = 0;
    if (a.length !== b.length) throw new Mismatch(path + ": different lengths");
    for (let j = 0; j < a.length; j++)
      compare(a[j], b[j], rtol, atol, path + "[" + j + "]");
    return;
  }
  const record = (x) =>
    x &&
    typeof x === "object" &&
    (Object.getPrototypeOf(x) === Object.prototype ||
      Object.getPrototypeOf(x) === null);
  if (
    !record(a) ||
    !record(b) ||
    Object.keys(a).length !== Object.keys(b).length
  )
    throw new Mismatch(path + ": incompatible results");
  for (const key of Object.keys(a)) {
    if (!Object.hasOwn(b, key)) throw new Mismatch(path + ": missing " + key);
    compare(a[key], b[key], rtol, atol, path + "." + key);
  }
}

export function dispatch(kernel, reference, options = {}) {
  const { mode, rtol, atol } = settings(options),
    name = options.name ?? "result";
  if (mode === "audit" && typeof reference !== "function")
    throw new Unsupported(name + ": audit requires a reference");
  let value;
  try {
    value = kernel();
  } catch (error) {
    if (
      mode !== "hybrid" ||
      !(error instanceof Unsupported) ||
      typeof reference !== "function"
    )
      throw error;
    return reference();
  }
  if (mode === "audit") compare(value, reference(), rtol, atol, name);
  return value;
}
