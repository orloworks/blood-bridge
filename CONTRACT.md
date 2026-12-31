# Binding contract v1

A contract describes synchronous numeric exports for one trusted Blood
library. The generator accepts JSON data without embedded code or formulas.
The file stem becomes the module name. Use a lowercase Python identifier.
A minimal example is [dot.json](contracts/dot.json).

```json
{
  "version": 1,
  "name": "Dot",
  "abi": ["dot_abi", 1],
  "methods": {
    "product": {
      "symbol": "dot_product",
      "args": [["x", "vector"], ["y", "vector"]],
      "result": "scalar",
      "declines": true
    }
  }
}
```

The generated Python class is `Dot`. The JS factory is `createDot`. Method
names use snake_case in JSON and Python, and camelCase in JavaScript. Keys of
returned records keep their original spelling. The optional `abi` pair names
a zero-argument i32 export and the expected version. Use a probe for new
libraries. The NanuQuant integration predates this convention.

## Discovery

`blood-bridge discover [ROOT]` runs Blood's frozen package check. For a
standalone project with dependencies, it uses `blood pkg info` to identify
the root package. For a workspace, select a member with `--package NAME`.
Bridge reads `blood map --sig` and `blood show` as JSON. It only includes
public functions with a named `@export` in the selected package. A function's
Blood name becomes its host method name and the export string becomes its
ABI symbol. In the [simulation example](examples/simulation/lib.blood), the
host method `sample` links to `sample_once`.

```blood
@export("sample_once")
pub fn sample(seed: u32) -> f64 {
    let rng = bml.core.SplitMix64.new(seed.to_u64())
    rng.next_f64()
}
```

Bridge maps immutable `[f64]` inputs to `vector` and preserves `u32`, `u64`
and `f64` in declaration order. Direct `f64` returns default to signed
values. Use `/// @bridge {"result":"nonnegative"}` only when a negative
return signals failure. An exported `abi()` or `abi_version()` returning a
single literal `i32` supplies the optional version probe.

For a function returning status, the trailing mutable slice gives the
element type but leaves the size and meaning of its contents unspecified.
Declare those details above the export, as in [Dot](examples/dot/lib.blood).

```blood
/// @bridge {"result":"scalar","declines":true}
@export("dot_product")
pub fn product(x: [f64], y: [f64], mut out: [f64]) -> i32 {
    // ...
}
```

Use one JSON object with `result` and optional `scratch` and `declines`.
The layout rules below apply. A `mut out: [u8]` requires `"mask"`.
Use `/// @bridge skip` to omit an export. Missing layouts, unsupported
signatures and invalid hints fail discovery. For a custom contract, pass
`--contract FILE` to `build`.

To preserve an established host API, set `name` for the method and use
`rename` for individual inputs. For example, this declaration exposes
`compute(rate)` and keeps the symbol `example_eval`.

```blood
/// @bridge {"name":"compute","rename":{"rf":"rate"}}
@export("example_eval")
pub fn evaluate(rf: f64) -> f64 { rf }
```

Aliases cannot change input order, types or the ABI symbol. Unknown input
names and duplicate host names are errors. To share one library between
several classes, give each method a PascalCase `interface` in its hint,
such as `{"interface":"Stats","result":"nonnegative"}`. The ABI probe
belongs to all classes. Use `discover --interface Stats` or
`build --interface Stats` to select one class. A package with multiple
interfaces must label every included method and select a class explicitly.

The package name `math_kit` gives class `MathKit` and module `math_kit`.
Override both with `--name SampleApi` for `SampleApi` and `sample_api`.
`discover --out math_kit.json --check` compares parsed contracts, ignoring
whitespace and object key order. It never rewrites the file. `build` uses
the same discovery rules and checks each target's emitted C header. Only a
test of the kernel can establish that it writes the promised output layout.

## Parameters

Arguments are ordered pairs of name and type. A `vector` expands to an
immutable slice of f64 values, a pointer followed by an element count.
Native lengths use size_t. Wasm32 lengths and pointers use i32. A `u32` is
a checked unsigned integer. A `u64` is limited to 2^53 − 1 for JS compatibility.
An `f64` is a scalar double. Slices are one
dimensional. Unsupported layouts belong in the host adapter.

| Result | Blood return | Trailing mutable slice (f64 unless specified) |
| --- | --- | --- |
| `"f64"` | f64, including negative values | None |
| `"nonnegative"` | f64, negative values encode errors | None |
| `"scalar"` | i32 status | One value |
| Positive integer k | i32 status | k values |
| Array of unique field names | i32 status | One value per field in declaration order |
| `"length"` | i32 status | One value per element of the first vector |
| `"mask"` | i32 status | One byte per element of the first vector |
| `"rows"` | i32 status | One value per row of the first matrix |
| `"matmul"` | i32 status | Flat row-major matrix product |
| `"windows"` | i32 status | Two values per full window, width from 2 to n |
| `"buffer"` | i32 status | [Caller-specified capacity](#registry-and-batch-kernels) |

For `rows`, start with a flat vector and a u32 column count. Additional
arguments are allowed. For `matmul`, use exactly two flat vectors followed
by their shared u32 dimension k. A length m×k and a length k×n give a flat
length m×n. Both layouts require nonempty matrices, positive dimensions,
complete rows and fewer than 2^28 output elements. Wasm also limits the
total work allocation. Neither layout permits scratch. Kernels must verify
all lengths independently for native callers.

For `mask`, supply a leading vector and a final `mut out: [u8]` in Blood.
Write exactly 0 or 1 to every lane on success. The generated API returns
an owned NumPy boolean array or a Uint8Array in JS. A compiled array view
can use `like.x` for the first vector x. Scratch space and reusable double
destinations are unavailable for this result type.

For `windows`, pass exactly one vector and a u32 width. Python returns an
array of shape (n − width + 1, 2). JS returns an interleaved Float64Array.
For `scratch: true`, the kernel receives the larger of the result size and
the first vector's length. It writes valid results at the start. The host
copies only that prefix. The slice's logical length is exact even if the
retained allocation is larger.

## Return codes

A buffered kernel must initialize every output slot it promises before
returning 1. With `declines: true`, zero means the kernel explicitly declines
the input, as in NanuQuant's default daily report. Otherwise zero is an error.
The error codes −1, −2 and −3 are reserved for size, range and domain errors.
Other unexpected status codes fail the call. A direct `nonnegative` result
can use the same three negative codes. A valid negative result belongs in
`f64` or a buffered output.

The native loader checks C declarations against the expected signature
before binding each function and checks the Blood trap record after calls.
The header must be generated with the binary. It cannot establish the
identity of an arbitrary shared library. Wasm requires an import-free
module, exported memory, constructors, allocator and deallocator. The
loader checks method arities and any declared version probe. Arity alone
cannot verify parameter types. Rebuild and run conformance tests on every
compiler or kernel change. A trapped Wasm instance must be replaced.

## Memory

- Native code borrows aligned C-contiguous NumPy float64 data until return. Other real numeric vectors are converted. Never modify borrowed data concurrently. The ctypes path retains per-thread scratch until `dispose()` or thread exit. The compiled path allocates temporary storage per call and returns owned results. A prepared NumPy copy has an independent lifetime.
- Each JS factory instantiates a fresh module. Ordinary vectors copy into a shared work allocation. A prepared vector owns a separate Wasm allocation. Reuse it only with its creating instance. Release handles explicitly. The bridge retains live handles until release. Disposal is idempotent and invalidates old handles. The bridge can allocate new buffers after disposal.
- Treat outputs as caller-owned. Wasm views are recreated after possible memory growth. No view into scratch is returned. Fall back or audit with care on large inputs. Passing a prepared Wasm vector to a reference copies its values back into a JS Float64Array.
- Kernels must never retain pointers between calls. Reuse a prepared vector to keep inputs resident or expose a single combined kernel like `nq_report24`. The bridge does not infer which calculations can share work.

## Optional Python array views

`scripts/embed.py --views FILE` adds strict shortcuts for kernels that
initialize every output element. Key the file by contract class and shortcut
name. Each shortcut names an existing method and an output shape. For example,
`{"Dense":{"scan":{"method":"scan","derive":{"width":"x.length"},"output":"flat.x"}}}`
derives a u32 width from the input size and returns a flat array. Use `like.x`
to preserve the shape or `scalar.x` for one value. The generator validates
these declarations against the contract. The caller must check that the kernel
writes the declared number of values for every permitted operation and shape.
Use the ordinary generated methods when the signature does not apply.

An embedded package can use `views._wrap(function)` to route positional
defaults directly to the view of the same name. The original Python callable
handles conversions, other keywords and any declined call. Use this only for
module-level functions whose positional defaults exactly match their views.
A scalar type selector may refer to a u32 argument fixed by `derive`.

On a `like.x` view without kernel scratch, `"out": true` accepts an extra
positional destination or a single `out=` keyword. The wrapper must provide
the same behavior for declined calls. The compiled path accepts exact
writable native C-contiguous float64 arrays of the expected shape and up to
256 elements. It calls the kernel on separate stack storage and copies after
checking success. Inputs can overlap the destination. Every output element
must be initialized on success, just as for the allocating view.

For a library selected through Python's `os.environ`, pass its key to
`_array_views(..., environment=key)`. CPython POSIX builds check the shared
bytes dictionary when available. Set and clear overrides through
`os.environ` or `os.environb`. Direct libc changes do not update those
mappings. Other environments retain the process environment lookup.

## Reference policy

The exported `dispatch(kernel, reference, ...)` helper accepts synchronous
zero-argument callables. The kernel may throw `Unsupported` for a known
eligibility rule. In hybrid mode that is the only exception that selects
the reference. Reference errors propagate. In audit mode a missing reference
or refusal fails the call. The first mismatch reports its field or index.
Each finite value must satisfy
`abs(actual - reference) <= atol + rtol * abs(reference)`.
Use a library-specific adapter for null policy, matching exceptions or
domain-specific tolerances. The [variance example](examples/numpy_variance.py)
illustrates the division of responsibilities.

## Registry and batch kernels

The optional `u64` input represents a nonnegative width or count up to
2^53 − 1. JS converts it to a Wasm i64. Wider identifiers and random
seeds need a dedicated integer interface.

A `buffer` result adds one host-only `layout` argument to the generated
method. The kernel receives an output pointer and its capacity in doubles.
Specify a positive `capacity` and exactly one of the following.

- `length` selects a fixed prefix of the output. Success requires status 1.
- `row_width` in Python or `rowWidth` in JS selects variable rows. A positive
  status encodes the number of complete rows plus one.

The returned record contains the integer `status` and an owned `values` vector.
Nonpositive statuses return no values. The consuming library translates
these codes into its own domain errors. Oversized counts and native traps
fail before any output is exposed. Only the host reads the declared prefix.
The caller must know the kernel's sizing rules. An output buffer is not a
substitute for validating dimensions in the kernel.

An existing, trusted, already initialized WebAssembly.Instance can be passed
to a factory when another adapter owns constructors and auxiliary exports.
The owner must coordinate the instance's lifetime. Module inputs retain
the default fresh-instance behavior.
