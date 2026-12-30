"""Compare the generated adapters on the same library, including owned results."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
from blood_bridge.adapters.dot import Dot

EXT = ".dylib" if sys.platform == "darwin" else ".so"


def package(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bits(value):
    if isinstance(value, dict):
        return tuple((k, bits(v)) for k, v in value.items())
    x = np.asarray(value)
    return type(value), x.dtype, x.shape, x.tobytes()


def measure(control, compiled, args):
    expected = bits(control(*args))

    def batch(fn, count):
        start = perf_counter_ns()
        for _ in range(count):
            value = fn(*args)
        elapsed = (perf_counter_ns() - start) / count
        if bits(value) != expected:
            raise AssertionError("Control and compiled result differ")
        return elapsed

    calls = {"control": control, "compiled": compiled}
    samples = {k: [] for k in calls}
    reps = {}
    for k, fn in calls.items():
        batch(fn, 1)
        reps[k] = max(1, min(12000, round(800000 / max(1, batch(fn, 4)))))
    for i in range(14):
        for k in list(calls)[:: (-1 if i % 2 else 1)]:
            ns = batch(calls[k], reps[k])
            if i >= 3:
                samples[k].append(ns)
    times = {k: median(v) for k, v in samples.items()}
    return dict(
        median_ns=times,
        samples_ns=samples,
        reps=reps,
        ratio=times["control"] / times["compiled"],
        identical=True,
    )


def main(args):
    stats = args.stats.resolve()
    nq_dir = args.nanuquant.resolve()
    sys.path.insert(0, str(stats))
    from bindings.blood_stats import Stats, Learning

    nq = package("current_nq", nq_dir / "nanuquant_blood.py")
    old = (
        package("old_nq", args.before_nanuquant.resolve() / "nanuquant_blood.py")
        if args.before_nanuquant
        else None
    )

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    if old and digest(old._lib._name) != digest(nq._lib._name):
        raise ValueError("NanuQuant binaries differ")
    lib = stats / "build" / ("stats" + EXT)
    adapters = {}
    for cls, path in [
        (Dot, Path("build") / ("dot" + EXT)),
        (Stats, lib),
        (Learning, lib),
    ]:
        adapters[cls.__name__] = (cls(path, accelerated=False), cls(path))
    adapters["NanuQuant"] = (
        type(nq._bridge)(
            nq._lib._name, header=nq_dir / "nanuquant.h", accelerated=False
        ),
        nq._bridge,
    )
    data = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        seed=args.seed,
        builds={},
        results=[],
    )
    for group, (before, after) in adapters.items():
        if not after._fast or set(after._fast) != set(after._ops) or before._fast:
            raise RuntimeError(f"Missing {group} accelerator or bad control")
        data["builds"][group] = [
            digest(after.library._name),
            digest(after._extension.__file__),
        ]
    sizes = [8, 32, 128, 512, 4096, 65536, 1048576]
    for n in sizes[::-1] if args.reverse else sizes:
        rng = np.random.default_rng([n, args.seed])
        # Keep compounded wealth distinguishable from zero over a million steps.
        x, y = rng.integers(-1024, 1025, (2, n)) / 262144.0
        x[:4] = [0.015625, -0.015625, 0.0078125, -0.00390625]
        two = np.array([1.0, 2.0])
        empty = np.empty(0)

        def layout(count):
            return {"length": count, "capacity": count}

        cases = {
            "Dot": {"product": (x, y)},
            "Stats": {
                "variance": (x,),
                "describe": (x,),
                "pair": (x, y),
                "quantile": (x, 0.25),
                "rolling": (x, 4),
                "normal_ppf": (x + 0.5,),
            },
            "Learning": {
                "affine": (x, two, two, 0),
                "normalize": (x, 2, 1),
                "linear": (x, two, two[:1], layout(n // 2)),
                "regression": (x, y),
            },
            "NanuQuant": {
                "metrics": (x, n, 0, layout(5)),
                "compute": (x, empty, 6, 252, 0, 0.0, layout(1)),
                "report24": (x,),
            },
        }
        if old:
            cases["NanuQuantPublic"] = {
                k: (x,)
                for k in ("batch_metrics", "sharpe", "comp", "cumulative_returns")
            }
        for group, methods in cases.items():
            before, after = adapters.get(group, (old, nq))
            for name, params in methods.items():
                if group in adapters and after._fast[name](*params) is NotImplemented:
                    raise AssertionError(f"Missed fast path for {name}")
                result = measure(getattr(before, name), getattr(after, name), params)
                data["results"].append(
                    dict(
                        group=group,
                        name=name,
                        n=n,
                        input_sha256=hashlib.sha256(x).hexdigest(),
                        **result,
                    )
                )
        print(n, "verified", flush=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stats", type=Path, default=Path("../blood-stats"))
    parser.add_argument(
        "--nanuquant", type=Path, default=Path("../nanuquant-blood/dist")
    )
    parser.add_argument("--before-nanuquant", type=Path)
    parser.add_argument("--seed", type=int, default=8127)
    parser.add_argument("--reverse", action="store_true")
    main(parser.parse_args())
