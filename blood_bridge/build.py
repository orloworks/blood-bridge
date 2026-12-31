"""Compile a trusted Blood package and stage its matching host bindings."""

import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from .native import check_header


def compile_package(args, spec, bindings):
    root = args.root.resolve()
    if (root / "workspace.blood").is_file():
        if not args.package:
            raise ValueError("Specify --package NAME for a workspace")
    elif not (root / "package.blood").is_file():
        raise ValueError(f"Expected package.blood or workspace.blood in {root}")
    if args.package is not None and not re.fullmatch(
        r"[a-zA-Z_][a-zA-Z_0-9-]*(?:\.[a-zA-Z_][a-zA-Z_0-9-]*)*", args.package
    ):
        raise ValueError("Invalid Blood package name")

    selected = [args.package] if args.package else []
    compiler = os.environ.get("BLOOD") or "blood"
    if os.path.dirname(compiler):
        compiler = os.path.abspath(compiler)

    def blood(*command):
        subprocess.run([compiler, *command], cwd=root, check=True)

    # Fetch may populate a cold cache from existing pins. Blood rejects a
    # missing or stale lock and owns all dependency and capability decisions.
    if (root / "package.lock").is_file():
        blood("pkg", "fetch", *(["--offline"] if args.offline else []))
    blood("check", *selected, "--frozen")
    if args.test:
        blood("test", *selected, "--release", "--frozen")

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    name = args.contract.stem
    targets = ("native", "wasm") if args.target == "both" else (args.target,)
    # Publish only the requested files, after every build and signature check.
    with TemporaryDirectory(dir=output, prefix=".blood-bridge-") as tmp:
        stage = Path(tmp)
        (stage / "bindings").mkdir()
        artifacts = []
        for target in targets:
            native = target == "native"
            if native:
                ext = {"darwin": ".dylib", "linux": ".so"}.get(sys.platform)
                if not ext:
                    raise ValueError(f"Unsupported native platform {sys.platform}")
                flags = []
                modules = (".py",)
            else:
                ext = ".wasm"
                flags = ["--target", "wasm32-unknown-unknown"]
                modules = (".mjs", ".d.mts")
            binary = stage / (name + ext)
            header = stage / (name + (".h" if native else ".wasm.h"))
            blood(
                "build",
                *selected,
                "--frozen",
                "--release",
                "--opt",
                "3",
                "--lto",
                "thin",
                "--emit",
                "cdylib",
                *flags,
                "--emit-header",
                header,
                "-o",
                binary,
            )
            check_header(header.read_text(), spec, native=native)
            artifacts.append(binary)
            if native:
                artifacts.append(header)
            # Keep Python modules away from name.so, which Python on Linux
            # would otherwise try to import as a CPython extension.
            for suffix in modules:
                module = stage / "bindings" / (name + suffix)
                module.write_text(bindings[suffix])
                artifacts.append(module)

        (output / "bindings").mkdir(exist_ok=True)
        for path in artifacts:
            destination = output / path.relative_to(stage)
            if destination.is_dir():
                raise IsADirectoryError(f"Expected an output file at {destination}")
            if not path.stat().st_size:
                raise ValueError(f"Empty build output for {path.name}")
        for path in artifacts:
            path.replace(output / path.relative_to(stage))
    print(f"Built {name} ({args.target}) in {output}")
