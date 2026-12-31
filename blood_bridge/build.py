"""Compile a trusted Blood package and stage its matching host bindings."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from .native import check_header


PACKAGE_NAME = re.compile(r"[a-zA-Z_][a-zA-Z_0-9-]*(?:\.[a-zA-Z_][a-zA-Z_0-9-]*)*")


class BloodPackage:
    def __init__(self, root, name, offline):
        self.root = root.resolve()
        self.name = name
        if (self.root / "workspace.blood").is_file():
            if not name:
                raise ValueError("Specify --package NAME for a workspace")
        elif not (self.root / "package.blood").is_file():
            raise ValueError(
                f"Expected package.blood or workspace.blood in {self.root}"
            )
        if name is not None and not PACKAGE_NAME.fullmatch(name):
            raise ValueError("Invalid Blood package name")
        self.compiler = os.environ.get("BLOOD") or "blood"
        if os.path.dirname(self.compiler):
            self.compiler = os.path.abspath(self.compiler)
        self.offline = offline

    def run(self, *command):
        # Keep stdout available for a machine-readable discovery result.
        subprocess.run(
            [self.compiler, *command], cwd=self.root, check=True, stdout=sys.stderr
        )

    def check(self):
        if (self.root / "package.lock").is_file():
            self.run("pkg", "fetch", *(["--offline"] if self.offline else []))
        if self.name:
            self.run("check", self.name, "--frozen")
            return

        # A namespace need not match its package. Standalone check lists
        # pinned dependencies too, so ask Blood which candidate owns ".".
        checked = self.query("check")
        names = checked.get("packages")
        if (
            not checked.get("ok")
            or not isinstance(names, list)
            or not all(
                isinstance(name, str) and PACKAGE_NAME.fullmatch(name) for name in names
            )
        ):
            raise ValueError("Invalid Blood package list")
        for name in names:
            if len(names) > 1:
                source = self.query("pkg", "info", name).get("source")
                if (
                    not isinstance(source, dict)
                    or source.get("kind") != "workspace"
                    or source.get("path") != "."
                ):
                    continue
            self.name = name
            return
        raise ValueError("Cannot identify the root package. Specify --package NAME")

    def query(self, *command):
        result = subprocess.run(
            [self.compiler, *command, "--frozen", "--json"],
            cwd=self.root,
            text=True,
            stdout=subprocess.PIPE,
        )
        if result.returncode:
            sys.stderr.write(result.stdout)
            result.check_returncode()
        data = json.loads(result.stdout)
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected response from blood {command[0]}")
        return data


def compile_package(package, args, name, spec, bindings, *, inferred):
    if args.test:
        package.run("test", package.name, "--release", "--frozen")

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    targets = ("native", "wasm") if args.target == "both" else (args.target,)
    # Publish only the requested files, after every build and signature check.
    with TemporaryDirectory(dir=output, prefix=".blood-bridge-") as tmp:
        stage = Path(tmp)
        (stage / "bindings").mkdir()
        artifacts = []
        if inferred:
            snapshot = stage / "bindings" / (name + ".json")
            snapshot.write_text(json.dumps(spec, indent=2) + "\n")
            artifacts.append(snapshot)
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
            package.run(
                "build",
                package.name,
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
