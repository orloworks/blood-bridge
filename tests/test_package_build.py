"""Build real packages through the public command, outside the checkout."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
EXT = ".dylib" if sys.platform == "darwin" else ".so"


def contents(directory):
    return {
        p.relative_to(directory): p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
    }


class PackageBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.tmp / "build"
        self.env = {**os.environ, "PYTHONPATH": str(ROOT)}

    def build(self, *args, error=None):
        result = subprocess.run(
            [sys.executable, "-m", "blood_bridge", "build", *args],
            cwd=self.tmp,
            env=self.env,
            capture_output=True,
            text=True,
        )
        output = result.stdout + result.stderr
        if error is None:
            self.assertEqual(result.returncode, 0, output)
        else:
            self.assertNotEqual(result.returncode, 0, output)
            self.assertIn(error, output)
            self.assertNotIn("Traceback", output)

    def test_external_workspace(self):
        root = self.tmp / "sample workspace"
        lib = root / "lib"
        api = root / "api"
        lib.mkdir(parents=True)
        api.mkdir()
        (root / "workspace.blood").write_text('Workspace { members: ["lib", "api"] }')
        (lib / "package.blood").write_text(
            'Package { name: "mathlib", caps: [], ffi: Ffi { symbols: ["lib_twice"] } }'
        )
        (lib / "lib.blood").write_text(
            "namespace mathlib\npub fn twice(x: f64) -> f64 { x + x }\n"
            '@export("lib_twice")\npub fn other(x: f64) -> f64 { twice(x) }\n'
        )
        (api / "package.blood").write_text(
            'Package { name: "example_api", caps: [], deps: [Dep { name: "mathlib" }],'
            ' ffi: Ffi { symbols: ["example_twice"] } }'
        )
        (api / "export.blood").write_text(
            'namespace example_api\n@export("example_twice")\n'
            "pub fn twice(x: f64) -> f64 { mathlib.twice(x) }\n"
        )
        method = {"symbol": "example_twice", "args": [["x", "f64"]], "result": "f64"}
        spec = {"version": 1, "name": "Sample", "methods": {"twice": method}}
        contract = self.tmp / "sample.json"
        contract.write_text(json.dumps(spec))
        args = [root, "--contract", contract.name, "--offline"]
        self.build(*args, error="--package NAME")
        args += ["--package", "example_api"]
        self.build(
            root,
            "--offline",
            "--package",
            "example_api",
            "--name",
            "Sample",
            "--target",
            "native",
        )
        native = contents(self.out)
        self.assertEqual(json.loads(native[Path("bindings/sample.json")]), spec)
        self.assertEqual(
            set(native),
            {
                Path("sample" + EXT),
                Path("sample.h"),
                Path("bindings/sample.py"),
                Path("bindings/sample.json"),
            },
        )
        self.build(*args, "--target", "wasm")
        files = contents(self.out)
        self.assertEqual({k: files[k] for k in native}, native)
        self.assertEqual(
            set(files) - set(native),
            {
                Path("sample.wasm"),
                Path("bindings/sample.mjs"),
                Path("bindings/sample.d.mts"),
            },
        )
        self.assertFalse((root / "package.lock").exists())
        subprocess.run(
            [
                sys.executable,
                "-c",
                f"from bindings.sample import Sample; assert Sample('sample{EXT}').twice(-3.0)==-6.0",
            ],
            env=self.env,
            cwd=self.out,
            check=True,
        )

    def test_invalid_signatures_leave_outputs_intact(self):
        contract = self.tmp / "dot.json"
        spec = json.loads((ROOT / "contracts/dot.json").read_text())
        spec["methods"]["product"]["args"][0][1] = "u32"
        contract.write_text(json.dumps(spec))
        args = [ROOT / "examples/dot", "--package", "dot", "--contract", contract]
        self.out.mkdir()
        (self.out / "dot.h").write_text("previous build")
        previous = contents(self.out)
        for target in ("native", "wasm"):
            with self.subTest(target=target):
                self.build(
                    *args,
                    "--target",
                    target,
                    error="incompatible declaration for dot_product",
                )
                self.assertEqual(previous, contents(self.out))

    def test_wasm_link_failure_preserves_native_and_bindings(self):
        shutil.copytree(ROOT / "examples/dot", self.tmp, dirs_exist_ok=True)
        self.build("--target", "native")
        previous = contents(self.out)
        self.assertIn(Path("bindings/dot.json"), previous)
        source = self.tmp / "lib.blood"
        source.write_text(
            source.read_text().replace(
                '@export("dot_product")', '@export("dot_changed")'
            )
        )
        self.env["BLOOD_WASM_LD"] = str(self.tmp / "missing-wasm-ld")
        self.build(error="missing-wasm-ld")
        self.assertEqual(previous, contents(self.out))

    def test_missing_and_stale_locks_are_never_rewritten(self):
        root = self.tmp / "simulation"
        shutil.copytree(ROOT / "examples/simulation", root)
        self.env["BLOOD_PKG_CACHE"] = str(self.tmp / "empty-cache")
        args = [
            root,
            "--package",
            "simulation",
            "--contract",
            root / "simulation.json",
            "--offline",
        ]
        lock = root / "package.lock"
        manifest = root / "package.blood"
        original = manifest.read_text()
        pins = lock.read_bytes()
        self.build(*args, error="offline")
        self.assertEqual(lock.read_bytes(), pins)
        lock.unlink()
        self.build(*args, error="package.lock")
        self.assertFalse(lock.exists())
        self.assertEqual(manifest.read_text(), original)
        lock.write_bytes(pins)
        changed = re.sub(r'rev: "[a-f0-9]{40}"', 'rev: "' + "1" * 40 + '"', original)
        self.assertNotEqual(changed, original)
        manifest.write_text(changed)
        self.build(*args, error="package.lock")
        self.assertEqual(lock.read_bytes(), pins)
        self.assertEqual(manifest.read_text(), changed)
        self.assertFalse(self.out.exists())
