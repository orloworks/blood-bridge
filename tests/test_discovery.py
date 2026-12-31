"""Discover checked Blood exports from a clean consumer directory."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from blood_bridge.discovery import discover


ROOT = Path(__file__).resolve().parents[1]


class Discovery(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "package.blood").write_text(
            'Package { name: "math_kit", caps: [], ffi: Ffi { symbols: ["mk_*"] } }'
        )
        self.src = self.root / "lib.blood"
        self.env = {**os.environ, "PYTHONPATH": str(ROOT)}

    def invoke(self, *args, error=None, verb="discover"):
        result = subprocess.run(
            [sys.executable, "-m", "blood_bridge", verb, "--offline", *args],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
        )
        if error:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(error, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(result.stdout, "")
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_exports_aliases_hints_and_drift(self):
        self.src.write_text("""namespace different_name
/// A pub fn with @export("mk_fake") in prose.
pub fn helper(x: f64) -> f64 { x }
@export("mk_version")
pub fn abi_version() -> i32 { 3 }
@export("mk_scale")
pub fn scale(
    x: [f64],
    n: u32,
    seed: u64,
    k: f64,
) -> f64 { k }
/// @bridge {"result":"mask"}
@export("mk_test")
pub fn is_good(x: [f64], mut out: [u8]) -> i32 { 1 }
/// @bridge {"result":"nonnegative"}
@export("mk_norm") pub fn norm(x:f64)->f64 { x * x }
/// @bridge skip
@export("mk_hidden")
pub fn hidden(x: i32) -> i32 { x }
""")
        expected = {
            "version": 1,
            "name": "MathKit",
            "abi": ["mk_version", 3],
            "methods": {
                "scale": {
                    "symbol": "mk_scale",
                    "args": [
                        ["x", "vector"],
                        ["n", "u32"],
                        ["seed", "u64"],
                        ["k", "f64"],
                    ],
                    "result": "f64",
                },
                "is_good": {
                    "symbol": "mk_test",
                    "args": [["x", "vector"]],
                    "result": "mask",
                },
                "norm": {
                    "symbol": "mk_norm",
                    "args": [["x", "f64"]],
                    "result": "nonnegative",
                },
            },
        }
        stdout = self.invoke()
        self.assertEqual(json.loads(stdout), expected)
        self.assertFalse((self.root / "build").exists())
        path = self.root / "spec" / "math_kit.json"
        self.invoke("--out", path)
        self.assertEqual(path.read_text(), stdout)
        path.write_text(json.dumps(expected, sort_keys=True))
        previous = path.read_bytes()
        self.invoke("--out", path, "--check")
        self.src.write_text(self.src.read_text().replace("mk_norm", "mk_changed"))
        self.invoke("--out", path, "--check", error="Stale contract")
        self.assertEqual(path.read_bytes(), previous)

    def test_many_exports_across_batches(self):
        self.src.write_text(
            "namespace math_kit\n"
            + "".join(
                f'@export("mk_{i}")\npub fn value_{i}(x: f64) -> f64 {{ x }}\n'
                for i in range(65)
            )
        )
        methods = json.loads(self.invoke())["methods"]
        self.assertEqual(
            {key: value["symbol"] for key, value in methods.items()},
            {f"value_{i}": f"mk_{i}" for i in range(65)},
        )

    def test_ambiguous_or_invalid_hints_preserve_outputs(self):
        path = self.root / "api.json"
        path.write_text("previous")
        source = """namespace math_kit
%s
@export("mk_run")
pub fn run(x: [f64], mut out: [f64]) -> i32 { 1 }
"""
        for hint, message in [
            ("", "Output layout required"),
            ('/// @bridge {"result":"mask"}', "byte output"),
            ('/// @bridge {"result":"scalar","result":1}', "Duplicate JSON key"),
            ('/// @bridge {"symbol":"override"}', "Expected @bridge metadata"),
            ("/// @bridge skip", "No public @export methods"),
        ]:
            with self.subTest(hint=hint):
                self.src.write_text(source % hint)
                self.invoke("--out", path, error=message)
                self.assertEqual(path.read_text(), "previous")
        self.src.write_text(source % "")
        self.invoke(error="math_kit.run", verb="build")
        self.assertFalse((self.root / "build").exists())

    def test_shared_abi_and_host_names(self):
        self.src.write_text("""namespace math_kit
@export("mk_version")
pub fn abi() -> i32 { 2 }
/// @bridge {"interface":"Scale","name":"run","rename":{"k":"factor"}}
@export("mk_scale")
pub fn apply(k: f64) -> f64 { k }
/// @bridge {"interface":"Square","name":"run"}
@export("mk_square")
pub fn square(x: f64) -> f64 { x * x }
""")
        self.invoke(error="Select --interface")
        self.invoke("--interface", "Unknown", error="Scale, Square")
        scale, square = [
            json.loads(self.invoke("--interface", name)) for name in ("Scale", "Square")
        ]
        for spec, symbol, arg in [
            (scale, "mk_scale", "factor"),
            (square, "mk_square", "x"),
        ]:
            self.assertEqual(spec["abi"], ["mk_version", 2])
            self.assertEqual(
                spec["methods"],
                {"run": {"symbol": symbol, "args": [[arg, "f64"]], "result": "f64"}},
            )

        out = self.root / "embedded"
        cmd = [
            sys.executable,
            ROOT / "scripts/embed.py",
            "Scale",
            out,
            "--also",
            "Square",
            "--discover",
            self.root,
        ]
        subprocess.run(cmd, cwd=self.root, env=self.env, check=True)
        self.assertEqual(json.loads((out / "adapter.json").read_text()), scale)
        self.assertEqual(json.loads((out / "square.json").read_text()), square)
        header = self.root / "incomplete.h"
        header.write_text(
            "extern int32_t mk_version(void);\nextern double mk_scale(double x);\n"
        )
        (out / "adapter.py").write_text("previous")
        failed = subprocess.run(
            [*cmd, "--wasm-header", header],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("incompatible declaration for mk_square", failed.stderr)
        self.assertEqual((out / "adapter.py").read_text(), "previous")

    def test_invalid_aliases_and_partial_grouping(self):
        for hint, error in [
            ('{"rename":{"typo":"factor"}}', "declared input names"),
            ('{"rename":{"x":"y"}}', "Invalid parameter"),
            ('{"name":"class"}', "Invalid name"),
            ('{"interface":"Other"}', "all methods or none"),
        ]:
            with self.subTest(hint=hint):
                self.src.write_text(
                    """namespace math_kit
/// @bridge %s
@export("mk_one")
pub fn one(x: f64, y: f64) -> f64 { x + y }
@export("mk_two")
pub fn two(x: f64) -> f64 { x }
"""
                    % hint
                )
                self.invoke(error=error)

    def test_dynamic_abi_is_never_evaluated(self):
        self.src.write_text("""namespace math_kit
@export("mk_abi")
pub fn abi() -> i32 { 1 + 2 }
@export("mk_run")
pub fn run(x: f64) -> f64 { x }
""")
        self.invoke(error="literal ABI version")

    def test_incomplete_compiler_answers_fail_closed(self):
        package = Mock()
        package.name = "math_kit"
        entry = dict(
            kind="fn",
            visibility="pub",
            name="math_kit.norm",
            file="lib.blood",
            sig="pub fn math_kit.norm(x: f64) -> f64",
        )
        for reply, message in [
            ([dict(skipped=1, sigs=[entry])], "Incomplete Blood signature map"),
            (
                [dict(skipped=0, sigs=[entry]), dict(ok=True, items=[])],
                "Incomplete Blood definitions",
            ),
        ]:
            package.query.side_effect = reply
            with self.assertRaisesRegex(ValueError, message):
                discover(package)
