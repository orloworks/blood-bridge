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

    def invoke(self, *args, error=None, verb="discover"):
        result = subprocess.run(
            [sys.executable, "-m", "blood_bridge", verb, "--offline", *args],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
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
