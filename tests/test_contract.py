import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from blood_bridge.__main__ import generate, main, unique
from blood_bridge.contract import validate


class Contracts(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(Path("contracts/dot.json").read_text())
        self.op = self.spec["methods"]["product"]

    def test_reject_bad_specs(self):
        for change in [
            {"args": [["x", "str"]]},
            {"args": [["x", "vector"], ["x", "vector"]]},
            {"args": [["for", "vector"]]},
            {"result": []},
            {"result": True},
            {"result": "nonnegative"},
            {"result": "windows"},
            {"result": "rows"},
            {"result": "matmul"},
            {"result": ["x", "x"]},
            {"symbol": "b();"},
            {"symbol": "dot_abi"},
            {"typo": True},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                generate({**self.spec, "methods": {"product": {**self.op, **change}}})

    def test_reserved_names(self):
        for name in ("prepare", "then", "_call", "one/../two", "1"):
            with self.assertRaises(ValueError):
                validate({**self.spec, "methods": {name: self.op}})
        with self.assertRaises(ValueError):
            validate(
                {
                    **self.spec,
                    "methods": {"ab1": self.op, "ab_1": {**self.op, "symbol": "abc"}},
                }
            )

    def test_duplicate_json_key(self):
        with self.assertRaises(ValueError):
            json.loads('{"name":1,"name":2}', object_pairs_hook=unique)

    def test_stale_files(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["blood-bridge", "contracts/dot.json", "--out", d]
            with patch("sys.argv", argv):
                main()
            with patch("sys.argv", argv + ["--check"]):
                main()
            (Path(d) / "dot.py").write_text("stale")
            with (
                patch("sys.argv", argv + ["--check"]),
                patch("sys.stderr"),
                self.assertRaises(SystemExit) as raised,
            ):
                main()
            self.assertEqual(raised.exception.code, 2)
