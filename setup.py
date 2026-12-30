"""Build typed adapters for bundled contracts without embedding a Blood binary."""

from pathlib import Path
import json
import sys

import numpy as np
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildAdapters(build_ext):
    def build_extensions(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from blood_bridge.accelerate import generate

        source = Path(self.build_temp) / "_accelerated.c"
        source.parent.mkdir(parents=True, exist_ok=True)
        specs = [
            json.loads(p.read_text()) for p in sorted(Path("contracts").glob("*.json"))
        ]
        source.write_text(generate(specs))
        self.extensions[0].sources = [str(source)]
        super().build_extensions()


setup(
    cmdclass={"build_ext": BuildAdapters},
    ext_modules=[
        Extension(
            "blood_bridge._accelerated",
            ["blood_bridge/_runtime.c"],
            include_dirs=[np.get_include()],
            libraries=["dl"] if sys.platform == "linux" else [],
            optional=True,
        )
    ],
)
