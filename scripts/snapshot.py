"""Refresh pinned, offline generator sources in one or more consumers."""

import argparse
import gzip
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def snapshot():
    files = [
        "LICENSE",
        "NOTICE",
        "scripts/embed.py",
        "blood_bridge/_runtime.c",
        "js/index.mjs",
        "js/index.d.mts",
        "js/policy.mjs",
    ]
    for path in [
        "blood_bridge/*.py",
        "contracts/*.json",
    ]:
        files.extend(p.relative_to(ROOT).as_posix() for p in ROOT.glob(path))
    contracts = sorted((ROOT / "contracts").glob("*.json"))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "blood_bridge",
            *contracts,
            "--out",
            "blood_bridge/adapters",
            "--check",
        ],
        cwd=ROOT,
        check=True,
    )
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name in sorted(files):
            data = (ROOT / name).read_bytes()
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return gzip.compress(blob.getvalue(), mtime=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projects", nargs="+", type=Path)
    options = parser.parse_args()
    archive = snapshot()
    digest = hashlib.sha256(archive).hexdigest()
    for project in options.projects:
        if not project.is_dir():
            raise ValueError(f"Missing consumer {project}")
        vendor = project / "vendor"
        vendor.mkdir(exist_ok=True)
        (vendor / "blood-bridge.tar.gz").write_bytes(archive)
        (vendor / "blood-bridge.sha256").write_text(
            f"{digest}  vendor/blood-bridge.tar.gz\n"
        )
        print(project, digest)
