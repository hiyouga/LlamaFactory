"""Verify the task checkout before deployment, without importing model or agent code."""

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(expected=None, root=ROOT):
    manifest = root / "SHA256SUMS"
    actual = digest(manifest)
    if expected is not None and actual != expected:
        raise ValueError("Different I1 release manifests")
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        path = root / name
        if (
            name in seen
            or not path.is_file()
            or path.resolve() != path
            or not path.is_relative_to(root)
            or digest(path) != checksum
        ):
            raise ValueError(f"Missing, changed or unsafe file: {name}")
        seen.add(name)
    if not {"bench.py", "spec/suite.json", "runtime/qwen4_engine.py", "locks/model.json"} <= seen:
        raise ValueError("Incomplete release manifest")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", help="Expected SHA-256 of SHA256SUMS from a trusted checkout")
    print(check(parser.parse_args().sha256))
