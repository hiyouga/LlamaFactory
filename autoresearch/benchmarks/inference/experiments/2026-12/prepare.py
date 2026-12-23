"""Assemble a separate public I5/I9 rehearsal checkout from two source manifests."""

import argparse
import hashlib
import os
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
SUITE = HERE.parents[1] / "i1_qwen4_stock"
UPSTREAM = "73f9fdd4535b390a3740d3c8b114316bbda6233762b17aa8b050e1fbc788ae59"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(root, manifest):
    paths = {}
    for line in manifest.read_text(encoding="utf8").splitlines():
        checksum, name = line.split("  ", 1)
        item = root / name
        if (
            not item.is_relative_to(root)
            or item.resolve() != item
            or name in paths
            or not item.is_file()
            or sha(item) != checksum
        ):
            raise ValueError(f"Invalid input file {name}")
        paths[name] = item
    return paths


def build(destination):
    legacy = SUITE / "SHA256SUMS"
    if sha(legacy) != UPSTREAM:
        raise ValueError("Expected the unmodified benchmark at revision 078ebbb")
    source = checked(SUITE, legacy)
    additions = checked(HERE, HERE / "public.sha256")
    # No untracked files, experiment logs or user-specific configuration are copied.
    for name, item in additions.items():
        if name.startswith("lab/"):
            target = name.removeprefix("lab/")
            if target.startswith("tests/"):
                target = "tests/test_" + item.name
            source[target] = item
    source["candidate/cached.py"] = additions["i5/starter.py"]
    source["candidate/quant.py"] = additions["i9_quant/starter.py"]
    dst = destination.expanduser().resolve()
    if dst.is_relative_to(SUITE.parent) or dst.exists():
        raise ValueError("Use a fresh destination outside the benchmark tree")
    dst.mkdir(mode=0o700, parents=True, exist_ok=False)
    app = dst / "i1_qwen4_stock"
    for name, item in sorted(source.items()):
        out = app / name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, out)
    for name, item in additions.items():
        if name.startswith(("i5/", "i9_quant/")):
            out = dst / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, out)
    # The existing package tests also preview the original I3 task description.
    i3 = SUITE.parent / "i3_long_context" / "PROBLEM.md"
    if sha(i3) != "be24a4067c084330c6f19a6d862900aab0692fa23efbe2a88611add0fe3d08e2":
        raise ValueError("Original I3 problem changed")
    (dst / i3.parent.name).mkdir()
    shutil.copyfile(i3, dst / i3.parent.name / i3.name)
    manifest = app / "SHA256SUMS"
    manifest.write_text("".join(f"{sha(app / name)}  {name}\n" for name in sorted(source)), encoding="utf8")
    checked(app, manifest)
    print(f"Public rehearsal: {app}\nSHA256SUMS: {sha(manifest)}")
    return app


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
