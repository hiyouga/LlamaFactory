"""Keep model downloads, environments and results on an external Linux mount."""

import os
import subprocess
from pathlib import Path


def external_root():
    root = Path(os.environ.get("I1_BASE", "~/data/rsi-i1")).expanduser().resolve(strict=True)
    mount = Path(os.environ.get("I1_MOUNT", "/srv/data")).resolve(strict=True)
    actual = subprocess.check_output(["findmnt", "-nro", "TARGET", "-T", root], text=True).strip()
    if (
        mount == Path("/")
        or not root.is_relative_to(mount)
        or root == mount
        or actual != str(mount)
        or root.stat().st_uid != os.getuid()
    ):
        raise RuntimeError("Expected an owned I1_BASE directory on the I1_MOUNT data volume")
    for child in ("envs", "models", "cache", "tmp", "runs"):
        path = root / child
        if path.is_symlink():
            raise RuntimeError(f"Unexpected symlink: {path}")
    return root


if __name__ == "__main__":
    print(external_root())
