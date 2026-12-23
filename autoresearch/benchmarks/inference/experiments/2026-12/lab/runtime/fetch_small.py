"""Stage the pinned Qwen3-4B snapshot on an external Linux volume. Dry-run by default."""
import argparse
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request

if __package__:
    from .storage import external_root
else:
    from storage import external_root

MANIFEST = Path(__file__).resolve().parents[1] / "locks/small.json"
PIN = "f3a43a01682f0d8d9c3e1e20a85ea2b56e5d1382d3198380a8da77a484ec4db7"


def locked_snapshot():
    data = MANIFEST.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected small model manifest")
    return json.loads(data)


def checked_file(path):
    if path.is_symlink() or path.resolve() != path or (path.exists() and not path.is_file()):
        raise ValueError(f"unsafe file path: {path.name}")
    return path


def verify(path, spec):
    if checked_file(path).stat().st_size != spec["size"]:
        raise ValueError(f"unexpected byte count: {path.name}")
    with path.open("rb") as src:
        if "sha256" in spec:
            ok = hashlib.file_digest(src, "sha256").hexdigest() == spec["sha256"]
        else:
            digest = hashlib.sha1(b"blob %d\0" % spec["size"] + src.read())
            ok = digest.hexdigest() == spec["git_blob_sha1"]
    if not ok:
        raise ValueError(f"checksum mismatch, inspect before retrying: {path}")


def fetch_file(snapshot, name, cache, model):
    if name not in snapshot["files"] or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("unlisted snapshot file")
    spec = snapshot["files"][name]
    target = checked_file(model / name)
    if target.exists():
        verify(target, spec)
        return
    part = checked_file(cache / (name + ".part"))
    url = f"https://huggingface.co/{snapshot['repo']}/resolve/{snapshot['revision']}/{name}"
    size = spec["size"]
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        if offset > size or (part.exists() and part.stat().st_nlink != 1):
            raise ValueError(f"unexpected partial file: {name}")
        if offset == size:
            break
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-{size - 1}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("HTTPS required")
                if response.status == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                        raise ValueError("unexpected byte range")
                elif offset or response.status != 200:
                    raise ValueError("server did not honor resume request")
                with part.open("ab") as out:
                    while offset < size:
                        chunk = response.read(min(4 * 2**20, size - offset))
                        if not chunk:
                            raise ConnectionError("incomplete response")
                        out.write(chunk)
                        offset += len(chunk)
                    out.flush()
                    os.fsync(out.fileno())
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.IncompleteRead) as exc:
            status = getattr(exc, "code", None)
            if attempt == 3 or (status and status < 500 and status not in (408, 429)):
                raise RuntimeError(f"download failed: {name}, HTTP {status}, resume by rerunning") from None
            time.sleep(2**attempt)
    verify(part, spec)
    # Same data volume. Link creation never replaces a concurrently created target.
    os.link(part, target)
    part.unlink()


def stage(snapshot, base):
    model = base / "models" / snapshot["repo"].split("/")[-1]
    cache = base / "cache" / ("small-fetch-" + snapshot["revision"])
    for folder in (model, cache):
        if folder.resolve() != folder:
            raise ValueError("unexpected directory link")
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with checked_file(cache / "fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.name not in snapshot["files"] for p in model.iterdir()):
            raise ValueError("unlisted files in model directory")
        required = 0
        for name, spec in snapshot["files"].items():
            if not checked_file(model / name).exists():
                part = checked_file(cache / (name + ".part"))
                required += max(0, spec["size"] - (part.stat().st_size if part.exists() else 0))
        if shutil.disk_usage(cache).free < required:
            raise RuntimeError("insufficient data volume space")
        for name in snapshot["files"]:
            fetch_file(snapshot, name, cache, model)
            print(f"Verified {name}", file=sys.stderr, flush=True)
    return model


def main(argv=None):
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--base", default=os.environ.get("I1_BASE", "~/data/rsi-i1"),
                     help="owned data directory on I1_MOUNT (default I1_BASE)")
    arg.add_argument("--download", action="store_true", help="fetch and verify on the Linux data mount")
    args = arg.parse_args(argv)
    snapshot = locked_snapshot()
    report = dict(repo=snapshot["repo"], revision=snapshot["revision"], files=len(snapshot["files"]),
                  bytes=sum(s["size"] for s in snapshot["files"].values()), base=args.base,
                  status="plan")
    if args.download:
        previous_base = os.environ.get("I1_BASE")
        previous_mask = os.umask(0o077)
        try:
            os.environ["I1_BASE"] = args.base
            report.update(model=str(stage(snapshot, external_root())), status="verified")
        finally:
            os.umask(previous_mask)
            if previous_base is None:
                os.environ.pop("I1_BASE", None)
            else:
                os.environ["I1_BASE"] = previous_base
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
