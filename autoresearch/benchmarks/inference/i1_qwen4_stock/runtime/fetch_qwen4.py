"""Resumable, hash-locked full Qwen4 snapshot. Run on Linux with stdlib Python."""

import concurrent.futures as futures
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request

os.umask(0o077)
from storage import external_root

root = external_root()
src = Path(__file__).resolve().parents[1] / "locks/model.json"


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if digest(src) != "c156766cc28c084ce75b277717c14a8a8d4f1761c0cdd5291250ed386176c212":
    raise ValueError("Wrong pinned manifest")
manifest = json.loads(src.read_text())
files = manifest["files"]
model = root / "models/Qwen4-35B-A3B"
tmp = root / "cache/qwen4-fetch-c93e56b88723"
meta = root / "cache/qwen4-metadata-c93e56b88723"
for folder in [model, tmp, meta]:
    if folder.resolve() != folder:
        raise ValueError("unexpected link")
    folder.mkdir(exist_ok=True)
lock = (tmp / "fetch.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
url = "https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/"
weights = [k for k in files if k.endswith(".safetensors")]


def log(*s):
    print(datetime.datetime.now().astimezone().isoformat(timespec="seconds"), *s, flush=True)


def check(p):
    if p.is_symlink() or p.resolve() != p:
        raise ValueError("unexpected link")
    return p


def verify(p, spec):
    if p.stat().st_size != spec["size"]:
        return False
    if "sha256" in spec:
        return digest(p) == spec["sha256"]
    b = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == spec["git_blob_sha1"]


def publish(p, dest):
    check(dest)
    if dest.exists():
        raise FileExistsError(dest.name)
    p.rename(dest)


for name, spec in files.items():
    if name in weights:
        continue
    dest = check(model / name)
    file = check(meta / name)
    if not dest.exists():
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url + name, timeout=90) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("HTTPS required")
                data = response.read(spec["size"] + 1)
            if len(data) != spec["size"]:
                raise RuntimeError(name)
            with file.open("xb") as f:
                f.write(data)
        if not verify(file, spec):
            raise RuntimeError(name)
        dest.parent.mkdir(exist_ok=True)
        with dest.open("xb") as out:
            out.write(file.read_bytes())
    if not verify(dest, spec):
        raise RuntimeError(name)
if shutil.disk_usage(model).free < sum(files[k]["size"] for k in weights if not (model / k).exists()) + 10 * 2**30:
    raise RuntimeError("Insufficient data space")
log("BEGIN", len(weights), "shards", manifest["revision"])


def transfer(name):
    size = files[name]["size"]
    dest = check(model / name)
    if dest.exists():
        if not verify(dest, files[name]):
            raise ValueError(name + " existing mismatch")
        log("EXISTING VERIFIED", name)
        return
    part = check(tmp / (name + ".part"))
    start = time.monotonic()
    for attempt in range(18):
        pos = part.stat().st_size if part.exists() else 0
        if pos > size:
            raise ValueError("part too long")
        h = hashlib.sha256()
        if pos:
            with part.open("rb") as f:
                for b in iter(lambda: f.read(8 * 2**20), b""):
                    h.update(b)
        if pos < size:
            try:
                req = urllib.request.Request(
                    url + name, headers={"Range": f"bytes={pos}-{size - 1}", "Accept-Encoding": "identity"}
                )
                with urllib.request.urlopen(req, timeout=90) as r:
                    if not r.url.startswith("https://"):
                        raise ValueError("HTTPS required")
                    if r.status == 206:
                        if r.headers.get("Content-Range") != f"bytes {pos}-{size - 1}/{size}":
                            raise ValueError("bad content range")
                    elif pos or r.status != 200:
                        raise ValueError("range unavailable")
                    with part.open("ab") as out:
                        while pos < size:
                            b = r.read(min(4 * 2**20, size - pos))
                            if not b:
                                raise ConnectionError("incomplete")
                            out.write(b)
                            h.update(b)
                            pos += len(b)
                        out.flush()
                        os.fsync(out.fileno())
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                log("RETRY", name, pos, type(exc).__name__, getattr(exc, "code", None))
                time.sleep(min(60, 3 * (attempt + 1)))
                continue
        if h.hexdigest() != files[name]["sha256"]:
            bad = tmp / (name + "." + str(time.time_ns()) + ".unverified")
            publish(part, bad)
            log("MISMATCH retained", bad.name)
            if attempt > 1:
                raise ValueError("digest mismatch")
            continue
        publish(part, dest)
        log("VERIFIED", name, size, "bytes", round(time.monotonic() - start, 1), "s")
        return
    raise RuntimeError(name + " retries exhausted")


with futures.ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool:
    jobs = {pool.submit(transfer, w): w for w in weights}
    failed = []
    for job in futures.as_completed(jobs):
        if job.exception():
            log("ERROR", jobs[job], type(job.exception()).__name__)
            failed.append(jobs[job])
if failed:
    raise RuntimeError("Unfinished " + str(failed))
log("COMPLETE", len(files), "files", sum(v["size"] for v in files.values()), "bytes")
