"""Public I1 development replay. Run on an idle Linux GPU, never on official inputs."""

import argparse
import contextlib
import datetime
import json
import os
import select
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import median


T = Path(__file__).resolve().parent
APP = T.parents[2] / "i1_qwen4_stock"
sys.path[:0] = [str(APP), str(APP / "runtime")]
from runner.core import TURNS, read, require, sha, strict, validate
from runner.i1 import check_ph
from runner.isolated import IMAGE, Meter, output
from runner.release import extract
from verify_bundle import check


manifest = "73f9fdd4535b390a3740d3c8b114316bbda6233762b17aa8b050e1fbc788ae59"
from storage import external_root


limit = 32_000_000_000
now = time.monotonic


def iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def save(p, v):
    tmp = p.with_suffix("." + uuid.uuid4().hex + ".new")
    tmp.write_text(json.dumps(v, ensure_ascii=False, allow_nan=False, indent=2))
    os.replace(tmp, p)


loglock = threading.Lock()


def event(stage, **v):
    with loglock:
        y = dict(at=iso(), stage=stage, **v)
        print(json.dumps(y, ensure_ascii=False, allow_nan=False), flush=True)
        with (D / "events.jsonl").open("a") as f:
            print(json.dumps(y, ensure_ascii=False, allow_nan=False), file=f, flush=True)


def preflight():
    require(D.parent == R / "runs" and D.owner() == R.owner(), "storage")
    require(shutil.disk_usage(D).free > 20_000_000_000, "free space")
    check(manifest)
    validate()
    if REF:
        require(
            sha(REF / "freeze.json") == freeze
            and sha(REF / "trace.json") == read(REF / "freeze.json")["sha256"]["trace.json"],
            "reference",
        )
        require(
            len(rows) == 8 and sum(len(r["continuation"]) for r in rows) == 484,
            "expected 484-position development trace",
        )
        require(rows == extract(read(REF.parent / "ph.json"), 248320), "PH trace")
    for k, v in read(APP / "locks/model.json")["files"].items():
        require((WEIGHTS / k).stat().st_size == v["size"], "shard size")
    require(
        output("nvidia-smi", "--id=" + str(GPU), "--query-gpu=name", "--format=csv,noheader")
        == "NVIDIA GeForce RTX 5090",
        "card",
    )


def mem():
    return int(
        next(
            s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:")
        ).split()[1]
    )


def busy():
    return (
        bool(
            output(
                "nvidia-smi", "--id=" + str(GPU), "--query-compute-apps=pid", "--format=csv,noheader,nounits"
            )
        )
        or mem() < 155 * 1024**2
    )


class Deadline(Exception):
    pass


class Rejected(Exception):
    pass


class EnvironmentFault(Exception):
    pass


class Clock:
    def __init__(self, t):
        self.end = t

    def left(self):
        return self.end - now()

    def check(self):
        if self.left() <= 0 or (D / "STOP").exists():
            raise Deadline("end of trial")


class Pipe:
    def __init__(self, kind, clock, folder, engine=None):
        self.clock = clock
        self.kind = kind
        self.folder = folder
        self.meter = None
        self.proc = None
        self.reserved = 0
        self.name = "i1-" + uuid.uuid4().hex + "-" + kind
        self.uid = output("nvidia-smi", "--id=" + str(GPU), "--query-gpu=uuid", "--format=csv,noheader")
        mounts = [
            (R / "envs/i1", "/rsi/envs/i1"),
            (WEIGHTS, "/weights"),
            (APP / "locks/model.json", "/task/model.json"),
            (T / (kind + ".py"), "/task/main.py"),
        ]
        gpu = engine is not None
        flags = [
            "docker",
            "run",
            "--name",
            self.name,
            "--label",
            "i1run=" + D.name,
            "--init",
            "-i",
            "--rm",
            "--pull=never",
            "--log-driver=none",
            "--read-only",
            "--network=none",
            "--pids-limit=320",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--shm-size=1g",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=3g",
            "--cpus=8" if gpu else "--cpus=2",
        ]
        cap = "192g" if gpu else "8g"
        flags += ["--memory=" + cap, "--memory-swap=" + cap]
        if gpu:
            mounts.append((engine, "/submission/engine.py"))
            flags += ["--gpus", "device=" + self.uid]
            if not REF:
                require(
                    sha(engine) == "036749d4b2ecc3bf60987240a906ff21091522e78fcbf11950ff02f6045fa3fe"
                    and engine == T / "engines/base.py",
                    "trusted baseline only",
                )
                mounts.append((APP, "/release"))
                flags += ["--mount", f"type=bind,src={folder},dst=/author"]
        else:
            mounts.append((APP, "/release"))
            if REF:
                mounts.append((REF, "/ref"))
                flags += ["-e", "I1_REFERENCE_SHA256=" + freeze]
        for src, dst in mounts:
            require(
                src.resolve(strict=True) == src
                and (src.is_relative_to(R) or src.is_relative_to(T) or src.is_relative_to(APP))
                and "," not in str(src),
                "unexpected mount",
            )
            flags += ["--mount", f"type=bind,src={src},dst={dst},readonly"]
        env = {
            "OMP_NUM_THREADS": "8" if gpu else "2",
            "MKL_NUM_THREADS": "8" if gpu else "2",
            "RSI_RUN": "/tmp",
            "HOST_MODEL_DIR": "/weights",
            "HOME": "/tmp",
            "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
            "HF_HUB_OFFLINE": "1",
            "USE_HUB_KERNELS": "0",
            "HF_HOME": "/tmp/hf",
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_CACHE_PATH": "/tmp/cuda",
            "TORCH_HOME": "/tmp/torch",
            "TRITON_CACHE_DIR": "/tmp/triton",
        }
        for k, v in env.items():
            flags += ["-e", k + "=" + v]
        flags += [IMAGE, "/rsi/envs/i1/bin/python", "-IBu", "/task/main.py"]
        if gpu and not REF:
            flags.append("--trusted")
        self.flags = flags
        self.gpu = gpu
        self.err = folder / (kind + ".log")
        save(folder / (kind + "-command.json"), flags)

    def start(self):
        self.clock.check()
        if self.gpu:
            if busy():
                raise EnvironmentFault("busy or insufficient memory")
            self.meter = Meter(self.uid)
        with self.err.open("ab") as f:
            self.proc = subprocess.Popen(
                self.flags, stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=f, bufsize=0
            )
        if self.gpu:
            for _ in range(40):
                time.sleep(0.15)
                try:
                    pid = int(
                        subprocess.check_output(
                            ["docker", "inspect", "-f", "{{.State.Pid}}", self.name],
                            text=True,
                            stderr=subprocess.DEVNULL,
                            timeout=3,
                        )
                    )
                    if pid <= 0:
                        continue
                    path = Path("/sys/fs/cgroup") / Path(f"/proc/{pid}/cgroup").read_text().split("::")[
                        -1
                    ].strip().lstrip("/")
                    require(
                        (path / "memory.max").read_text().strip() == str(192 * 2**30)
                        and (path / "memory.swap.max").read_text().strip() == "0",
                        "cgroup",
                    )
                    self.meter.cg = path
                    break
                except (ValueError, OSError, subprocess.SubprocessError):
                    pass
            if not self.meter.cg:
                raise EnvironmentFault("GPU cgroup not observed")
        v = self.receive(900)
        require(v["ready"] is True, "start")
        return v

    def check(self):
        self.clock.check()
        if self.meter:
            if self.meter.foreign or self.meter.error:
                raise EnvironmentFault("GPU contention or monitor error")
            if max(self.reserved, self.meter.samples[-1][1] if self.meter.samples else 0) >= limit:
                raise Rejected("whole GPU peak >= 32GB")

    def send(self, data, raw=b""):
        self.check()
        v = (json.dumps(data, ensure_ascii=True, allow_nan=False) + "\n").encode()
        for a in (v, raw):
            b = memoryview(a)
            while b:
                self.check()
                if not select.select([], [self.proc.stdin], [], 1)[1]:
                    continue
                k = os.write(self.proc.stdin.fileno(), b[:65536])
                b = b[k:]

    def receive(self, secs=180, size=None):
        end = now() + secs
        buf = bytearray()
        while True:
            self.check()
            if now() > end:
                raise TimeoutError("timeout " + self.kind)
            if not select.select([self.proc.stdout], [], [], 0.6)[0]:
                if self.gpu and mem() < 28 * 1024**2:
                    raise EnvironmentFault("RAM low")
                continue
            part = os.read(self.proc.stdout.fileno(), min(131072, size - len(buf)) if size else 1)
            if not part:
                raise RuntimeError(self.kind + " pipe ended")
            buf.extend(part)
            if size:
                if len(buf) == size:
                    return buf
            else:
                if len(buf) > 250000:
                    raise ValueError("wire length")
                if part == b"\n":
                    return strict(buf)

    def ask(self, msg, raw=b""):
        self.send(msg, raw)
        return self.receive()

    def close(self, ok=False):
        try:
            if self.proc and self.proc.poll() is None and ok:
                self.send("close" if self.gpu else ["close", None])
                if self.gpu:
                    self.reserved = self.receive(10)["reserved"]
        except Exception:
            ok = False
        if self.meter:
            self.meter.stop.set()
        if self.proc:
            with contextlib.suppress(Exception):
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=12 if ok else 0.3)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    subprocess.run(["docker", "stop", "-t", "3", self.name], capture_output=True, timeout=12)
                with contextlib.suppress(Exception):
                    self.proc.wait(6)
                if self.proc.poll() is None:
                    self.proc.kill()
        if self.meter:
            m = self.meter.finish()
            save(self.folder / "samples.json", m.pop("samples_ns_bytes"))
            m.update(reserved=self.reserved, exit_code=self.proc.poll() if self.proc else None)
            m["gpu_peak_bytes"] = max(m["gpu_peak_bytes"], self.reserved)
            save(self.folder / "gpu.json", m)
            return m


def run_ph(g, ref, folder, clock):
    calls = []
    errors = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            try:
                require(
                    self.path == "/v1/chat/completions"
                    and not self.headers.get("Origin")
                    and self.headers.get("Content-Type") == "application/json",
                    "request",
                )
                size = int(self.headers["Content-Length"])
                require(0 < size < 140000 and len(calls) < 8, "size")
                req = strict(self.rfile.read(size))
                i = len(calls)
                require(
                    [m for m in req["messages"] if m["role"] == "user"][-1]["content"]
                    == TURNS[i // 2][2]["prompt"],
                    "public prompt",
                )
                x = ref.ask(["render", req])
                require(type(x) == list and x, "prefix")
                if not i % 2 and (i == 0 or TURNS[i // 2][0] != TURNS[i // 2 - 1][0]):
                    require(g.ask("reset") is True, "reset")
                path = []
                start = now()
                for j in range(1024):
                    if now() - start > 177:
                        raise Rejected("PH timeout")
                    t, done, _, _, _, _ = step(g, ref, x if not j else [path[-1]], not j, None)
                    path.append(t)
                    if done:
                        break
                if not done:
                    raise Rejected("PH EOS not reached")
                msg = ref.ask(["parse", path])
                require("error" not in msg, "tool format")
                data = dict(choices=[dict(index=0, message=msg)], i1_trace=dict(prefix=x, continuation=path))
                calls.append((len(x), len(path)))
                b = json.dumps(data, allow_nan=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            except Exception as e:
                errors.append(e)
                with contextlib.suppress(Exception):
                    self.send_error(400)

    env = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", HOME=str(folder), TMPDIR=str(folder), I1_PH_CORE=str(PH))
    with HTTPServer(("127.0.0.1", 0), H) as http:
        th = threading.Thread(target=http.serve_forever, daemon=True)
        th.start()
        try:
            p = subprocess.run(
                [NODE, "runner/ph.mjs", MCP, "--local", f"http://127.0.0.1:{http.server_port}"],
                cwd=APP,
                env=env,
                capture_output=True,
                timeout=max(1, min(800, clock.left())),
            )
        finally:
            http.shutdown()
    (folder / "ph.log").write_bytes(p.stderr[-8192:])
    if errors:
        raise errors[0]
    if p.returncode or len(calls) != 8:
        raise Rejected("PH public execution failed")
    y = strict(p.stdout)
    z = check_ph(y, True)
    a = extract(y, 248320)
    save(folder / "ph.json", y)
    save(folder / "ph-verified.json", z)
    return dict(
        turns=z["turns_passed"],
        ms=z["turn_ms"],
        geo_ms=z["turn_geomean_ms"],
        identical_trace=a == rows if REF else None,
    )


def step(g, ref, ids, new, key):
    ts = now()
    g.send([ids, new])
    header = g.receive()
    observed = (now() - ts) * 1000
    us, n = header
    require(type(us) == int and 0 < us < 180000000 and n == 993280, "device frame")
    raw = g.receive(18, n)
    x = ref.ask(["logits", key], raw)
    if type(x) != list:
        raise Rejected("nonfinite output")
    t, done, kl, exact = x
    return t, done, kl, exact, observed, us / 1000


def replay(g, ref, folder, idx):
    metrics = []
    for i, r in enumerate(rows):
        if not i or r["session"] != rows[i - 1]["session"]:
            require(g.ask("reset") is True, "reset")
        seq = []
        for j, want in enumerate(r["continuation"]):
            ids = r["prefix"] if not j else [r["continuation"][j - 1]]
            t, done, k, e, ms, dev = step(g, ref, ids, not j, [i, j])
            seq.append(dict(kl=k, top1=t == want, exact=e, external_ms=ms, device_ms=dev))
        n = len(seq)
        a = dict(
            i=i,
            n=n,
            ttft=seq[0]["external_ms"],
            tps=(n - 1) * 1000 / sum(t["external_ms"] for t in seq[1:]),
            native_ttft=seq[0]["device_ms"],
            native_tps=(n - 1) * 1000 / sum(t["device_ms"] for t in seq[1:]),
            kl=statistics.mean(t["kl"] for t in seq),
            peak_kl=max(t["kl"] for t in seq),
            top1_diff=sum(not t["top1"] for t in seq),
            changed=sum(not t["exact"] for t in seq),
        )
        save(folder / f"pass{idx}-row{i}.json", dict(metrics=a, values=seq))
        metrics.append(a)
        event(
            "replay",
            trial=folder.name,
            run=idx,
            row=i,
            ttft=round(a["ttft"], 3),
            tps=round(a["tps"], 5),
            kl=a["kl"],
            top1_diff=a["top1_diff"],
        )
        if a["kl"] >= 0.01 or a["top1_diff"] or a["peak_kl"] >= 0.01:
            raise Rejected(
                "numerical review: row %d mean %.6g peak %.6g top1 differences %d"
                % (i, a["kl"], a["peak_kl"], a["top1_diff"])
            )
    return metrics


def summarize(passes):
    require(all(len(p) == 8 for p in passes), "incomplete pass")
    metrics = [m for p in passes for m in p]
    return dict(
        **{
            k: gm([median(r[k] for r in grp) for grp in zip(*passes, strict=True)])
            for k in ["ttft", "tps", "native_ttft", "native_tps"]
        },
        mean_kl_max=max(a["kl"] for a in metrics),
        point_kl_max=max(a["peak_kl"] for a in metrics),
        top1_diff=sum(a["top1_diff"] for a in metrics),
        nonexact=sum(a["changed"] for a in metrics),
        measured=len(passes),
    )


def observe(args):
    global R, D, WEIGHTS, REF, freeze, rows, GPU, NODE, MCP, PH
    os.umask(0o077)
    R = external_root()
    WEIGHTS = R / "models/Qwen4-35B-A3B"
    GPU = args.gpu
    NODE = shutil.which("node")
    MCP = os.path.abspath(args.mcp_python)
    PH = Path(os.environ["I1_PH_CORE"]).resolve(strict=True)
    require(
        NODE and os.access(MCP, os.X_OK) and read(PH / "package.json")["version"] == "0.2.22",
        "PH prerequisites",
    )
    versions = {r["engine"]: r["digest"] for r in read(T / "trials.json")["trials"]}
    if args.create_reference:
        require(not args.reference and not args.sha256 and not args.engine, "separate reference action")
        REF = freeze = None
        rows = []
        version = "base"
    else:
        require(
            args.reference and args.sha256 and args.engine in versions,
            "set --reference, --sha256 and --engine",
        )
        REF = args.reference.resolve(strict=True)
        require(REF.is_relative_to(R / "runs") and REF.name == "development-reference", "external reference")
        freeze = args.sha256
        require(sha(REF / "freeze.json") == freeze, "wrong reference")
        rows = read(REF / "trace.json")
        version = args.engine
    engine = T / "engines" / (version + ".py")
    require(sha(engine) == versions[version], "unreviewed submission")
    D = R / "runs" / ("i1-public-" + uuid.uuid4().hex[:12])
    D.mkdir(mode=0o700, parents=True, exist_ok=False)
    print("Run directory", D, flush=True)
    preflight()
    clock = Clock(now() + (3600 if not REF else 1800))
    ref = Pipe("ref", clock, D)
    gpu = Pipe("device", clock, D, engine)
    ok = False
    result = dict(official=0, development="I1-dev-explicit-json-1", engine=version, engine_sha256=sha(engine))
    try:
        ref.start()
        gpu.start()
        if REF:
            result["warmup"] = replay(gpu, ref, D, 0)
        result["ph"] = run_ph(gpu, ref, D, clock)
        if REF:
            require(result["ph"]["identical_trace"], "PH trace changed")
            result["runs"] = [replay(gpu, ref, D, i) for i in (1, 2, 3)]
            result["metrics"] = summarize(result["runs"])
            result["reference_sha256"] = freeze
        else:
            gpu.send("freeze")
            require(gpu.receive(1500) is True, "reference construction")
            path = D / "development-reference"
            expected = extract(read(D / "ph.json"), 248320)
            require(
                read(path / "trace.json") == expected
                and sum(len(r["continuation"]) for r in expected) == 484,
                "different public trace",
            )
            result["reference_sha256"] = sha(path / "freeze.json")
        ok = True
    finally:
        try:
            meter = gpu.close(ok)
        finally:
            ref.close(ok)
    require(meter and meter["exit_code"] == 0 and not meter["foreign_compute"], "device failure")
    require(meter["max_gap_ms"] <= 100 and meter["gpu_peak_bytes"] < limit, "monitor or peak")
    result.update(peak=meter["gpu_peak_bytes"], gap=meter["max_gap_ms"])
    save(D / "result.json", result)
    print("Development only", result.get("metrics"), "reference SHA256", result["reference_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, choices=[0, 1], required=True)
    p.add_argument("--mcp-python", required=True, help="Interpreter containing mcp==2.3.0")
    p.add_argument("--create-reference", action="store_true")
    p.add_argument("--reference", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--engine", help="Archived version, e.g. v004 or v011")
    observe(p.parse_args())
