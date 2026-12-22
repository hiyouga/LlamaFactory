"""One controlled single-GPU Q&A run. No exposed server port. GPU measured on host."""

from pathlib import Path
import sys, os, json, subprocess, time, datetime, uuid
import argparse
from storage import external_root

app = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(app))
from runner.isolated import Meter, IMAGE, output
from runner.core import validate, require, read, sha

os.umask(0o077)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, choices=[0, 1], default=0)
    p.add_argument("--bridge", action="store_true")
    p.add_argument("--resident", type=int, default=11, choices=range(13))
    p.add_argument("--prompt", type=str)
    p.add_argument("--bundle-sha256", required=True)
    args = p.parse_args()
    from verify_bundle import check

    check(args.bundle_sha256)
    root = external_root()
    validate()
    weights = root / "models/Qwen4-35B-A3B"
    lock = app / "locks/model.json"
    for k, v in read(lock)["files"].items():
        path = weights / k
        require(path.is_file() and path.stat().st_size == v["size"], "missing/incomplete " + k)
    avail = int(
        next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")).split()[1]
    )
    require(avail > 140 * 1024**2, "Not enough free host memory for shared machine")
    q = ["nvidia-smi", "--id=" + str(args.gpu), "--format=csv,noheader,nounits"]
    gpu, device, power, driver = [
        v.strip() for v in output(*q, "--query-gpu=uuid,name,power.limit,driver_version").split(",")
    ]
    require(
        device == "NVIDIA GeForce RTX 5090" and not output(*q, "--query-compute-apps=pid"),
        "GPU busy or wrong hardware",
    )
    run = root / "runs" / (datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-qwen4-" + uuid.uuid4().hex[:8])
    run.mkdir(exist_ok=False)
    name = "i1-" + run.name
    print("I1_RUN", run, flush=True)
    flags = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--pull=never",
        "--log-driver=none",
        "--network=none",
        "--read-only",
        "--gpus",
        "device=" + gpu,
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--init",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--cpus=8",
        "--memory=192g",
        "--memory-swap=192g",
        "--shm-size=2g",
        "--pids-limit=320",
    ]
    mounts = [
        (root / "envs/i1", "/rsi/envs/i1", True),
        (weights, "/weights", True),
        (app / "runtime/qwen4_engine.py", "/task/qwen4_engine.py", True),
        (app / "runtime/qwen4_qa.py", "/task/qwen4_qa.py", True),
        (lock, "/task/model.json", True),
        (run, "/out", False),
        (root / "cache", "/cache", False),
        (root / "tmp", "/tmp", False),
    ]
    for src, dst, ro in mounts:
        require(src.resolve(strict=True) == src and src.is_relative_to(root), "mount " + str(src))
        flags += ["--mount", f"type=bind,src={src},dst={dst}" + (",readonly" if ro else "")]
    env = {
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "RSI_RUN": "/out",
        "HOST_MODEL_DIR": "/weights",
        "HF_HUB_OFFLINE": "1",
        "USE_HUB_KERNELS": "0",
        "TMPDIR": "/tmp",
        "HOME": "/cache/py-home",
        "HF_HOME": "/cache/huggingface",
        "CUDA_CACHE_PATH": "/cache/cuda",
        "XDG_CACHE_HOME": "/cache/xdg",
        "TORCH_HOME": "/cache/torch",
        "TRITON_CACHE_DIR": "/cache/triton",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
        "TOKENIZERS_PARALLELISM": "false",
    }
    for k, v in env.items():
        flags.extend(["--env", k + "=" + v])
    flags.extend([IMAGE, "/rsi/envs/i1/bin/python", "-Bu", "/task/qwen4_qa.py", "--resident", str(args.resident)])
    if args.prompt:
        flags += ["--prompt", args.prompt]
    if args.bridge:
        flags.append("--bridge")
    meta = dict(
        official=0,
        bundle_sha256=args.bundle_sha256,
        gpu_index=args.gpu,
        gpu_uuid=gpu,
        gpu=device,
        power_w=power,
        driver=driver,
        image=IMAGE,
        model_manifest=sha(lock),
        started_at=datetime.datetime.now().astimezone().isoformat(),
    )
    meter = Meter(gpu)
    proc = None
    try:
        proc = subprocess.Popen(flags)
        for _ in range(40):
            if proc.poll() is not None:
                break
            time.sleep(0.25)
            try:
                pid = int(
                    subprocess.check_output(
                        ["docker", "inspect", "-f", "{{.State.Pid}}", name],
                        stderr=subprocess.DEVNULL,
                        text=True,
                        timeout=3,
                    )
                )
                if pid < 1:
                    continue
                rel = Path(f"/proc/{pid}/cgroup").read_text().strip().split("::")[-1]
                cg = Path("/sys/fs/cgroup") / rel.lstrip("/")
                meta["cgroup"] = {
                    f: (cg / f).read_text().strip() for f in ("cpu.max", "memory.max", "memory.swap.max")
                }
                meter.cg = cg
                break
            except (subprocess.SubprocessError, ValueError, FileNotFoundError):
                continue
        require("cgroup" in meta, "container did not start")
        end = time.monotonic() + 3600
        while proc.poll() is None and not (run / "peak.json").exists():
            if time.monotonic() > end:
                raise TimeoutError("Qwen4 session timeout")
            time.sleep(0.04)
        meter.stop.set()
        meta["exit_code"] = proc.wait(timeout=40)
    finally:
        if proc and proc.poll() is None:
            subprocess.run(["docker", "stop", "--time", "10", name], timeout=30, stdout=subprocess.DEVNULL)
        try:
            data = meter.finish()
            with (run / "gpu-samples.json").open("x") as f:
                json.dump(data.pop("samples_ns_bytes"), f)
            meta.update(data)
        except Exception as e:
            meta["monitor_issue"] = str(e)
        meta.update(ended_at=datetime.datetime.now().astimezone().isoformat())
        with (run / "observation.json").open("x") as f:
            json.dump(meta, f, indent=2)
        print("I1_OBS", json.dumps(meta), flush=True)
    return meta["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
