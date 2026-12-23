"""B-side checks. Never pulls images, reserves a GPU, or installs dependencies."""
import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path

from .core import ROOT, RESOURCE, verify_model
from .isolated import IMAGE, output
from runtime.storage import external_root


def inspect_host(base, gpu, task):
    failures, verified = {}, []

    def test(label, fn):
        try:
            if not fn():
                raise ValueError("missing or incompatible")
            verified.append(label)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failures[label] = str(exc)

    test("Linux x86_64", lambda: platform.system() == "Linux" and platform.machine() == "x86_64")
    test("cgroup v2", lambda: Path("/sys/fs/cgroup/cgroup.controllers").is_file())
    test("NVML", lambda: ctypes.CDLL("libnvidia-ml.so.1"))
    for tool in ("docker", "nvidia-smi"):
        test(tool, lambda: shutil.which(tool))
    base = base.resolve()

    def volume():
        old = os.environ.get("I1_BASE")
        try:
            os.environ["I1_BASE"] = str(base)
            return external_root() == base
        finally:
            if old is None:
                del os.environ["I1_BASE"]
            else:
                os.environ["I1_BASE"] = old
    test("owned data volume (I1_MOUNT)", volume)
    if base.is_dir():
        test("disk headroom", lambda: shutil.disk_usage(base).free > (10 if task == "I9" else 1)*2**30)
    test("model snapshot", lambda: verify_model(base/"models/Qwen3-4B-Instruct-2507", "small"))
    test("venv", lambda: (base/"envs/i1/bin/python").is_symlink() or (base/"envs/i1/bin/python").is_file())
    test("dependency lock", lambda: (base/"envs/i1.lock").read_bytes() == (ROOT/"locks/i1.lock").read_bytes())
    if "docker" not in failures:
        test("pinned Docker image", lambda: output("docker", "image", "inspect", "-f", "{{.Id}}", IMAGE))
    if "nvidia-smi" not in failures:
        args = ("nvidia-smi", "--id="+str(gpu), "--format=csv,noheader,nounits")
        test("idle RTX 5090", lambda: gpu >= 0 and output(*args, "--query-gpu=name") == RESOURCE["gpu"]
             and not output(*args, "--query-compute-apps=pid"))
    if not failures:
        # Exercise the actual NVIDIA container runtime and locked Python environment without loading the model.
        script = """import subprocess, sys, torch, transformers, accelerate, safetensors
from pathlib import Path
cg=Path("/sys/fs/cgroup")
quota, period=map(int,(cg/"cpu.max").read_text().split())
assert quota==period*8 and int((cg/"memory.max").read_text())==192*2**30
assert int((cg/"memory.swap.max").read_text())==0 and int((cg/"memory.peak").read_text())>0
assert "oom_kill " in (cg/"memory.events").read_text()
assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 5090'
assert torch.cuda.is_bf16_supported()
assert torch.ones(1, device='cuda').item()==1
wanted=set(open('/i1.lock').read().splitlines())
installed=set(subprocess.check_output([sys.executable,'-m','pip','freeze','--all'],text=True).splitlines())
assert wanted==installed, wanted ^ installed
print('ok')"""
        def probe():
            uid = output(*args, "--query-gpu=uuid")
            cmd = ["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
                   "--gpus", f"device={uid}", "--cpus=8", "--memory=192g", "--memory-swap=192g",
                   "--cgroupns=private", "--pids-limit=256", "--user", f"{os.getuid()}:{os.getgid()}",
                   "--cap-drop=ALL", "--security-opt=no-new-privileges", "--tmpfs", "/tmp:rw,size=1g",
                   "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1",
                   "-v", f"{base}/envs/i1:/rsi/envs/i1:ro", "-v", f"{base}/envs/i1.lock:/i1.lock:ro",
                   IMAGE, "/rsi/envs/i1/bin/python", "-IB", "-c", script]
            return subprocess.check_output(cmd, text=True, timeout=120).strip().endswith("ok")
        test("offline CUDA runtime", probe)
    return dict(task=task, official=0, status="blocked" if failures else "ready_for_trial",
                checks=verified, failures=failures)
