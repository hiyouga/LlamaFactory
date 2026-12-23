"""Linux-only GPU trial, externally observed. The verifier never imports the submission."""
import ctypes as C
import os
from pathlib import Path
import selectors
import subprocess
import threading
import time
import uuid
from .core import ROOT, RESOURCE, require, strict, sha, verify_model
import json

IMAGE="python@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b"


def output(*args):
    return subprocess.check_output(args,text=True,timeout=20).strip()


class Memory(C.Structure):
    _fields_=[(name,C.c_ulonglong) for name in ("total","free","used")]


class Process(C.Structure):
    _fields_=[("pid",C.c_uint),("used",C.c_ulonglong),("gpu",C.c_uint),("compute",C.c_uint)]


class Meter:
    def __init__(self,uid):
        self.lib=C.CDLL("libnvidia-ml.so.1")
        self.handle=C.c_void_p()
        self.call("nvmlInit_v2")
        self.call("nvmlDeviceGetHandleByUUID",uid.encode(),C.byref(self.handle))
        self.stop=threading.Event()
        self.error=None
        self.samples=[]
        self.foreign=False
        self.cg=None
        self.pids=set()
        self.thread=threading.Thread(target=self.loop,daemon=True)
        self.thread.start()

    def call(self,name,*args):
        rc=getattr(self.lib,name)(*args)
        require(rc==0,f"{name} returned {rc}")

    def loop(self):
        mem=Memory()
        array=(Process*64)()
        try:
            while not self.stop.is_set():
                self.call("nvmlDeviceGetMemoryInfo",self.handle,C.byref(mem))
                self.samples.append((time.monotonic_ns(),mem.used))
                count=C.c_uint(64)
                self.call("nvmlDeviceGetComputeRunningProcesses_v3",self.handle,C.byref(count),array)
                self.pids.update(array[i].pid for i in range(count.value))
                if self.cg:
                    own={int(x) for x in (self.cg/"cgroup.procs").read_text().split()}
                    if self.pids-own:
                        self.foreign=True
                    self.pids.clear()
                self.stop.wait(RESOURCE["monitor_interval_ms"]/1000)
        except Exception as e:
            self.error=str(e)

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=5)
        self.lib.nvmlShutdown()
        require(not self.thread.is_alive() and not self.error and len(self.samples)>1,
                self.error or "NVML sampling incomplete")
        ts=[t for t,_ in self.samples]
        return dict(gpu_peak_bytes=max(v for _,v in self.samples),samples=len(ts),
                    max_gap_ms=max(b-a for a,b in zip(ts,ts[1:]))/1e6,
                    monitor_complete=True,foreign_compute=self.foreign,
                    samples_ns_bytes=self.samples)


class Worker:
    def __init__(self,index,base,kind,cap,submission=None,*,extra_mounts=(),
                 mount_weights=True,entry_args=()):
        require(type(index) is int and index>=0 and kind in ("toy","small"),"device/backend")
        self.extra_mounts=[]
        self.mount_weights=mount_weights
        self.entry_args=list(entry_args)
        require(len(extra_mounts)<=1 and all(isinstance(x,str) for x in entry_args),"worker arguments")
        for host,destination,readonly in extra_mounts:
            host=Path(host)
            require(destination=="/artifact" and type(readonly) is bool and host.is_dir()
                    and not host.is_symlink() and "," not in str(host.resolve()),"artifact mount")
            self.extra_mounts+=["--mount",f"type=bind,src={host.resolve()},dst={destination}"
                                +(",readonly" if readonly else "")]
        self.real_weights=kind=="small"
        self.cap=cap
        self.base=Path(base).resolve(strict=True)
        self.venv=self.base/"envs/i1"
        self.code=Path(submission or ROOT/"candidate/engine.py")
        require(self.code.is_file() and not self.code.is_symlink(),"regular engine file required")
        self.digest=sha(self.code)
        self.name="i1-eval-"+uuid.uuid4().hex[:16]
        self.weights=self.base/"models/Qwen3-4B-Instruct-2507"
        if self.real_weights:
            verify_model(self.weights,"small")
        self.kind=kind
        selector=["nvidia-smi","--id="+str(index),"--format=csv,noheader,nounits"]
        self.uid,self.name_gpu,self.driver,self.watts=[
            x.strip() for x in output(*selector,"--query-gpu=uuid,name,driver_version,power.limit").split(",")]
        require(self.name_gpu==RESOURCE["gpu"] and not output(*selector,"--query-compute-apps=pid"),
                "GPU busy or wrong hardware")
        self.meter=None
        self.proc=None
        self.record=None

    def __enter__(self):
        args=["docker","create","--pull=never","--name",self.name,"-i","--network=none",
              "--gpus","device="+self.uid,"--user",f"{os.getuid()}:{os.getgid()}",
              "--cap-drop=ALL","--security-opt=no-new-privileges","--read-only",
              "--pids-limit=256","--cpus=8","--memory=192g","--memory-swap=192g",
              "--tmpfs","/tmp:rw,nosuid,nodev,size=1024m","--shm-size=1g",
              "--mount",f"type=bind,src={self.venv},dst=/rsi/envs/i1,readonly",
              "--mount",f"type=bind,src={self.code.resolve()},dst=/entry.py,readonly",
              "-e","HOME=/tmp","-e","HF_HUB_OFFLINE=1","-e","USE_HUB_KERNELS=0",
              "-e","OMP_NUM_THREADS=8","-e","NVIDIA_DRIVER_CAPABILITIES=compute,utility"]
        if self.real_weights:
            args += ["-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"]
        args+=self.extra_mounts
        if self.real_weights and self.mount_weights:
            args+=["--mount",f"type=bind,src={self.weights},dst=/weights,readonly"]
        args += [IMAGE,"/rsi/envs/i1/bin/python","-IBu","/entry.py",self.kind,
                 str(min(25*2**30,int(self.cap*0.76)))]+self.entry_args
        self.cid=output(*args)
        try:
            self.meter=Meter(self.uid)
            self.proc=subprocess.Popen(["docker","start","-ai",self.cid],
                                       stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            self.started=time.monotonic()
            hello=self.receive(900)
            require(hello["ready"]==self.kind and hello["devices"]==1,"worker mismatch")
            # Only inspect the new trial container. Read evidence on the host.
            pid,net,ro=output("docker","inspect","-f",
                "{{.State.Pid}} {{.HostConfig.NetworkMode}} {{.HostConfig.ReadonlyRootfs}}",self.cid).split()
            rel=Path("/proc",pid,"cgroup").read_text().strip().split("::")[-1]
            self.cg=Path("/sys/fs/cgroup")/rel.lstrip("/")
            self.meter.cg=self.cg
            quota,period=map(int,(self.cg/"cpu.max").read_text().split())
            require(quota==8*period and int((self.cg/"memory.max").read_text())==RESOURCE["memory_bytes"]
                    and int((self.cg/"memory.swap.max").read_text())==0 and net=="none" and ro=="true",
                    "container limits mismatch")
            require(int((self.cg/"memory.peak").read_text()) > 0
                    and "oom_kill " in (self.cg/"memory.events").read_text(), "missing cgroup counters")
            self.meta=dict(gpu_uuid=self.uid,gpu_name=self.name_gpu,driver=self.driver,power_limit_w=self.watts,
                network=net,root_readonly=ro=="true",device_count=hello["devices"],torch=hello["torch"],
                image=IMAGE,candidate_sha256=self.digest,cpu_quota=quota/period,
                memory_limit=int((self.cg/"memory.max").read_text()),
                swap_limit=int((self.cg/"memory.swap.max").read_text()))
            return self
        except BaseException:
            self.cleanup()
            raise

    def receive(self,timeout=180):
        with selectors.DefaultSelector() as sel:
            sel.register(self.proc.stdout,selectors.EVENT_READ)
            deadline=time.monotonic()+timeout
            data=b""
            while b"\n" not in data:
                require(sel.select(max(0,deadline-time.monotonic())),"worker timeout")
                chunk=os.read(self.proc.stdout.fileno(),65537)
                require(chunk and len(data)+len(chunk)<=65536,"bad worker frame")
                data+=chunk
        require(data and len(data)<=65536 and data.endswith(b"\n"),"invalid worker reply")
        return strict(data)

    def step(self,rows):
        require(time.monotonic()-self.started<=1800,"trial timeout")
        if self.meter.error or self.meter.foreign:
            raise ValueError(self.meter.error or "concurrent GPU compute")
        self.proc.stdin.write((json.dumps(rows)+"\n").encode())
        self.proc.stdin.flush()
        return self.receive()

    @staticmethod
    def now():
        return time.monotonic_ns()/1e6

    def wait(self,at):
        time.sleep(max(0,(at-self.now())/1000))

    def cleanup(self):
        if self.meter and not self.meter.stop.is_set():
            self.meter.stop.set()
            self.meter.thread.join(3)
            self.meter.lib.nvmlShutdown()
        subprocess.run(["docker","rm","-f",self.cid],stdout=subprocess.DEVNULL,timeout=30)
        if self.proc:
            self.proc.wait(timeout=20)

    def __exit__(self,typ,value,tb):
        try:
            if typ is None:
                peak=int((self.cg/"memory.peak").read_text())
                events=dict(x.split() for x in (self.cg/"memory.events").read_text().splitlines())
                m=self.meter.finish()
                closing=self.step("close")
                self.proc.stdin.close()
                require(self.proc.wait(timeout=25)==0 and self.digest==sha(self.code),"worker changed")
                self.record=dict(**self.meta,**m,host_peak_bytes=peak,oom_kill=int(events["oom_kill"]),
                                 reported_reserved_bytes=closing["reserved"])
                self.record["gpu_peak_bytes"]=max(m["gpu_peak_bytes"],closing["reserved"])
        finally:
            self.cleanup()
