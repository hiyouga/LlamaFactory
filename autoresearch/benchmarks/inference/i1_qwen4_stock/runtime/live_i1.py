"""Run real single-GPU text generation and the existing, unchanged I1 PH driver.
The only HTTP listener is short-lived, loopback only. No provider key.
"""

import json
from pathlib import Path
import os, sys, time, threading, subprocess, queue
from http.server import BaseHTTPRequestHandler, HTTPServer
import argparse, re, shlex

HERE = Path(__file__).resolve().parent
APP = HERE.parent
sys.path.insert(0, str(APP))
from runner.core import validate, require, read, strict, CFG, TURNS
from runner.i1 import check_ph
from runner.release import extract


def main():
    validate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=[0, 1], default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host", help="OpenSSH host alias. Without this run the observer locally.")
    parser.add_argument("--ssh-config", type=Path)
    parser.add_argument("--remote-task", help="absolute path to the same I1 task on the worker")
    args = parser.parse_args()
    from verify_bundle import check

    from importlib.metadata import version

    require(version("mcp") == "2.3.0", "MCP version")
    bundle = check()
    idx = args.gpu
    env = os.environ.copy()
    env.pop("I1_PRIVATE_CASES", None)
    require("I1_PH_CORE" in env, "set I1_PH_CORE to the PenguinHarness Core package directory")
    require(read(Path(env["I1_PH_CORE"]) / "package.json")["version"] == "0.2.22", "PH Core version")
    out = args.out.resolve()
    flags = ["--gpu", str(idx), "--bridge", "--bundle-sha256", bundle]
    if args.host:
        require(
            re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", args.host)
            and args.remote_task
            and args.remote_task.startswith("/"),
            "use an SSH alias and absolute remote task path",
        )
        worker = ["ssh", "-T", "-o", "ConnectTimeout=35", "-o", "BatchMode=yes"]
        if args.ssh_config:
            worker += ["-F", str(args.ssh_config.resolve(strict=True))]
        worker += [args.host, shlex.join(["python3", "-Bu", args.remote_task + "/runtime/observe_qwen4.py", *flags])]
    else:
        require(not args.remote_task and not args.ssh_config, "--host required for SSH")
        worker = [sys.executable, "-Bu", str(HERE / "observe_qwen4.py"), *flags]
    out.mkdir(parents=True, exist_ok=False)
    (out / "bundle.sha256").write_text(bundle + "\n")
    print("LOCAL_RUN", out, flush=True)
    stream = queue.Queue()
    proc = subprocess.Popen(worker, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def consume():
        with (out / "run.log").open("w", encoding="utf-8") as log:
            try:
                for raw in proc.stdout:
                    line = raw.decode("utf-8", errors="replace").rstrip()
                    if line.startswith("I1_RESPONSE "):
                        stream.put(line)
                        continue
                    print(line, flush=True)
                    log.write(line + "\n")
                    log.flush()
                    if line.startswith("I1_RUN "):
                        (out / "remote.txt").write_text(line.split(" ", 1)[1], encoding="utf8")
                    if line.split(" ", 1)[0] in {"I1_READY", "I1_INVALID", "I1_QA", "I1_OBS", "I1_DONE"}:
                        kind, body = line.split(" ", 1)
                        (out / (kind[3:].lower() + ".json")).write_text(body, encoding="utf8")
                        if kind in {"I1_READY", "I1_INVALID"}:
                            stream.put(line)
            finally:
                stream.put(None)

    reader = threading.Thread(target=consume, daemon=True)
    reader.start()

    def expect(kind, timeout):
        line = stream.get(timeout=timeout)
        require(line and line.startswith("I1_" + kind + " "), "inference process failed. See run.log")
        return strict(line.split(" ", 1)[1])

    timer = time.monotonic()
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                require(
                    self.path == "/v1/chat/completions"
                    and not self.headers.get("Origin")
                    and self.headers.get("Content-Type") == "application/json",
                    "unexpected request",
                )
                size = int(self.headers["Content-Length"])
                require(0 < size < 100000 and len(calls) < 8, "request limit")
                data = strict(self.rfile.read(size))
                msgs = data["messages"]
                require(
                    data["model"] == CFG["model"]["repo"]
                    and msgs[0] == {"role": "system", "content": CFG["generation"]["system"]}
                    and [m for m in msgs if m["role"] == "user"][-1]["content"] == TURNS[len(calls) // 2][2]["prompt"],
                    "wrong problem",
                )
                calls.append(time.monotonic())
                proc.stdin.write((json.dumps(data, ensure_ascii=True) + "\n").encode())
                proc.stdin.flush()
                reply = expect("RESPONSE", 180)
                resp = json.dumps(reply, ensure_ascii=True).encode("ascii")
                (out / f"response-{len(calls)}.json").write_bytes(resp)
                print(f"PH request {len(calls)}/8 in {time.monotonic() - calls[-1]:.2f}s", flush=True)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            except Exception as e:
                print("PH error", type(e).__name__, str(e)[:220], flush=True)
                self.send_error(400)

        def log_message(self, *args):
            pass

    try:
        expect("READY", 1900)
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            serving = threading.Thread(target=server.serve_forever, daemon=True)
            serving.start()
            try:
                endpoint = "http://127.0.0.1:" + str(server.server_port)
                r = subprocess.run(
                    ["node", "runner/ph.mjs", sys.executable, "--local", endpoint],
                    cwd=APP,
                    env=env,
                    capture_output=True,
                    timeout=1500,
                )
            finally:
                server.shutdown()
            (out / "ph.log").write_bytes(r.stderr)
            if r.returncode:
                print(r.stderr.decode("utf8", errors="replace")[-1600:], flush=True)
                raise RuntimeError("PH did not pass. Raw Q&A is still in the run directory.")
            e = strict(r.stdout)
            (out / "ph.json").write_bytes(r.stdout)
            result = check_ph(e, real=True)
            rows = extract(e, 248320)
            (out / "trace.json").write_text(json.dumps(rows), encoding="utf8")
            (out / "verified.json").write_text(json.dumps(result, indent=2), encoding="utf8")
            print("PASS live Qwen4", result["turns_passed"], "turns", len(rows), "requests", flush=True)
    finally:
        if proc.poll() is None:
            try:
                proc.stdin.write(b"quit\n")
                proc.stdin.flush()
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        status = proc.wait(timeout=245)
        reader.join(30)
        print("SSH exit", status, "elapsed", round(time.monotonic() - timer, 2), flush=True)
        require(status == 0, "worker failed")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    main()
