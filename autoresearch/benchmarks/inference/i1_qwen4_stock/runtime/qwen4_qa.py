"""Single-GPU smoke question followed by optional PH JSON requests on stdin."""

import argparse
import copy
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

from qwen4_engine import Engine, torch, ensure, digest
from transformers import AutoTokenizer
import transformers

FOLDER = Path(os.environ["HOST_MODEL_DIR"])
OUT = Path(os.environ["RSI_RUN"])
TOOL = "mcp__market__get_daily_bar"
MODE = {"reasoning_effort": "off", "preserve_thinking": False}
DEFAULT_PROMPT = "请直接回答，18 加 24 等于多少？仅给出数字。"


def save(name, data):
    with (OUT / name).open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


def emit(kind, data):
    print("I1_" + kind + " " + json.dumps(data, ensure_ascii=True, allow_nan=False), flush=True)


def parse(text):
    if "<tool_call>" not in text:
        return {"role": "assistant", "content": text}
    call = re.fullmatch(r"\s*<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>\s*", text, re.S)
    ensure(call is not None and call[1] == TOOL, "invalid function or extra content")
    args = {}
    tail = call[2]
    while tail:
        p = re.match(r"<parameter=([a-zA-Z_]+)>(.*?)</parameter>\s*", tail, re.S)
        ensure(p and p[1] not in args, "malformed or duplicate tool parameter")
        v = p[2].strip()
        args[p[1]] = json.loads(v) if v.startswith('"') else v
        tail = tail[p.end() :]
    ensure(set(args) == {"symbol", "date"} and all(isinstance(v, str) for v in args.values()), "tool fields")
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_" + uuid.uuid4().hex,
                "type": "function",
                "function": {"name": call[1], "arguments": json.dumps(args, separators=(",", ":"))},
            }
        ],
    }


def render(tok, messages, tools):
    msgs = copy.deepcopy(messages)
    for m in msgs:
        for call in m.get("tool_calls", []):
            f = call["function"]
            if isinstance(f["arguments"], str):
                f["arguments"] = json.loads(f["arguments"])
    txt = tok.apply_chat_template(msgs, tools=tools or None, tokenize=False, add_generation_prompt=True, **MODE)
    ids = tok.encode(txt, add_special_tokens=False)
    ensure(0 < len(ids) <= 8192, "phase-one prompt too long")
    return ids


def usage():
    peak_file = Path("/sys/fs/cgroup/memory.peak")
    return dict(
        torch_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
        torch_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
        cgroup_host_peak_bytes=int(peak_file.read_text()) if peak_file.exists() else None,
    )


@torch.inference_mode()
def answer(engine, tok, messages, tools, max_tokens):
    prompt = render(tok, messages, tools)
    ids = torch.tensor([prompt], dtype=torch.long, device="cuda")
    stops = set(json.loads((FOLDER / "generation_config.json").read_text())["eos_token_id"])
    tokens = []
    times = []
    engine.reset()
    torch.cuda.synchronize()
    begin = time.monotonic()
    for i in range(max_tokens):
        logits = engine.step(ids, i == 0)
        ensure(logits.ndim == 1 and logits.numel() == 248320 and bool(torch.isfinite(logits).all()), "bad logits")
        ids = logits.argmax().view(1, 1)
        token = ids.item()
        times.append((time.monotonic() - begin) * 1000)
        tokens.append(token)
        if token in stops:
            break
        if time.monotonic() - begin > 175:
            break
    stop = tokens[-1] in stops
    text = tok.decode(tokens[:-1] if stop else tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    engine.reset()
    record = {
        "messages": messages,
        "tools": tools,
        "raw_text": text,
        "i1_trace": {"prefix": prompt, "continuation": tokens},
        "input_tokens": len(prompt),
        "output_tokens_including_stop": len(tokens),
        "stopped": stop,
        "step_end_ms": times,
        "first_ms": times[0],
        "generation_ms": times[-1],
        "decode_tps": (len(tokens) - 1) * 1000 / (times[-1] - times[0]) if len(times) > 1 else None,
        **usage(),
    }
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bridge", action="store_true")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--resident", type=int, default=11)
    a = p.parse_args()
    ensure(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5090", "wrong GPU")
    torch.manual_seed(20261221)
    torch.cuda.reset_peak_memory_stats()
    engine = Engine(FOLDER, resident=a.resident)
    tok = AutoTokenizer.from_pretrained(FOLDER / "tokenizer-compat", local_files_only=True, trust_remote_code=False)
    env = dict(
        engine=engine.info,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(0),
        cuda=str(torch.version.cuda),
        devices=torch.cuda.device_count(),
        dtype="BF16",
        tokenizer="tokenizer-compat",
        generation=MODE,
        greedy=True,
        official=0,
        engine_sha256=digest(Path(__file__).with_name("qwen4_engine.py")),
        qa_sha256=digest(Path(__file__)),
    )
    save("model.json", env)
    row = answer(engine, tok, [{"role": "user", "content": a.prompt}], [], 48)
    save("qa.json", row)
    emit(
        "QA",
        {
            "prompt": a.prompt,
            **{k: v for k, v in row.items() if k not in ("step_end_ms", "i1_trace", "messages", "tools")},
        },
    )
    if a.bridge:
        emit("READY", {"model": engine.info["repo"], "version": 1})
        for i, line in enumerate(sys.stdin):
            if line.strip() == "quit":
                break
            ensure(i < 8 and len(line) < 200000, "request limit")
            req = json.loads(line)
            ensure(
                req["model"] == engine.info["repo"]
                and req["temperature"] == 0
                and req["max_tokens"] == 1024
                and req["stream"] is False
                and req["chat_template_kwargs"] == MODE,
                "generation configuration",
            )
            tools = req["tools"]
            ensure(len(tools) == 1 and tools[0]["function"]["name"] == TOOL, "tool configuration")
            row = answer(engine, tok, req["messages"], tools, req["max_tokens"])
            save(f"request-{i}.json", row)
            try:
                ensure(row["stopped"], "model did not finish in time")
                message = parse(row["raw_text"])
            except ValueError:
                emit("INVALID", {"index": i, "text": row["raw_text"][:1500]})
                raise
            emit("RESPONSE", {"choices": [{"index": 0, "message": message}], "i1_trace": row["i1_trace"]})
    save("peak.json", usage())
    emit("DONE", usage())


if __name__ == "__main__":
    main()
