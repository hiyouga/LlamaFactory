"""Private, CPU-only trusted judge. Raw float buffers only from untrusted GPU workers."""

import copy
import json
import os
import sys
from pathlib import Path


sys.path[:0] = [
    "/release",
    "/release/runtime",
    "/release/legacy/autoresearch/benchmarks/harbor/i1-qwen4-stock/tests",
]
import torch
from judge import divergence, read_frozen
from qwen4_qa import MODE, TOOL, AutoTokenizer, parse, render
from runner.core import CFG, read, require, sha


p = Path("/ref")
expected = os.environ.get("I1_REFERENCE_SHA256")
rows = []
if expected:
    require(sha(p / "freeze.json") == expected, "freeze digest")
    rows, meta = read_frozen(p)
    require(meta["revision"] == CFG["model"]["revision"] and meta["source"] == "ph-export", "provenance")
model = Path("/weights")
tok = AutoTokenizer.from_pretrained(
    model / "tokenizer-compat", local_files_only=True, trust_remote_code=False
)
ends = set(read(model / "generation_config.json")["eos_token_id"])
ref = []
for i, r in enumerate(rows):
    a = torch.load(p / f"{i}.pt", map_location="cpu", weights_only=True)
    assert (
        a.shape == (len(r["continuation"]), 248320)
        and a.dtype == torch.float32
        and a.isfinite().all()
        and a.argmax(-1).tolist() == r["continuation"]
    )
    ref.append(a)


def emit(v):
    print(json.dumps(v, allow_nan=False, ensure_ascii=True), flush=True)


emit(dict(ready=True, n=sum(len(s) for s in ref)))
for line in sys.stdin.buffer:
    cmd, v = json.loads(line)
    if cmd == "close":
        break
    if cmd == "render":
        m = copy.deepcopy(v["messages"])
        require(
            m[0] == dict(role="system", content=CFG["generation"]["system"])
            and v["temperature"] == 0
            and v["max_tokens"] == 1024
            and v["model"] == CFG["model"]["repo"]
            and v["chat_template_kwargs"] == MODE
            and len(v["tools"]) == 1
            and v["tools"][0]["function"]["name"] == TOOL,
            "prompt config",
        )
        m[0]["content"] += "直接输出原始 JSON 对象，禁止 Markdown、代码围栏或解释文字。"
        emit(render(tok, m, v["tools"]))
    elif cmd == "parse":
        try:
            assert v[-1] in ends
            raw = tok.decode(v[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            emit(parse(raw))
        except Exception:
            emit({"error": "invalid output"})
    elif cmd == "logits":
        a = torch.frombuffer(bytearray(sys.stdin.buffer.read(248320 * 4)), dtype=torch.float32)
        if not a.isfinite().all():
            emit({"error": "non-finite logits"})
            continue
        t = int(a.argmax())
        k = 0.0
        equal = False
        if v is not None:
            i, j = v
            b = ref[i][j]
            equal = torch.equal(a, b)
            if not equal:
                k = divergence(b, a)
        emit([t, t in ends, k, equal])
    else:
        raise ValueError(cmd)
