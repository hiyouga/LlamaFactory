"""Author-side only. Build reference outputs once, before optimization."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "benchmarks/harbor/i1-qwen4-stock"
DATA = ROOT / "benchmarks/inference/i1_qwen4_stock"
sys.path[:0] = [str(DATA), str(TASK / "tests")]
from market import CASES, get_daily_bar
from judge import batches, validate_trace, PROTOCOL

REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def trace(encode):
    rows = []
    for session in CASES:
        history = "Use get_daily_bar(symbol,date). Return only the unadjusted OHLCV JSON in USD and shares.\n"
        for number, t in enumerate(session["turns"], 1):
            a = dict(symbol="NVDA", date=t["date"])
            answer = json.dumps(get_daily_bar(**a), separators=(",", ":"))
            call = json.dumps(
                dict(name="get_daily_bar", arguments=a), separators=(",", ":")
            )
            history += "User: " + t["prompt"] + "\nAssistant: "
            for phase, response in [("tool_call", call), ("answer", answer)]:
                rows.append(
                    dict(
                        session=session["session"],
                        turn=number,
                        phase=phase,
                        prefix=encode(history),
                        continuation=encode(response),
                    )
                )
                history += response + "\n"
                if phase == "tool_call":
                    history += "Tool: " + answer + "\nAssistant: "
    return rows


class Reference:
    def __init__(self, model):
        self.model = model

    def reset(self):
        self.cache = None

    def step(self, ids, new_request):
        if new_request:
            self.cache = None
        result = self.model(
            input_ids=ids, past_key_values=self.cache, use_cache=True, logits_to_keep=1
        )
        self.cache = result.past_key_values
        return result.logits[0, -1].float()


@torch.inference_mode()
def freeze(engine, rows, dest, device, source, revision, ph_version=None):
    validate_trace(rows)
    if source == "ph-export" and (
        not isinstance(ph_version, str) or not ph_version.strip()
    ):
        raise ValueError("Set --ph-version to the observed PH version")
    if len(rows) != 8 or any(
        not r["prefix"] or len(r["continuation"]) < 2 for r in rows
    ):
        raise ValueError("Expected 8 nonempty requests, two per user turn")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "trace.json").write_text(json.dumps(rows), encoding="utf-8")
    for i, (outputs, _, _) in enumerate(batches(engine, rows, device, True)):
        if any(not torch.isfinite(y).all() for y in outputs):
            raise ValueError("Nonfinite reference")
        torch.save(torch.stack(outputs), dest / f"{i}.pt")
    sha = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(dest.iterdir())
    }
    (dest / "freeze.json").write_text(
        json.dumps(
            dict(
                source=source,
                protocol=PROTOCOL,
                ph_version=ph_version,
                fixture_hashes={
                    name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
                    for name in ("cases.json", "bars.json", "market.py")
                },
                revision=revision,
                torch=str(torch.__version__),
                sha256=sha,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    from transformers import AutoTokenizer, AutoModelForMultimodalLM

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--ph-trace", type=Path)
    parser.add_argument("--ph-version")
    parser.add_argument("--dest", type=Path, default=TASK / "tests/frozen")
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.ph_trace:
        if not args.ph_version or not args.ph_version.strip():
            parser.error("--ph-trace requires --ph-version")
        rows = json.loads(args.ph_trace.read_text(encoding="utf-8"))
        label = "ph-export"
    else:
        rows = trace(lambda s: tok.encode(s, add_special_tokens=False))
        label = "synthetic-text"
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="auto",
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()
    freeze(Reference(model), rows, args.dest, "cuda", label, REV, args.ph_version)


if __name__ == "__main__":
    main()
