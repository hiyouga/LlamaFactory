"""Offline wiring checks. This does not load Qwen4."""

import sys
import tempfile
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
from freeze import Reference, freeze, trace, CASES, get_daily_bar
from judge import grade, evaluate
from check_live import check
from transformers import Qwen2Config, Qwen2ForCausalLM


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Unexpected pass")


def main():
    torch.manual_seed(1)
    torch.set_num_threads(1)
    live = []
    for case in CASES:
        for n, t in enumerate(case["turns"], 1):
            args = dict(symbol="NVDA", date=t["date"])
            bar = get_daily_bar(**args)
            live.append(
                dict(
                    session=case["session"],
                    turn=n,
                    prompt=t["prompt"],
                    model_calls=2,
                    calls=[dict(name="get_daily_bar", args=args, result=bar)],
                    answer=bar,
                )
            )
    assert check(live)
    rejected(lambda: check([dict(live[0], calls=[])] + live[1:]))
    rejected(lambda: check(live[:-1] + [dict(live[-1], answer=live[-2]["answer"])]))
    rejected(lambda: get_daily_bar("NVDA", "2025-11-01"))
    assert grade([0], 31999999999, 1000, 10) == 1
    for k, p in [(0.01, 1), (float("nan"), 1), (0, 32000000000)]:
        assert grade([k], p, 1000, 10) == 0
    print("PASS: four user turns, wrong tools/date, strict KL and memory gates")
    rows = trace(lambda s: [x % 128 for x in s.encode()][-32:])
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            bos_token_id=1,
            eos_token_id=2,
        )
    ).eval()

    class Bad(Reference):
        def step(self, ids, new_request):
            return super().step(ids, new_request) * 50

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "frozen"
        freeze(Reference(model), rows, d, "cpu", "toy", "toy")
        good = evaluate(Reference(model), d, "cpu")
        assert len(good["rounds"]) == 8 and max(good["kl"]) < 1e-8
        wrong = evaluate(Bad(model), d, "cpu")
        assert grade(wrong["kl"], 1, 1000, 10) == 0
        (d / "trace.json").write_text("[]")
        rejected(lambda: evaluate(Reference(model), d, "cpu"))
    print(
        "PASS: tiny Qwen2 CPU, 8 requests, reference, corrupted logits and tamper rejection"
    )


if __name__ == "__main__":
    main()
