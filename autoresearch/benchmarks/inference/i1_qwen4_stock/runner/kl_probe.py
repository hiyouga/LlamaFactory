"""Test the I1 starter with a tiny random Qwen4 MoE and explicit eager experts."""
import sys
import tempfile
from pathlib import Path

import json, os
os.environ["USE_HUB_KERNELS"]="0"
root=Path(__file__).resolve().parents[1]
legacy=root/"legacy/autoresearch"
sys.path[:0]=[str(legacy),str(root)]
from reference.freeze import freeze
from judge import evaluate
from runner.core import plans
from runner.freeze_stock import uncached_audit
from runner.i1 import validate_trace, replay
import torch
from transformers import AutoModelForMultimodalLM, Qwen4MoeConfig

sys.path.insert(0, str((legacy/"benchmarks/harbor/i1-qwen4-stock/environment").resolve()))
from engine import Engine

torch.manual_seed(123)
cfg = Qwen4MoeConfig(
    text_config=dict(
        vocab_size=128, hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, linear_key_head_dim=32, linear_value_head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=2, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_count=2, hc_lowrank=16,
        layer_types=["linear_attention", "indexed_attention"], max_position_embeddings=256,
        indexer_n_heads=2, indexer_head_dim=32, indexer_budget=32, num_mtp_layers=0,
        ple_layer_ids=[1], heads_per_ngram=2, ngram_vocab_size_base=256, split_ngram_parts=1,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [6, 5, 5]},
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    ),
    vision_config=dict(depth=1, hidden_size=64, intermediate_size=64, num_heads=2,
                       out_hidden_size=64, num_position_embeddings=16),
)
with tempfile.TemporaryDirectory() as path:
    tiny = AutoModelForMultimodalLM.from_config(cfg, attn_implementation="eager")
    params = sum(p.numel() for p in tiny.parameters())
    if not 0 < params < 5_000_000:
        raise RuntimeError(f"Unexpected model size {params}")
    tiny.save_pretrained(path)
    del tiny
    engine = Engine(path)
    # Transformers 5.27.1 auto selection reads memory_clock_rate, missing in torch 2.8.
    engine.model.set_experts_implementation("eager")

    class Uncached:
        def reset(self):
            self.ids=None
        def step(self,ids,new_request):
            self.ids=ids if new_request else torch.cat([self.ids,ids],dim=-1)
            return engine.model(input_ids=self.ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()

    torch.cuda.reset_peak_memory_stats()
    rows=[dict(session=r["session"],turn=r["turn"],phase=r["phase"],
          prefix=[1]+list(range(12,19+i)),continuation=[33,44,23+i,20]) for i,r in enumerate(plans("I1"))]
    frozen=Path(path)/"frozen"
    lens=validate_trace(rows,128)
    freeze(Uncached(),rows,frozen,"cuda","tiny-uncached","tiny-random")
    metrics=evaluate(engine,frozen,"cuda")
    metrics["peak_bytes"]=torch.cuda.max_memory_reserved()
    report=replay(metrics,lens)
    audit=uncached_audit(engine.model,rows,frozen)
    result=dict(official=0,backend="random tiny Qwen4 MoE",params=params,audit=audit,
        dtype=str(next(engine.model.parameters()).dtype),vocab=128,metrics=metrics,lengths=lens,report=report,
        device=torch.cuda.get_device_name(0),torch=str(torch.__version__),reference="same weights, recompute without cache")
    target=Path(os.environ["RSI_RUN"])/"tiny.json"
    target.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(target,params,report["samples"],report["max_kl"],result["dtype"])
