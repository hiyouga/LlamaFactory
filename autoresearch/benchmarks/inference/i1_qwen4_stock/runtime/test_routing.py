"""Validate routing, CPU n-gram assembly and cached decode vs a native miniature model."""

import json
from pathlib import Path
import tempfile
from safetensors.torch import save_file
from qwen4_engine import torch, AutoModelForMultimodalLM, init_empty_weights, materialize, NGRAM, digest, ensure
from transformers import Qwen4MoeConfig

torch.manual_seed(123)
cfg = Qwen4MoeConfig(
    text_config=dict(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=2,
        hc_lowrank=16,
        layer_types=["linear_attention", "indexed_attention"],
        max_position_embeddings=256,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_budget=32,
        num_mtp_layers=0,
        ple_layer_ids=[1],
        heads_per_ngram=2,
        ngram_vocab_size_base=256,
        split_ngram_parts=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [6, 5, 5]},
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    ),
    vision_config=dict(
        depth=1, hidden_size=64, intermediate_size=64, num_heads=2, out_hidden_size=64, num_position_embeddings=16
    ),
)
with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
    path = Path(tmp)
    native = AutoModelForMultimodalLM.from_config(cfg, attn_implementation="eager", dtype=torch.bfloat16).eval()
    native.set_experts_implementation("eager")
    allstate = {}
    for key, x in native.state_dict().items():
        if NGRAM in key:
            for j, sl in enumerate(x.chunk(4, 0)):
                allstate[key.removesuffix("weight") + f"shard_{j}.weight"] = sl.clone()
        else:
            allstate[key] = x
    files = {}
    idx = {}
    for j in range(3):
        name = f"test-{j}.safetensors"
        data = {k: v for k, v in list(allstate.items())[j::3]}
        save_file(data, path / name)
        files[name] = dict(size=(path / name).stat().st_size, sha256=digest(path / name))
        for k in data:
            idx[k] = name
    with init_empty_weights(include_buffers=False):
        split = AutoModelForMultimodalLM.from_config(cfg, attn_implementation="eager", dtype=torch.bfloat16).eval()
    split.set_experts_implementation("eager")
    report = materialize(split, path, idx, files, 1)
    native.cuda()
    a = b = None
    worst = 0
    for step in range(8):
        ids = torch.tensor([[1, 10, 28, 50, 62, 22, 53, 31]] if step == 0 else [[step + 32]], device="cuda")
        full = native(input_ids=ids, cache=a, use_cache=True, logits_to_keep=1)
        ours = split(input_ids=ids, cache=b, use_cache=True, logits_to_keep=1)
        a, b = full.cache, ours.cache
        ensure(a is not None and b is not None, "missing cache")
        worst = max(worst, (full.logits - ours.logits).abs().max().item())
        torch.testing.assert_close(full.logits, ours.logits, rtol=0, atol=0)
    print(json.dumps(dict(report=report, steps=8, max_abs_diff=worst, device=torch.cuda.get_device_name(0))))
