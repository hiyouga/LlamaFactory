"""I9 starter. A single file serves the build and the offline inference phase."""
import json
from pathlib import Path
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM


@torch.inference_mode()
def pack(weights, artifact, device="cuda"):
    """Per-output-channel symmetric INT8. Keep embeddings, norms and head BF16."""
    state = {}
    for shard in sorted(weights.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                value = f.get_tensor(key)
                if key.startswith("model.layers.") and key.endswith(".weight") and value.ndim == 2:
                    values = value.to(device=device, dtype=torch.float32)
                    scale = values.abs().amax(dim=1, keepdim=True).clamp_min_(1e-8).div_(127)
                    quant = values.div_(scale).round_().clamp_(-127, 127).to(torch.int8)
                    name = key.removesuffix("weight")
                    state[name + "packed"] = quant.cpu()
                    state[name + "scale"] = scale.cpu()
                    del values, scale, quant
                else:
                    state[key] = value.contiguous()
    save_file(state, str(artifact / "weights.safetensors"))
    shutil.copyfile(weights / "config.json", artifact / "config.json")


class RowLinear(torch.nn.Module):
    """Load INT8 rows and prepare native FP8 projections once."""
    limit = torch.finfo(torch.float8_e4m3fn).max

    def __init__(self, layer):
        super().__init__()
        self.register_buffer("packed", torch.empty_like(layer.weight, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(layer.out_features, 1, dtype=torch.float32))
        self.bias = layer.bias

    @torch.no_grad()
    def prepare(self, *others, norm=None):
        parts = (self,) + others
        self.widths = tuple(p.packed.shape[0] for p in parts)
        weights = [p.packed.float().mul_(p.scale) for p in parts]
        weight = torch.cat(weights, dim=0) if others else weights[0]
        del weights
        if others and self.bias is not None:
            self.bias = torch.nn.Parameter(torch.cat([p.bias for p in parts]), requires_grad=False)
        self.scale = weight.abs().amax().clamp_min_(1e-12).div_(self.limit)
        self.packed = weight.div_(self.scale).to(torch.float8_e4m3fn)
        activation_scale = None
        if norm is not None:
            # RMS-normalized coordinates are bounded by sqrt(hidden_size).
            bound = norm.weight.float().abs().amax().clamp_min_(1e-12)
            bound = bound * (norm.weight.numel() ** 0.5) * (1 + 2 * torch.finfo(norm.weight.dtype).eps)
            activation_scale = torch.exp2(torch.ceil(torch.log2(bound / self.limit)))
            norm.weight.div_(activation_scale)
        self.register_buffer('activation_scale', activation_scale)
        return self

    def forward(self, x):
        rows = x.reshape(-1, x.shape[-1])
        scale = self.activation_scale
        if scale is None:
            scale = rows.abs().amax().float().clamp_min_(1e-12).div_(self.limit)
            rows = rows / scale
        out = torch._scaled_mm(
            rows.to(torch.float8_e4m3fn), self.packed.t(),
            scale_a=scale, scale_b=self.scale,
            out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        if self.bias is not None:
            out.add_(self.bias)
        return out.view(*x.shape[:-1], -1)


def restore(artifact, device="cuda"):
    cfg = AutoConfig.from_pretrained(str(artifact), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    for name, layer in list(model.named_modules()):
        if name.startswith("model.layers.") and isinstance(layer, torch.nn.Linear):
            parent, attr = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), attr, RowLinear(layer))
    # The tied head may be omitted by safetensors. No other missing tensor is allowed.
    result = model.load_state_dict(load_file(str(artifact / "weights.safetensors")), strict=False)
    allowed = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
    if set(result.missing_keys) - allowed or result.unexpected_keys:
        raise ValueError(str(result))
    model.eval().to(device)
    if cfg.tie_word_embeddings:
        model.tie_weights()

    from transformers.modeling_outputs import BaseModelOutputWithPast
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    for block in model.model.layers:
        attn = block.self_attn
        attn.qkv_proj = attn.q_proj.prepare(attn.k_proj, attn.v_proj, norm=block.input_layernorm)
        del attn.q_proj, attn.k_proj, attn.v_proj
        attn.o_proj.prepare()
        mlp = block.mlp
        mlp.gate_up_proj = mlp.gate_proj.prepare(mlp.up_proj, norm=block.post_attention_layernorm)
        del mlp.gate_proj, mlp.up_proj
        mlp.down_proj.prepare()

    class Decoder(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.config = base.config
            self.embed_tokens = base.embed_tokens
            self.layers = base.layers
            self.rotary_emb = base.rotary_emb
            self.norm = base.norm
            self.graphs = {}
            self.stream = torch.cuda.Stream(device=device)

        def compute(self, x):
            batch, length, _ = x.shape
            positions = torch.arange(length, device=x.device).unsqueeze(0)
            cos, sin = self.rotary_emb(x, positions)
            for block in self.layers:
                attn = block.self_attn
                qkv = attn.qkv_proj(block.input_layernorm(x))
                q, k, v = qkv.split(attn.qkv_proj.widths, dim=-1)
                shape = (batch, length, -1, attn.head_dim)
                q = attn.q_norm(q.view(shape)).transpose(1, 2)
                k = attn.k_norm(k.view(shape)).transpose(1, 2)
                v = v.view(shape).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                y = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True, scale=attn.scaling, enable_gqa=True,
                )
                x = x + attn.o_proj(y.transpose(1, 2).reshape(batch, length, -1))
                mlp = block.mlp
                gu = mlp.gate_up_proj(block.post_attention_layernorm(x))
                gate, up = gu.split(mlp.gate_up_proj.widths, dim=-1)
                x = x + mlp.down_proj(mlp.act_fn(gate) * up)
            return self.norm(x)

        def forward(self, input_ids=None, **kwargs):
            x = self.embed_tokens(input_ids)
            length = x.shape[1]
            width = ((length + 31) // 32) * 32
            entry = self.graphs.get(width)
            if entry is not None:
                graph, buf, out = entry
                buf[:, :length].copy_(x)
                if width > length:
                    buf[:, length:].zero_()
                graph.replay()
                y = out
            else:
                buf = torch.nn.functional.pad(x, (0, 0, 0, width - length))
                if len(self.graphs) < 4:
                    current = torch.cuda.current_stream(x.device)
                    self.stream.wait_stream(current)
                    with torch.cuda.stream(self.stream):
                        y = self.compute(buf)
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin()
                        out = self.compute(buf)
                        graph.capture_end()
                    current.wait_stream(self.stream)
                    self.graphs[width] = (graph, buf, out)
                else:
                    y = self.compute(buf)
            return BaseModelOutputWithPast(last_hidden_state=y[:, :length])

    model.model = Decoder(model.model)
    return model.eval()


@torch.inference_mode()
def route(model, msg, device="cuda"):
    ids = torch.tensor([msg["ids"]], dtype=torch.long, device=device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
    return {"tag": msg["tag"], "logits": logits[msg["choices"]].float().tolist()}


def emit(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def main():
    kind, _, phase = sys.argv[1:]
    if kind != "small" or phase not in ("pack", "serve") or torch.cuda.device_count() != 1:
        raise RuntimeError("expected I9 worker on one GPU")
    artifact = Path("/artifact")
    if phase == "serve":
        if Path("/weights").exists():
            raise RuntimeError("raw weights must be absent")
        model = restore(artifact)
    emit(dict(ready=kind, devices=1, torch=str(torch.__version__)))
    for line in sys.stdin:
        msg = json.loads(line)
        if msg == "close":
            emit(dict(reserved=torch.cuda.max_memory_reserved()))
            break
        if phase == "pack" and msg["op"] == "pack":
            pack(Path("/weights"), artifact)
            emit({"packed": True})
        elif phase == "serve" and msg["op"] == "route":
            emit(route(model, msg))
        else:
            raise ValueError("unexpected operation")


if __name__ == "__main__":
    main()
