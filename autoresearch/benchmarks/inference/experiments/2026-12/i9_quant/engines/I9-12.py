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
    """Load the original INT8 representation for one-time conversion."""
    def __init__(self, layer):
        super().__init__()
        self.register_buffer("packed", torch.empty_like(layer.weight, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(layer.out_features, 1, dtype=torch.float32))
        self.bias = layer.bias

    def matrix(self, gain=None):
        w = self.packed.float().mul_(self.scale)
        if gain is not None:
            w.mul_(gain)
        return w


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
    if cfg.tie_word_embeddings:
        model.tie_weights()
    from transformers.modeling_outputs import CausalLMOutputWithPast
    F = torch.nn.functional
    fp8 = torch.float8_e4m3fn
    bf16 = torch.bfloat16
    width = cfg.hidden_size
    heads = cfg.num_attention_heads
    kv = cfg.num_key_value_heads
    dim = cfg.head_dim
    eps = cfg.rms_norm_eps
    unit = torch.ones(1, device=device, dtype=torch.float32)

    class Projection(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            lo, hi = torch.aminmax(w)
            scale = torch.maximum(-lo, hi).clamp_min_(1e-12).div_(448.0).reshape(1)
            self.register_buffer('scale', scale)
            self.register_buffer('weight', w.div_(scale).to(fp8).t())

        def forward(self, x):
            a = x.to(dtype=fp8, memory_format=torch.contiguous_format)
            return torch._scaled_mm(a, self.weight, scale_a=unit, scale_b=self.scale,
                                    out_dtype=bf16, use_fast_accum=True)

    def interleave(w):
        return w.unflatten(0, (-1, 2, dim // 2)).transpose(1, 2).flatten(0, 2)

    def row_norm(w):
        return torch.linalg.vector_norm(w, dim=1).clamp_min_(1e-12)

    class Block(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            att = layer.self_attn
            gain = layer.input_layernorm.weight.float()
            q = interleave(att.q_proj.matrix(gain))
            k = interleave(att.k_proj.matrix(gain))
            v = att.v_proj.matrix(gain)
            vs = row_norm(v).reciprocal_().mul_(288.0 / (width ** 0.5))
            v.mul_(vs[:, None])
            self.qkv = Projection(torch.cat((q, k, v), dim=0))
            del q, k, v
            oscale = vs.view(kv, 1, dim).expand(kv, heads // kv, dim).reshape(-1)
            self.out = Projection(att.o_proj.matrix().div_(oscale))
            qgain = interleave(att.q_norm.weight).expand(heads, -1)
            kgain = interleave(att.k_norm.weight).expand(kv, -1)
            self.register_buffer('qk_gain', torch.cat((qgain, kgain), dim=0).float())

            mlp = layer.mlp
            gain = layer.post_attention_layernorm.weight.float()
            gate = mlp.gate_proj.matrix(gain)
            up = mlp.up_proj.matrix(gain)
            un = row_norm(up)
            bound = row_norm(gate).mul_(un).add_((gate * up).sum(1).abs_())
            us = bound.clamp_min_(1e-12).reciprocal_().mul_(576.0 / width)
            us = torch.minimum(us, un.reciprocal_().mul_(288.0 / (width ** 0.5)))
            up.mul_(us[:, None])
            self.gate_up = Projection(torch.cat((gate, up), dim=0))
            del gate, up
            self.down = Projection(mlp.down_proj.matrix().div_(us))

        def forward(self, x, phase):
            length = x.shape[0]
            a = F.rms_norm(x, (width,), eps=eps)
            qkv = self.qkv(a).view(length, heads + 2 * kv, dim)
            qk = F.rms_norm(qkv[:, :heads + kv], (dim,), eps=eps)
            qk = torch.mul(qk, self.qk_gain)
            pairs = torch.view_as_complex(qk.view(length, heads + kv, dim // 2, 2))
            pairs.mul_(phase)
            qk = torch.view_as_real(pairs).flatten(-2).to(bf16)
            q, k = qk.transpose(0, 1).unsqueeze(0).split((heads, kv), dim=1)
            v = qkv[:, heads + kv:].transpose(0, 1).unsqueeze(0)
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                  enable_gqa=heads != kv)
            x = self.out(ctx.transpose(1, 2).reshape(length, heads * dim)).add_(x)
            a = F.rms_norm(x, (width,), eps=eps)
            gate, up = self.gate_up(a).chunk(2, dim=-1)
            return self.down(F.silu(gate).mul_(up)).add_(x)

    class Decoder(torch.nn.Module):
        def __init__(self, source):
            super().__init__()
            core = source.model
            self.embed = core.embed_tokens
            self.rotary = core.rotary_emb
            self.blocks = torch.nn.ModuleList()
            for i in range(len(core.layers)):
                self.blocks.append(Block(core.layers[i]))
                core.layers[i] = torch.nn.Identity()
            self.head = Projection(source.lm_head.weight.float().mul_(core.norm.weight.float()))
            self.graphs = {}
            self.stream = None

        def phases(self, x):
            pos = torch.arange(x.shape[0], device=x.device, dtype=torch.long).unsqueeze(0)
            c, s = self.rotary(x.unsqueeze(0), pos)
            return torch.complex(c[0, :, :dim // 2].float(),
                                 s[0, :, :dim // 2].float()).unsqueeze(1)

        def decode(self, x, phase):
            for block in self.blocks:
                x = block(x, phase)
            return x

        def hidden(self, x):
            n = x.shape[0]
            size = ((n + 31) // 32) * 32
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=x.device)
                return self.decode(x, self.phases(x))
            if size not in self.graphs:
                if len(self.graphs) >= 6 or size > 2048:
                    return self.decode(x, self.phases(x))
                buf = x.new_empty((size, width))
                phase = self.phases(buf)
                graph = torch.cuda.CUDAGraph()
                current = torch.cuda.current_stream(x.device)
                self.stream.wait_stream(current)
                with torch.cuda.stream(self.stream):
                    graph.capture_begin()
                    result = self.decode(buf, phase)
                    graph.capture_end()
                current.wait_stream(self.stream)
                self.graphs[size] = (graph, buf, phase, result)
            graph, buf, phase, result = self.graphs[size]
            buf[:n].copy_(x)
            if n < size:
                buf[n:].zero_()
            graph.replay()
            return result[:n]

        def forward(self, input_ids, use_cache=False, logits_to_keep=0):
            x = self.hidden(self.embed(input_ids)[0])
            x = F.rms_norm(x[-logits_to_keep:], (width,), eps=eps)
            return CausalLMOutputWithPast(logits=self.head(x).unsqueeze(0))

    with torch.inference_mode():
        return Decoder(model.eval().to(device)).eval()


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
