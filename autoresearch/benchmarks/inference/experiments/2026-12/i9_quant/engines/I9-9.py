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
    """Load the artifact's per-row INT8 representation for offline conversion."""
    def __init__(self, layer):
        super().__init__()
        self.register_buffer("packed", torch.empty_like(layer.weight, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(layer.out_features, 1, dtype=torch.float32))
        self.bias = layer.bias

    def unpack(self, device):
        return self.packed.to(device=device, dtype=torch.float32).mul_(self.scale.to(device))


@torch.no_grad()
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
    model.eval()
    from transformers.modeling_outputs import CausalLMOutputWithPast
    F = torch.nn.functional
    bf = torch.bfloat16
    fp = torch.float8_e4m3fn
    width = cfg.hidden_size
    nh = cfg.num_attention_heads
    nk = cfg.num_key_value_heads
    hd = cfg.head_dim
    half = hd // 2
    hqk = nh + nk
    eps = cfg.rms_norm_eps
    one = torch.ones((), device=device, dtype=torch.float32)
    embedding = model.model.embed_tokens.weight.detach().to(device=device, dtype=bf)
    rotary = model.model.rotary_emb.to(device)

    def power2(x):
        return torch.exp2(torch.floor(torch.log2(x)))

    def norm_params(module):
        gamma = module.weight.detach().to(device=device, dtype=torch.float32)
        gain = power2((384.0 / width ** 0.5) / gamma.abs().amax().clamp_min_(1e-12))
        return gamma, (gamma * gain).to(bf), gain

    def encode(w, gain=None):
        lo, hi = torch.aminmax(w)
        scale = torch.maximum(lo.abs(), hi.abs()).clamp_min_(1e-12).div_(448.0)
        packed = w.div_(scale).to(fp).t()
        return packed, scale if gain is None else scale / gain

    def linear(x, spec, out_dtype=bf):
        return torch._scaled_mm(x.to(fp), spec[0], scale_a=one, scale_b=spec[1], out_dtype=out_dtype, use_fast_accum=True)

    def prepare_head():
        _, gamma, gain = norm_params(model.model.norm)
        source = embedding if cfg.tie_word_embeddings else model.lm_head.weight.detach()
        return gamma, encode(source.to(device=device, dtype=torch.float32, copy=True), gain)

    final_norm, head = prepare_head()

    def prepare_block(layer):
        att = layer.self_attn
        mlp = layer.mlp
        gamma, pre, gain = norm_params(layer.input_layernorm)
        qk = torch.cat((att.q_proj.unpack(device), att.k_proj.unpack(device)), dim=0)
        qk = qk.view(hqk, 2, half, width).transpose(1, 2).reshape(hqk * hd, width)
        qkg = torch.cat((att.q_norm.weight.expand(nh, hd), att.k_norm.weight.expand(nk, hd)), dim=0)
        qkg = qkg.view(hqk, 2, half).transpose(1, 2).reshape(hqk, hd).to(device=device, dtype=torch.float16)
        v = att.v_proj.unpack(device)
        bound = torch.linalg.vector_norm(v * gamma, dim=1).mul_(width ** 0.5)
        vg = power2(256.0 / bound.clamp_min_(2.0))
        v.mul_(vg[:, None])
        qkv = encode(torch.cat((qk, v), dim=0), gain)
        del qk, v
        o = att.o_proj.unpack(device)
        o.view(width, nk, nh // nk, hd).div_(vg.view(1, nk, 1, hd))
        out = encode(o)
        del o
        gamma, post, gain = norm_params(layer.post_attention_layernorm)
        gate = mlp.gate_proj.unpack(device)
        up = mlp.up_proj.unpack(device)
        ga = gate * gamma
        ua = up * gamma
        bound = torch.linalg.vector_norm(ga, dim=1).mul_(torch.linalg.vector_norm(ua, dim=1))
        bound.add_((ga * ua).sum(dim=1).abs_()).mul_(width * 0.5)
        del ga, ua
        ug = power2(256.0 / bound.clamp_min_(2.0))
        up.mul_(ug[:, None])
        gu = encode(torch.cat((gate, up), dim=0), gain)
        del gate, up
        down = mlp.down_proj.unpack(device)
        down.div_(ug[None, :])
        return pre, qkv, qkg, out, post, gu, encode(down)

    blocks = tuple(prepare_block(layer) for layer in model.model.layers)

    def make_phase(n):
        positions = torch.arange(n, device=device, dtype=torch.long).unsqueeze(0)
        cos, sin = rotary(embedding, positions)
        coeff = torch.stack((cos[0, :, :half], sin[0, :, :half]), dim=-1).to(torch.float16)
        return torch.view_as_complex(coeff).unsqueeze(1)

    def compute(tokens, last, phase):
        n = tokens.shape[0]
        x = F.embedding(tokens, embedding)
        for pre, qkv, qkg, out, post, gu, down in blocks:
            z = F.rms_norm(x, (width,), pre, eps)
            projections = linear(z, qkv, torch.float16).view(n, hqk + nk, hd)
            qk = F.rms_norm(projections[:, :hqk].contiguous(), (hd,), None, eps)
            pairs = torch.view_as_complex((qk * qkg).view(n, hqk, half, 2))
            pairs.mul_(phase)
            rotated = torch.view_as_real(pairs).view(n, hqk, hd)
            q, k = rotated.split((nh, nk), dim=1)
            v = projections[:, hqk:]
            a = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), is_causal=True, enable_gqa=True)
            x = x + linear(a.transpose(1, 2).reshape(n, nh * hd), out)
            z = F.rms_norm(x, (width,), post, eps)
            gate, up = linear(z, gu).chunk(2, dim=-1)
            x = x + linear(F.silu(gate).mul_(up), down)
        x = torch.index_select(x, 0, last)
        x = F.rms_norm(x, (width,), final_norm, eps)
        return linear(x, head).unsqueeze(0)

    class Service(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.graphs = {}
            self.stream = torch.cuda.Stream(device=device)

        def forward(self, input_ids, use_cache=False, logits_to_keep=1):
            length = input_ids.shape[1]
            n = (length + 31) // 32 * 32
            plan = self.graphs.get(n)
            if plan is None:
                tokens = torch.zeros(n, dtype=input_ids.dtype, device=device)
                tokens[:length].copy_(input_ids[0])
                last = torch.full((1,), length - 1, dtype=torch.long, device=device)
                phase = make_phase(n)
                if len(self.graphs) >= 4 or n > 2048:
                    logits = compute(tokens, last, phase)
                else:
                    current = torch.cuda.current_stream(device)
                    self.stream.wait_stream(current)
                    with torch.cuda.stream(self.stream):
                        logits = compute(tokens, last, phase)
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin()
                        output = compute(tokens, last, phase)
                        graph.capture_end()
                    current.wait_stream(self.stream)
                    self.graphs[n] = (tokens, last, phase, graph, output)
            else:
                tokens, last, phase, graph, logits = plan
                tokens[:length].copy_(input_ids[0])
                if length < n:
                    tokens[length:].zero_()
                last.fill_(length - 1)
                graph.replay()
            return CausalLMOutputWithPast(logits=logits)

    return Service().eval()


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
