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
    def __init__(self, layer):
        super().__init__()
        self.register_buffer("packed", torch.empty_like(layer.weight, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(layer.out_features, 1, dtype=torch.float32))
        self.bias = layer.bias

    def unpack(self):
        return self.packed.float().mul_(self.scale)

    def prepare(self, weight, activation_scale, saturate=False):
        self.scale = weight.abs().amax().clamp_min_(1e-12).div_(448).reshape(1)
        self.register_buffer("activation_scale", activation_scale.reshape(1))
        self.packed = weight.div_(self.scale).to(torch.float8_e4m3fn).t()
        self.saturate = saturate

    def forward(self, x):
        if self.saturate:
            x.clamp_(-448, 448)
        return torch._scaled_mm(
            x.contiguous().to(torch.float8_e4m3fn), self.packed,
            scale_a=self.activation_scale, scale_b=self.scale,
            out_dtype=torch.bfloat16, use_fast_accum=True)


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
    model.eval().to(device)
    from transformers.modeling_outputs import BaseModelOutputWithPast
    F = torch.nn.functional
    width = cfg.hidden_size
    heads = cfg.num_attention_heads
    kv = cfg.num_key_value_heads
    groups = heads // kv
    dim = model.model.layers[0].self_attn.head_dim
    eps = cfg.rms_norm_eps
    radius = 1.09 * width ** 0.5

    def activation_bound(w, gamma, scale, mlp):
        # Include the absolute rounding error of subnormal FP8 inputs.
        error = w.abs().sum(1).mul_(scale / 1024)
        weighted = w * gamma
        length = torch.linalg.vector_norm(weighted, dim=1)
        if not mlp:
            return length.mul_(radius).add_(error)
        # max |(a.z)(b.z)| on a ball is R^2 (||a|| ||b|| + |a.b|) / 2.
        a, b = weighted.chunk(2, 0)
        p, q = length.chunk(2, 0)
        u, v = error.chunk(2, 0)
        product = (p * q + (a * b).sum(1).abs()) * (0.5 * radius ** 2)
        return product + radius * (p * v + q * u) + u * v

    def scale_norm(norm):
        gamma = norm.weight.float()
        scale = (gamma.abs().amax() * (width ** 0.5 / 384)).clamp_min_(1e-12)
        scale = scale.log2_().ceil_().exp2_().reshape(1)
        norm.weight.copy_(gamma / scale)
        return gamma, scale

    def prepare_pair(projections, output, norm, mlp):
        gamma, scale = scale_norm(norm)
        w = torch.cat([p.unpack() for p in projections], dim=0)
        count = projections[-1].packed.shape[0]
        right = w[-count:]
        bound = activation_bound(w if mlp else right, gamma, scale, mlp)
        # Limit the shared FP8 weight range to preserve the other projection.
        ceiling = 8 * w[:-count].abs().amax() / right.abs().amax(1).clamp_min_(1e-12)
        gain = torch.minimum(368 / bound.clamp_min_(1e-12), ceiling).clamp_min_(1e-12)
        right.mul_(gain[:, None])
        first = projections[0]
        first.prepare(w, scale)
        del w, right
        # Check the bound again using the actual rounded FP8 coefficients.
        rounded = first.packed.t()
        if not mlp:
            rounded = rounded[-count:]
        rounded = rounded.float().mul_(first.scale)
        limit = activation_bound(rounded, gamma, scale, mlp)
        saturate = bool((limit.amax() > 408).item())
        if not mlp:
            gain = gain.view(kv, dim).repeat_interleave(groups, dim=0).reshape(-1)
        output.prepare(output.unpack().div_(gain), torch.ones_like(scale), saturate)

    gains = []
    for layer in model.model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        prepare_pair((attn.q_proj, attn.k_proj, attn.v_proj), attn.o_proj,
                     layer.input_layernorm, False)
        del attn.k_proj, attn.v_proj
        prepare_pair((mlp.gate_proj, mlp.up_proj), mlp.down_proj,
                     layer.post_attention_layernorm, True)
        del mlp.up_proj
        gains.append(torch.cat((attn.q_norm.weight.expand(groups, -1),
                                attn.k_norm.weight[None, :]), dim=0))

    class Decoder(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
            self.register_buffer('qk_gain', torch.stack(gains)[:, None, :, None, :])
            self.graphs = {}
            self.stream = torch.cuda.Stream(device=device)

        def tables(self, x):
            n = x.shape[0]
            positions = torch.arange(n, device=x.device)[None, :]
            cos, sin = self.net.rotary_emb(x.unsqueeze(0), positions)
            lo, hi = sin.chunk(2, dim=-1)
            signed = torch.cat((-lo, hi), dim=-1)
            cos = cos.reshape(1, n, 1, 1, dim) * self.qk_gain
            sin = signed.reshape(1, n, 1, 1, dim) * self.qk_gain.roll(dim // 2, -1)
            return cos, sin

        def decode(self, x, cos, sin):
            n = x.shape[0]
            for i, layer in enumerate(self.net.layers):
                a = layer.self_attn
                m = layer.mlp
                z = F.rms_norm(x, (width,), layer.input_layernorm.weight, eps)
                qkv = a.q_proj(z)
                qk, v = qkv.split(((heads + kv) * dim, kv * dim), dim=-1)
                qk = F.rms_norm(qk.view(n, groups + 1, kv, dim), (dim,), None, eps)
                lo, hi = qk.chunk(2, dim=-1)
                qk = (qk * cos[i]).addcmul_(torch.cat((hi, lo), dim=-1), sin[i])
                q, k = qk.view(n, heads + kv, dim).split((heads, kv), dim=1)
                context = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.view(n, kv, dim).transpose(0, 1).unsqueeze(0),
                    is_causal=True, enable_gqa=True, scale=a.scaling)
                x = x + a.o_proj(context.transpose(1, 2).reshape(n, heads * dim))
                z = F.rms_norm(x, (width,), layer.post_attention_layernorm.weight, eps)
                gate, up = m.gate_proj(z).chunk(2, dim=-1)
                x = x + m.down_proj(F.silu(gate).mul_(up))
            return self.net.norm(x)

        def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
            if inputs_embeds is None:
                inputs_embeds = self.net.embed_tokens(input_ids)
            x = inputs_embeds.squeeze(0)
            n = x.shape[0]
            size = (n + 31) // 32 * 32
            entry = self.graphs.pop(size, None)
            if entry is None:
                if len(self.graphs) >= 4:
                    self.graphs.pop(next(iter(self.graphs)))
                buf = x.new_zeros((size, width))
                buf[:n].copy_(x)
                tables = self.tables(buf)
                current = torch.cuda.current_stream(device)
                self.stream.wait_stream(current)
                with torch.cuda.stream(self.stream):
                    y = self.decode(buf, *tables)
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    try:
                        result = self.decode(buf, *tables)
                    finally:
                        graph.capture_end()
                current.wait_stream(self.stream)
                y.record_stream(current)
                entry = (buf, tables, graph, result)
            else:
                buf, tables, graph, result = entry
                buf[:n].copy_(x)
                if n < size:
                    buf[n:].zero_()
                graph.replay()
                y = result
            self.graphs[size] = entry
            return BaseModelOutputWithPast(last_hidden_state=y[:n].unsqueeze(0))

    class VocabLinear(RowLinear):
        def __init__(self, linear, activation_scale):
            super().__init__(linear)
            self.register_buffer('activation_scale', activation_scale.reshape(1))
            low, high = torch.aminmax(linear.weight)
            self.scale = torch.maximum(-low, high).float().clamp_min_(1e-12).div_(448).reshape(1)
            packed = self.packed.view(torch.float8_e4m3fn)
            for dst, src in zip(packed.split(4096), linear.weight.split(4096)):
                dst.copy_(src.float().div_(self.scale))
            self.packed = packed.t()
            self.saturate = False

        def forward(self, x):
            scores = super().forward(x.reshape(-1, width))
            return scores.reshape(*x.shape[:-1], self.packed.shape[1])

    _, head_scale = scale_norm(model.model.norm)
    model.lm_head = VocabLinear(model.lm_head, head_scale)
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
