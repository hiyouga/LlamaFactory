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
    def __init__(self, layer=None):
        super().__init__()
        if layer is not None:
            self.register_buffer("packed", torch.empty_like(layer.weight, dtype=torch.int8))
            self.register_buffer("scale", torch.empty(layer.out_features, 1, dtype=torch.float32))
            self.bias = layer.bias

    def unpack(self):
        weight = self.packed.float().mul_(self.scale)
        self.packed = None
        self.scale = None
        return weight

    @classmethod
    def fp8(cls, weight, x_scale):
        module = cls()
        low, high = torch.aminmax(weight)
        scale = torch.maximum(-low, high).clamp_min_(1e-12).div_(448.0)
        matrix = weight.div_(scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
        module.register_buffer('weight', matrix.t())
        module.register_buffer('scale', scale)
        module.register_buffer('x_scale', x_scale)
        return module

    def forward(self, x):
        a = x.to(torch.float8_e4m3fn, memory_format=torch.contiguous_format)
        return torch._scaled_mm(a, self.weight, scale_a=self.x_scale,
                                scale_b=self.scale, out_dtype=torch.bfloat16,
                                use_fast_accum=True)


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
    model.eval().requires_grad_(False).to(device)
    from transformers.modeling_outputs import CausalLMOutputWithPast

    F = torch.nn.functional
    hidden = cfg.hidden_size
    heads = cfg.num_attention_heads
    kv_heads = cfg.num_key_value_heads
    groups = heads // kv_heads
    dim = cfg.head_dim
    half = dim // 2
    q_width = heads * dim
    kv_width = kv_heads * dim
    qk_width = q_width + kv_width
    eps = cfg.rms_norm_eps
    root = hidden ** 0.5
    one = torch.ones((), device=device, dtype=torch.float32)

    def gain(bound):
        return torch.exp2(torch.floor(torch.log2(320.0 / bound.clamp_min(1e-10))))

    def scaled_norm(norm):
        w = norm.weight.float()
        factor = gain(w.abs().amax() * root)
        return (w * factor).bfloat16(), factor.reciprocal()

    class Block(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            attn = layer.self_attn
            mlp = layer.mlp
            pre, pre_scale = scaled_norm(layer.input_layernorm)
            post, post_scale = scaled_norm(layer.post_attention_layernorm)
            self.register_buffer('pre', pre)
            self.register_buffer('post', post)

            q = attn.q_proj.unpack()
            k = attn.k_proj.unpack()
            v = attn.v_proj.unpack()
            out = attn.o_proj.unpack()
            v_bound = torch.linalg.vector_norm(
                v * layer.input_layernorm.weight.float(), dim=1) * root
            v_gain = gain(v_bound)
            common = float(v_gain.amin().item())
            v_gain.clamp_max_(common * 8.0)
            q.mul_(common)
            k.mul_(common)
            self.qk_eps = eps * common * common
            v.mul_(v_gain[:, None])
            out.view(hidden, kv_heads, groups, dim).div_(
                v_gain.view(1, kv_heads, 1, dim))
            self.qkv = RowLinear.fp8(torch.cat((q, k, v), dim=0), pre_scale)
            self.output = RowLinear.fp8(out, one)
            del q, k, v, out

            gate = mlp.gate_proj.unpack()
            up = mlp.up_proj.unpack()
            down = mlp.down_proj.unpack()
            norm = layer.post_attention_layernorm.weight.float()
            a = gate * norm
            b = up * norm
            bound = torch.linalg.vector_norm(a, dim=1) * torch.linalg.vector_norm(b, dim=1)
            bound.add_((a * b).sum(dim=1).abs()).mul_(hidden * 0.5)
            del a, b
            up_gain = gain(bound).clamp_max_(16.0)
            up.mul_(up_gain[:, None])
            down.div_(up_gain[None, :])
            self.gate_up = RowLinear.fp8(torch.cat((gate, up), dim=0), post_scale)
            self.down = RowLinear.fp8(down, one)

        def forward(self, x, coefficients):
            length = x.shape[0]
            z = F.rms_norm(x, (hidden,), self.pre, eps)
            qkv = self.qkv(z)
            qk = qkv[:, :qk_width].contiguous().view(length, groups + 1, kv_heads, dim)
            qk = F.rms_norm(qk, (dim,), eps=self.qk_eps)
            cosine, negative_sine, positive_sine = coefficients
            rotated = qk * cosine
            rotated[..., :half].addcmul_(qk[..., half:], negative_sine)
            rotated[..., half:].addcmul_(qk[..., :half], positive_sine)
            q = rotated[:, :groups].reshape(length, heads, dim).transpose(0, 1).unsqueeze(0)
            k = rotated[:, groups].transpose(0, 1).unsqueeze(0)
            v = qkv[:, qk_width:].view(length, kv_heads, dim).transpose(0, 1).unsqueeze(0)
            context = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            context = context.transpose(1, 2).reshape(length, q_width)
            x = self.output(context).add_(x)
            z = F.rms_norm(x, (hidden,), self.post, eps)
            gate, up = self.gate_up(z).chunk(2, dim=-1)
            return self.down(F.silu(gate).mul_(up)).add_(x)

    class Bucket:
        def __init__(self, buffer, coefficients):
            self.buffer = buffer
            self.coefficients = coefficients
            self.graph = None
            self.output = None

    class Engine(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.embedding = base.model.embed_tokens
            self.rotary = base.model.rotary_emb
            gains = []
            self.blocks = torch.nn.ModuleList()
            for layer in base.model.layers:
                attn = layer.self_attn
                gains.append(torch.cat((attn.q_norm.weight.reshape(1, dim).expand(groups, dim),
                                        attn.k_norm.weight.reshape(1, dim)), dim=0))
                self.blocks.append(Block(layer))
            self.register_buffer('qk_gains', torch.stack(gains).view(-1, 1, groups + 1, 1, dim))
            final_norm, final_scale = scaled_norm(base.model.norm)
            self.register_buffer('final_norm', final_norm)
            self.head = RowLinear.fp8(base.lm_head.weight.float(), final_scale)
            self.buckets = {}
            self.stream = torch.cuda.Stream(device=device)

        def coefficients(self, length):
            positions = torch.arange(length, device=device, dtype=torch.long).unsqueeze(0)
            cosine, sine = self.rotary(self.embedding.weight, positions)
            cosine = cosine.reshape(1, length, 1, 1, dim)
            sine = sine.reshape(1, length, 1, 1, dim)
            gamma = self.qk_gains
            c = gamma * cosine
            left = gamma[..., half:] * (-sine[..., :half])
            right = gamma[..., :half] * sine[..., half:]
            return tuple(zip(c.unbind(0), left.unbind(0), right.unbind(0)))

        def decode(self, bucket):
            x = bucket.buffer
            for block, coefficients in zip(self.blocks, bucket.coefficients):
                x = block(x, coefficients)
            return F.rms_norm(x, (hidden,), self.final_norm, eps)

        def forward(self, input_ids, use_cache=False, logits_to_keep=1):
            n = input_ids.shape[1]
            length = ((n + 31) // 32) * 32
            current = torch.cuda.current_stream(device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                bucket = self.buckets.get(length)
                fresh = bucket is None
                if fresh:
                    buffer = self.embedding.weight.new_empty((length, hidden))
                    bucket = Bucket(buffer, self.coefficients(length))
                    if len(self.buckets) >= 6:
                        self.buckets.pop(next(iter(self.buckets)))
                    self.buckets[length] = bucket
                torch.index_select(self.embedding.weight, 0, input_ids[0], out=bucket.buffer[:n])
                if length > n:
                    bucket.buffer[n:].zero_()
                if fresh:
                    states = self.decode(bucket)
                else:
                    if bucket.graph is None:
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin()
                        try:
                            bucket.output = self.decode(bucket)
                        finally:
                            graph.capture_end()
                        bucket.graph = graph
                    bucket.graph.replay()
                    states = bucket.output
                start = max(0, n - logits_to_keep) if logits_to_keep else 0
                logits = self.head(states[start:n]).unsqueeze(0)
            current.wait_stream(self.stream)
            return CausalLMOutputWithPast(logits=logits)

    return Engine(model).eval()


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
