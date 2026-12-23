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

    def prepare(self):
        self.register_buffer("weight", self.unpack().to(torch.bfloat16))
        del self.packed, self.scale

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias)

    class FP8MLP(torch.nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.act_fn = mlp.act_fn
            self.down_proj = mlp.down_proj
            weight = torch.cat((mlp.gate_proj.unpack(), mlp.up_proj.unpack()), dim=0)
            self.limit = torch.finfo(torch.float8_e4m3fn).max
            scale = weight.abs().amax().clamp_min_(1e-8).div_(self.limit).reshape(1)
            weight.div_(scale).clamp_(-self.limit, self.limit)
            self.register_buffer("weight_t", weight.to(torch.float8_e4m3fn).t())
            self.register_buffer("weight_scale", scale)
            self.register_buffer("input_scale", torch.ones_like(scale))

        def forward(self, x):
            a = x.reshape(-1, x.shape[-1]).clamp(-self.limit, self.limit).to(torch.float8_e4m3fn)
            projected = torch._scaled_mm(
                a, self.weight_t,
                scale_a=self.input_scale, scale_b=self.weight_scale,
                out_dtype=torch.bfloat16, use_fast_accum=True,
            )
            gate, up = projected.chunk(2, dim=-1)
            return self.down_proj(self.act_fn(gate) * up).reshape_as(x)

    class GraphDecoder(torch.nn.Module):
        def __init__(self, decoder):
            super().__init__()
            self.decoder = decoder
            self.stream = torch.cuda.Stream(device=decoder.embed_tokens.weight.device)
            self.plans = {}

        def blocks(self, hidden):
            positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
            rotary = self.decoder.rotary_emb(hidden, positions)
            for block in self.decoder.layers:
                hidden = block(
                    hidden, attention_mask=None, position_ids=positions,
                    position_embeddings=rotary, use_cache=False,
                )
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
            return hidden

        def forward(self, input_ids=None, **kwargs):
            from transformers.modeling_outputs import BaseModelOutputWithPast
            if (input_ids is None or kwargs.get('use_cache') or
                    getattr(self.decoder, 'has_sliding_layers', False) or
                    any(kwargs.get(k) is not None for k in (
                        'attention_mask', 'position_ids', 'past_key_values', 'inputs_embeds')) or
                    kwargs.get('output_attentions') or kwargs.get('output_hidden_states')):
                return self.decoder(input_ids=input_ids, **kwargs)
            batch, length = input_ids.shape
            capacity = ((length + 31) // 32) * 32
            key = (batch, capacity)
            plan = self.plans.pop(key, None)
            if plan is None and len(self.plans) >= 4:
                self.plans.pop(next(iter(self.plans)))
            caller = torch.cuda.current_stream(input_ids.device)
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                embeddings = self.decoder.embed_tokens(input_ids)
                if plan is None:
                    buf = embeddings.new_empty((batch, capacity, embeddings.shape[-1]))
                    graph = None
                    graph_output = None
                else:
                    buf, graph, graph_output = plan
                buf[:, :length].copy_(embeddings)
                if length < capacity:
                    buf[:, length:].zero_()
                if plan is None:
                    hidden = self.blocks(buf)
                else:
                    if graph is None:
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin()
                        try:
                            graph_output = self.blocks(buf)
                        finally:
                            graph.capture_end()
                    graph.replay()
                    hidden = graph_output
                self.plans[key] = (buf, graph, graph_output)
                result = self.decoder.norm(hidden[:, :length])
            caller.wait_stream(self.stream)
            result.record_stream(caller)
            return BaseModelOutputWithPast(last_hidden_state=result)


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
    model.to(device)
    with torch.no_grad():
        for block in model.model.layers:
            if block.mlp.gate_proj.bias is None and block.mlp.up_proj.bias is None:
                block.mlp = RowLinear.FP8MLP(block.mlp)
        for layer in model.modules():
            if isinstance(layer, RowLinear):
                layer.prepare()
    model.model = RowLinear.GraphDecoder(model.model)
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
