"""Single-file independent starting point for the v0.4 service tasks."""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

CHUNK = 1024


def prompt(row, history):
    def draw(seed, count):
        gen = torch.Generator().manual_seed(seed)
        return torch.randint(100, 20000, (count,), generator=gen).tolist()

    if "prompt_ids" in row:
        if len(row["prompt_ids"]) != row["input_tokens"]:
            raise ValueError("short document")
        return list(row["prompt_ids"])
    previous = history[row["session"]] if row["turn"] > 1 else []
    return previous + draw(row["seed"] + 1000003 * row["turn"], row["input_tokens"] - len(previous))


class Engine:
    def __init__(self, model, device="cuda"):
        self.model = model
        self.device = device
        self.groups = []
        self.reset()

    def reset(self):
        self.history = {}
        for lane in self.groups:
            lane[1] = None

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _select(self, logits, answer):
        answer[:1].copy_(logits.argmax(-1))
        answer[1:].copy_(torch.isfinite(logits).all(-1))

    def _prefill(self, row):
        slot = row["session"]
        seq = prompt(row, self.history)
        self.history[slot] = seq
        n = len(seq)
        ids = torch.tensor([seq], dtype=torch.long, device=self.device)
        cache = None
        for offset in range(0, n, CHUNK):
            logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
        answer = ids.new_empty((2,))
        self._select(logits, answer)
        state = {"rid": row["rid"], "answer": answer, "length": n}
        if row["output_tokens"] > 1:
            capacity = n + row["output_tokens"] - 1
            buffers = []
            for block in cache.layers:
                k, v = block.keys, block.values
                keys = k.new_empty((*k.shape[:2], capacity, k.shape[-1]))
                values = v.new_empty((*v.shape[:2], capacity, v.shape[-1]))
                keys[:, :, :n].copy_(k)
                values[:, :, :n].copy_(v)
                buffers.append((keys, values))
            state["kv"] = buffers
            state["position"] = ids.new_full((1,), n)
            weight = self.model.model.layers[0].self_attn.o_proj.weight
            state["projected"] = weight.new_empty((1, weight.shape[0]))
            state["done"] = torch.cuda.Event()
        return state

    def _rotate(self, x, cos, sin):
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin

    def _record(self, state):
        core = self.model.model
        layers = core.layers
        pool = torch.cuda.graph_pool_handle()
        graphs = []
        position = state["position"]
        answer = state["answer"]
        projected = state["projected"].view(1, 1, -1)
        for i in range(len(layers) + 1):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=pool)
            if i == 0:
                x = core.embed_tokens(answer[:1].view(1, 1))
                cos, sin = core.rotary_emb(x, position.view(1, 1))
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
            else:
                previous = layers[i - 1]
                x = x + projected
                x = x + previous.mlp(previous.post_attention_layernorm(x))
            if i < len(layers):
                layer = layers[i]
                attn = layer.self_attn
                y = layer.input_layernorm(x)
                shape = (1, 1, -1, attn.head_dim)
                q = attn.q_norm(attn.q_proj(y).view(shape)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(y).view(shape)).transpose(1, 2)
                v = attn.v_proj(y).view(shape).transpose(1, 2)
                q = self._rotate(q, cos, sin)
                k = self._rotate(k, cos, sin)
                keys, values = state["kv"][i]
                keys.index_copy_(2, position, k)
                values.index_copy_(2, position, v)
            else:
                logits = self.model.lm_head(core.norm(x))[:, -1]
                self._select(logits, answer)
                position.add_(1)
                q = None
            graph.capture_end()
            graphs.append((graph, q, x))
        state["graphs"] = graphs
        state["rope"] = (cos, sin)

    def _decode(self, lanes):
        lanes.sort(key=lambda lane: lane[1]["length"], reverse=True)
        for stream, state in lanes:
            state["length"] += 1
        parallel = len(lanes) > 1
        for i, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            weight = attn.o_proj.weight.t()
            for stream, state in lanes:
                with torch.cuda.stream(stream):
                    graph, query, residual = state["graphs"][i]
                    graph.replay()
                    keys, values = state["kv"][i]
                    n = state["length"]
                    context = torch.nn.functional.scaled_dot_product_attention(
                        query, keys[:, :, :n], values[:, :, :n],
                        dropout_p=0.0, is_causal=False, scale=attn.scaling,
                        enable_gqa=True)
                    flat = context.transpose(1, 2).reshape(1, -1)
                    if attn.o_proj.bias is None:
                        torch.mm(flat, weight, out=state["projected"])
                    else:
                        state["projected"].copy_(attn.o_proj(flat))
                    if parallel:
                        state["done"].record(stream)
            if parallel:
                for stream, state in lanes:
                    for other_stream, other in lanes:
                        if other is not state:
                            stream.wait_event(other["done"])
        for stream, state in lanes:
            with torch.cuda.stream(stream):
                state["graphs"][-1][0].replay()

    @torch.inference_mode()
    def step(self, rows):
        if not rows:
            return []
        parent = torch.cuda.current_stream()
        active = {lane[1]["rid"]: lane for lane in self.groups if lane[1] is not None}
        ordered = []
        fresh = []
        decoding = []
        for row in rows:
            if row["step"] == 0:
                lane = next((item for item in self.groups if item[1] is None), None)
                if lane is None:
                    lane = [torch.cuda.Stream(), None]
                    self.groups.append(lane)
                stream = lane[0]
                stream.wait_stream(parent)
                with torch.cuda.stream(stream):
                    lane[1] = self._prefill(row)
                if row["output_tokens"] > 1:
                    fresh.append(lane)
            else:
                lane = active[row["rid"]]
                decoding.append(lane)
            ordered.append(lane)
        for stream, state in fresh:
            with torch.cuda.stream(stream):
                self._record(state)
        if decoding:
            self._decode(decoding)
        for stream, state in ordered:
            parent.wait_stream(stream)
        answers = torch.stack([state["answer"] for stream, state in ordered]).tolist()
        result = []
        for row, lane, (token, finite) in zip(rows, ordered, answers, strict=True):
            if not finite:
                raise ValueError("nonfinite logits")
            self.history[row["session"]].append(token)
            result.append(token)
            if row["step"] + 1 >= row["output_tokens"]:
                lane[1] = None
        return result


def main():
    if sys.argv[1] != "small" or torch.cuda.device_count() != 1:
        raise RuntimeError("one GPU required, small backend only")
    # Reserve space for CUDA, KV and the layer being transferred on the I4 caps.
    budget = int(sys.argv[2])
    model = AutoModelForCausalLM.from_pretrained(
        "/weights", local_files_only=True, use_safetensors=True, trust_remote_code=False,
        device_map="auto" if budget < 8 * 2**30 else {"": 0},
        max_memory={0: budget, "cpu": "148GiB"}, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    if "disk" in getattr(model, "hf_device_map", {}).values():
        raise RuntimeError("disk offload forbidden")
    engine = Engine(model)
    print(json.dumps(dict(ready="small", devices=1, torch=str(torch.__version__))), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        if msg == "reset":
            engine.reset()
            value = True
        elif msg == "close":
            print(json.dumps({"reserved": torch.cuda.max_memory_reserved()}), flush=True)
            return
        else:
            value = engine.step(msg)
        print(json.dumps(value, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
