"""Pure-PyTorch standalone MiniCPM5-15B-A2.5B (160 Experts Top-16 + Shared Expert + Gated GQA) v0 scaffold.

Zero dependency on `transformers` modeling code, `LLaMA-Factory`, or `accelerate`.
Loads directly from HF `config.json` + sharded `*.safetensors` and exports sharded HF `safetensors`.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class MiniCPM5MoeConfig:
    vocab_size: int = 130560
    hidden_size: int = 2048
    intermediate_size: int = 8192
    moe_intermediate_size: int = 512
    num_hidden_layers: int = 28
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    n_routed_experts: int = 160
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    first_k_dense_replace: int = 1
    routed_scaling_factor: float = 3.66
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 524288
    pad_token_id: int = 1

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "MiniCPM5MoeConfig":
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        n_heads = int(cfg["num_attention_heads"])
        hidden = int(cfg["hidden_size"])
        rope_params = cfg.get("rope_parameters") or {}
        rope_theta = float(cfg.get("rope_theta", rope_params.get("rope_theta", 5000000.0)))
        return cls(
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=int(cfg["intermediate_size"]),
            moe_intermediate_size=int(cfg.get("moe_intermediate_size", 512)),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=n_heads,
            num_key_value_heads=int(cfg.get("num_key_value_heads", 2)),
            head_dim=int(cfg.get("head_dim", hidden // n_heads)),
            n_routed_experts=int(cfg.get("n_routed_experts", cfg.get("num_local_experts", 160))),
            n_shared_experts=int(cfg.get("n_shared_experts", 1)),
            num_experts_per_tok=int(cfg.get("num_experts_per_tok", 16)),
            first_k_dense_replace=int(cfg.get("first_k_dense_replace", 1)),
            routed_scaling_factor=float(cfg.get("routed_scaling_factor", 3.66)),
            n_group=int(cfg.get("n_group", 1)),
            topk_group=int(cfg.get("topk_group", 1)),
            norm_topk_prob=bool(cfg.get("norm_topk_prob", True)),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            attention_bias=bool(cfg.get("attention_bias", False)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            max_position_embeddings=int(cfg.get("max_position_embeddings", 524288)),
            pad_token_id=int(cfg.get("pad_token_id", 1)),
        )


class MiniCPM5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * normed.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 5000000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = self._build_inv_freq(device=torch.device("cpu"))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _build_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim)
        )

    def reset_inv_freq(self, device: torch.device | None = None) -> None:
        target = device if device is not None else torch.device("cpu")
        self.inv_freq = self._build_inv_freq(target)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq
        if inv_freq.device.type == "meta":
            inv_freq = self._build_inv_freq(position_ids.device)
            self.inv_freq = inv_freq
        freqs = position_ids[..., None].float() * inv_freq.to(device=position_ids.device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    d2 = q.shape[-1] // 2
    q_half = torch.cat((-q[..., d2:], q[..., :d2]), dim=-1)
    k_half = torch.cat((-k[..., d2:], k[..., :d2]), dim=-1)
    return (q * cos) + (q_half * sin), (k * cos) + (k_half * sin)


class MiniCPM5GatedAttention(nn.Module):
    """Gated 16:1 GQA attention matching HF `self_attn.{q,k,v,o}_proj.weight` safetensors keys."""

    def __init__(self, cfg: MiniCPM5MoeConfig):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        # HF safetensors stores fused query+gate projection under `self_attn.q_proj.weight` [8192, 2048]
        self.q_proj = nn.Linear(cfg.hidden_size, 2 * self.n_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        qg = self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, 2 * self.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        q = q.transpose(1, 2)
        gate = gate.reshape(bsz, seq_len, self.n_heads * self.head_dim)

        k = self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if sdpa_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.n_heads * self.head_dim)
        out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class MiniCPM5MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniCPM5TopkRouter(nn.Module):
    """Aux-loss-free bias-corrected sigmoid Top-K router kept in FP32."""

    def __init__(self, cfg: MiniCPM5MoeConfig):
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.num_experts = cfg.n_routed_experts
        self.hidden_dim = cfg.hidden_size
        self.routed_scaling_factor = cfg.routed_scaling_factor
        self.num_group = cfg.n_group
        self.topk_group = cfg.topk_group
        self.norm_topk_prob = cfg.norm_topk_prob
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, flat_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        router_logits = F.linear(flat_x.float(), self.weight.float())
        scores = torch.sigmoid(router_logits)
        scores_for_choice = scores + self.e_score_correction_bias.float()

        if self.num_group > 1 and self.topk_group < self.num_group:
            group_scores = (
                scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
                .topk(2, dim=-1)[0]
                .sum(dim=-1)
            )
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1.0)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(-1, self.num_group, self.num_experts // self.num_group)
                .reshape(-1, self.num_experts)
            )
            scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))

        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * self.routed_scaling_factor
        return scores, topk_weights, topk_indices


class MiniCPM5SparseMoeBlock(nn.Module):
    """Intentionally naive trivial reference 160-expert MoE loop + shared expert for Stage 1 baseline."""

    def __init__(self, cfg: MiniCPM5MoeConfig):
        super().__init__()
        self.num_experts = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.gate = MiniCPM5TopkRouter(cfg)
        self.experts = nn.ModuleList(
            [MiniCPM5MLP(cfg.hidden_size, cfg.moe_intermediate_size) for _ in range(cfg.n_routed_experts)]
        )
        self.shared_experts = MiniCPM5MLP(cfg.hidden_size, cfg.moe_intermediate_size * cfg.n_shared_experts)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, hidden_dim = hidden_states.shape
        flat_x = hidden_states.reshape(-1, hidden_dim)

        scores, topk_weights, topk_indices = self.gate(flat_x)

        final_hidden = torch.zeros_like(flat_x)
        with torch.no_grad():
            expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).permute(2, 1, 0)
        for expert_idx in range(self.num_experts):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                if self.training:
                    # Keep zero-token experts attached to autograd graph so FSDP2 never deadlocks across ranks
                    final_hidden = final_hidden + 0.0 * self.experts[expert_idx](flat_x[:1]).sum()
                continue
            current_state = flat_x[token_idx]
            current_out = self.experts[expert_idx](current_state).float() * topk_weights[token_idx, top_k_pos, None]
            final_hidden.index_add_(0, token_idx, current_out.to(final_hidden.dtype))

        out = final_hidden.reshape(bsz, seq_len, hidden_dim) + self.shared_experts(hidden_states)
        return out, scores


class MiniCPM5DecoderLayer(nn.Module):
    def __init__(self, cfg: MiniCPM5MoeConfig, layer_idx: int):
        super().__init__()
        self.is_moe = layer_idx >= cfg.first_k_dense_replace
        self.input_layernorm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = MiniCPM5GatedAttention(cfg)
        self.post_attention_layernorm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.is_moe:
            self.mlp = MiniCPM5SparseMoeBlock(cfg)
        else:
            self.mlp = MiniCPM5MLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.training:
            attn_out = torch.utils.checkpoint.checkpoint(
                lambda h: self.self_attn(self.input_layernorm(h), cos=cos, sin=sin, sdpa_mask=sdpa_mask),
                x,
                use_reentrant=False,
            )
        else:
            attn_out = self.self_attn(self.input_layernorm(x), cos=cos, sin=sin, sdpa_mask=sdpa_mask)
        x = x + attn_out

        normed = self.post_attention_layernorm(x)
        if self.is_moe:
            if self.training:
                mlp_out, router_scores = torch.utils.checkpoint.checkpoint(
                    self.mlp, normed, use_reentrant=False
                )
            else:
                mlp_out, router_scores = self.mlp(normed)
        else:
            mlp_out = self.mlp(normed)
            router_scores = None
        x = x + mlp_out
        return x, router_scores


class MiniCPM5Backbone(nn.Module):
    def __init__(self, cfg: MiniCPM5MoeConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList([MiniCPM5DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, theta=cfg.rope_theta)
        self.use_grad_checkpoint = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        cos, sin = self.rotary_emb(position_ids, x.dtype)

        sdpa_mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.all()):
            causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device))
            allowed = causal[None, None, :, :] & attention_mask[:, None, None, :].bool()
            sdpa_mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=x.dtype, device=input_ids.device)
            sdpa_mask = sdpa_mask.masked_fill(~allowed, torch.finfo(x.dtype).min)

        all_router_scores: list[torch.Tensor] = []
        for layer in self.layers:
            if self.use_grad_checkpoint and self.training and not layer.is_moe:
                x, r_scores = torch.utils.checkpoint.checkpoint(
                    layer, x, cos, sin, sdpa_mask, use_reentrant=False
                )
            else:
                x, r_scores = layer(x, cos, sin, sdpa_mask=sdpa_mask)
            if r_scores is not None:
                all_router_scores.append(r_scores)
        return self.norm(x), all_router_scores


def compute_mean_router_entropy(
    all_router_scores: list[torch.Tensor],
    attention_mask: torch.Tensor | None = None,
) -> float:
    """Mean Shannon entropy of normalized sigmoid router scores over valid (non-padding) tokens."""
    if not all_router_scores:
        return 0.0
    flat_mask = attention_mask.reshape(-1).bool() if attention_mask is not None else None
    entropies: list[float] = []
    with torch.no_grad():
        for scores in all_router_scores:
            s = scores.detach().float()
            if flat_mask is not None and bool(flat_mask.any()):
                s = s[flat_mask]
            p = s / (s.sum(dim=-1, keepdim=True) + 1e-20)
            ent = -(p * (p + 1e-20).log()).sum(dim=-1).mean()
            entropies.append(float(ent.item()))
    return sum(entropies) / max(len(entropies), 1)


class MiniCPM5MoeCausalLM(nn.Module):
    def __init__(self, cfg: MiniCPM5MoeConfig):
        super().__init__()
        self.cfg = cfg
        self.model = MiniCPM5Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self._init_saved_keys: list[str] | None = None
        self._init_key_dtypes: dict[str, torch.dtype] = {}
        self.last_router_entropy: float = 0.0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        hidden, all_router_scores = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids)
        logits = self.lm_head(hidden)
        if labels is None:
            return logits, None

        shift_logits = logits[:, :-1, :].contiguous().float()
        del logits
        shift_labels = labels[:, 1:].contiguous()
        ce_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=ignore_index,
        )
        self.last_router_entropy = compute_mean_router_entropy(all_router_scores, attention_mask=attention_mask)
        return None, ce_loss

    @classmethod
    def from_hf_safetensors(cls, model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> "MiniCPM5MoeCausalLM":
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors found in {model_dir}")

        cfg = MiniCPM5MoeConfig.from_model_dir(model_dir)
        # Instantiate on meta device first to avoid 60GB FP32 CPU allocation before assigning sharded weights
        with torch.device("meta"):
            model = cls(cfg)

        sd: dict[str, torch.Tensor] = {}
        key_dtypes: dict[str, torch.dtype] = {}
        for fp in st_files:
            shard = load_file(str(fp), device="cpu")
            for k, v in shard.items():
                key_dtypes[k] = v.dtype
                if k.endswith("e_score_correction_bias"):
                    sd[k] = v if v.dtype == torch.float32 else v.to(dtype=torch.float32)
                else:
                    sd[k] = v if v.dtype == dtype else v.to(dtype=dtype)

        model._init_saved_keys = sorted(sd.keys())
        model._init_key_dtypes = key_dtypes
        missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        model.model.rotary_emb.reset_inv_freq(device=torch.device("cpu"))
        return model

    def export_hf_safetensors(
        self,
        src_model_dir: Path,
        out_dir: Path,
        state_dict_override: dict[str, torch.Tensor] | None = None,
        max_shard_bytes: int = 4_800_000_000,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        ):
            src = src_model_dir / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)

        raw_sd = state_dict_override if state_dict_override is not None else self.state_dict()
        export_keys = self._init_saved_keys or sorted(raw_sd.keys())

        shards: list[dict[str, torch.Tensor]] = []
        cur_shard: dict[str, torch.Tensor] = {}
        cur_bytes = 0
        total_size = 0
        for k in export_keys:
            if k not in raw_sd:
                continue
            t = raw_sd[k].detach().cpu()
            orig_dt = self._init_key_dtypes.get(k)
            if orig_dt is not None and t.dtype != orig_dt:
                t = t.to(dtype=orig_dt)
            t = t.contiguous()
            nbytes = t.numel() * t.element_size()
            if cur_shard and (cur_bytes + nbytes > max_shard_bytes):
                shards.append(cur_shard)
                cur_shard = {}
                cur_bytes = 0
            cur_shard[k] = t
            cur_bytes += nbytes
            total_size += nbytes
        if cur_shard:
            shards.append(cur_shard)

        if len(shards) == 1:
            save_file(shards[0], str(out_dir / "model.safetensors"))
            return

        weight_map: dict[str, str] = {}
        n_shards = len(shards)
        for idx, shard_sd in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            save_file(shard_sd, str(out_dir / fname))
            for k in shard_sd:
                weight_map[k] = fname

        index_payload = {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2), encoding="utf-8"
        )


def load_trivial_model(model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> MiniCPM5MoeCausalLM:
    return MiniCPM5MoeCausalLM.from_hf_safetensors(model_dir, dtype=dtype)
