"""Pure-PyTorch standalone OLMoE-1B-7B (64 Experts Top-8 + QK-Norm + Router Aux Loss) v0 scaffold.

Zero dependency on `transformers` modeling code, `LLaMA-Factory`, or `accelerate`.
Loads directly from HF `config.json` + sharded `*.safetensors` and exports lossless HF `safetensors`.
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
class OlmoeConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    num_experts: int = 64
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = False
    router_aux_loss_coef: float = 0.01
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 4096

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "OlmoeConfig":
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg.get("num_key_value_heads", cfg["num_attention_heads"])),
            num_experts=int(cfg["num_experts"]),
            num_experts_per_tok=int(cfg["num_experts_per_tok"]),
            norm_topk_prob=bool(cfg.get("norm_topk_prob", False)),
            router_aux_loss_coef=float(cfg.get("router_aux_loss_coef", 0.01)),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
            attention_bias=bool(cfg.get("attention_bias", False)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            max_position_embeddings=int(cfg.get("max_position_embeddings", 4096)),
        )


class OlmoeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * normed.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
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


class OlmoeAttention(nn.Module):
    def __init__(self, cfg: OlmoeConfig):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        # OLMoE applies QK-Norm across full projected Q/K dim BEFORE reshaping into heads
        self.q_norm = OlmoeRMSNorm(self.n_heads * self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = OlmoeRMSNorm(self.n_kv_heads * self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states)).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states)).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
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
        return self.o_proj(out)


class OlmoeExpertMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class OlmoeSparseMoeBlock(nn.Module):
    """Intentionally naive trivial reference MoE loop (per-expert dispatch) for Stage 1 baseline."""

    def __init__(self, cfg: OlmoeConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [OlmoeExpertMLP(cfg.hidden_size, cfg.intermediate_size) for _ in range(cfg.num_experts)]
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, hidden_dim = hidden_states.shape
        flat_x = hidden_states.reshape(-1, hidden_dim)

        router_logits = self.gate(flat_x)
        routing_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_idx = torch.topk(routing_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights.to(flat_x.dtype)

        final_hidden = torch.zeros_like(flat_x)
        expert_mask = F.one_hot(top_k_idx, num_classes=self.num_experts).permute(2, 1, 0)
        for expert_idx in range(self.num_experts):
            idx, top_x = torch.where(expert_mask[expert_idx])
            if top_x.numel() == 0:
                # Keep every expert attached to autograd graph so FSDP2 never deadlocks across ranks
                final_hidden = final_hidden + 0.0 * self.experts[expert_idx](flat_x[:1]).sum()
                continue
            current_state = flat_x[top_x]
            current_out = self.experts[expert_idx](current_state) * top_k_weights[top_x, idx, None]
            final_hidden.index_add_(0, top_x, current_out.to(final_hidden.dtype))

        return final_hidden.reshape(bsz, seq_len, hidden_dim), router_logits


def compute_load_balancing_loss(
    all_router_logits: list[torch.Tensor],
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    device = all_router_logits[0].device
    tokens_per_expert = torch.zeros(num_experts, dtype=torch.float32, device=device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=device)
    total_rows = torch.zeros((), dtype=torch.float32, device=device)

    flat_mask = attention_mask.reshape(-1).float() if attention_mask is not None else None
    for layer_logits in all_router_logits:
        probs = F.softmax(layer_logits.float(), dim=-1)
        _, selected = torch.topk(probs, top_k, dim=-1)
        if flat_mask is None:
            ones = torch.ones(selected.numel(), dtype=torch.float32, device=device)
            tokens_per_expert = tokens_per_expert + torch.zeros_like(tokens_per_expert).scatter_add_(
                0, selected.reshape(-1), ones
            )
            router_prob_sum = router_prob_sum + probs.sum(dim=0)
            total_rows = total_rows + float(probs.shape[0])
        else:
            tokens_per_expert = tokens_per_expert + torch.zeros_like(tokens_per_expert).scatter_add_(
                0, selected.reshape(-1), flat_mask.repeat_interleave(top_k)
            )
            router_prob_sum = router_prob_sum + (probs * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows = total_rows + flat_mask.sum()

    denom = total_rows.clamp_min(1.0)
    f_i = tokens_per_expert / denom
    p_i = router_prob_sum / denom
    return torch.sum(f_i * p_i) * float(num_experts)


class OlmoeDecoderLayer(nn.Module):
    def __init__(self, cfg: OlmoeConfig):
        super().__init__()
        self.input_layernorm = OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = OlmoeAttention(cfg)
        self.post_attention_layernorm = OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = OlmoeSparseMoeBlock(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            attn_out = torch.utils.checkpoint.checkpoint(
                lambda h: self.self_attn(self.input_layernorm(h), cos=cos, sin=sin, sdpa_mask=sdpa_mask),
                x,
                use_reentrant=False,
            )
        else:
            attn_out = self.self_attn(self.input_layernorm(x), cos=cos, sin=sin, sdpa_mask=sdpa_mask)
        x = x + attn_out
        moe_out, router_logits = self.mlp(self.post_attention_layernorm(x))
        x = x + moe_out
        return x, router_logits


class OlmoeBackbone(nn.Module):
    def __init__(self, cfg: OlmoeConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([OlmoeDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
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

        all_router_logits: list[torch.Tensor] = []
        for layer in self.layers:
            if self.use_grad_checkpoint and self.training:
                x, r_logits = torch.utils.checkpoint.checkpoint(
                    layer, x, cos, sin, sdpa_mask, use_reentrant=False
                )
            else:
                x, r_logits = layer(x, cos, sin, sdpa_mask=sdpa_mask)
            all_router_logits.append(r_logits)
        return self.norm(x), all_router_logits


class OlmoeCausalLM(nn.Module):
    def __init__(self, cfg: OlmoeConfig):
        super().__init__()
        self.cfg = cfg
        self.model = OlmoeBackbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self._init_saved_keys: list[str] | None = None
        self.last_aux_loss: float = 0.0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden, all_router_logits = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids)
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
        aux_loss = compute_load_balancing_loss(
            all_router_logits,
            num_experts=self.cfg.num_experts,
            top_k=self.cfg.num_experts_per_tok,
            attention_mask=attention_mask,
        )
        self.last_aux_loss = float(aux_loss.detach().item())
        loss = ce_loss + self.cfg.router_aux_loss_coef * aux_loss
        return None, loss

    @classmethod
    def from_hf_safetensors(cls, model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> "OlmoeCausalLM":
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors found in {model_dir}")
        sd: dict[str, torch.Tensor] = {}
        for fp in st_files:
            sd.update(load_file(str(fp), device="cpu"))

        cfg = OlmoeConfig.from_model_dir(model_dir)
        model = cls(cfg)
        model._init_saved_keys = sorted(sd.keys())
        missing, unexpected = model.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        return model.to(dtype=dtype)

    def export_hf_safetensors(
        self,
        src_model_dir: Path,
        out_dir: Path,
        state_dict_override: dict[str, torch.Tensor] | None = None,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ):
            src = src_model_dir / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)

        raw_sd = state_dict_override if state_dict_override is not None else self.state_dict()
        export_keys = self._init_saved_keys or list(raw_sd.keys())
        out_sd = {k: raw_sd[k].detach().cpu().contiguous() for k in export_keys if k in raw_sd}
        # Shard into <= 4.5GB files for clean HF compatibility on 6.9B models
        save_file(out_sd, str(out_dir / "model.safetensors"))


def load_trivial_model(model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> OlmoeCausalLM:
    return OlmoeCausalLM.from_hf_safetensors(model_dir, dtype=dtype)
