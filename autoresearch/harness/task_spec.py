"""Strongly-typed loader & validator for Benchmark Task Specifications (task.yaml)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _parse_scalar(val: str) -> Any:
    v = val.strip()
    if not v:
        return ""
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1]
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    if v.startswith("{") and v.endswith("}"):
        inner = v[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for part in inner.split(","):
            if ":" not in part:
                continue
            k, val_s = part.split(":", 1)
            out[str(_parse_scalar(k))] = _parse_scalar(val_s)
        return out
    low = v.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        if "." in v or "e" in low:
            return float(v)
        return int(v)
    except ValueError:
        return v


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _load_yaml_fallback(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML parser for task.yaml when PyYAML is unavailable."""
    raw_lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        cleaned = _strip_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        raw_lines.append((indent, cleaned.strip()))

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(raw_lines):
            return {}, idx
        indent, content = raw_lines[idx]
        if content.startswith("- "):
            arr: list[Any] = []
            while idx < len(raw_lines):
                cur_indent, cur_content = raw_lines[idx]
                if cur_indent < min_indent or not cur_content.startswith("- "):
                    break
                if cur_indent != indent:
                    break
                arr.append(_parse_scalar(cur_content[2:]))
                idx += 1
            return arr, idx

        obj: dict[str, Any] = {}
        while idx < len(raw_lines):
            cur_indent, cur_content = raw_lines[idx]
            if cur_indent < min_indent:
                break
            if cur_indent != indent:
                break
            if ":" not in cur_content:
                raise ValueError(f"Invalid YAML line: {cur_content}")
            key, rest = cur_content.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            idx += 1
            if rest:
                obj[key] = _parse_scalar(rest)
            else:
                if idx < len(raw_lines) and raw_lines[idx][0] > cur_indent:
                    child, idx = parse_block(idx, raw_lines[idx][0])
                    obj[key] = child
                else:
                    obj[key] = {}
        return obj, idx

    parsed, _ = parse_block(0, 0)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level task specification must be a mapping.")
    return parsed


def load_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in {path}")
        return data
    except ImportError:
        return _load_yaml_fallback(text)


@dataclass(frozen=True)
class AlgorithmSpec:
    method: str
    precision: str
    optimizer: str
    lr: float
    weight_decay: float
    betas: tuple[float, float]
    eps: float
    lr_scheduler: str
    warmup_ratio: float
    max_grad_norm: float
    seed: int
    ignore_index: int = -100
    # Mixed-precision boundary (Plan A: strict locked contract per tier — no silent precision downgrade)
    master_weight_dtype: str = "fp32"
    optimizer_state_dtype: str = "fp32"
    precision_policy: str = "strict_contract"
    # Optional S3 PEFT LoRA hyperparameters
    lora_rank: int | None = None
    lora_alpha: float | None = None
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = ()
    # Optional S5 DPO hyperparameters
    dpo_beta: float | None = None
    dpo_loss_type: str | None = None


@dataclass(frozen=True)
class DataSpec:
    source_dataset: str
    format: str
    train_num_samples: int
    eval_probe_num_samples: int
    min_seq_len: int = 32
    max_sample_seq_len: int | None = None
    pack_token_tolerance_ratio: float = 0.08
    split: str = "train"
    prompt_template: str = "alpaca_instruction_v1"
    tokenizer_source: str = "model_dir"


@dataclass(frozen=True)
class StageAGates:
    steps: int
    loss_abs_tol: float
    loss_rel_tol: float
    delta_w_cos_min: float
    delta_w_norm_ratio_min: float
    delta_w_norm_ratio_max: float
    probe_layer_indices: tuple[int, ...] = (0, -2, -1)
    probe_weight_suffixes: tuple[str, ...] = (
        "embed_tokens.weight",
        "self_attn.q_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.down_proj.weight",
        "lm_head.weight",
    )


@dataclass(frozen=True)
class StageBGates:
    eval_probe_abs_tol: float
    eval_probe_rel_tol: float
    train_loss_tail_rel_tol: float
    require_exact_sample_coverage: bool = True
    allow_nan_or_inf: bool = False
    min_outer_wall_clock_ratio: float = 0.95


@dataclass(frozen=True)
class GatesSpec:
    stage_a: StageAGates
    stage_b: StageBGates


@dataclass(frozen=True)
class MetricsSpec:
    primary: str
    direction: str
    min_relative_improvement: float
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class TierSpec:
    name: str
    hardware_profile: str
    num_devices: int
    model_name_or_path: str
    max_seq_len: int
    global_batch_size: int
    warmup_steps: int
    timed_steps: int
    total_steps: int
    vram_budget_gb: float
    max_startup_sec: float
    stage_a_timeout_sec: int = 600
    stage_b_timeout_sec: int = 1800
    cpu_cores_budget: int = 16
    host_ram_budget_gb: float = 128.0
    # Dual-track classification: "dev" (local 2x5090 validation) | "benchmark" (public standard clusters)
    track: str = "dev"
    # Resolved per-tier precision contract (inherits from spec.algorithm unless overridden per tier)
    precision: str = "bf16"
    master_weight_dtype: str = "fp32"
    optimizer_state_dtype: str = "fp32"
    precision_policy: str = "strict_contract"
    # Resolved per-tier sample sequence length bounds (inherits from spec.data unless overridden per tier)
    min_seq_len: int = 512
    max_sample_seq_len: int | None = None


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    version: str
    scenario_type: str
    title: str
    description: str
    algorithm: AlgorithmSpec
    data: DataSpec
    gates: GatesSpec
    metrics: MetricsSpec
    tiers: dict[str, TierSpec] = field(default_factory=dict)
    complexity_level: str = ""
    source_path: Path | None = None

    def get_tier(self, tier_name: str) -> TierSpec:
        if tier_name not in self.tiers:
            available = ", ".join(sorted(self.tiers.keys()))
            raise KeyError(f"Unknown tier '{tier_name}' for task '{self.task_id}'. Available: {available}")
        return self.tiers[tier_name]

    def list_tiers(self, track: str | None = None) -> list[TierSpec]:
        items = list(self.tiers.values())
        if track is not None:
            items = [t for t in items if t.track == track]
        return items


def load_task_spec(path: str | Path) -> TaskSpec:
    p = Path(path).resolve()
    raw = load_yaml_or_json(p)

    alg_raw = raw["algorithm"]
    betas_raw = alg_raw["betas"]
    alg = AlgorithmSpec(
        method=str(alg_raw["method"]),
        precision=str(alg_raw["precision"]),
        optimizer=str(alg_raw["optimizer"]),
        lr=float(alg_raw["lr"]),
        weight_decay=float(alg_raw["weight_decay"]),
        betas=(float(betas_raw[0]), float(betas_raw[1])),
        eps=float(alg_raw["eps"]),
        lr_scheduler=str(alg_raw["lr_scheduler"]),
        warmup_ratio=float(alg_raw["warmup_ratio"]),
        max_grad_norm=float(alg_raw["max_grad_norm"]),
        seed=int(alg_raw["seed"]),
        ignore_index=int(alg_raw.get("ignore_index", -100)),
        master_weight_dtype=str(alg_raw.get("master_weight_dtype", "fp32")),
        optimizer_state_dtype=str(alg_raw.get("optimizer_state_dtype", "fp32")),
        precision_policy=str(alg_raw.get("precision_policy", "strict_contract")),
        lora_rank=int(alg_raw["lora_rank"]) if alg_raw.get("lora_rank") is not None else None,
        lora_alpha=float(alg_raw["lora_alpha"]) if alg_raw.get("lora_alpha") is not None else None,
        lora_dropout=float(alg_raw.get("lora_dropout", 0.0)),
        lora_target_modules=tuple(str(x) for x in alg_raw.get("lora_target_modules", [])),
        dpo_beta=float(alg_raw["dpo_beta"]) if alg_raw.get("dpo_beta") is not None else None,
        dpo_loss_type=str(alg_raw["dpo_loss_type"]) if alg_raw.get("dpo_loss_type") is not None else None,
    )

    data_raw = raw["data"]
    data = DataSpec(
        source_dataset=str(data_raw["source_dataset"]),
        format=str(data_raw["format"]),
        train_num_samples=int(data_raw["train_num_samples"]),
        eval_probe_num_samples=int(data_raw["eval_probe_num_samples"]),
        min_seq_len=int(data_raw.get("min_seq_len", 32)),
        max_sample_seq_len=int(data_raw["max_sample_seq_len"]) if data_raw.get("max_sample_seq_len") is not None else None,
        pack_token_tolerance_ratio=float(data_raw.get("pack_token_tolerance_ratio", 0.08)),
        split=str(data_raw.get("split", "train")),
        prompt_template=str(data_raw.get("prompt_template", "alpaca_instruction_v1")),
        tokenizer_source=str(data_raw.get("tokenizer_source", "model_dir")),
    )

    ga_raw = raw["gates"]["stage_a"]
    stage_a = StageAGates(
        steps=int(ga_raw["steps"]),
        loss_abs_tol=float(ga_raw["loss_abs_tol"]),
        loss_rel_tol=float(ga_raw["loss_rel_tol"]),
        delta_w_cos_min=float(ga_raw["delta_w_cos_min"]),
        delta_w_norm_ratio_min=float(ga_raw["delta_w_norm_ratio_min"]),
        delta_w_norm_ratio_max=float(ga_raw["delta_w_norm_ratio_max"]),
        probe_layer_indices=tuple(int(i) for i in ga_raw.get("probe_layer_indices", [0, -2, -1])),
        probe_weight_suffixes=tuple(
            str(s)
            for s in ga_raw.get(
                "probe_weight_suffixes",
                [
                    "embed_tokens.weight",
                    "self_attn.q_proj.weight",
                    "self_attn.o_proj.weight",
                    "mlp.down_proj.weight",
                    "lm_head.weight",
                ],
            )
        ),
    )

    gb_raw = raw["gates"]["stage_b"]
    stage_b = StageBGates(
        eval_probe_abs_tol=float(gb_raw["eval_probe_abs_tol"]),
        eval_probe_rel_tol=float(gb_raw["eval_probe_rel_tol"]),
        train_loss_tail_rel_tol=float(gb_raw["train_loss_tail_rel_tol"]),
        require_exact_sample_coverage=bool(gb_raw.get("require_exact_sample_coverage", True)),
        allow_nan_or_inf=bool(gb_raw.get("allow_nan_or_inf", False)),
        min_outer_wall_clock_ratio=float(gb_raw.get("min_outer_wall_clock_ratio", 0.95)),
    )

    m_raw = raw["metrics"]
    metrics = MetricsSpec(
        primary=str(m_raw["primary"]),
        direction=str(m_raw["direction"]),
        min_relative_improvement=float(m_raw.get("min_relative_improvement", 0.01)),
        diagnostics=tuple(str(x) for x in m_raw.get("diagnostics", [])),
    )

    tiers: dict[str, TierSpec] = {}
    for t_name, t_raw in raw["tiers"].items():
        warmup = int(t_raw["warmup_steps"])
        timed = int(t_raw["timed_steps"])
        total = int(t_raw["total_steps"])
        if warmup + timed != total:
            raise ValueError(
                f"Tier '{t_name}': warmup_steps({warmup}) + timed_steps({timed}) != total_steps({total})"
            )
        default_track = "dev" if t_name.startswith("dev_") else "benchmark"
        track = str(t_raw.get("track", default_track))
        if track not in ("dev", "benchmark"):
            raise ValueError(f"Tier '{t_name}': invalid track '{track}', expected 'dev' or 'benchmark'")
        t_max_seq = int(t_raw["max_seq_len"])
        t_min_seq = int(t_raw.get("min_seq_len", data.min_seq_len))
        t_max_sample = (
            int(t_raw["max_sample_seq_len"])
            if "max_sample_seq_len" in t_raw and t_raw["max_sample_seq_len"] is not None
            else (
                min(data.max_sample_seq_len, t_max_seq)
                if data.max_sample_seq_len is not None
                else None
            )
        )
        if t_min_seq > t_max_seq:
            raise ValueError(f"Tier '{t_name}': min_seq_len({t_min_seq}) > max_seq_len({t_max_seq})")
        if t_max_sample is not None and t_min_seq > t_max_sample:
            raise ValueError(
                f"Tier '{t_name}': min_seq_len({t_min_seq}) > max_sample_seq_len({t_max_sample})"
            )
        tiers[t_name] = TierSpec(
            name=t_name,
            hardware_profile=str(t_raw["hardware_profile"]),
            num_devices=int(t_raw["num_devices"]),
            model_name_or_path=str(t_raw["model_name_or_path"]),
            max_seq_len=t_max_seq,
            global_batch_size=int(t_raw["global_batch_size"]),
            warmup_steps=warmup,
            timed_steps=timed,
            total_steps=total,
            vram_budget_gb=float(t_raw["vram_budget_gb"]),
            max_startup_sec=float(t_raw["max_startup_sec"]),
            stage_a_timeout_sec=int(t_raw.get("stage_a_timeout_sec", 600)),
            stage_b_timeout_sec=int(t_raw.get("stage_b_timeout_sec", 1800)),
            cpu_cores_budget=int(t_raw.get("cpu_cores_budget", max(8, int(t_raw["num_devices"]) * 8))),
            host_ram_budget_gb=float(t_raw.get("host_ram_budget_gb", max(64.0, float(t_raw["num_devices"]) * 64.0))),
            track=track,
            precision=str(t_raw.get("precision", alg.precision)),
            master_weight_dtype=str(t_raw.get("master_weight_dtype", alg.master_weight_dtype)),
            optimizer_state_dtype=str(t_raw.get("optimizer_state_dtype", alg.optimizer_state_dtype)),
            precision_policy=str(t_raw.get("precision_policy", alg.precision_policy)),
            min_seq_len=t_min_seq,
            max_sample_seq_len=t_max_sample,
        )

    return TaskSpec(
        task_id=str(raw["task_id"]),
        version=str(raw["version"]),
        scenario_type=str(raw["scenario_type"]),
        title=str(raw["title"]),
        description=str(raw["description"]),
        algorithm=alg,
        data=data,
        gates=GatesSpec(stage_a=stage_a, stage_b=stage_b),
        metrics=metrics,
        tiers=tiers,
        complexity_level=str(raw.get("complexity_level", "")),
        source_path=p,
    )
