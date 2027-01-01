"""Generate a standalone, offline-ready HTML dashboard & reader for RSI Training Benchmark (T01..T08).

Usage:
    python3 -m autoresearch.benchmarks.rsi.authoring.build_viewer \
        --rsi-root autoresearch/benchmarks/rsi \
        --output autoresearch/benchmarks/rsi/viewer.html
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

from autoresearch.harness.task_spec import load_yaml_or_json

RSI_ROOT = Path(__file__).resolve().parents[1]
ALL_TASK_IDS = ("T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10")


def _inline_md(text: str) -> str:
    """Render inline Markdown (code, bold, italic, links, simple math) safely to HTML."""
    # Protect inline code first
    code_tokens: list[str] = []

    def _repl_code(m: re.Match[str]) -> str:
        idx = len(code_tokens)
        val = html.escape(m.group(1))
        cls = ' class="tbd-chip"' if val.startswith("&lt;TBD_") else ""
        code_tokens.append(f"<code{cls}>{val}</code>")
        return f"\x00CODE{idx}\x00"

    s = re.sub(r"`([^`]+)`", _repl_code, text)

    # Protect display/inline math nicely
    math_tokens: list[str] = []

    def _repl_math(m: re.Match[str]) -> str:
        idx = len(math_tokens)
        expr = html.escape(m.group(1).strip())
        # Pretty-print common LaTeX constructs for crisp zero-dependency reading
        expr = expr.replace(r"\text{", "").replace(r"\frac{", "(")
        expr = expr.replace(r"\times", "×").replace(r"\le", "≤").replace(r"\ge", "≥")
        expr = expr.replace(r"\sum_", "∑").replace(r"\max_", "max").replace(r"\cos", "cos").replace(r"\pi", "π")
        expr = expr.replace(r"\cdot", "·").replace("}", "")
        math_tokens.append(f'<span class="math-inline">{expr}</span>')
        return f"\x00MATH{idx}\x00"

    s = re.sub(r"\$([^$\n]+)\$", _repl_math, s)
    s = html.escape(s)

    # Links [label](url)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<span class="md-link" title="\2">\1</span>', s)
    # Bold & italic
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)

    for idx, tok in enumerate(math_tokens):
        s = s.replace(f"\x00MATH{idx}\x00", tok)
    for idx, tok in enumerate(code_tokens):
        s = s.replace(f"\x00CODE{idx}\x00", tok)
    return s


def _pretty_formula(raw: str) -> str:
    expr = raw.strip()
    if "Effective TPS/GPU" in expr:
        if r"\times 8" in expr:
            return "Effective TPS/GPU = ∑(NonPaddingTokens_timed) / (T_train × 8)"
        if r"\times 2" in expr:
            return "Effective TPS/GPU = ∑(NonPaddingTokens_timed) / (T_train × 2)"
        return "Effective TPS/GPU = ∑(NonPaddingTokens_timed) / T_train"
    if "Effective TPS/Mac" in expr:
        return "Effective TPS/Mac = ∑(NonPaddingTokens_timed) / T_train"
    if "Effective TPS/NPU" in expr:
        return "Effective TPS/NPU = ∑(NonPaddingMultimodalTokens_timed) / (T_train × 2)" if "Multimodal" in expr else "Effective TPS/NPU = ∑(NonPaddingTokens_timed) / (T_train × 2)"
    return expr


def md_to_html(md_text: str) -> str:
    """Clean, dependency-free Markdown -> HTML converter tailored for RSI specs."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = html.escape(stripped[3:].strip())
            buf: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append(f'<pre class="code-block" data-lang="{lang}"><code>{html.escape(chr(10).join(buf))}</code></pre>')
            continue

        # Display math $$...$$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                expr = stripped[2:-2]
                i += 1
            else:
                buf = [stripped[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    buf.append(lines[i])
                    i += 1
                if i < n:
                    buf.append(lines[i].strip()[:-2])
                    i += 1
                expr = " ".join(buf)
            out.append(f'<div class="math-block">{html.escape(_pretty_formula(expr))}</div>')
            continue

        # Horizontal rule
        if stripped in ("---", "***", "___"):
            out.append("<hr>")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            out.append(f"<h{lvl}>{_inline_md(hm.group(2))}</h{lvl}>")
            i += 1
            continue

        # Markdown table
        if "|" in stripped and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", lines[i + 1]):
            def _split_row(r: str) -> list[str]:
                r = r.strip()
                if r.startswith("|"):
                    r = r[1:]
                if r.endswith("|"):
                    r = r[:-1]
                return [c.strip() for c in r.split("|")]

            headers = _split_row(lines[i])
            i += 2  # skip header + separator
            rows: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(_split_row(lines[i]))
                i += 1
            th_html = "".join(f"<th>{_inline_md(h)}</th>" for h in headers)
            body_html = "".join(
                "<tr>" + "".join(f"<td>{_inline_md(c)}</td>" for c in row) + "</tr>"
                for row in rows
            )
            out.append(f'<div class="table-wrap"><table><thead><tr>{th_html}</tr></thead><tbody>{body_html}</tbody></table></div>')
            continue

        # Unordered or ordered list (supporting 2-space nested bullets)
        if re.match(r"^[-*]\s+", stripped) or re.match(r"^\d+\.\s+", stripped):
            is_ol = bool(re.match(r"^\d+\.\s+", stripped))
            tag = "ol" if is_ol else "ul"
            items: list[str] = []
            while i < n:
                cur = lines[i]
                cs = cur.strip()
                if not cs:
                    break
                m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", cur)
                m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", cur)
                if m_ul and not is_ol:
                    indent = len(m_ul.group(1))
                    cls = ' class="sub-item"' if indent >= 2 else ""
                    items.append(f"<li{cls}>{_inline_md(m_ul.group(2))}</li>")
                    i += 1
                elif m_ol and is_ol:
                    items.append(f"<li>{_inline_md(m_ol.group(2))}</li>")
                    i += 1
                elif m_ul and is_ol and len(m_ul.group(1)) >= 2:
                    items.append(f'<li class="sub-item">{_inline_md(m_ul.group(2))}</li>')
                    i += 1
                else:
                    break
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue

        # Paragraph
        para: list[str] = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith("```")
                or nxt.startswith("$$")
                or nxt in ("---", "***")
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or ("|" in nxt and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", lines[i + 1]))
            ):
                break
            para.append(nxt)
            i += 1
        out.append(f"<p>{_inline_md(' '.join(para))}</p>")

    return "\n".join(out)


def collect_bundle(rsi_root: Path) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []
    for tid in ALL_TASK_IDS:
        tdir = rsi_root / tid
        pub_yaml_raw = (tdir / "public" / "task.yaml").read_text(encoding="utf-8")
        priv_yaml_raw = (tdir / "private" / "rubric.yaml").read_text(encoding="utf-8")
        meta_yaml_raw = (tdir / "dashboard" / "metadata.yaml").read_text(encoding="utf-8")
        stats_raw = (tdir / "dashboard" / "statistics.json").read_text(encoding="utf-8")

        pub_obj = load_yaml_or_json(tdir / "public" / "task.yaml")
        priv_obj = load_yaml_or_json(tdir / "private" / "rubric.yaml")
        dash_obj = load_yaml_or_json(tdir / "dashboard" / "metadata.yaml")

        prob_md = (tdir / "public" / "PROBLEM.md").read_text(encoding="utf-8")
        meta_md = (tdir / "dashboard" / "META_SPEC.md").read_text(encoding="utf-8")

        acc = pub_obj["environment"]["accelerator"]
        host = pub_obj["environment"]["host"]
        hw_dev = str(acc["device"])
        hw_family = (
            "RTX 5090" if "5090" in hw_dev else
            "A100 80GB" if "A100" in hw_dev else
            "RTX 3070" if "3070" in hw_dev else
            "Ascend 910C" if "910C" in hw_dev else
            "Apple M5" if "Apple M5" in hw_dev else hw_dev
        )
        max_seq = int(pub_obj["data"]["max_seq_len"])
        seq_label = f"≤ {max_seq:,}"

        # Build crisp human-readable parameter chips directly from YAML
        tr = pub_obj["training"]
        prec = tr["precision"]
        if tr["trainable"] == "all_parameters":
            method_summary = "全参 SFT (Full-Finetune)"
        elif tr["trainable"] == "multi_lora_only":
            lora = tr["lora"]
            method_summary = f"Multi-LoRA ×{lora['num_adapters']} (r∈{lora['ranks']}, α=2r)"
        else:
            lora = tr["lora"]
            extra_l = ""
            if "parameters" in lora:
                extra_l = f", {lora['parameters']/1e6:.2f}M"
            elif lora.get("includes_vision_and_projector"):
                extra_l = ", 含视觉塔"
            method_summary = f"LoRA (r={lora['rank']}, α={lora['alpha']}{extra_l})"

        if "weights" in prec:
            mom = str(prec.get("moments") or prec.get("optimizer_states") or "fp32").upper()
            if "lora_weights" in prec:
                mw = f"LoRA {str(prec['lora_weights']).upper()}"
            else:
                mw = "FP32 Master" if prec.get("master_weights") else "无 FP32 Master"
            precision_summary = (
                f"W-{str(prec['weights']).upper()} / A-{str(prec['activations']).upper()} / "
                f"G-{str(prec['gradients']).upper()} / O-{mom} ({mw})"
            )
        elif "compute_options" in prec:
            opts = "/".join(str(x).upper() for x in prec["compute_options"])
            precision_summary = f"计算 {opts} 可选 · GO-{str(prec['gradients_and_moments']).upper()} · 导出 FP32"
        else:
            precision_summary = "底座量化可选 · 适配器导出 FP32"

        opt = tr["optimizer"]
        opt_summary = (
            f"{opt['name']} · lr={opt['peak_lr']} · β=({opt['betas'][0]},{opt['betas'][1]}) · "
            f"wd={opt['weight_decay']} · clip={opt['clip_global_norm']}"
        )
        sched_summary = f"10% Warmup + Cosine (末步非零)"

        ps = pub_obj["public_stages"]
        hs = priv_obj["hidden_stages"]
        steps_summary = (
            f"quick {ps['quick']['steps']} / round {ps['round']['steps']} / "
            f"final {hs['final']['steps']} (前4步预热)"
        )

        bud = pub_obj["budgets_public"]
        vram_lim = bud.get("vram_peak_gb_per_device_limit") or bud.get("vram_peak_gb_per_device")
        if vram_lim is not None:
            vram_str = f"≤ {vram_lim} GB/卡"
        else:
            vram_str = f"{bud.get('unified_memory_gb_limit', 16)} GB 统一内存"
        host_str = (
            f"{host.get('cpu_cores', acc.get('cpu_cores', '-'))}c / "
            f"{host.get('ram_gb', acc.get('unified_memory_gb', '-'))}GB"
        )
        gbs_val = pub_obj["data"].get("global_batch_size")
        if gbs_val is not None:
            gbs_str = f"{gbs_val}"
        elif "prompts_per_round" in pub_obj["data"]:
            gbs_str = f"{pub_obj['data']['prompts_per_round']}题×{pub_obj['data'].get('samples_per_prompt', 4)}采样"
        else:
            gbs_str = f"≤{pub_obj['data'].get('max_concurrent_adapters', 20)} 并发租户"
        shapes = pub_obj["data"].get("logical_tensor_shapes", {})
        shape_str = str(
            shapes.get("padded_batch_input_ids")
            or shapes.get("active_batch_input_ids")
            or f"[{gbs_str}, L]"
        )
        m_obj = pub_obj["model"]
        model_detail = dash_obj["overview"]["model_name"]
        if "backbone_params_b" in m_obj and "engram_params_b" in m_obj:
            model_detail += f" ({m_obj['backbone_params_b']}B+{m_obj['engram_params_b']}B Engram)"
        elif "backbone_params_b" in m_obj and "ngram_embedding_params_b" in m_obj:
            model_detail += f" ({m_obj['backbone_params_b']}B+{m_obj['ngram_embedding_params_b']}B N-gram)"
        elif "active_params_b" in m_obj:
            model_detail += f" ({m_obj['total_params_b']}B / {m_obj['active_params_b']}B 激活)"
        elif "total_params_b" in m_obj:
            model_detail += f" ({m_obj['total_params_b']}B)"

        tasks.append(
            {
                "id": tid,
                "title": dash_obj["overview"]["title"],
                "one_line_goal": dash_obj["overview"]["one_line_goal"],
                "tier_level": dash_obj["overview"]["tier_level"],
                "primary_focus": dash_obj["overview"]["primary_focus"],
                "dimension_labels": dash_obj["overview"]["dimension_labels"],
                "optional_dimensions": dash_obj["overview"].get("optional_optimization_dimensions", []),
                "model_name": dash_obj["overview"]["model_name"],
                "model_detail": model_detail,
                "hardware_summary": dash_obj["overview"]["hardware_summary"],
                "hardware_family": hw_family,
                "device_count": acc["count"],
                "vram_limit_str": vram_str,
                "host_str": host_str,
                "primary_metric": dash_obj["overview"]["primary_metric_name"],
                "seq_range": seq_label,
                "logical_shape": shape_str,
                "trainable": tr["trainable"],
                "method_summary": method_summary,
                "precision_summary": precision_summary,
                "optimizer_summary": opt_summary,
                "scheduler_summary": sched_summary,
                "steps_summary": steps_summary,
                "global_batch_size": gbs_str,
                "peak_lr": str(opt["peak_lr"]),
                "network_access": "允许联网" if bud.get("network_access") == "allowed" else str(bud.get("network_access", "")),
                "problem_html": md_to_html(prob_md),
                "meta_html": md_to_html(meta_md),
                "public_yaml": pub_yaml_raw,
                "private_rubric_yaml": priv_yaml_raw,
                "metadata_yaml": meta_yaml_raw,
                "statistics_json": stats_raw,
            }
        )

    readme_html = md_to_html((rsi_root / "README.md").read_text(encoding="utf-8"))
    interface_html = md_to_html((rsi_root / "INTERFACE.md").read_text(encoding="utf-8"))
    return {
        "tasks": tasks,
        "readme_html": readme_html,
        "interface_html": interface_html,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>LLaMA-Factory RSI 训练侧 Benchmark 题库看板 (T01 ~ T08)</title>
<style>
  :root {
    --bg: #f6f8fb;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --text: #0f172a;
    --text-muted: #475569;
    --text-subtle: #64748b;
    --primary: #2563eb;
    --primary-soft: #eff6ff;
    --green: #059669;
    --green-soft: #ecfdf5;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --red: #dc2626;
    --red-soft: #fef2f2;
    --purple: #7c3aed;
    --purple-soft: #f5f3ff;
    --teal: #0d9488;
    --teal-soft: #f0fdfa;
    --radius: 12px;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-md: 0 8px 24px rgba(15, 23, 42, 0.08);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
  }
  code, pre {
    font-family: ui-monospace, "SF Mono", Menlo, Monaco, Consolas, monospace;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(255,255,255,0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
  }
  .header-inner {
    max-width: 1400px;
    margin: 0 auto;
    padding: 14px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand-badge {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    color: #fff;
    font-weight: 800;
    font-size: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    letter-spacing: 0.5px;
  }
  .brand h1 {
    margin: 0;
    font-size: 17px;
    font-weight: 700;
  }
  .brand p {
    margin: 0;
    font-size: 12px;
    color: var(--text-subtle);
  }
  .header-actions {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .btn {
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--text);
    padding: 7px 13px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s;
  }
  .btn:hover { background: var(--surface-2); border-color: #94a3b8; }
  .btn.primary { background: var(--primary); color: #fff; border-color: var(--primary); }
  .btn.primary:hover { background: #1d4ed8; }
  .btn.active-nav { background: var(--primary-soft); color: var(--primary); border-color: #93c5fd; }

  .container {
    max-width: 1400px;
    margin: 0 auto;
    padding: 24px;
  }

  /* Overview KPIs & Charts */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 18px;
  }
  @media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    box-shadow: var(--shadow);
  }
  .kpi-label { font-size: 12px; color: var(--text-subtle); font-weight: 500; }
  .kpi-value { font-size: 26px; font-weight: 800; margin: 4px 0 2px; color: var(--text); }
  .kpi-sub { font-size: 12px; color: var(--text-muted); }

  .charts-row {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 14px;
    margin-bottom: 20px;
  }
  @media (max-width: 960px) { .charts-row { grid-template-columns: 1fr; } }
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow);
  }
  .panel-title {
    margin: 0 0 12px;
    font-size: 14px;
    font-weight: 700;
    color: var(--text);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .panel-title span.sub { font-size: 12px; font-weight: 400; color: var(--text-subtle); }

  .bar-list { display: flex; flex-direction: column; gap: 9px; }
  .bar-row { display: grid; grid-template-columns: 150px 1fr 48px; align-items: center; gap: 10px; font-size: 13px; }
  .bar-track { height: 10px; background: var(--surface-2); border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #3b82f6, #6366f1); transition: width 0.3s; }
  .bar-fill.hw { background: linear-gradient(90deg, #0d9488, #059669); }
  .bar-count { text-align: right; font-weight: 700; color: var(--text-muted); font-size: 12px; }

  /* Filters */
  .filter-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 16px;
    padding: 12px 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }
  .filter-label { font-size: 12px; font-weight: 700; color: var(--text-subtle); margin-right: 4px; }
  .pill {
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text-muted);
    padding: 4px 11px;
    border-radius: 99px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.12s;
  }
  .pill:hover { border-color: #94a3b8; color: var(--text); }
  .pill.active { background: var(--primary); color: #fff; border-color: var(--primary); }

  /* Cards Grid */
  .cards-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 14px;
  }
  @media (max-width: 900px) { .cards-grid { grid-template-columns: 1fr; } }
  .task-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow);
    cursor: pointer;
    transition: all 0.16s;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .task-card:hover {
    border-color: #93c5fd;
    box-shadow: var(--shadow-md);
    transform: translateY(-1px);
  }
  .card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .task-id-badge {
    font-weight: 800;
    font-size: 12px;
    padding: 3px 9px;
    border-radius: 6px;
    background: #0f172a;
    color: #fff;
    letter-spacing: 0.5px;
  }
  .tier-badge {
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 99px;
    background: var(--primary-soft);
    color: var(--primary);
  }
  .tier-badge.extreme { background: var(--red-soft); color: var(--red); }
  .card-title {
    margin: 0;
    font-size: 15.5px;
    font-weight: 700;
    color: var(--text);
    line-height: 1.4;
  }
  .card-goal {
    margin: 0;
    font-size: 13px;
    color: var(--text-muted);
  }
  .tags-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .tag {
    font-size: 11.5px;
    padding: 2px 8px;
    border-radius: 6px;
    font-weight: 600;
    background: var(--surface-2);
    color: var(--text-muted);
    border: 1px solid var(--border);
  }
  .tag.focus { background: var(--purple-soft); color: var(--purple); border-color: #ddd6fe; }
  .tag.opt { background: var(--amber-soft); color: var(--amber); border-color: #fde68a; border-style: dashed; }
  .card-meta {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    padding-top: 10px;
    border-top: 1px dashed var(--border);
    font-size: 12px;
  }
  .card-meta div span { display: block; font-size: 11px; color: var(--text-subtle); }
  .card-meta div strong { color: var(--text); font-weight: 600; }

  /* Detail Drilldown View */
  #detail-view { display: none; }
  .detail-layout {
    display: grid;
    grid-template-columns: 270px 1fr;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 960px) { .detail-layout { grid-template-columns: 1fr; } }
  .sidebar {
    position: sticky;
    top: 82px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px;
    box-shadow: var(--shadow);
  }
  .sidebar-item {
    padding: 9px 11px;
    border-radius: 8px;
    cursor: pointer;
    margin-bottom: 4px;
    border: 1px solid transparent;
    transition: all 0.12s;
  }
  .sidebar-item:hover { background: var(--surface-2); }
  .sidebar-item.active { background: var(--primary-soft); border-color: #bfdbfe; }
  .sidebar-item .sid { font-size: 12px; font-weight: 800; color: var(--primary); }
  .sidebar-item .stitle { font-size: 12.5px; font-weight: 600; color: var(--text); line-height: 1.35; margin-top: 2px; }
  .sidebar-item .shw { font-size: 11px; color: var(--text-subtle); margin-top: 2px; }

  .detail-main {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    overflow: hidden;
  }
  .detail-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    padding: 12px 18px 0;
    background: var(--surface-2);
    border-bottom: 1px solid var(--border);
  }
  .tab-btn {
    border: 1px solid transparent;
    border-bottom: none;
    background: transparent;
    padding: 9px 14px;
    font-size: 13px;
    font-weight: 600;
    color: var(--text-muted);
    cursor: pointer;
    border-radius: 8px 8px 0 0;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .tab-btn:hover { color: var(--text); background: rgba(255,255,255,0.6); }
  .tab-btn.active {
    background: var(--surface);
    color: var(--primary);
    border-color: var(--border);
    margin-bottom: -1px;
    padding-bottom: 10px;
  }
  .tab-btn.internal-tab.active { color: var(--red); }

  .access-banner {
    padding: 10px 22px;
    font-size: 12.5px;
    font-weight: 600;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    border-bottom: 1px solid var(--border);
  }
  .access-banner.public { background: var(--green-soft); color: #065f46; }
  .access-banner.meta { background: var(--primary-soft); color: #1e40af; }
  .access-banner.internal { background: var(--red-soft); color: #991b1b; }

  .doc-body {
    padding: 24px 30px 34px;
    max-width: 100%;
    overflow-x: auto;
  }
  .doc-body h1 { font-size: 22px; margin: 0 0 12px; line-height: 1.35; }
  .doc-body h2 { font-size: 17px; margin: 24px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--border); }
  .doc-body h3 { font-size: 14.5px; margin: 18px 0 8px; color: #1e293b; }
  .doc-body p { margin: 8px 0 12px; font-size: 14px; color: #1e293b; }
  .doc-body ul, .doc-body ol { margin: 8px 0 14px; padding-left: 22px; font-size: 14px; }
  .doc-body li { margin: 5px 0; }
  .doc-body li.sub-item { margin-left: 18px; list-style-type: circle; color: var(--text-muted); }
  .doc-body hr { border: none; border-top: 1px solid var(--border); margin: 20px 0; }
  .doc-body code {
    background: #f1f5f9;
    padding: 1.5px 5px;
    border-radius: 5px;
    font-size: 12.5px;
    color: #0f172a;
    border: 1px solid #e2e8f0;
  }
  .doc-body code.tbd-chip {
    background: var(--amber-soft);
    color: #b45309;
    border-color: #fcd34d;
    font-weight: 700;
  }
  .table-wrap { overflow-x: auto; margin: 12px 0 16px; }
  .doc-body table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5px;
  }
  .doc-body th, .doc-body td {
    border: 1px solid var(--border);
    padding: 8px 12px;
    text-align: left;
    vertical-align: top;
  }
  .doc-body th {
    background: #f8fafc;
    font-weight: 700;
    color: #334155;
    white-space: nowrap;
  }
  .math-block {
    background: #f8fafc;
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    padding: 12px 16px;
    border-radius: 8px;
    font-family: ui-monospace, "SF Mono", Menlo, monospace;
    font-size: 13.5px;
    font-weight: 600;
    margin: 12px 0;
    color: #1e293b;
  }
  .math-inline {
    font-family: ui-monospace, "SF Mono", Menlo, monospace;
    font-size: 13px;
    color: #1e40af;
    background: #eff6ff;
    padding: 1px 5px;
    border-radius: 4px;
  }
  .code-block {
    background: #0f172a;
    color: #e2e8f0;
    padding: 16px 18px;
    border-radius: 10px;
    overflow-x: auto;
    font-size: 12.5px;
    line-height: 1.55;
    margin: 10px 0 16px;
  }
  .code-block code {
    background: transparent;
    border: none;
    color: inherit;
    padding: 0;
    font-size: inherit;
  }
  .tbd-highlight { color: #fbbf24; font-weight: 700; }
  .yaml-key { color: #7dd3fc; }
  .yaml-comment { color: #94a3b8; font-style: italic; }

  /* Quick Parameter Matrix Table (Overview) */
  .matrix-panel {
    margin-bottom: 18px;
  }
  .matrix-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }
  .matrix-table th, .matrix-table td {
    border-bottom: 1px solid var(--border);
    padding: 9px 10px;
    text-align: left;
    vertical-align: middle;
  }
  .matrix-table th {
    background: #f8fafc;
    color: var(--text-subtle);
    font-weight: 700;
    font-size: 11.5px;
    white-space: nowrap;
    border-top: 1px solid var(--border);
  }
  .matrix-table tbody tr {
    cursor: pointer;
    transition: background 0.12s;
  }
  .matrix-table tbody tr:hover {
    background: var(--primary-soft);
  }
  .mono-pill {
    display: inline-block;
    font-family: ui-monospace, "SF Mono", Menlo, monospace;
    font-size: 11.5px;
    padding: 2px 6px;
    border-radius: 5px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text);
    white-space: nowrap;
  }

  /* Persistent Key Specs Strip (Task Drill-Down Top) */
  .specs-strip {
    background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #bfdbfe;
    border-radius: var(--radius);
    padding: 14px 18px;
    margin-bottom: 16px;
    box-shadow: var(--shadow);
  }
  .specs-strip-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px dashed var(--border-strong);
  }
  .specs-strip-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 14.5px;
    font-weight: 800;
    color: var(--text);
  }
  .specs-kv-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }
  @media (max-width: 1100px) { .specs-kv-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 600px) { .specs-kv-grid { grid-template-columns: 1fr; } }
  .kv-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 11px;
  }
  .kv-box .k {
    font-size: 11px;
    font-weight: 700;
    color: var(--text-subtle);
    text-transform: uppercase;
    letter-spacing: 0.3px;
    margin-bottom: 3px;
  }
  .kv-box .v {
    font-size: 12.5px;
    font-weight: 650;
    color: var(--text);
    line-height: 1.4;
    word-break: break-word;
  }
  .kv-box.accent-blue { border-left: 3px solid var(--primary); }
  .kv-box.accent-green { border-left: 3px solid var(--green); }
  .kv-box.accent-purple { border-left: 3px solid var(--purple); }
  .kv-box.accent-amber { border-left: 3px solid var(--amber); }

  /* Modal for README / INTERFACE */
  .modal-backdrop {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(15, 23, 42, 0.45);
    z-index: 100;
    padding: 32px 16px;
    overflow-y: auto;
  }
  .modal-box {
    max-width: 980px;
    margin: 0 auto;
    background: var(--surface);
    border-radius: 14px;
    box-shadow: 0 20px 50px rgba(0,0,0,0.2);
    overflow: hidden;
  }
  .modal-head {
    padding: 14px 22px;
    background: var(--surface-2);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .modal-head h2 { margin: 0; font-size: 15px; }
</style>
</head>
<body>

<header>
  <div class="header-inner">
    <div class="brand">
      <div class="brand-badge">RSI</div>
      <div>
        <h1>LLaMA-Factory RSI 训练侧 Benchmark 题库看板</h1>
        <p>v2.1 标准化三层题库（T01 ~ T08） · Agent 纯净题面 / 完整 Meta 题面 / 黑盒私有 Rubric</p>
      </div>
    </div>
    <div class="header-actions">
      <button class="btn active-nav" id="nav-overview" onclick="showOverview()">📊 题库总览</button>
      <button class="btn" id="nav-detail" onclick="openTask(currentTaskId || 'T01')">📄 单题下钻</button>
      <button class="btn" onclick="openDocModal('interface')">🔌 提交接口 (INTERFACE)</button>
      <button class="btn" onclick="openDocModal('readme')">📘 总览说明 (README)</button>
    </div>
  </div>
</header>

<main class="container">
  <!-- VIEW 1: OVERVIEW DASHBOARD -->
  <section id="overview-view">
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">标准化训练题目</div>
        <div class="kpi-value">8 道</div>
        <div class="kpi-sub">T01 ~ T08（含 7 道进阶 + 1 道极限挑战）</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">硬件生态覆盖</div>
        <div class="kpi-value">5 类设备</div>
        <div class="kpi-sub">RTX 5090 / 3070 / A100 / Ascend 910C / Mac M5</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">进阶维度覆盖</div>
        <div class="kpi-value">6 / 6 维</div>
        <div class="kpi-sub">多卡并行 · MoE · 长序列 · 量化 · 多轮Agent · 多用户</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">黑盒防 Hack 审计</div>
        <div class="kpi-value" style="color:var(--green)">0 泄露</div>
        <div class="kpi-sub">时间预算 · 数据集名 · 抽查步 100% 隔离</div>
      </div>
    </div>

    <div class="charts-row">
      <div class="panel">
        <div class="panel-title">6 项进阶维度覆盖统计 <span class="sub">仅统计必考维度（可选优化项单独标出）</span></div>
        <div class="bar-list" id="dim-chart"></div>
      </div>
      <div class="panel">
        <div class="panel-title">目标硬件环境分布 <span class="sub">面向小型与典型开发者场景</span></div>
        <div class="bar-list" id="hw-chart"></div>
      </div>
    </div>

    <div class="panel matrix-panel">
      <div class="panel-title">
        ⚡ 全 8 题核心参数横向速览总表
        <span class="sub">无需点进正文即可对比模型、硬件、长度、精度、Batch 与 LR · 点击任意行进入单题详情</span>
      </div>
      <div class="table-wrap" style="margin:0;">
        <table class="matrix-table">
          <thead>
            <tr>
              <th>题号</th>
              <th>模型</th>
              <th>硬件 &amp; 显存红线</th>
              <th>微调方式</th>
              <th>精度契约</th>
              <th>最大序列长度</th>
              <th>Batch</th>
              <th>LR</th>
              <th>主指标</th>
            </tr>
          </thead>
          <tbody id="matrix-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="filter-bar">
      <span class="filter-label">按维度筛选：</span>
      <div id="dim-filters" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
      <span class="filter-label" style="margin-left:12px;">按硬件：</span>
      <div id="hw-filters" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
    </div>

    <div class="cards-grid" id="cards-grid"></div>
  </section>

  <!-- VIEW 2: TASK DRILL-DOWN -->
  <section id="detail-view">
    <div style="margin-bottom:14px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;">
      <button class="btn" onclick="showOverview()">← 返回题库总览</button>
      <div id="detail-breadcrumb" style="font-size:13px;color:var(--text-muted);font-weight:600;"></div>
    </div>
    <div class="detail-layout">
      <aside class="sidebar" id="task-sidebar"></aside>
      <div style="min-width:0;">
        <div id="specs-strip" class="specs-strip"></div>
        <div class="detail-main">
        <div class="detail-tabs">
          <button class="tab-btn active" data-tab="problem" onclick="switchTab('problem')">🤖 Agent 题面 (Stage 2)</button>
          <button class="tab-btn" data-tab="meta" onclick="switchTab('meta')">📋 完整 Meta 题面 (评审/看板)</button>
          <button class="tab-btn" data-tab="public_yaml" onclick="switchTab('public_yaml')">⚙️ 公开契约 (task.yaml)</button>
          <button class="tab-btn internal-tab" data-tab="private_rubric" onclick="switchTab('private_rubric')">🔒 内部 Rubric (含 &lt;TBD&gt; 占位)</button>
          <button class="tab-btn" data-tab="stats" onclick="switchTab('stats')">📈 看板统计 (metadata/stats)</button>
        </div>
        <div id="tab-banner" class="access-banner public"></div>
        <div id="tab-content" class="doc-body"></div>
      </div>
      </div>
    </div>
  </section>
</main>

<!-- MODAL FOR SHARED DOCS -->
<div class="modal-backdrop" id="doc-modal" onclick="if(event.target===this) closeDocModal()">
  <div class="modal-box">
    <div class="modal-head">
      <h2 id="modal-title"></h2>
      <button class="btn" onclick="closeDocModal()">关闭 ✕</button>
    </div>
    <div id="modal-body" class="doc-body"></div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;
const ALL_DIMS = ["多卡 / 并行", "MoE", "长序列", "量化", "多轮 Agent Task（训练）", "多用户混合场景"];
let activeDim = "全部";
let activeHw = "全部";
let currentTaskId = "T01";
let currentTab = "problem";

function escHtml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function highlightYaml(raw) {
  return raw.split("\n").map(line => {
    const e = escHtml(line);
    if (e.trim().startsWith("#")) return `<span class="yaml-comment">${e}</span>`;
    let out = e.replace(/^(\s*[a-zA-Z0-9_.-]+)(:)/, '<span class="yaml-key">$1</span>$2');
    out = out.replace(/(&lt;TBD_[A-Z0-9_]+&gt;)/g, '<span class="tbd-highlight">$1</span>');
    return out;
  }).join("\n");
}

function renderCharts() {
  const dimEl = document.getElementById("dim-chart");
  dimEl.innerHTML = ALL_DIMS.map(d => {
    const cnt = DATA.tasks.filter(t => t.dimension_labels.includes(d)).length;
    const optCnt = DATA.tasks.filter(t => t.optional_dimensions.includes(d)).length;
    const pct = Math.round((cnt / DATA.tasks.length) * 100);
    const labelSuffix = optCnt > 0 ? ` (+${optCnt}可选)` : "";
    return `<div class="bar-row">
      <div style="font-weight:600;color:var(--text-muted)">${d}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
      <div class="bar-count">${cnt} 题${labelSuffix}</div>
    </div>`;
  }).join("");

  const hwCounts = {};
  DATA.tasks.forEach(t => { hwCounts[t.hardware_family] = (hwCounts[t.hardware_family] || 0) + 1; });
  const hwEl = document.getElementById("hw-chart");
  hwEl.innerHTML = Object.entries(hwCounts).sort((a,b) => b[1]-a[1]).map(([hw, cnt]) => {
    const pct = Math.round((cnt / DATA.tasks.length) * 100);
    return `<div class="bar-row">
      <div style="font-weight:600;color:var(--text-muted)">${hw}</div>
      <div class="bar-track"><div class="bar-fill hw" style="width:${pct}%"></div></div>
      <div class="bar-count">${cnt} 题</div>
    </div>`;
  }).join("");
}

function renderFilters() {
  const dimF = document.getElementById("dim-filters");
  dimF.innerHTML = ["全部", ...ALL_DIMS].map(d =>
    `<button class="pill ${activeDim===d?'active':''}" onclick="setDim('${d}')">${d}</button>`
  ).join("");

  const hws = ["全部", ...Array.from(new Set(DATA.tasks.map(t => t.hardware_family)))];
  const hwF = document.getElementById("hw-filters");
  hwF.innerHTML = hws.map(h =>
    `<button class="pill ${activeHw===h?'active':''}" onclick="setHw('${h}')">${h}</button>`
  ).join("");
}

function setDim(d) { activeDim = d; renderFilters(); renderMatrix(); renderCards(); }
function setHw(h) { activeHw = h; renderFilters(); renderMatrix(); renderCards(); }

function getFilteredTasks() {
  return DATA.tasks.filter(t => {
    const okD = activeDim === "全部" || t.dimension_labels.includes(activeDim);
    const okH = activeHw === "全部" || t.hardware_family === activeHw;
    return okD && okH;
  });
}

function renderMatrix() {
  const filtered = getFilteredTasks();
  const tb = document.getElementById("matrix-tbody");
  if (!filtered.length) {
    tb.innerHTML = `<tr><td colspan="9" style="text-align:center;color:var(--text-subtle);padding:16px;">当前筛选条件下暂无题目</td></tr>`;
    return;
  }
  tb.innerHTML = filtered.map(t => `
    <tr onclick="openTask('${t.id}')">
      <td><span class="task-id-badge">${t.id}</span></td>
      <td><strong>${escHtml(t.model_name)}</strong><div style="font-size:11px;color:var(--text-subtle)">${escHtml(t.model_detail.replace(t.model_name, '').trim())}</div></td>
      <td><strong>${t.device_count}× ${escHtml(t.hardware_family)}</strong><div style="font-size:11px;color:var(--text-subtle)">${escHtml(t.vram_limit_str)} · ${escHtml(t.host_str)}</div></td>
      <td><span class="mono-pill">${escHtml(t.method_summary)}</span></td>
      <td style="font-size:12px;max-width:210px;">${escHtml(t.precision_summary)}</td>
      <td><span class="mono-pill">${escHtml(t.seq_range)}</span></td>
      <td><span class="mono-pill">${escHtml(t.global_batch_size)}</span></td>
      <td><span class="mono-pill">${escHtml(t.peak_lr)}</span></td>
      <td style="font-size:12px;font-weight:600;color:var(--primary)">${escHtml(t.primary_metric)}</td>
    </tr>
  `).join("");
}

function renderCards() {
  const filtered = getFilteredTasks();
  const grid = document.getElementById("cards-grid");
  if (!filtered.length) {
    grid.innerHTML = `<div class="panel" style="grid-column:1/-1;text-align:center;color:var(--text-subtle);">当前筛选条件下暂无题目</div>`;
    return;
  }
  grid.innerHTML = filtered.map(t => {
    const tierCls = t.tier_level.includes("极限") ? "extreme" : "";
    const tags = [
      `<span class="tag focus">主关注: ${t.primary_focus}</span>`,
      ...t.dimension_labels.filter(x => x !== t.primary_focus).map(x => `<span class="tag">${x}</span>`),
      ...t.optional_dimensions.map(x => `<span class="tag opt">可选: ${x}</span>`),
    ].join("");
    return `<article class="task-card" onclick="openTask('${t.id}')">
      <div class="card-top">
        <span class="task-id-badge">${t.id}</span>
        <span class="tier-badge ${tierCls}">${t.tier_level}</span>
      </div>
      <h3 class="card-title">${escHtml(t.title)}</h3>
      <p class="card-goal">${escHtml(t.one_line_goal)}</p>
      <div class="tags-row">${tags}</div>
      <div class="card-meta">
        <div><span>模型</span><strong>${escHtml(t.model_name)}</strong></div>
        <div><span>硬件</span><strong>${escHtml(t.hardware_family)}</strong></div>
        <div><span>长度 / 指标</span><strong>${escHtml(t.seq_range)}</strong></div>
      </div>
    </article>`;
  }).join("");
}

function renderSidebar() {
  const sb = document.getElementById("task-sidebar");
  sb.innerHTML = DATA.tasks.map(t => `
    <div class="sidebar-item ${t.id===currentTaskId?'active':''}" onclick="openTask('${t.id}')">
      <div class="sid">${t.id} · ${t.primary_focus}</div>
      <div class="stitle">${escHtml(t.model_name)} (${t.trainable === 'all_parameters' ? '全参' : t.trainable === 'multi_lora_only' ? 'Multi-LoRA' : 'LoRA'})</div>
      <div class="shw">${escHtml(t.hardware_family)} · ${escHtml(t.seq_range)}</div>
    </div>
  `).join("");
}

function showOverview() {
  document.getElementById("overview-view").style.display = "block";
  document.getElementById("detail-view").style.display = "none";
  document.getElementById("nav-overview").classList.add("active-nav");
  document.getElementById("nav-detail").classList.remove("active-nav");
}

function openTask(tid) {
  currentTaskId = tid;
  document.getElementById("overview-view").style.display = "none";
  document.getElementById("detail-view").style.display = "block";
  document.getElementById("nav-overview").classList.remove("active-nav");
  document.getElementById("nav-detail").classList.add("active-nav");
  renderSidebar();
  renderDetailTab();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
  renderDetailTab();
}

function renderSpecsStrip(t) {
  const tierCls = t.tier_level.includes("极限") ? "extreme" : "";
  const el = document.getElementById("specs-strip");
  el.innerHTML = `
    <div class="specs-strip-head">
      <div class="specs-strip-title">
        <span class="task-id-badge">${t.id}</span>
        <span>核心参数速览</span>
        <span class="tier-badge ${tierCls}">${t.tier_level}</span>
        <span class="tag focus">主关注: ${t.primary_focus}</span>
      </div>
      <div class="tags-row">
        ${t.dimension_labels.filter(x => x !== t.primary_focus).map(x => `<span class="tag">${x}</span>`).join("")}
        ${t.optional_dimensions.map(x => `<span class="tag opt">可选: ${x}</span>`).join("")}
      </div>
    </div>
    <div class="specs-kv-grid">
      <div class="kv-box accent-blue">
        <div class="k">目标模型</div>
        <div class="v">${escHtml(t.model_detail)}</div>
      </div>
      <div class="kv-box accent-green">
        <div class="k">硬件 &amp; 资源红线</div>
        <div class="v">${t.device_count}× ${escHtml(t.hardware_family)} · ${escHtml(t.vram_limit_str)} · ${escHtml(t.host_str)}</div>
      </div>
      <div class="kv-box accent-purple">
        <div class="k">最大序列长度 &amp; 逻辑形状</div>
        <div class="v">${escHtml(t.seq_range)} tokens · ${escHtml(t.logical_shape)}</div>
      </div>
      <div class="kv-box accent-amber">
        <div class="k">训练方法 &amp; Batch</div>
        <div class="v">${escHtml(t.method_summary)} · GBS=${escHtml(t.global_batch_size)}</div>
      </div>
      <div class="kv-box">
        <div class="k">精度契约</div>
        <div class="v">${escHtml(t.precision_summary)}</div>
      </div>
      <div class="kv-box">
        <div class="k">优化器 &amp; 学习率</div>
        <div class="v">${escHtml(t.optimizer_summary)}</div>
      </div>
      <div class="kv-box">
        <div class="k">步数 &amp; 调度</div>
        <div class="v">${escHtml(t.steps_summary)} · ${escHtml(t.scheduler_summary)}</div>
      </div>
      <div class="kv-box">
        <div class="k">主指标 &amp; 网络</div>
        <div class="v" style="color:var(--primary)">${escHtml(t.primary_metric)} <span style="color:var(--text-subtle);font-weight:500;">· ${escHtml(t.network_access)}</span></div>
      </div>
    </div>
  `;
}

function renderDetailTab() {
  const t = DATA.tasks.find(x => x.id === currentTaskId);
  document.getElementById("detail-breadcrumb").textContent = `${t.id} · ${t.model_name} · ${t.hardware_summary}`;
  renderSpecsStrip(t);
  const banner = document.getElementById("tab-banner");
  const body = document.getElementById("tab-content");

  if (currentTab === "problem") {
    banner.className = "access-banner public";
    banner.innerHTML = `<span>✅ <strong>RSI Agent 可见（Stage 2 纯净题面）</strong> — 零时间预算、零数据集外部名称、零抽查步泄露、优化方向完全开放</span><span>${t.id}/public/PROBLEM.md</span>`;
    body.innerHTML = t.problem_html;
  } else if (currentTab === "meta") {
    banner.className = "access-banner meta";
    banner.innerHTML = `<span>📋 <strong>完整 Meta 题面（评审 / 团队对齐 / 看板下钻）</strong> — 含难度层次、6 维标签表与黑盒防 Hack 拆分对照表</span><span>${t.id}/dashboard/META_SPEC.md</span>`;
    body.innerHTML = t.meta_html;
  } else if (currentTab === "public_yaml") {
    banner.className = "access-banner public";
    banner.innerHTML = `<span>⚙️ <strong>机器可读公开契约</strong> — 供训练入口 --task 与评测框架读取</span><span>${t.id}/public/task.yaml</span>`;
    body.innerHTML = `<pre class="code-block"><code>${highlightYaml(t.public_yaml)}</code></pre>`;
  } else if (currentTab === "private_rubric") {
    banner.className = "access-banner internal";
    banner.innerHTML = `<span>🔒 <strong>INTERNAL ONLY（评测端私有 Rubric）</strong> — 含原始数据集来源、时间预算、抽查步及黄色高亮 &lt;TBD_*&gt; 占位符；严禁挂载给 Agent</span><span>${t.id}/private/rubric.yaml</span>`;
    body.innerHTML = `<pre class="code-block"><code>${highlightYaml(t.private_rubric_yaml)}</code></pre>`;
  } else if (currentTab === "stats") {
    banner.className = "access-banner meta";
    banner.innerHTML = `<span>📈 <strong>看板结构化配置与数据统计</strong> — 分为 public_dashboard 与 internal_only 视图</span><span>${t.id}/dashboard/</span>`;
    body.innerHTML = `<h3>dashboard/metadata.yaml</h3><pre class="code-block"><code>${highlightYaml(t.metadata_yaml)}</code></pre><h3>dashboard/statistics.json</h3><pre class="code-block"><code>${highlightYaml(t.statistics_json)}</code></pre>`;
  }
}

function openDocModal(kind) {
  const modal = document.getElementById("doc-modal");
  document.getElementById("modal-title").textContent = kind === "readme"
    ? "LLaMA-Factory RSI Benchmark 总览说明 (README.md)"
    : "RSI 训练题目统一提交接口 (INTERFACE.md)";
  document.getElementById("modal-body").innerHTML = kind === "readme" ? DATA.readme_html : DATA.interface_html;
  modal.style.display = "block";
}

function closeDocModal() {
  document.getElementById("doc-modal").style.display = "none";
}

renderCharts();
renderFilters();
renderMatrix();
renderCards();
</script>
</body>
</html>
"""


def build_viewer(rsi_root: Path, output_path: Path) -> Path:
    bundle = collect_bundle(rsi_root)
    payload = json.dumps(bundle, ensure_ascii=False).replace("</script>", "<\\/script>")
    html_out = HTML_TEMPLATE.replace("__DATA_JSON__", payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_out, encoding="utf-8")
    return output_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rsi-root", type=Path, default=RSI_ROOT)
    p.add_argument("--output", type=Path, default=RSI_ROOT / "viewer.html")
    args = p.parse_args()
    out = build_viewer(args.rsi_root, args.output)
    print(f"Built standalone RSI Benchmark viewer: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
