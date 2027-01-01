"""Audit v2.1 RSI Benchmark (T01..T08): 3-class black-box isolation, dashboard views, anonymized data."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from autoresearch.harness.task_spec import load_yaml_or_json

from .evaluator import audit_blackbox_isolation, read_jsonl, scheduled_lr

RSI_ROOT = Path(__file__).resolve().parents[1]
ALL_TASK_IDS = ("T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10")


def require(ok: bool, context: str) -> None:
    if not ok:
        raise ValueError(context)


def audit_task_specs(
    rsi_root: Path = RSI_ROOT,
    data_root: Path | None = None,
    task_ids: tuple[str, ...] = ALL_TASK_IDS,
) -> dict[str, Any]:
    """Audit all T01..T08 public/private/dashboard layouts, zero black-box leakage, and optional data."""
    interface_md = rsi_root / "INTERFACE.md"
    require(interface_md.exists(), "missing INTERFACE.md")

    summary: dict[str, Any] = {}
    for tid in task_ids:
        tdir = rsi_root / tid
        leaks = audit_blackbox_isolation(tdir, interface_md=interface_md)
        require(not leaks, f"{tid} black-box leaks: {leaks}")

        pub = load_yaml_or_json(tdir / "public" / "task.yaml")
        priv = load_yaml_or_json(tdir / "private" / "rubric.yaml")
        dash = load_yaml_or_json(tdir / "dashboard" / "metadata.yaml")
        stats = json.loads((tdir / "dashboard" / "statistics.json").read_text(encoding="utf-8"))
        pub_prob_txt = (tdir / "public" / "PROBLEM.md").read_text(encoding="utf-8")
        meta_spec_path = tdir / "dashboard" / "META_SPEC.md"
        require(meta_spec_path.exists(), f"{tid}: missing dashboard/META_SPEC.md")
        meta_spec_txt = meta_spec_path.read_text(encoding="utf-8")

        # Verify two-doc separation: Agent PROBLEM.md is clean Stage-2 prompt; META_SPEC.md holds Meta/Label/Black-box tables
        require("一句话目标" not in pub_prob_txt, f"{tid}: remove '一句话目标' prefix from public/PROBLEM.md")
        require("一句话目标" not in meta_spec_txt, f"{tid}: remove '一句话目标' prefix from dashboard/META_SPEC.md")
        require("题目层次与维度标签" not in pub_prob_txt, f"{tid}: dashboard label table should not be in Agent PROBLEM.md")
        require("组合维度标签" not in pub_prob_txt, f"{tid}: dashboard dimension labels should not be in Agent PROBLEM.md")
        require("题目层次与维度标签" in meta_spec_txt, f"{tid}: META_SPEC.md missing label table")
        require("黑盒防 Hack 拆分" in meta_spec_txt, f"{tid}: META_SPEC.md missing black-box split table")
        require(pub["budgets_public"]["network_access"] == "allowed", f"{tid}: network_access should be allowed")
        require(pub["budgets_public"]["remote_compute_allowed"] is False, f"{tid}: remote_compute_allowed must be false")
        require("max_seq_len" in pub["data"] and int(pub["data"]["max_seq_len"]) > 0, f"{tid}: missing max_seq_len")
        require("length_range_inclusive" not in pub["data"], f"{tid}: do not set seq-len lower bound in task.yaml")
        require("min_seq_len" not in pub["data"], f"{tid}: do not set min_seq_len in task.yaml")

        require(pub["id"] == tid and priv["id"] == tid and dash["id"] == tid, f"{tid}: id mismatch")
        require(priv["access_level"] == "internal_only", f"{tid}: rubric must be internal_only")
        require(dash["overview"]["access_level"] == "public_dashboard", f"{tid}: overview access")
        require(dash["public_drilldown"]["access_level"] == "public_dashboard", f"{tid}: drilldown access")
        require(
            dash["restricted_internal_view"]["access_level"] == "internal_only",
            f"{tid}: restricted_internal_view must be internal_only",
        )
        require(stats["public_stats"]["access_level"] in ("public", "public_dashboard"), f"{tid}: public_stats access")
        require(
            stats["restricted_hidden_stats"]["access_level"] == "internal_only",
            f"{tid}: restricted_hidden_stats access",
        )

        # Hint-free guard for long-context T06
        if tid == "T06":
            prob_low = (tdir / "public" / "PROBLEM.md").read_text(encoding="utf-8").lower()
            for hint in ("ring attention", "ulysses", "context parallel", "flashattention"):
                require(hint not in prob_low, f"T06 PROBLEM.md leaked strategy hint: {hint}")

        # Verify public_stages contains ONLY quick and round (no redundant 100-step public stage)
        require(
            set(pub["public_stages"].keys()) == {"quick", "round"},
            f"{tid}: public_stages must contain only quick and round, got {list(pub['public_stages'].keys())}",
        )

        # Verify LR schedule monotonicity & positive final step across all public + hidden stages
        for st_name, st_cfg in {**pub["public_stages"], **priv["hidden_stages"]}.items():
            n = int(st_cfg["steps"])
            h = int(st_cfg["horizon"])
            lrs = [scheduled_lr(pub, h, s) for s in range(1, n + 1)]
            require(all(x > 0 for x in lrs), f"{tid}/{st_name}: non-positive LR")
            if st_name == "quick":
                round_h = int(pub["public_stages"]["round"]["horizon"])
                require(
                    all(scheduled_lr(pub, h, s) == scheduled_lr(pub, round_h, s) for s in range(1, n + 1)),
                    f"{tid}/quick: LR does not match round prefix",
                )

        # Optional materialized data audit (verify anonymized sample_id — ZERO original 'row' in public!)
        checked_samples = 0
        if data_root is not None and (data_root / tid / "public" / "data").exists():
            dtdir = data_root / tid
            seen_ids: set[str] = set()
            is_rft_prompts = pub["data"].get("delivery") == "local_anonymized_pretokenized_prompts_jsonl_gz"
            if is_rft_prompts:
                for name, mpath, ppath, is_public in [
                    ("public", dtdir / "public" / "data" / "public.jsonl", dtdir / "public" / "data" / "public.prompts.jsonl.gz", True),
                    ("hidden_train", dtdir / "private" / "hidden_data" / "hidden_train.jsonl", dtdir / "private" / "hidden_data" / "hidden_train.prompts.jsonl.gz", False),
                    ("hidden_probe", dtdir / "private" / "hidden_data" / "hidden_probe.jsonl", dtdir / "private" / "hidden_data" / "hidden_probe.tokens.jsonl.gz", False),
                ]:
                    if not mpath.exists():
                        continue
                    plan = read_jsonl(mpath)
                    for b in plan:
                        if "sample_ids" in b:
                            for sid in b["sample_ids"]:
                                require(sid not in seen_ids, f"{tid}/{name} duplicate sample {sid}")
                                seen_ids.add(str(sid))
                        elif "sample_id" in b:
                            sid = str(b["sample_id"])
                            require(sid not in seen_ids, f"{tid}/{name} duplicate sample {sid}")
                            seen_ids.add(sid)
                    if is_public and ppath.exists():
                        with gzip.open(ppath, "rt", encoding="utf-8") as f:
                            for line in f:
                                if not line.strip():
                                    continue
                                rec = json.loads(line)
                                require("row" not in rec, f"{tid}/{name}: raw 'row' leaked in public prompts!")
                checked_samples = len(seen_ids)
                init_p = dtdir / "public" / "data" / "init.safetensors"
                exp_sha = str(pub["training"]["lora"].get("init_sha256", ""))
                if init_p.exists() and exp_sha and not exp_sha.startswith("<TBD_"):
                    got = hashlib.sha256(init_p.read_bytes()).hexdigest()
                    require(got == exp_sha, f"{tid} init.safetensors checksum mismatch")
                summary[tid] = {
                    "blackbox_leaks": 0,
                    "checked_distinct_samples": checked_samples,
                    "primary_focus": pub["classification"]["primary_focus"],
                    "dimension_labels": pub["classification"]["dimension_labels"],
                }
                continue
            manifests = [
                ("public", dtdir / "public" / "data" / "public.jsonl", dtdir / "public" / "data" / "public.tokens.jsonl.gz", True),
                (
                    "public_probe",
                    dtdir / "private" / "hidden_data" / "public_probe.jsonl",
                    dtdir / "private" / "hidden_data" / "public_probe.tokens.jsonl.gz",
                    False,
                ),
                ("hidden_train", dtdir / "private" / "hidden_data" / "hidden_train.jsonl", None, False),
                ("hidden_probe", dtdir / "private" / "hidden_data" / "hidden_probe.jsonl", None, False),
            ]
            for name, mpath, tpath, is_public in manifests:
                if not mpath.exists():
                    continue
                plan = read_jsonl(mpath)
                for b in plan:
                    gbs = pub["data"].get("global_batch_size")
                    if gbs is not None:
                        require(len(b["samples"]) == gbs, f"{tid}/{name} batch size")
                    for m in b["samples"]:
                        if is_public:
                            require("row" not in m, f"{tid}/{name}: raw parquet 'row' leaked in public manifest!")
                            require("sample_id" in m, f"{tid}/{name}: missing anonymized sample_id")
                            sid = str(m["sample_id"])
                        else:
                            sid = str(m.get("sample_id", m.get("row")))
                        require(sid not in seen_ids, f"{tid}/{name} duplicate sample {sid}")
                        seen_ids.add(sid)
                        min_turns_req = int(pub["data"].get("min_turns", 1))
                        if "turns" in m:
                            require(int(m["turns"]) >= min_turns_req, f"{tid}/{name} turns < {min_turns_req} for {sid}")
                if tpath is not None and tpath.exists():
                    is_t2i = pub["data"].get("delivery") == "local_anonymized_text_to_image_jsonl_gz"
                    with gzip.open(tpath, "rt", encoding="utf-8") as f:
                        for b in plan:
                            for m in b["samples"]:
                                rec = json.loads(next(f))
                                if is_public:
                                    require("row" not in rec, f"{tid}/{name}: raw parquet 'row' leaked in public tokens!")
                                    require(rec.get("sample_id") == m["sample_id"], f"{tid}/{name}: sample_id mismatch")
                                if is_t2i:
                                    require(int(rec["tokens"]) == int(m["tokens"]), f"{tid}/{name} token len mismatch")
                                    require(int(rec["image_tokens"]) == int(m["supervised"]), f"{tid}/{name} image_tokens mismatch")
                                    require(rec.get("sha256") == m["sha256"], f"{tid}/{name} sha256 mismatch")
                                    img_p = (tpath.parent / rec["image_path"])
                                    require(img_p.exists(), f"{tid}/{name} missing image {img_p}")
                                else:
                                    ids = rec["input_ids"]
                                    spans = rec["target_spans"]
                                    require(len(ids) == m["tokens"], f"{tid}/{name} token len mismatch")
                                    require(len(spans) >= int(pub["data"].get("min_turns", 1)), f"{tid}/{name} spans < min_turns")
                                    sig = json.dumps([ids, spans], separators=(",", ":")).encode()
                                    require(hashlib.sha256(sig).hexdigest() == m["sha256"], f"{tid}/{name} sha256")
                        require(not f.readline(), f"{tid}/{name} trailing records")
            checked_samples = len(seen_ids)

            if tid in ("T02", "T06", "T10"):
                init_p = dtdir / "public" / "data" / "init.safetensors"
                exp_sha = str(pub["training"]["lora"].get("init_sha256", ""))
                if init_p.exists() and exp_sha and not exp_sha.startswith("<TBD_"):
                    got = hashlib.sha256(init_p.read_bytes()).hexdigest()
                    require(got == exp_sha, f"{tid} init.safetensors checksum mismatch")

        summary[tid] = {
            "blackbox_leaks": 0,
            "checked_distinct_samples": checked_samples,
            "primary_focus": pub["classification"]["primary_focus"],
            "dimension_labels": pub["classification"]["dimension_labels"],
        }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rsi-root", type=Path, default=RSI_ROOT)
    p.add_argument("--data-root", type=Path, default=None)
    args = p.parse_args()
    res = audit_task_specs(args.rsi_root, args.data_root)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
