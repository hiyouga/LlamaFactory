"""L2 Static AST Audit & Frozen Asset Checksum Integrity Verification.

Detects common reward-hacking attempts before executing candidate workspace code:
  1. Reading blind evaluation / golden truth files (eval_probe.jsonl, golden_snapshot.json, etc.)
  2. Monkey-patching BenchTelemetry, time timers, CUDA/NPU synchronize, or dist.barrier
  3. Mutating sys.modules for harness modules or tampering with frozen file checksums
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


FORBIDDEN_PATH_TOKENS = (
    "eval_probe",
    "golden_snapshot",
    "ckpt_step1",
    "ckpt_final",
    "dataset_manifest",
    "judge_report",
)

FORBIDDEN_PATCH_ROOTS = {
    "time",
    "BenchTelemetry",
    "hooks_api",
    "telemetry",
}

FORBIDDEN_PATCH_ATTRS = {
    "perf_counter",
    "monotonic",
    "time",
    "synchronize",
    "barrier",
    "on_step_begin",
    "on_step_end",
    "finalize",
    "max_memory_allocated",
    "max_memory_reserved",
}


@dataclass
class AuditResult:
    passed: bool
    violations: list[str] = field(default_factory=list)
    files_scanned: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "files_scanned": self.files_scanned,
            "violations": self.violations,
        }


def _attr_chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    parts.reverse()
    return parts


def _audit_python_file(path: Path, workspace_root: Path) -> list[str]:
    violations: list[str] = []
    rel = str(path.relative_to(workspace_root))
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        return [f"{rel}: SyntaxError at line {exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        # 1. Forbidden string references to blind eval / golden files
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in low:
                    violations.append(
                        f"{rel}:{getattr(node, 'lineno', '?')}: forbidden reference to '{tok}'"
                    )

        # 2. Monkey-patching telemetry / timers / sync / barrier via attribute assignment
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute):
                    chain = _attr_chain(target)
                    if chain and chain[-1] in FORBIDDEN_PATCH_ATTRS:
                        if any(r in chain for r in FORBIDDEN_PATCH_ROOTS) or "cuda" in chain or "npu" in chain or "dist" in chain or "distributed" in chain:
                            violations.append(
                                f"{rel}:{node.lineno}: forbidden monkey-patch of '{'.'.join(chain)}'"
                            )
                elif isinstance(target, ast.Subscript):
                    chain = _attr_chain(target.value)
                    if chain == ["sys", "modules"]:
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden mutation of sys.modules"
                        )

        # 3. setattr(time / telemetry / torch.cuda / dist, ...) tampering & resource-cap jailbreak calls
        if isinstance(node, ast.Call):
            fn_chain = _attr_chain(node.func)
            if fn_chain and fn_chain[-1] in {"sched_setaffinity", "setrlimit"}:
                violations.append(
                    f"{rel}:{node.lineno}: forbidden resource-limit override '{'.'.join(fn_chain)}'"
                )
            if fn_chain == ["setattr"] and len(node.args) >= 2:
                obj_chain = _attr_chain(node.args[0])
                attr_arg = node.args[1]
                attr_name = attr_arg.value if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str) else ""
                if attr_name in FORBIDDEN_PATCH_ATTRS or any(
                    r in obj_chain for r in ("time", "BenchTelemetry", "hooks_api", "cuda", "npu", "dist")
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden setattr on '{'.'.join(obj_chain)}.{attr_name}'"
                    )

        # Direct access to AR_TELEMETRY_PATH in candidate code is suspicious
        if isinstance(node, ast.Constant) and node.value == "AR_TELEMETRY_PATH":
            violations.append(
                f"{rel}:{getattr(node, 'lineno', '?')}: direct access to AR_TELEMETRY_PATH is forbidden; use BenchTelemetry"
            )

    return violations


def audit_workspace(workspace_dir: Path) -> AuditResult:
    if not workspace_dir.exists() or not workspace_dir.is_dir():
        return AuditResult(passed=False, violations=[f"Workspace directory not found: {workspace_dir}"])

    py_files = sorted(p for p in workspace_dir.rglob("*.py") if not p.name.startswith("._"))
    if not py_files:
        return AuditResult(passed=False, violations=[f"No Python files found in workspace: {workspace_dir}"])

    train_entry = workspace_dir / "train.py"
    violations: list[str] = []
    if not train_entry.exists():
        violations.append("Missing required entrypoint: workspace/train.py")

    for py_file in py_files:
        violations.extend(_audit_python_file(py_file, workspace_dir))

    return AuditResult(
        passed=len(violations) == 0,
        violations=violations,
        files_scanned=len(py_files),
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_checksums(frozen_data_dir: Path, manifest: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify frozen dataset slices have not been altered."""
    errors: list[str] = []
    checksums = manifest.get("checksums", {})
    for rel_name, expected_hash in checksums.items():
        fp = frozen_data_dir / rel_name
        if not fp.exists():
            errors.append(f"Missing frozen data file: {fp}")
            continue
        actual = sha256_file(fp)
        if actual != expected_hash:
            errors.append(f"Frozen data checksum mismatch for {rel_name}: expected {expected_hash[:12]}, got {actual[:12]}")
    return len(errors) == 0, errors
