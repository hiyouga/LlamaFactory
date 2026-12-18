"""Git state machine & strict workspace-only write whitelist guard."""

from __future__ import annotations

import subprocess
from pathlib import Path


class GitWorkspaceGuard:
    """Enforces that Codex may only modify files inside `workspace_dir` and handles commit/rollback."""

    def __init__(self, repo_root: Path, workspace_dir: Path, ignored_prefixes: tuple[str, ...] = ("runs/",)):
        self.repo_root = repo_root.resolve()
        self.workspace_dir = workspace_dir.resolve()
        try:
            rel_ws = self.workspace_dir.relative_to(self.repo_root).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"workspace_dir ({self.workspace_dir}) must be inside repo_root ({self.repo_root})"
            ) from exc
        self.workspace_prefix = rel_ws.rstrip("/") + "/"
        self.ignored_prefixes = tuple(p.rstrip("/") + "/" for p in ignored_prefixes)

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.repo_root),
            text=True,
            capture_output=True,
            check=check,
        )

    def head_commit(self) -> str:
        return self._git("rev-parse", "HEAD").stdout.strip()

    def changed_paths(self) -> list[str]:
        """Return repo-relative paths of all modified, added, deleted, or untracked files."""
        proc = self._git("status", "--porcelain", "-uall")
        paths: list[str] = []
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            # Porcelain v1 format: XY <path> (or XY <old> -> <new>)
            raw_path = line[3:].strip()
            if " -> " in raw_path:
                old_p, new_p = raw_path.split(" -> ", 1)
                paths.append(old_p.strip().strip('"'))
                paths.append(new_p.strip().strip('"'))
            else:
                paths.append(raw_path.strip('"'))
        return paths

    def check_only_workspace_modified(self) -> tuple[bool, list[str], list[str]]:
        """Validate all changes fall inside `workspace/` (ignoring `runs/` log artifacts).

        Returns:
          (ok, workspace_changed_paths, unauthorized_paths)
        """
        ws_paths: list[str] = []
        unauthorized: list[str] = []
        for p in self.changed_paths():
            norm = p.lstrip("./")
            if any(norm.startswith(ign) for ign in self.ignored_prefixes):
                continue
            if norm.startswith(self.workspace_prefix) or norm == self.workspace_prefix.rstrip("/"):
                ws_paths.append(norm)
            else:
                unauthorized.append(norm)
        return len(unauthorized) == 0, ws_paths, unauthorized

    def diff_stat(self) -> str:
        proc = self._git("diff", "--stat", "--", self.workspace_prefix.rstrip("/"), check=False)
        return proc.stdout.strip()

    def diff_patch(self) -> str:
        """Return full unified diff of tracked + untracked changes inside `workspace/`."""
        ws_rel = self.workspace_prefix.rstrip("/")
        chunks: list[str] = []
        tracked = self._git("diff", "--", ws_rel, check=False).stdout
        if tracked.strip():
            chunks.append(tracked.rstrip())

        untracked_proc = self._git("ls-files", "--others", "--exclude-standard", "--", ws_rel, check=False)
        for rel in sorted(p.strip() for p in untracked_proc.stdout.splitlines() if p.strip()):
            fp = self.repo_root / rel
            if not fp.is_file():
                continue
            try:
                content = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            added_lines = "\n".join(f"+{line}" for line in content.splitlines())
            chunks.append(f"diff --git a/{rel} b/{rel}\nnew file\n--- /dev/null\n+++ b/{rel}\n{added_lines}")

        return "\n\n".join(chunks).strip() + ("\n" if chunks else "")

    def commit_workspace(self, message: str) -> str:
        ws_rel = self.workspace_prefix.rstrip("/")
        self._git("add", "-A", "--", ws_rel)
        self._git("commit", "-m", message)
        return self.head_commit()

    def rollback_to(self, commit_sha: str, extra_clean_paths: list[str] | None = None) -> None:
        """Hard-reset tracked files to `commit_sha` and remove untracked files in workspace & unauthorized paths."""
        self._git("reset", "--hard", commit_sha)
        ws_rel = self.workspace_prefix.rstrip("/")
        self._git("clean", "-fd", "--", ws_rel)
        if extra_clean_paths:
            for p in extra_clean_paths:
                if not any(p.startswith(ign) for ign in self.ignored_prefixes):
                    self._git("clean", "-fd", "--", p, check=False)
