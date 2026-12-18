"""Harbor Custom Agent wrapping our AutoResearch Codex iterative pipeline.

Usage with Harbor CLI:
  harbor run -p autoresearch/benchmarks/harbor/s1-dense-sft \
    --agent autoresearch.pipeline.harbor_agent:AutoResearchCodexAgent \
    -m openai/gpt-5.2

Runs our exact AutoResearch loop (`pipeline/runner.py --local-self-ref`) inside the
Harbor task sandbox against the initial v0 workspace without seeing hidden `tests/`.
When the loop finishes, Harbor mounts hidden `tests/test.sh` for final blind grading.
"""

from __future__ import annotations

import os
import shlex
from typing import Any

try:
    from harbor.agents.installed.base import BaseInstalledAgent  # type: ignore
except ImportError:
    class BaseInstalledAgent:  # type: ignore
        """Minimal fallback base class so module imports and unit-tests cleanly without harbor installed."""

        def __init__(self, logs_dir: Any = None, model_name: str | None = None, **kwargs: Any):
            self.logs_dir = logs_dir
            self.model_name = model_name
            self.kwargs = kwargs

        async def exec_as_agent(self, environment: Any, command: str, env: dict[str, str] | None = None) -> Any:
            return await environment.exec(command=command, env=env)


class AutoResearchCodexAgent(BaseInstalledAgent):
    """Harbor Custom Agent executing the unmodified AutoResearch iterative optimization loop."""

    def __init__(
        self,
        logs_dir: Any = None,
        model_name: str | None = None,
        max_iters: int = 0,
        time_budget_min: float = 50.0,
        tier: str = "dev_5090_1gpu",
        **kwargs: Any,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.max_iters = int(max_iters)
        self.time_budget_min = float(time_budget_min)
        self.tier = str(tier)

    @staticmethod
    def name() -> str:
        return "autoresearch-codex"

    def version(self) -> str | None:
        return "0.1.0"

    async def install(self, environment: Any) -> None:
        """Install OpenAI Codex CLI inside the Harbor sandbox if not already pre-installed."""
        await self.exec_as_agent(
            environment,
            command=(
                "command -v codex >/dev/null 2>&1 || "
                "(command -v npm >/dev/null 2>&1 && npm install -g @openai/codex)"
            ),
        )

    def build_runner_command(self) -> str:
        codex_parts = ["codex", "exec", "--sandbox", "workspace-write"]
        if self.model_name:
            # Strip provider prefix if passed in `openai/<model>` Harbor convention
            model_arg = self.model_name.split("/", 1)[-1]
            codex_parts.extend(["--model", model_arg])
        codex_parts.append("-")
        codex_cmd = " ".join(shlex.quote(p) for p in codex_parts)

        args = [
            "python3",
            "-m",
            "autoresearch.pipeline.runner",
            "--repo-root",
            "/app",
            "--task",
            "/app/task.yaml",
            "--tier",
            self.tier,
            "--workspace",
            "/app/workspace",
            "--runs-dir",
            "/app/runs/harbor_trial",
            "--max-iters",
            str(self.max_iters),
            "--time-budget-min",
            str(self.time_budget_min),
            "--local-self-ref",
            "--init-model-dir",
            "/mnt/models",
            "--train-data-jsonl",
            "/mnt/frozen_train/train_slice.jsonl",
            "--codex-cmd",
            codex_cmd,
        ]
        return " ".join(shlex.quote(a) for a in args)

    async def run(
        self,
        instruction: str,
        environment: Any,
        context: Any = None,
    ) -> None:
        """Persist Harbor instruction into /app/PROBLEM.md and launch the AutoResearch loop."""
        # Pass API key cleanly into the sandbox environment if available on host
        env_vars: dict[str, str] = {"PYTHONPATH": "/opt/autoresearch:/app"}
        for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_API_KEY"):
            val = os.environ.get(key)
            if val:
                env_vars[key] = val

        # Sync instruction.md into /app/PROBLEM.md so prompt_builder reads exact Harbor prompt
        escaped_instr = shlex.quote(instruction)
        await self.exec_as_agent(
            environment,
            command=f"printf '%s' {escaped_instr} > /app/PROBLEM.md",
            env=env_vars,
        )

        runner_cmd = self.build_runner_command()
        await self.exec_as_agent(
            environment,
            command=runner_cmd,
            env=env_vars,
        )
