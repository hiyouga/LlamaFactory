#!/usr/bin/env bash
# Harbor Hidden Verifier for S1 Dense Full SFT (`tests/test.sh`)
# Mounted ONLY after the agent finishes. Runs full Frozen Judge (Stage A ΔW + Stage B + Blind Eval Probe)
# and writes `/logs/verifier/reward.json`.

set -u

REWARD_PATH="/logs/verifier/reward.json"
OUT_DIR="/logs/verifier/judge_run"
mkdir -p "$(dirname "${REWARD_PATH}")" "${OUT_DIR}"

# Fallback zero reward if anything crashes unexpectedly
write_zero_reward() {
  if [ ! -f "${REWARD_PATH}" ]; then
    cat > "${REWARD_PATH}" <<'EOF'
{
  "reward": 0.0,
  "passed_gates": 0.0,
  "speedup": 0.0
}
EOF
  fi
}
trap write_zero_reward EXIT

TASK_YAML="${VERIFIER_TASK_YAML:-/opt/autoresearch/autoresearch/benchmarks/training/s1_dense_sft/task.yaml}"
TIER="${VERIFIER_TIER:-dev_5090_1gpu}"
FROZEN_DATA_DIR="${VERIFIER_FROZEN_DATA_DIR:-/tests/frozen_data/${TIER}}"
GOLDEN_DIR="${VERIFIER_GOLDEN_DIR:-/tests/golden/${TIER}}"
WORKSPACE_DIR="${VERIFIER_WORKSPACE_DIR:-/app/workspace}"

export PYTHONPATH="/opt/autoresearch:/app:${PYTHONPATH:-}"

python3 -m autoresearch.harness.evaluate \
  --task "${TASK_YAML}" \
  --tier "${TIER}" \
  --workspace "${WORKSPACE_DIR}" \
  --output-dir "${OUT_DIR}" \
  --frozen-data-dir "${FROZEN_DATA_DIR}" \
  --golden-dir "${GOLDEN_DIR}" \
  --reward-json "${REWARD_PATH}"

# Always exit 0 after reward.json is written so Harbor reads structured reward cleanly
exit 0
