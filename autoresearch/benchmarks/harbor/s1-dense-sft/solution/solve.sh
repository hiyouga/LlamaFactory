#!/usr/bin/env bash
# Harbor Oracle Reference Solution (`solution/solve.sh`)
# Applies a clean, mathematically equivalent baseline optimization (TF32 + Fused AdamW)
# to verify the Harbor sandbox and hidden verifier end-to-end with `harbor run -a oracle`.

set -euo pipefail

python3 - <<'PY'
from pathlib import Path

train_py = Path("/app/workspace/train.py")
src = train_py.read_text(encoding="utf-8")

# Enable TF32 matmul precision & fused AdamW on CUDA
old_opt = """    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
    )"""

new_opt = """    if dist_ctx.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        fused=(dist_ctx.device.type == "cuda"),
    )"""

if old_opt in src:
    train_py.write_text(src.replace(old_opt, new_opt, 1), encoding="utf-8")
PY

python3 -m py_compile /app/workspace/*.py
