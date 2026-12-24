"""Create the deterministic untrained LoRA adapter for T02 (112 tensors, 2,809,856 params)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from prepare import checked_files


def main() -> None:
    import numpy as np
    from safetensors.numpy import load_file, save_file

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    checked_files(args.files)
    c = json.loads((args.files / "config.json").read_text(encoding="utf-8"))
    index = json.loads((args.files / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weights = index["weight_map"]
    d = c["hidden_size"]
    dims = {
        "q_proj": c["num_attention_heads"] * c["head_dim"] * (2 if c["use_gated_attention"] else 1),
        "v_proj": c["num_key_value_heads"] * c["head_dim"],
    }
    rng = np.random.Generator(np.random.PCG64(42))
    tensors = {}
    for layer in range(c["num_hidden_layers"]):
        for proj, out in dims.items():
            prefix = f"model.layers.{layer}.self_attn.{proj}"
            if prefix + ".weight" not in weights:
                raise ValueError(prefix)
            tensors[prefix + ".lora_A.weight"] = rng.uniform(-(d**-0.5), d**-0.5, (8, d)).astype("<f4")
            tensors[prefix + ".lora_B.weight"] = np.zeros((out, 8), dtype="<f4")
    n = sum(a.size for a in tensors.values())
    if (len(tensors), n) != (112, 2809856):
        raise ValueError("unexpected adapter layout")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output))
    saved = load_file(str(args.output))
    if saved.keys() != tensors.keys() or any(not np.array_equal(saved[k], a) for k, a in tensors.items()):
        raise ValueError("adapter serialization failed")
    print(n, "parameters;", len(saved), "tensors;", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
