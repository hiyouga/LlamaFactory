"""Development starter with CPU dispatch."""

import torch
from transformers import AutoModelForMultimodalLM


class Engine:
    def __init__(self, path):
        self.model = AutoModelForMultimodalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
            max_memory={0: "25GiB", "cpu": "148GiB"},
            attn_implementation="eager",
            use_safetensors=True,
        ).eval()

    def reset(self):
        self.cache = None

    def step(self, ids, new_request):
        if new_request:
            self.cache = None
        out = self.model(
            input_ids=ids, past_key_values=self.cache, use_cache=True, logits_to_keep=1
        )
        self.cache = out.past_key_values
        return out.logits[0, -1].float()
