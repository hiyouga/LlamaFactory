# Copyright 2026 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, PreTrainedModel
from transformers.modeling_utils import SAFE_WEIGHTS_NAME


def _load_llama_pro_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "llama_pro.py"
    spec = importlib.util.spec_from_file_location("llama_pro_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


llama_pro = _load_llama_pro_module()


def test_resolve_text_config():
    plain_cfg = SimpleNamespace(num_hidden_layers=8)
    assert llama_pro._resolve_text_config(plain_cfg) is plain_cfg

    none_text_cfg = SimpleNamespace(num_hidden_layers=8, text_config=None)
    assert llama_pro._resolve_text_config(none_text_cfg) is none_text_cfg

    inner_cfg = SimpleNamespace(num_hidden_layers=4)
    vlm_cfg = SimpleNamespace(text_config=inner_cfg)
    assert llama_pro._resolve_text_config(vlm_cfg) is inner_cfg


def test_resolve_model_class():
    vlm_config_cls = next(iter(AutoModelForImageTextToText._model_mapping.keys()))
    vlm_config = vlm_config_cls.__new__(vlm_config_cls)
    assert llama_pro._resolve_model_class(vlm_config) is AutoModelForImageTextToText

    class DummyCausalConfig:
        pass

    assert llama_pro._resolve_model_class(DummyCausalConfig()) is AutoModelForCausalLM


def test_build_layer_mapping_dense_and_hybrid():
    mapping, layer_types, new_num_layers = llama_pro._build_layer_mapping(4, 2, None)
    assert mapping == {0: [0], 1: [1, 2], 2: [3], 3: [4, 5]}
    assert layer_types is None
    assert new_num_layers == 6

    old_types = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
    mapping, layer_types, new_num_layers = llama_pro._build_layer_mapping(4, 2, old_types)
    assert layer_types == [
        "linear_attention",
        "full_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
        "full_attention",
    ]
    assert new_num_layers == 6


@pytest.mark.parametrize(
    ("num_layers", "num_expand", "layer_types"),
    [
        (0, 2, None),
        (4, 0, None),
        (4, 3, None),
        (4, 2, ["full_attention", "full_attention"]),
    ],
)
def test_build_layer_mapping_invalid_inputs(num_layers: int, num_expand: int, layer_types: list[str] | None):
    with pytest.raises(ValueError):
        llama_pro._build_layer_mapping(num_layers, num_expand, layer_types)


def test_expand_state_dict_dense_and_moe():
    state_dict = OrderedDict(
        [
            ("model.embed_tokens.weight", torch.ones(4, 2)),
            ("model.layers.0.self_attn.q_proj.weight", torch.full((2, 2), 1.0)),
            ("model.layers.0.self_attn.o_proj.weight", torch.full((2, 2), 2.0)),
            ("model.layers.0.linear_attn.out_proj.weight", torch.full((2, 2), 3.0)),
            ("model.layers.0.mlp.experts.0.down_proj.weight", torch.full((2, 2), 4.0)),
            ("model.layers.1.self_attn.q_proj.weight", torch.full((2, 2), 5.0)),
            ("model.layers.1.self_attn.o_proj.weight", torch.full((2, 2), 6.0)),
            ("model.norm.weight", torch.ones(2)),
        ]
    )
    mapping, _, _ = llama_pro._build_layer_mapping(2, 1, None)
    assert mapping == {0: [0], 1: [1, 2]}

    expanded = llama_pro._expand_state_dict(state_dict, mapping)
    assert torch.equal(expanded["model.layers.0.self_attn.o_proj.weight"], torch.full((2, 2), 2.0))
    assert torch.equal(expanded["model.layers.1.self_attn.q_proj.weight"], torch.full((2, 2), 5.0))
    assert torch.equal(expanded["model.layers.1.self_attn.o_proj.weight"], torch.full((2, 2), 6.0))
    assert torch.equal(expanded["model.layers.2.self_attn.q_proj.weight"], torch.full((2, 2), 5.0))
    assert torch.equal(expanded["model.layers.2.self_attn.o_proj.weight"], torch.zeros((2, 2)))
    assert torch.equal(expanded["model.layers.0.linear_attn.out_proj.weight"], torch.full((2, 2), 3.0))
    assert torch.equal(expanded["model.layers.0.mlp.experts.0.down_proj.weight"], torch.full((2, 2), 4.0))
    assert torch.equal(expanded["model.embed_tokens.weight"], torch.ones(4, 2))
    assert torch.equal(expanded["model.norm.weight"], torch.ones(2))


def test_expand_state_dict_preserves_vision_layers():
    state_dict = OrderedDict(
        [
            ("model.visual.blocks.0.attn.qkv.weight", torch.full((2, 2), 9.0)),
            ("model.vision_tower.vision_model.encoder.layers.0.self_attn.o_proj.weight", torch.full((2, 2), 8.0)),
            ("model.vision_tower.vision_model.encoder.layers.1.self_attn.o_proj.weight", torch.full((2, 2), 7.0)),
            ("model.language_model.layers.0.self_attn.q_proj.weight", torch.full((2, 2), 1.0)),
            ("model.language_model.layers.0.linear_attn.out_proj.weight", torch.full((2, 2), 2.0)),
            ("model.language_model.layers.1.self_attn.q_proj.weight", torch.full((2, 2), 3.0)),
            ("model.language_model.layers.1.mlp.down_proj.weight", torch.full((2, 2), 4.0)),
        ]
    )
    mapping, _, _ = llama_pro._build_layer_mapping(2, 2, None)
    assert mapping == {0: [0, 1], 1: [2, 3]}

    expanded = llama_pro._expand_state_dict(state_dict, mapping)
    assert "model.visual.blocks.0.attn.qkv.weight" in expanded
    assert "model.vision_tower.vision_model.encoder.layers.0.self_attn.o_proj.weight" in expanded
    assert "model.vision_tower.vision_model.encoder.layers.1.self_attn.o_proj.weight" in expanded
    assert "model.vision_tower.vision_model.encoder.layers.2.self_attn.o_proj.weight" not in expanded
    assert torch.equal(expanded["model.language_model.layers.0.linear_attn.out_proj.weight"], torch.full((2, 2), 2.0))
    assert torch.equal(expanded["model.language_model.layers.1.linear_attn.out_proj.weight"], torch.zeros((2, 2)))
    assert torch.equal(expanded["model.language_model.layers.1.self_attn.q_proj.weight"], torch.full((2, 2), 1.0))
    assert torch.equal(expanded["model.language_model.layers.2.mlp.down_proj.weight"], torch.full((2, 2), 4.0))
    assert torch.equal(expanded["model.language_model.layers.3.mlp.down_proj.weight"], torch.zeros((2, 2)))


def test_block_expansion_end_to_end_vlm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class DummyTextConfig:
        def __init__(self):
            self.num_hidden_layers = 2
            self.layer_types = ["linear_attention", "full_attention"]
            self.tie_word_embeddings = True

    class DummyVLMConfig:
        def __init__(self):
            self.text_config = DummyTextConfig()
            self.tie_word_embeddings = True

        def save_pretrained(self, save_dir: str):
            payload = {
                "tie_word_embeddings": self.tie_word_embeddings,
                "text_config": {
                    "num_hidden_layers": self.text_config.num_hidden_layers,
                    "layer_types": self.text_config.layer_types,
                },
            }
            Path(save_dir, "config.json").write_text(json.dumps(payload), encoding="utf-8")

    class DummyVLMModel(PreTrainedModel):
        def __init__(self, cfg: DummyVLMConfig):
            torch.nn.Module.__init__(self)
            self.config = cfg
            self.embed_weight = torch.nn.Parameter(torch.ones(4, 2))
            self.lm_head = torch.nn.Linear(2, 4, bias=False)
            self.lm_head.weight = self.embed_weight
            self.model = torch.nn.Module()
            self.model.vision_tower = torch.nn.Module()
            self.model.vision_tower.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)])
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict({"out_proj": torch.nn.Linear(2, 2, bias=False)}),
                    torch.nn.ModuleDict({"o_proj": torch.nn.Linear(2, 2, bias=False)}),
                ]
            )
            torch.nn.init.constant_(self.model.language_model.layers[0]["out_proj"].weight, 2.0)
            torch.nn.init.constant_(self.model.language_model.layers[1]["o_proj"].weight, 5.0)

    class DummySaver:
        def __init__(self, filename: str):
            self.filename = filename

        def save_pretrained(self, save_dir: str):
            Path(save_dir, self.filename).write_text("{}", encoding="utf-8")

    class DummyAutoVLM:
        _model_mapping = {DummyVLMConfig: DummyVLMModel}

        @staticmethod
        def from_pretrained(*args, **kwargs):
            return DummyVLMModel(DummyVLMConfig())

    monkeypatch.setattr(llama_pro, "MODEL_CLASS_CANDIDATES", (DummyAutoVLM,))
    monkeypatch.setattr(llama_pro.AutoConfig, "from_pretrained", lambda *args, **kwargs: DummyVLMConfig())
    monkeypatch.setattr(
        llama_pro.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: DummySaver("tokenizer.json")
    )
    monkeypatch.setattr(
        llama_pro.AutoProcessor, "from_pretrained", lambda *args, **kwargs: DummySaver("preprocessor_config.json")
    )

    out_dir = tmp_path / "expanded_vlm"
    llama_pro.block_expansion("dummy/vlm-model", str(out_dir), num_expand=1)

    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["text_config"]["num_hidden_layers"] == 3
    assert saved_cfg["text_config"]["layer_types"] == ["linear_attention", "full_attention", "full_attention"]
    assert (out_dir / "tokenizer.json").exists()
    assert (out_dir / "preprocessor_config.json").exists()

    saved_tensors = load_file(str(out_dir / SAFE_WEIGHTS_NAME))
    assert "lm_head.weight" not in saved_tensors
    assert "model.vision_tower.layers.0.weight" in saved_tensors
    assert "model.vision_tower.layers.1.weight" not in saved_tensors
    assert torch.equal(saved_tensors["model.language_model.layers.1.o_proj.weight"], torch.full((2, 2), 5.0))
    assert torch.equal(saved_tensors["model.language_model.layers.2.o_proj.weight"], torch.zeros((2, 2)))
