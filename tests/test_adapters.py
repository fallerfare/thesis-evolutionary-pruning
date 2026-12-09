import pytest
import torch.nn as nn
from transformers import LlamaConfig

from evohybrid import qwen_model as qm
from evohybrid.adapters import Qwen2Adapter, adapter_for


def test_real_config_sizes(real_config):
    a = adapter_for(real_config)
    assert (a.n_layers, a.hidden, a.intermediate) == (24, 896, 4864)
    assert (a.n_heads, a.n_kv_heads, a.head_dim, a.gqa_group_size) == (14, 2, 64, 7)
    assert a.linear_shapes() == {"q": (896, 896), "k": (128, 896), "v": (128, 896), "o": (896, 896),
                                 "gate": (4864, 896), "up": (4864, 896), "down": (896, 4864)}
    assert a.lm_head_shape() == (151936, 896)


def test_paths_resolve_on_tiny_model(tiny_model):
    a = adapter_for(tiny_model)
    assert a.n_layers == 3 and a.gqa_group_size == 2
    for i in range(a.n_layers):
        for path in list(a.attn_linears(i).values()) + list(a.mlp_linears(i).values()):
            assert isinstance(tiny_model.get_submodule(path), nn.Linear)
        assert a.layer(tiny_model, i) is tiny_model.model.layers[i]
    assert a.attn_linears(1)["o"] == "model.layers.1.self_attn.o_proj"
    assert a.mlp_linears(2)["down"] == "model.layers.2.mlp.down_proj"
    assert a.linear_paths(0)["q_proj"] == "model.layers.0.self_attn.q_proj"
    assert a.body(tiny_model) is tiny_model.model
    with pytest.raises(IndexError):
        a.layer_path(3)


def test_check_rejects_a_model_that_disagrees_with_its_config(tiny_model):
    tiny_model.model.layers[1].mlp.down_proj = nn.Linear(100, 64)
    with pytest.raises(ValueError, match="down_proj"):
        adapter_for(tiny_model)


def test_unsupported_model_type_is_refused():
    with pytest.raises(NotImplementedError):
        adapter_for(LlamaConfig())


def test_head_dim_falls_back_to_hidden_over_heads(real_config):
    real_config.head_dim = None
    assert Qwen2Adapter.from_config(real_config).head_dim == 64


def test_discover_modules_uses_adapter_paths(tiny_model):
    handles = qm.discover_modules(tiny_model)
    assert [h.spec.name for h in handles[:3]] == ["L0.down_proj", "L0.o_proj", "L0.q_proj"]
    assert handles[0].hf_path == "model.layers.0.mlp.down_proj"
    assert handles[0].linear is tiny_model.model.layers[0].mlp.down_proj
    assert len(qm.discover_modules(tiny_model, layers=[1])) == 3
