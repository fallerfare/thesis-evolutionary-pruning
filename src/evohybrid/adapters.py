"""
Model adapters: where a decoder model keeps its layers and linears, and how big they are
=======================================================================================

Everything that depends on the model family's module layout or config field names goes here,
so the database, MAC accounting and runtime code never hard-code paths such as
``model.layers.3.mlp.down_proj`` or sizes such as 896 / 4864.

Only ``Qwen2Adapter`` exists for now (Qwen2 / Qwen2.5). A Llama adapter (SmolLM) has the same
module names and is added only if the second-model study is approved.

Paths are dotted strings relative to the ``*ForCausalLM`` model, usable with
``model.get_submodule(path)``. The adapter is built from the HF config alone, so it also works
without loading weights (for MAC tables and tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Dict, Protocol

import torch.nn as nn

ATTN_ROLES = ("q", "k", "v", "o")
MLP_ROLES = ("gate", "up", "down")


class ModelAdapter(Protocol):
    n_layers: int
    hidden: int
    intermediate: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int

    def layer_path(self, i: int) -> str: ...
    def attn_linears(self, i: int) -> Dict[str, str]: ...
    def mlp_linears(self, i: int) -> Dict[str, str]: ...
    def linear_paths(self, i: int) -> Dict[str, str]: ...
    def lm_head_path(self) -> str: ...
    def body(self, model: nn.Module) -> nn.Module: ...
    def layer(self, model: nn.Module, i: int) -> nn.Module: ...
    def check(self, model: nn.Module) -> None: ...


@dataclass(frozen=True)
class Qwen2Adapter:
    """Qwen2 / Qwen2.5 decoder (GQA, biased q/k/v, SwiGLU MLP)."""

    n_layers: int
    hidden: int
    intermediate: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    tie_word_embeddings: bool

    _ATTN: ClassVar[Dict[str, str]] = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}
    _MLP: ClassVar[Dict[str, str]] = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}

    # -- construction --------------------------------------------------------
    @classmethod
    def from_config(cls, cfg) -> "Qwen2Adapter":
        n_heads = int(cfg.num_attention_heads)
        n_kv = int(getattr(cfg, "num_key_value_heads", None) or n_heads)
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
        if n_heads % n_kv:
            raise ValueError(f"{n_heads} query heads are not divisible into {n_kv} KV groups")
        return cls(n_layers=int(cfg.num_hidden_layers), hidden=int(cfg.hidden_size),
                   intermediate=int(cfg.intermediate_size), n_heads=n_heads, n_kv_heads=n_kv,
                   head_dim=int(head_dim), vocab=int(cfg.vocab_size),
                   tie_word_embeddings=bool(getattr(cfg, "tie_word_embeddings", False)))

    @classmethod
    def from_model(cls, model: nn.Module) -> "Qwen2Adapter":
        adapter = cls.from_config(model.config)
        adapter.check(model)
        return adapter

    # -- derived sizes -------------------------------------------------------
    @property
    def gqa_group_size(self) -> int:
        """Query heads that share one KV head."""
        return self.n_heads // self.n_kv_heads

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def linear_shapes(self) -> Dict[str, tuple]:
        """(d_out, d_in) of every linear in one decoder layer, keyed by role."""
        h, m = self.hidden, self.intermediate
        return {"q": (self.q_dim, h), "k": (self.kv_dim, h), "v": (self.kv_dim, h),
                "o": (h, self.q_dim), "gate": (m, h), "up": (m, h), "down": (h, m)}

    def lm_head_shape(self) -> tuple:
        return (self.vocab, self.hidden)

    # -- paths ---------------------------------------------------------------
    def layer_path(self, i: int) -> str:
        if not 0 <= i < self.n_layers:
            raise IndexError(f"layer {i} out of range (model has {self.n_layers})")
        return f"model.layers.{i}"

    def attn_linears(self, i: int) -> Dict[str, str]:
        base = self.layer_path(i)
        return {role: f"{base}.self_attn.{name}" for role, name in self._ATTN.items()}

    def mlp_linears(self, i: int) -> Dict[str, str]:
        base = self.layer_path(i)
        return {role: f"{base}.mlp.{name}" for role, name in self._MLP.items()}

    def linear_paths(self, i: int) -> Dict[str, str]:
        """All linears of layer i keyed by their HF attribute name (q_proj, ..., down_proj)."""
        roles = {**self._ATTN, **self._MLP}
        paths = {**self.attn_linears(i), **self.mlp_linears(i)}
        return {roles[r]: p for r, p in paths.items()}

    def lm_head_path(self) -> str:
        return "lm_head"

    # -- module access -------------------------------------------------------
    def body(self, model: nn.Module) -> nn.Module:
        """Decoder stack without lm_head (embeddings, layers, final norm)."""
        return model.model

    def layer(self, model: nn.Module, i: int) -> nn.Module:
        return model.get_submodule(self.layer_path(i))

    def check(self, model: nn.Module) -> None:
        """Raise if the model's linears do not have the shapes the config implies.

        Wrapped layers (anything exposing in_features / out_features) are accepted."""
        layers = self.body(model).layers
        if len(layers) != self.n_layers:
            raise ValueError(f"config says {self.n_layers} layers, model has {len(layers)}")
        shapes = self.linear_shapes()
        for i in range(self.n_layers):
            paths = {**self.attn_linears(i), **self.mlp_linears(i)}
            for role, path in paths.items():
                lin = model.get_submodule(path)
                got = (lin.out_features, lin.in_features)
                if got != shapes[role]:
                    raise ValueError(f"{path}: shape {got}, config implies {shapes[role]}")
        head = model.get_submodule(self.lm_head_path())
        if (head.out_features, head.in_features) != self.lm_head_shape():
            raise ValueError(f"lm_head: shape {(head.out_features, head.in_features)}, "
                             f"config implies {self.lm_head_shape()}")


_ADAPTERS = {"qwen2": Qwen2Adapter}


def adapter_for(model_or_config) -> Qwen2Adapter:
    """Pick the adapter from ``config.model_type``. Accepts a model or a config."""
    cfg = getattr(model_or_config, "config", model_or_config)
    kind = getattr(cfg, "model_type", None)
    if kind not in _ADAPTERS:
        raise NotImplementedError(f"no adapter for model_type={kind!r} (have: {sorted(_ADAPTERS)})")
    cls = _ADAPTERS[kind]
    return cls.from_model(model_or_config) if cfg is not model_or_config else cls.from_config(cfg)
