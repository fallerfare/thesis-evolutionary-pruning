"""Locked MAC accounting for EvoHybrid-SLM.

This module is the single definition of the counted-MAC convention used by the
database, the search, the evaluation, and the tests.  No other module may
redefine these numbers.

Counted MACs are linear-projection multiply-accumulates per processed token.
Included: q, k, v, o, gate, up, down and lm_head.  Excluded: the embedding
lookup, QK^T, the attention-weighted value product, normalization, activations,
softmax, RoPE, residual adds, masking, biases, and other elementwise work.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelDims:
    """Structural dimensions that determine the counted-MAC arithmetic."""

    hidden: int
    intermediate: int
    vocab: int
    layers: int
    q_heads: int
    kv_heads: int
    head_dim: int

    @property
    def q_macs(self) -> int:
        return self.hidden * self.q_heads * self.head_dim

    @property
    def k_macs(self) -> int:
        return self.hidden * self.kv_heads * self.head_dim

    @property
    def v_macs(self) -> int:
        return self.k_macs

    @property
    def o_macs(self) -> int:
        return self.q_macs

    @property
    def attention_block(self) -> int:
        return self.q_macs + self.k_macs + self.v_macs + self.o_macs

    @property
    def gate_macs(self) -> int:
        return self.hidden * self.intermediate

    @property
    def up_macs(self) -> int:
        return self.gate_macs

    @property
    def down_macs(self) -> int:
        return self.gate_macs

    @property
    def mlp_block(self) -> int:
        return self.gate_macs + self.up_macs + self.down_macs

    @property
    def layer_macs(self) -> int:
        return self.attention_block + self.mlp_block

    @property
    def target_blocks(self) -> int:
        return 2 * self.layers

    @property
    def target_blocks_macs(self) -> int:
        return self.layers * self.layer_macs

    @property
    def lm_head(self) -> int:
        return self.vocab * self.hidden

    @property
    def whole_model(self) -> int:
        return self.layers * self.layer_macs + self.lm_head

    @property
    def target_block_share(self) -> float:
        return self.target_blocks_macs / self.whole_model

    @classmethod
    def from_config(cls, cfg) -> "ModelDims":
        """Build from a Hugging Face config, validating the locked shapes."""
        hidden = int(cfg.hidden_size)
        heads = int(cfg.num_attention_heads)
        head_dim = int(getattr(cfg, "head_dim", None) or hidden // heads)
        return cls(
            hidden=hidden,
            intermediate=int(cfg.intermediate_size),
            vocab=int(cfg.vocab_size),
            layers=int(cfg.num_hidden_layers),
            q_heads=heads,
            kv_heads=int(cfg.num_key_value_heads),
            head_dim=head_dim,
        )

    def validate_locked(self) -> None:
        if self != QWEN25_05B:
            raise ValueError(
                "The countable-MAC convention is locked to Qwen2.5-0.5B "
                f"(896/4864/24/14/2/64/151936); got {self}."
            )


QWEN25_05B = ModelDims(
    hidden=896,
    intermediate=4864,
    vocab=151936,
    layers=24,
    q_heads=14,
    kv_heads=2,
    head_dim=64,
)

# Frequently quoted concrete numbers (per token).
Q = QWEN25_05B.q_macs                      # 802,816
K = QWEN25_05B.k_macs                      # 114,688
V = QWEN25_05B.v_macs                      # 114,688
O = QWEN25_05B.o_macs                      # 802,816
ATTENTION_BLOCK = QWEN25_05B.attention_block     # 1,835,008
GATE = QWEN25_05B.gate_macs                # 4,358,144
UP = QWEN25_05B.up_macs                    # 4,358,144
DOWN = QWEN25_05B.down_macs                # 4,358,144
MLP_BLOCK = QWEN25_05B.mlp_block           # 13,074,432
LAYER = QWEN25_05B.layer_macs              # 14,909,440
TARGET_BLOCKS = QWEN25_05B.target_blocks_macs    # 357,826,560
LM_HEAD = QWEN25_05B.lm_head               # 136,134,656
WHOLE_MODEL = QWEN25_05B.whole_model       # 493,961,216

MAC_UNIT = "whole_model_counted_linear_macs_per_token"


def budget_whole(reduction: float, dims: ModelDims = QWEN25_05B) -> int:
    """Exact upper bound on whole-model counted MACs.  Floor, never round."""
    if not 0.0 <= reduction < 1.0:
        raise ValueError(f"whole-model reduction must be in [0, 1); got {reduction}")
    return math.floor((1.0 - reduction) * dims.whole_model)


def budget_blocks(reduction: float, dims: ModelDims = QWEN25_05B) -> int:
    """MACs available to the searchable blocks (lm_head is fixed)."""
    return budget_whole(reduction, dims) - dims.lm_head


def budget_band(reduction: float, delta: float, dims: ModelDims = QWEN25_05B) -> tuple[int, int]:
    """Two-sided feasible band (B_lo, B_hi) in whole-model counted MACs.

    The upper bound is the contract constraint.  The lower bound implements the
    matched-budget comparison; delta is a fraction of the whole model.
    """
    if not 0.0 < delta < 0.02:
        raise ValueError(f"budget band delta must be in (0, 0.02); got {delta}")
    hi = budget_whole(reduction, dims)
    lo = math.floor(hi - delta * dims.whole_model)
    return lo, hi


def target_block_reduction(reduction: float, dims: ModelDims = QWEN25_05B) -> float:
    """Target-block reduction implied by a whole-model target."""
    return 1.0 - budget_blocks(reduction, dims) / dims.target_blocks_macs


def whole_from_block(block_reduction: float, dims: ModelDims = QWEN25_05B) -> float:
    """Whole-model reduction when every target block has the same reduction."""
    return dims.target_block_share * block_reduction


def block_reduction(block_type: str, actual: int, dims: ModelDims = QWEN25_05B) -> float:
    base = dims.attention_block if block_type == "attention" else dims.mlp_block
    return 1.0 - actual / base


def attention_prune_macs(heads_removed: int, dims: ModelDims = QWEN25_05B) -> int:
    """q/o sliced to the retained query heads; k/v dense."""
    if not 0 <= heads_removed < dims.q_heads:
        raise ValueError(f"heads_removed must be in [0, {dims.q_heads}); got {heads_removed}")
    kept = (dims.q_heads - heads_removed) * dims.head_dim * dims.hidden
    return 2 * kept + dims.k_macs + dims.v_macs


def attention_svd_macs(rank: int, dims: ModelDims = QWEN25_05B) -> int:
    """q and o at `rank`; k/v dense."""
    if not 0 <= rank <= min(dims.hidden, dims.head_dim * dims.q_heads):
        raise ValueError(f"invalid attention rank {rank}")
    return 2 * rank * (dims.hidden + dims.head_dim * dims.q_heads) + dims.k_macs + dims.v_macs


def mlp_prune_macs(channels_removed: int, dims: ModelDims = QWEN25_05B) -> int:
    """gate/up rows and down columns removed together; all three credited."""
    if not 0 <= channels_removed < dims.intermediate:
        raise ValueError(f"channels_removed must be in [0, {dims.intermediate})")
    return 3 * dims.hidden * (dims.intermediate - channels_removed)


def mlp_svd_macs(rank: int, dims: ModelDims = QWEN25_05B) -> int:
    """All three MLP matrices at `rank`."""
    if not 0 <= rank <= min(dims.intermediate, dims.hidden):
        raise ValueError(f"invalid MLP rank {rank}")
    return 3 * rank * (dims.intermediate + dims.hidden)


def block_macs(block_type: str, operator: str, param: int,
               dims: ModelDims = QWEN25_05B) -> int:
    """Actual block MACs from the executable shapes.

    param is operator-specific: heads removed (attention prune), channels
    removed (MLP prune), rank (SVD).
    """
    if operator == "dense":
        return dims.attention_block if block_type == "attention" else dims.mlp_block
    if operator == "prune":
        return (attention_prune_macs(param, dims) if block_type == "attention"
                else mlp_prune_macs(param, dims))
    if operator == "svd":
        return (attention_svd_macs(param, dims) if block_type == "attention"
                else mlp_svd_macs(param, dims))
    raise ValueError(f"unknown operator {operator!r}")


def max_whole_reduction(attention_rung_reduction: float, mlp_rung_reduction: float,
                        dims: ModelDims = QWEN25_05B) -> float:
    """Maximum whole-model reduction for a uniform deepest-rung allocation."""
    saved = (dims.layers * dims.attention_block * attention_rung_reduction
             + dims.layers * dims.mlp_block * mlp_rung_reduction)
    return saved / dims.whole_model


def rank_for_macs(block_type: str, target_macs: int, dims: ModelDims = QWEN25_05B) -> int:
    """Rank whose SVD block cost is nearest to `target_macs`."""
    fixed = dims.k_macs + dims.v_macs
    if block_type == "attention":
        if target_macs < fixed:
            raise ValueError("attention SVD cost cannot be below the dense k/v cost")
        width = dims.hidden + dims.q_heads * dims.head_dim
        # rank at which the two factorized matmuls cost exactly the dense one
        max_rank = (dims.hidden * dims.q_heads * dims.head_dim) // width
        return max(1, min(round((target_macs - fixed) / (2 * width)), max_rank))
    width = dims.intermediate + dims.hidden
    max_rank = (dims.intermediate * dims.hidden) // width
    return max(1, min(round(target_macs / (3 * width)), max_rank))
