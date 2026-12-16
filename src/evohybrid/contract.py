"""MAC accounting for EvoHybrid-SLM.

This module is the single definition of the counted-MAC convention used by the
database, the search, the evaluation, and the tests.  No other module may
redefine these numbers.

Counted MACs are linear-projection multiply-accumulates per processed token.
Included: q, k, v, o, gate, up, down and lm_head.  Excluded: the embedding
lookup, QK^T, the attention-weighted value product, normalization, activations,
softmax, RoPE, residual adds, masking, biases, and other elementwise work.

The convention is model-independent: every function takes a :class:`ModelDims`
describing the geometry of the model being compressed, and nothing here
defaults to one model.  ``QWEN25_05B`` and ``QWEN25_15B`` are the geometries the
pipeline has been certified against; the module-level constants near the bottom
are Qwen2.5-0.5B reference values for the tests and the documentation only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping

#: MLP pruning granularity: intermediate channels are removed in multiples of
#: this, and a group-OBS group is this many columns of ``down_proj``.
MLP_GROUP = 32

#: Local reconstruction diagnostics are measured on this many leading windows of
#: the covariance split (16 x 512 = 8,192 tokens).  There is no separate
#: diagnostic split: the measurement is in-sample with respect to the covariance
#: that built the candidate, and it is a diagnostic only -- no rule, objective or
#: ranking may read it.
BLOCK_ERROR_WINDOWS = 16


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

    @property
    def lm_head_share(self) -> float:
        return self.lm_head / self.whole_model

    # -- construction ------------------------------------------------------
    @classmethod
    def from_config(cls, cfg) -> "ModelDims":
        """Build from a Hugging Face config."""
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

    @classmethod
    def from_dict(cls, d: Mapping) -> "ModelDims":
        return cls(hidden=int(d["hidden"]), intermediate=int(d["intermediate"]),
                   vocab=int(d["vocab"]), layers=int(d["layers"]),
                   q_heads=int(d["q_heads"]), kv_heads=int(d["kv_heads"]),
                   head_dim=int(d["head_dim"]))

    def as_dict(self) -> Dict[str, int]:
        return {"hidden": self.hidden, "intermediate": self.intermediate,
                "vocab": self.vocab, "layers": self.layers,
                "q_heads": self.q_heads, "kv_heads": self.kv_heads,
                "head_dim": self.head_dim}

    def with_layers(self, layers: int) -> "ModelDims":
        return ModelDims(**{**self.as_dict(), "layers": int(layers)})

    # -- validation --------------------------------------------------------
    def validate_structural(self) -> None:
        """Check the invariants the counted-MAC convention relies on.

        These are geometry requirements, not a model allowlist: any decoder with
        grouped-query attention and a 32-divisible MLP width satisfies them.
        They exist so an unsupported checkpoint fails here instead of producing
        a plausible but wrong database.
        """
        problems = []
        fields = self.as_dict()
        if any(v <= 0 for v in fields.values()):
            problems.append(f"every dimension must be positive; got {fields}")
        if self.kv_heads <= 0 or self.q_heads % self.kv_heads:
            problems.append("num_attention_heads must be a positive multiple of "
                            "num_key_value_heads (grouped-query attention)")
        if self.q_heads <= self.kv_heads:
            problems.append("head pruning needs more query heads than KV heads so "
                            "that at least one query head per KV group survives")
        if self.intermediate % MLP_GROUP:
            problems.append(f"intermediate_size must be a multiple of the MLP group "
                            f"({MLP_GROUP}); got {self.intermediate}")
        if self.layers < 2:
            problems.append("at least two layers are needed for level-swap mutations")
        if min(self.hidden, self.q_heads * self.head_dim) < 2:
            problems.append("attention width too small to factorize")
        if min(self.intermediate, self.hidden) < 2:
            problems.append("MLP width too small to factorize")
        if problems:
            raise ValueError("invalid model geometry: " + "; ".join(problems))

    def validate_for_model(self, model_id: str, allow_unknown: bool = False) -> None:
        """Validate the geometry of ``model_id`` against the registered set.

        A geometry is accepted when (a) ``model_id`` is registered and the
        dimensions match exactly, or (b) it is identical to a registered
        geometry under another name (a fine-tune or a local path).  Anything
        else needs an explicit opt-in: a new geometry changes every budget
        conversion in the thesis and must not happen by accident.
        """
        self.validate_structural()
        known = KNOWN_DIMS.get(model_id)
        if known is not None:
            if self != known:
                raise ValueError(
                    f"{model_id} is registered as {known.as_dict()} but the checkpoint "
                    f"reports {self.as_dict()}; fix model.id or model.dims.")
            return
        if any(self == d for d in KNOWN_DIMS.values()):
            return
        if allow_unknown:
            return
        registered = ", ".join(sorted(KNOWN_DIMS))
        raise ValueError(
            f"the geometry {self.as_dict()} of {model_id!r} is not registered "
            f"(known: {registered}). The counted-MAC convention and every budget "
            f"conversion depend on it, so a new geometry must be reviewed first; "
            f"set model.allow_unknown_dims=true in the config to proceed anyway.")


QWEN25_05B = ModelDims(
    hidden=896,
    intermediate=4864,
    vocab=151936,
    layers=24,
    q_heads=14,
    kv_heads=2,
    head_dim=64,
)

QWEN25_15B = ModelDims(
    hidden=1536,
    intermediate=8960,
    vocab=151936,
    layers=28,
    q_heads=12,
    kv_heads=2,
    head_dim=128,
)

#: Geometries whose counted MACs the pipeline has been verified against.
KNOWN_DIMS: Dict[str, ModelDims] = {
    "Qwen/Qwen2.5-0.5B": QWEN25_05B,
    "Qwen/Qwen2.5-1.5B": QWEN25_15B,
}

# Qwen2.5-0.5B reference values (per token).  Convenience constants for tests,
# documentation and the study guide; no pipeline code may read them, because a
# single model's numbers must not leak into a model-independent path.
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


# =============================================================================
# Budget conversions
# =============================================================================

def budget_whole(reduction: float, dims: ModelDims) -> int:
    """Exact upper bound on whole-model counted MACs.  Floor, never round."""
    if not 0.0 <= reduction < 1.0:
        raise ValueError(f"whole-model reduction must be in [0, 1); got {reduction}")
    return math.floor((1.0 - reduction) * dims.whole_model)


def budget_blocks(reduction: float, dims: ModelDims) -> int:
    """MACs available to the searchable blocks (lm_head is fixed)."""
    return budget_whole(reduction, dims) - dims.lm_head


def budget_band(reduction: float, delta: float, dims: ModelDims) -> tuple[int, int]:
    """Two-sided feasible band (B_lo, B_hi) in whole-model counted MACs.

    The upper bound is the contract constraint.  The lower bound is the
    anti-undershoot rule: it stops an arm from claiming a target while being
    materially more compressed than that target.  It does *not* implement the
    matched-budget comparison; matching is a separate, tighter requirement with
    its own margin (``matching.MARGIN_FRACTION`` = 0.05 pp, Ch. 3 §3.6.3).
    delta is a feasibility width, a fraction of the dense whole model.
    """
    if not 0.0 < delta < 0.02:
        raise ValueError(f"budget band delta must be in (0, 0.02); got {delta}")
    hi = budget_whole(reduction, dims)
    lo = math.floor(hi - delta * dims.whole_model)
    return lo, hi


def target_block_reduction(reduction: float, dims: ModelDims) -> float:
    """Target-block reduction implied by a whole-model target."""
    return 1.0 - budget_blocks(reduction, dims) / dims.target_blocks_macs


def whole_from_block(block_reduction: float, dims: ModelDims) -> float:
    """Whole-model reduction when every target block has the same reduction."""
    return dims.target_block_share * block_reduction


def block_reduction(block_type: str, actual: int, dims: ModelDims) -> float:
    base = dims.attention_block if block_type == "attention" else dims.mlp_block
    return 1.0 - actual / base


# =============================================================================
# Executable block shapes
# =============================================================================

def attention_prune_macs(heads_removed: int, dims: ModelDims) -> int:
    """q/o sliced to the retained query heads; k/v dense."""
    if not 0 <= heads_removed < dims.q_heads:
        raise ValueError(f"heads_removed must be in [0, {dims.q_heads}); got {heads_removed}")
    kept = (dims.q_heads - heads_removed) * dims.head_dim * dims.hidden
    return 2 * kept + dims.k_macs + dims.v_macs


def attention_svd_macs(rank: int, dims: ModelDims) -> int:
    """q and o at `rank`; k/v dense."""
    if not 0 <= rank <= min(dims.hidden, dims.head_dim * dims.q_heads):
        raise ValueError(f"invalid attention rank {rank}")
    return 2 * rank * (dims.hidden + dims.head_dim * dims.q_heads) + dims.k_macs + dims.v_macs


def mlp_prune_macs(channels_removed: int, dims: ModelDims) -> int:
    """gate/up rows and down columns removed together; all three credited."""
    if not 0 <= channels_removed < dims.intermediate:
        raise ValueError(f"channels_removed must be in [0, {dims.intermediate})")
    return 3 * dims.hidden * (dims.intermediate - channels_removed)


def mlp_svd_macs(rank: int, dims: ModelDims) -> int:
    """All three MLP matrices at `rank`."""
    if not 0 <= rank <= min(dims.intermediate, dims.hidden):
        raise ValueError(f"invalid MLP rank {rank}")
    return 3 * rank * (dims.intermediate + dims.hidden)


def block_macs(block_type: str, operator: str, param: int, dims: ModelDims) -> int:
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
                        dims: ModelDims) -> float:
    """Whole-model reduction of the deepest-rung allocation (a fraction of `whole_model`).

    This is an accounting ceiling — every target block at its deepest rung — not a
    quality claim.  It is *whole-model*, so it is directly comparable to a budget
    target (0.10/0.20/0.30) and **not** comparable to `target_block_reduction`,
    which is the smaller block-level requirement implied by such a target.
    """
    saved = (dims.layers * dims.attention_block * attention_rung_reduction
             + dims.layers * dims.mlp_block * mlp_rung_reduction)
    return saved / dims.whole_model


def svd_max_rank(block_type: str, dims: ModelDims) -> int:
    """Largest rank whose factorized block is no more expensive than the dense one."""
    if block_type == "attention":
        width = dims.hidden + dims.q_heads * dims.head_dim
        return (dims.hidden * dims.q_heads * dims.head_dim) // width
    width = dims.intermediate + dims.hidden
    return (dims.intermediate * dims.hidden) // width


def rank_for_macs(block_type: str, target_macs: int, dims: ModelDims) -> int:
    """Rank whose SVD block cost is nearest to `target_macs`."""
    fixed = dims.k_macs + dims.v_macs
    max_rank = svd_max_rank(block_type, dims)
    if block_type == "attention":
        if target_macs < fixed:
            raise ValueError("attention SVD cost cannot be below the dense k/v cost")
        width = dims.hidden + dims.q_heads * dims.head_dim
        return max(1, min(round((target_macs - fixed) / (2 * width)), max_rank))
    width = dims.intermediate + dims.hidden
    return max(1, min(round(target_macs / (3 * width)), max_rank))


def require_exact_attention_pairing(dims: ModelDims) -> None:
    """Refuse a geometry whose attention operator switch would not be free (C68).

    ``rank_for_macs`` solves the attention SVD rank from the prune rung's block
    MACs.  With ``q_heads * head_dim == hidden`` that solution is exactly
    ``r_k = (q_heads - k) * head_dim / 2`` — 448 - 32k at 0.5B, 768 - 64k at
    1.5B — so the SVD entry at rung k costs exactly the prune entry and the
    operator switch spends no budget.  A non-square q/o projection leaves a
    rounding residual that can exceed the 0.1 % pairing gate and would silently
    suppress operator switches at those rungs, so the build refuses instead.

    Checked at build start (Chapter 3, Algorithm 3.3 step 2), not in
    ``validate_structural``: a non-square geometry is a legal decoder and the
    constraint belongs to this study's paired ladder, not to the architecture.
    """
    q_width = dims.q_heads * dims.head_dim
    if q_width != dims.hidden:
        raise ValueError(
            f"attention pairing is exact only when q_heads * head_dim == hidden (C68); "
            f"this geometry has {dims.q_heads} * {dims.head_dim} = {q_width} != "
            f"hidden {dims.hidden}. The SVD rank is solved from the prune rung, so the "
            f"operator switch would be approximate and could fall outside the 0.1 % "
            f"pairing gate; a dedicated approximate-pairing build mode would be needed "
            f"first.")

