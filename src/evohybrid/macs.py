"""
MAC accounting: the one place that turns an allocation into multiply-accumulates
================================================================================

Convention (design contract): MACs are counted **per token, for linear layers only**. Attention
score compute (QK^T, softmax, AV), norms, activations and the embedding lookup are excluded.
lm_head is a linear layer; whether it is part of the denominator is a reporting choice
(decision D2), so every whole-model function takes ``include_lm_head`` explicitly.

What each operator removes (contract, "Operators"):

- Attention block, structured pruning: whole query heads. A removed head drops ``head_dim`` rows
  of q_proj and the matching ``head_dim`` columns of o_proj. k_proj / v_proj are never touched
  (GQA), so they are always counted dense.
- Attention block, SVD: q_proj and o_proj each become ``A B`` with rank r, costing
  ``r * (d_out + d_in)``. k_proj / v_proj stay dense.
- MLP block, structured pruning: intermediate channels. A removed channel drops one row of
  gate_proj, one row of up_proj and one column of down_proj, so all three matrices are credited.
- MLP block, SVD: gate, up and down each factorised with their own rank.

Blocks are named ``L{i}.attn`` and ``L{i}.mlp`` (the unit of the block-level database).
Nothing here knows about the database or the search; it only needs a model adapter for sizes.
"""

from __future__ import annotations

from typing import Mapping, Optional, Union

from .adapters import Qwen2Adapter

Ranks = Union[int, Mapping[str, int]]


# =============================================================================
# Single matrices
# =============================================================================

def linear_macs(d_out: int, d_in: int) -> int:
    """Dense y = W x with W in R^{d_out x d_in}."""
    if d_out < 0 or d_in < 0:
        raise ValueError(f"negative shape ({d_out}, {d_in})")
    return d_out * d_in


def svd_macs(d_out: int, d_in: int, r: int) -> int:
    """Low-rank y = A (B x) with A in R^{d_out x r}, B in R^{r x d_in}."""
    if not 0 <= r <= min(d_out, d_in):
        raise ValueError(f"rank {r} outside [0, {min(d_out, d_in)}] for a {d_out}x{d_in} matrix")
    return r * (d_out + d_in)


def _rank_for(ranks: Ranks, role: str) -> int:
    if isinstance(ranks, Mapping):
        if role not in ranks:
            raise KeyError(f"no rank given for {role!r}")
        return int(ranks[role])
    return int(ranks)


# =============================================================================
# Blocks
# =============================================================================

def attention_block_macs(adapter: Qwen2Adapter, heads_removed: int = 0,
                         q_rank: Optional[int] = None, o_rank: Optional[int] = None) -> int:
    """MACs of one attention block (q, k, v, o).

    ``heads_removed`` query heads are pruned (q rows and o columns), OR q / o are factorised
    with ``q_rank`` / ``o_rank``. Pruning and SVD in the same block is the sequential extension,
    which the contract does not include yet, so combining them raises.
    """
    a = adapter
    if not 0 <= heads_removed <= a.n_heads:
        raise ValueError(f"heads_removed={heads_removed} outside [0, {a.n_heads}]")
    if heads_removed and (q_rank is not None or o_rank is not None):
        raise ValueError("head removal and SVD in one block is the sequential extension (not supported)")
    shapes = a.linear_shapes()
    kv = linear_macs(*shapes["k"]) + linear_macs(*shapes["v"])

    kept_q = (a.n_heads - heads_removed) * a.head_dim
    q = svd_macs(*shapes["q"], q_rank) if q_rank is not None else linear_macs(kept_q, a.hidden)
    o = svd_macs(*shapes["o"], o_rank) if o_rank is not None else linear_macs(a.hidden, kept_q)
    return q + kv + o


def mlp_block_macs(adapter: Qwen2Adapter, channels_removed: int = 0,
                   ranks: Optional[Ranks] = None) -> int:
    """MACs of one MLP block (gate, up, down).

    ``channels_removed`` intermediate channels are pruned (credited in all three matrices), OR
    every matrix is factorised with ``ranks`` (one int for all, or {"gate", "up", "down"} -> rank).
    """
    a = adapter
    if not 0 <= channels_removed <= a.intermediate:
        raise ValueError(f"channels_removed={channels_removed} outside [0, {a.intermediate}]")
    if channels_removed and ranks is not None:
        raise ValueError("channel pruning and SVD in one block is the sequential extension (not supported)")
    if ranks is not None:
        shapes = a.linear_shapes()
        return sum(svd_macs(*shapes[r], _rank_for(ranks, r)) for r in ("gate", "up", "down"))
    kept = a.intermediate - channels_removed
    return 3 * linear_macs(kept, a.hidden)


def dense_block_macs(adapter: Qwen2Adapter, block_type: str) -> int:
    if block_type == "attn":
        return attention_block_macs(adapter)
    if block_type == "mlp":
        return mlp_block_macs(adapter)
    raise ValueError(f"unknown block type {block_type!r} (expected 'attn' or 'mlp')")


def compressible_block_macs(adapter: Qwen2Adapter, block_type: str) -> int:
    """Dense MACs of the matrices an operator can change: q + o (attn), gate + up + down (mlp)."""
    s = adapter.linear_shapes()
    roles = {"attn": ("q", "o"), "mlp": ("gate", "up", "down")}[block_type]
    return sum(linear_macs(*s[r]) for r in roles)


# =============================================================================
# Whole model
# =============================================================================

def block_names(adapter: Qwen2Adapter):
    """All block names in chromosome order: L0.attn, L0.mlp, L1.attn, ..."""
    return [f"L{i}.{b}" for i in range(adapter.n_layers) for b in ("attn", "mlp")]


def lm_head_macs(adapter: Qwen2Adapter) -> int:
    return linear_macs(*adapter.lm_head_shape())


def whole_model_macs(adapter: Qwen2Adapter, block_macs: Optional[Mapping[str, int]] = None,
                     include_lm_head: bool = True) -> int:
    """Total per-token linear MACs.

    ``block_macs`` maps block names (``L{i}.attn`` / ``L{i}.mlp``) to their actual MACs; blocks
    not listed are dense. Unknown names raise, so a typo cannot silently count as dense.
    """
    block_macs = dict(block_macs or {})
    total = 0
    for name in block_names(adapter):
        if name in block_macs:
            total += int(block_macs.pop(name))
        else:
            total += dense_block_macs(adapter, name.split(".", 1)[1])
    if block_macs:
        raise KeyError(f"unknown block names: {sorted(block_macs)}")
    if include_lm_head:
        total += lm_head_macs(adapter)
    return total


def compressible_macs(adapter: Qwen2Adapter) -> int:
    """Dense MACs of every matrix the search can change (q, o, gate, up, down in all layers)."""
    return adapter.n_layers * (compressible_block_macs(adapter, "attn") + compressible_block_macs(adapter, "mlp"))


def reduction(macs: int, base_macs: int) -> float:
    """Fractional MAC reduction, e.g. 0.30 for 30% fewer MACs."""
    return 1.0 - macs / base_macs


def required_compressible_cut(adapter: Qwen2Adapter, target: float, include_lm_head: bool = True) -> float:
    """Fraction of the compressible MACs that must be removed for a whole-model ``target`` reduction."""
    return target * whole_model_macs(adapter, include_lm_head=include_lm_head) / compressible_macs(adapter)


def budget_macs(adapter: Qwen2Adapter, target: float, include_lm_head: bool = True) -> int:
    """Upper bound on whole-model MACs for a ``target`` reduction, floored (never over budget)."""
    if not 0.0 <= target < 1.0:
        raise ValueError(f"target {target} outside [0, 1)")
    base = whole_model_macs(adapter, include_lm_head=include_lm_head)
    return int(base * (1.0 - target))
