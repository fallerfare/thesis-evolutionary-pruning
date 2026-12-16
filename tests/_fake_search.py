"""Synthetic search problem and fitness for backend tests (no checkpoint, no GPU).

The database is the two-layer fake of ``test_staged_search.py``.  The fitness is
deterministic, differs per stage and is rounded so that ties happen often: the
``(fitness, index)`` tie-break is then exercised, not just present.
"""

from __future__ import annotations

import hashlib
from typing import List, Sequence

from evohybrid import contract
from evohybrid.adapters.base import BlockEntry, BlockSpec
from evohybrid.algorithm import SearchProblem

DIMS = contract.ModelDims(hidden=8, intermediate=16, vocab=32, layers=2,
                          q_heads=2, kv_heads=1, head_dim=4)


def dims_for(layers: int) -> contract.ModelDims:
    return contract.ModelDims(hidden=8, intermediate=16, vocab=32, layers=layers,
                              q_heads=2, kv_heads=1, head_dim=4)
ATTN = [192, 150, 120, 100]
MLP = [384, 285, 220, 180]


class FakeDB:
    def __init__(self, layers: int = 2):
        self.blocks = []
        for layer in range(layers):
            self.blocks.append(BlockSpec(f"L{layer}.attention", "attention",
                                         ("q_proj", "o_proj"), ATTN[0], layer))
            self.blocks.append(BlockSpec(f"L{layer}.mlp", "mlp",
                                         ("gate_proj", "up_proj", "down_proj"), MLP[0], layer))
        self.entries = {}
        for b in self.blocks:
            vals = ATTN if b.block_type == "attention" else MLP
            self.entries[(b.name, "dense", 0)] = BlockEntry(
                b.name, b.block_type, "dense", 0, b.dense_macs, b.dense_macs, {}, 0.0)
            for r in range(1, 4):
                for op in ("prune", "svd"):
                    self.entries[(b.name, op, r)] = BlockEntry(
                        b.name, b.block_type, op, r, vals[r], b.dense_macs,
                        {"rank": 4} if op == "svd" else {"channels_removed": 4}, 0.0)
        self.switch_table = {}
        for b in self.blocks[:2]:
            for r in range(1, 4):
                self.switch_table[(b.block_type, r)] = {"max_pair_delta": 0, "pairing_ok": True}

    def candidates(self, name):
        return [e for (n, _, _), e in self.entries.items() if n == name]

    def allowed(self, name):
        return ["prune", "svd"]

    def entry(self, name, op, rung):
        return self.entries[(name, op, int(rung))]


def make_problem(target: float = 0.20, layers: int = 2, **kwargs) -> SearchProblem:
    """The two-layer fake by default; more layers give a search space large enough
    that most offspring are new (useful when a test needs many evaluations)."""
    db = FakeDB(layers)
    return SearchProblem(db.blocks, db, target, 0.005, dims=dims_for(layers), **kwargs)


def stage_value(stage: int, entries: Sequence[BlockEntry]) -> float:
    """Deterministic, stage-dependent, tie-prone fitness of one allocation."""
    key = "|".join(f"{e.block}:{e.operator}:{e.rung}" for e in entries)
    h = int(hashlib.sha256(f"{stage}/{key}".encode()).hexdigest()[:8], 16)
    base = sum((e.rung + (0.5 if e.operator == "svd" else 0.0)) * (i + 1)
               for i, e in enumerate(entries))
    return round(0.1 * base + (h % 7) * (0.05 + 0.01 * stage), 2)


class StageFitness:
    """Callable stage that records every call (stage, allocation) into ``log``."""

    def __init__(self, stage: int, log: List[tuple] | None = None):
        self.stage = int(stage)
        self.log = log if log is not None else []
        self.n_calls = 0
        self.dense_roundoff = 0.0

    def __call__(self, entries) -> float:
        self.n_calls += 1
        self.log.append((self.stage, tuple((e.block, e.operator, e.rung) for e in entries)))
        return stage_value(self.stage, entries)


def make_stages(n: int = 3, log: List[tuple] | None = None) -> List[StageFitness]:
    log = [] if log is None else log
    return [StageFitness(k, log) for k in range(n)]
