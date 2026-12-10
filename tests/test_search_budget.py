import numpy as np
import pytest

from evohybrid import contract
from evohybrid.adapters.base import BlockEntry, BlockSpec
from evohybrid.algorithm import (PRUNE, SVD, InfeasibleTarget, SearchProblem, evolve,
                                 random_search, result_to_dict)

DIMS = contract.ModelDims(hidden=8, intermediate=16, vocab=32, layers=2,
                          q_heads=2, kv_heads=1, head_dim=4)
ATTN = [192, 150, 120, 100]
MLP = [384, 285, 220, 180]


class FakeDB:
    def __init__(self):
        self.blocks = []
        for layer in range(2):
            self.blocks.append(BlockSpec(f"L{layer}.attention", "attention", ("q_proj", "o_proj"),
                                         ATTN[0], layer))
            self.blocks.append(BlockSpec(f"L{layer}.mlp", "mlp",
                                         ("gate_proj", "up_proj", "down_proj"), MLP[0], layer))
        self.entries = {}
        for b in self.blocks:
            vals = ATTN if b.block_type == "attention" else MLP
            self.entries[(b.name, "dense", 0)] = BlockEntry(
                b.name, b.block_type, "dense", 0, b.dense_macs, b.dense_macs, {})
            for r in range(1, 4):
                for op in ("prune", "svd"):
                    proxy = (0.3 if op == "prune" else 0.1) if b.block_type == "attention" else (
                        0.1 if op == "prune" else 0.3)
                    self.entries[(b.name, op, r)] = BlockEntry(
                        b.name, b.block_type, op, r, vals[r], b.dense_macs,
                        {"rank": 4} if op == "svd" else {"channels_removed": 4}, proxy)
        self.switch_table = {}
        for b in self.blocks[:1] + self.blocks[1:2]:
            for r in range(1, 4):
                self.switch_table[(b.block_type, r)] = {"max_pair_delta": 0, "pairing_ok": True}

    def candidates(self, name):
        return [e for (n, _, _), e in self.entries.items() if n == name]

    def allowed(self, name):
        return ["prune", "svd"]

    def entry(self, name, op, rung):
        return self.entries[(name, op, rung)]


def problem(target=0.20, **kw):
    return SearchProblem(FakeDB().blocks, FakeDB(), target, 0.005, dims=DIMS, **kw)


def test_uniform_allocation_is_feasible_and_uses_proxy_rule():
    p = problem()
    ch = p.uniform_allocation()
    assert p.feasible(ch)
    assert p.cost(ch) == p.budget_hi
    # attention: SVD has the lower proxy error; MLP: prune does.
    for i, b in enumerate(p.blocks):
        want = SVD if b.block_type == "attention" else PRUNE
        assert int(ch.ops[i]) == want


def test_fixed_rule_uniform_operator_option():
    p = problem(operator_rule="fixed_rule")
    ch = p.uniform_allocation()
    assert p.feasible(ch)
    for i, b in enumerate(p.blocks):
        assert int(ch.ops[i]) == (SVD if b.block_type == "attention" else PRUNE)


def test_fixed_rule_operators():
    p = problem()
    ch = p.fixed_rule_allocation()
    assert p.feasible(ch)
    for i, b in enumerate(p.blocks):
        assert int(ch.ops[i]) == (SVD if b.block_type == "attention" else PRUNE)


def test_dense_chromosome_is_outside_the_band():
    p = problem()
    assert not p.feasible(p.dense_chromosome())


def test_budget_band_fuzz_10k_mutations():
    p = problem()
    ch = p.uniform_allocation()
    rng = np.random.default_rng(0)
    for _ in range(10_000):
        child, _counts = p.mutate(ch, rng)
        assert p.feasible(child), p.cost(child)
        assert p.budget_lo <= p.cost(child) <= p.budget_hi


def test_operator_switch_changes_only_operator():
    p = problem()
    ch = p.uniform_allocation()
    rng = np.random.default_rng(1)
    for _ in range(100):
        sw = p._op_swap(ch, rng)
        if sw is not None:
            assert np.array_equal(sw.rungs, ch.rungs)
            assert not np.array_equal(sw.ops, ch.ops)
            assert p.feasible(sw)
            return
    pytest.fail("no operator switch accepted")


def test_target_above_envelope_raises():
    p = problem(target=0.90)
    with pytest.raises(InfeasibleTarget):
        p.uniform_allocation()


def test_evolve_deterministic_and_schema():
    def fitness(entries):
        return float(sum(e.proxy_error for e in entries))

    p = problem()
    a = evolve(p, fitness, generations=3, lam=4, seed=7)
    b = evolve(p, fitness, generations=3, lam=4, seed=7)
    assert a.best.key() == b.best.key()
    assert a.history == b.history
    out = result_to_dict(p, a, {"build_hash": "x", "search_hash": "y", "eval_hash": "z"})
    assert set(out["best"]) >= {"fitness", "whole_model_realized", "target_block_realized",
                                "per_block", "operator_mix"}
    assert {"whole_model_target", "target_block_budget", "whole_model_realized",
            "target_block_realized", "history", "seeds"} <= set(out)
    assert len(out["best"]["per_block"]) == len(p.blocks)
    assert p.feasible(a.best)


def test_random_search_uses_same_evaluation_budget():
    calls = {"n": 0}

    def fitness(entries):
        calls["n"] += 1
        return float(sum(e.proxy_error for e in entries))

    p = problem()
    random_search(p, fitness, generations=2, lam=3, seed=0, log_every=0)
    # Cache hits are possible in a tiny state space; the evaluation budget is the cap.
    assert 1 <= calls["n"] <= 1 + 2 * 3
