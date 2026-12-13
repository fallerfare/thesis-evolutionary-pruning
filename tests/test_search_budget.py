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
                b.name, b.block_type, "dense", 0, b.dense_macs, b.dense_macs, {}, 0.0)
            for r in range(1, 4):
                for op in ("prune", "svd"):
                    local = (0.3 if op == "prune" else 0.1) if b.block_type == "attention" else (
                        0.1 if op == "prune" else 0.3)
                    self.entries[(b.name, op, r)] = BlockEntry(
                        b.name, b.block_type, op, r, vals[r], b.dense_macs,
                        {"rank": 4} if op == "svd" else {"channels_removed": 4}, local)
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


def test_uniform_allocation_is_feasible_and_operator_neutral():
    p = problem()
    ch = p.uniform_allocation()
    assert p.feasible(ch)
    assert p.cost(ch) == p.budget_hi
    # Operators come from a declared rule, never from a local error (audit F-a).
    # "alternate" splits each block type 50/50 by block position.
    by_type = {}
    for i, b in enumerate(p.blocks):
        by_type.setdefault(b.block_type, []).append(int(ch.ops[i]))
    for t, ops in by_type.items():
        assert set(ops) == {PRUNE, SVD}, (t, ops)
        assert abs(ops.count(PRUNE) - ops.count(SVD)) <= 1, (t, ops)
    # Reproducible on the same database even if the derived block-error file
    # appears or vanishes (audit F-b): the arm may not depend on it.
    for e in p.db.entries.values():
        if e.block_error is not None:
            e.block_error = 1.0 - e.block_error
    assert tuple(p.uniform_allocation().ops) == tuple(ch.ops)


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
        return float(sum(e.block_error for e in entries))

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
        return float(sum(e.block_error for e in entries))

    p = problem()
    random_search(p, fitness, generations=2, lam=3, seed=0, log_every=0)
    # Cache hits are possible in a tiny state space; the evaluation budget is the cap.
    assert 1 <= calls["n"] <= 1 + 2 * 3


# =============================================================================
# E11 / R10: cross-type budget movement and the reported attention/MLP split
# =============================================================================

ATTN_FINE = [192, 182, 172, 162]   # one attention rung = 10 MACs (a query head's share)
MLP_FINE = [384, 354, 324, 294]    # one MLP rung = 30 MACs (~3x an attention rung)


class FineDB(FakeDB):
    """The same blocks with finer rung spacing so cross-type moves can land.

    ``FakeDB``'s rungs are coarse (30 / 285 MACs) next to a 7-MAC band, which is
    not what the real database looks like: at 0.5B the band is ~2.47M MACs and a
    cross-type move is ~1.19M.
    """

    def __init__(self):
        super().__init__()
        for b in self.blocks:
            vals = ATTN_FINE if b.block_type == "attention" else MLP_FINE
            for (name, op, rung), e in self.entries.items():
                if name == b.name and op != "dense":
                    e.actual_macs = vals[rung]


def fine_problem(**kw):
    db = FineDB()
    kw.setdefault("p_cross_type", 1.0)
    return SearchProblem(db.blocks, db, 0.03, 0.01, dims=DIMS, **kw)


def test_cross_type_swap_moves_macs_between_types():
    p = fine_problem(p_op_switch=0.0)
    parent = p.uniform_allocation()
    rng = np.random.default_rng(3)
    accepted = 0
    for _ in range(200):
        child = p._cross_type_swap(parent, rng)
        if child is None:
            continue
        accepted += 1
        assert p.feasible(child)
        before, after = p.type_macs(parent), p.type_macs(child)
        assert before != after
        # budget moved between the types, it was not created or destroyed
        assert after["attention"] + after["mlp"] == sum(e.actual_macs for e in p.entries(child))
    assert accepted > 0, "no cross-type move was ever feasible"


def test_cross_type_swap_is_off_at_zero_probability():
    p = fine_problem(p_op_switch=0.0, p_cross_type=0.0)
    ch = p.uniform_allocation()
    rng = np.random.default_rng(0)
    for _ in range(200):
        _child, counts = p.mutate(ch, rng)
        assert counts["cross_type"] == 0


def test_mutate_counts_cross_type_moves():
    p = fine_problem(p_op_switch=0.0)
    ch = p.uniform_allocation()
    rng = np.random.default_rng(5)
    total = 0
    for _ in range(100):
        child, counts = p.mutate(ch, rng)
        assert p.feasible(child)
        total += counts["cross_type"]
    assert total > 0


def test_search_can_move_budget_between_types():
    """F1's acceptance criterion: a run whose attention share differs from init."""
    p = fine_problem(p_op_switch=0.0)
    init = p.uniform_allocation()
    attn0 = p.per_type(init)["attention"]["macs"]
    mlp0 = p.per_type(init)["mlp"]["macs"]

    def fitness(entries):
        # only a cross-type move can lower the attention total: level swaps are
        # MAC-neutral within a type and the operator switch is MAC-matched
        return float(sum(e.actual_macs for e in entries if e.block_type == "attention"))

    res = evolve(p, fitness, generations=30, lam=8, seed=0)
    assert p.feasible(res.best)
    final = p.per_type(res.best)
    assert final["attention"]["macs"] < attn0
    assert final["attention"]["share"] < attn0 / (attn0 + mlp0)
    assert final["mlp"]["macs"] > mlp0
    assert res.mutation_counts["cross_type"] > 0


def test_result_reports_the_split_as_searched():
    p = fine_problem(p_op_switch=0.0)
    init = p.uniform_allocation()

    def fitness(entries):
        return float(sum(e.actual_macs for e in entries if e.block_type == "attention"))

    res = evolve(p, fitness, generations=10, lam=4, seed=0)
    out = result_to_dict(p, res, {"build_hash": "x", "search_hash": "y", "eval_hash": "z",
                                  "seed": 0, "init_per_type": p.per_type(init)})
    split = out["per_type"]
    assert set(split) >= {"attention", "mlp"}
    assert abs(split["attention"]["share"] + split["mlp"]["share"] - 1.0) < 1e-12
    assert split["target_block_macs"] == out["best"]["whole_model_cost"] - DIMS.lm_head
    assert out["init_per_type"]["attention"]["share"] > split["attention"]["share"]
    assert out["attention_share_shift"] < 0
    assert out["per_type_changed"] is True
    # the static arms have no search, so their split is unchanged by construction
    static = result_to_dict(p, res, {"seed": 0, "init_per_type": split})
    assert static["per_type_changed"] is False and abs(static["attention_share_shift"]) < 1e-12

