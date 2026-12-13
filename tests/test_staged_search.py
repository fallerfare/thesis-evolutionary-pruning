"""Staged (multi-fidelity) search: the one-stage path must equal plain `evolve`.

The staged schedule is only admissible as a comparison if (a) a one-stage
schedule is bit-identical to the existing flat search, and (b) the multi-stage
schedule keeps the same mutation stream, the same accept rule and the documented
survivor counts.  These tests use the same synthetic problem as
``test_search_budget.py``: no checkpoint, no GPU.
"""

import numpy as np

from evohybrid import contract
from evohybrid.adapters.base import BlockEntry, BlockSpec
from evohybrid.algorithm import SearchProblem, evolve, evolve_staged

DIMS = contract.ModelDims(hidden=8, intermediate=16, vocab=32, layers=2,
                          q_heads=2, kv_heads=1, head_dim=4)
ATTN = [192, 150, 120, 100]
MLP = [384, 285, 220, 180]


class FakeDB:
    def __init__(self):
        self.blocks = []
        for layer in range(2):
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
                    local = (0.3 if op == "prune" else 0.1) if b.block_type == "attention" else (
                        0.1 if op == "prune" else 0.3)
                    self.entries[(b.name, op, r)] = BlockEntry(
                        b.name, b.block_type, op, r, vals[r], b.dense_macs,
                        {"rank": 4} if op == "svd" else {"channels_removed": 4}, local)
        self.switch_table = {}
        for b in self.blocks[:2]:
            for r in range(1, 4):
                self.switch_table[(b.block_type, r)] = {"max_pair_delta": 0, "pairing_ok": True}

    def candidates(self, name):
        return [e for (n, _, _), e in self.entries.items() if n == name]

    def allowed(self, name):
        return ["prune", "svd"]

    def entry(self, name, op, rung):
        return self.entries[(name, op, rung)]


def problem(target=0.20):
    db = FakeDB()
    return SearchProblem(db.blocks, db, target, 0.005, dims=DIMS)


def _fitness(scale=1.0, bias=0.0):
    def f(entries):
        return bias + scale * float(sum(e.block_error for e in entries))
    return f


def test_one_stage_equals_flat_evolve():
    p = problem()
    fit = _fitness()
    initial = p.init_chromosome(rng=np.random.default_rng([0, 0x1F17]))
    flat = evolve(p, fit, generations=12, lam=8, seed=3, initial=initial)
    staged = evolve_staged(p, [fit], [], generations=12, lam=8, seed=3, initial=initial)
    assert staged["result"].history == flat.history
    assert staged["result"].best.rungs.tolist() == flat.best.rungs.tolist()
    assert staged["result"].best.ops.tolist() == flat.best.ops.tolist()
    assert staged["result"].n_unique_evals == flat.n_unique_evals
    assert staged["n_evals_per_stage"] == [flat.n_unique_evals]


def test_staged_schedule_keeps_survivor_counts():
    p = problem()
    fit = _fitness()
    initial = p.init_chromosome(rng=np.random.default_rng([0, 0x1F17]))
    out = evolve_staged(p, [fit, fit, fit], [4, 1], generations=6, lam=16, seed=3,
                        initial=initial)
    recs = out["records"]
    assert len(recs) == 6
    for r in recs:
        assert [s["n_candidates"] for s in r["stages"]] == [16, 4, 1]
        assert len(r["stages"][0]["kept"]) == 4
        assert len(r["stages"][1]["kept"]) == 1
        assert r["finalist"] == r["stages"][1]["kept"][0]
    s1, s2, s3 = out["n_evals_per_stage"]
    assert s1 <= 16 * 6 and s2 <= 4 * 6 and s3 <= 6 + 1


def test_staged_parent_never_worsens_and_rejects_agree():
    p = problem()
    good, bad = _fitness(scale=1.0), _fitness(scale=5.0, bias=10.0)
    initial = p.init_chromosome(rng=np.random.default_rng([0, 0x1F17]))
    out = evolve_staged(p, [good, good, bad], [4, 1], generations=5, lam=8, seed=1,
                        initial=initial)
    hist = out["result"].history
    assert all(b <= a + 1e-12 for a, b in zip(hist, hist[1:]))
    # a finalist is only accepted when its final-stage fitness beats the parent's
    for r in out["records"]:
        if r["accepted"] and r["improved"]:
            assert r["finalist_fitness"] < r["parent_fitness"] - 1e-12


def test_staged_rejects_bad_survivor_list():
    p = problem()
    fit = _fitness()
    initial = p.init_chromosome(rng=np.random.default_rng([0, 0x1F17]))
    try:
        # three stages need two transition counts
        evolve_staged(p, [fit, fit, fit], [4], generations=1, lam=2, seed=0, initial=initial)
    except ValueError as exc:
        assert "survivors" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for a mis-sized survivor list")
