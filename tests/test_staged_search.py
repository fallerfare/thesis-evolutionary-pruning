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


def test_checkpoint_pause_and_extend_exact_continuation(tmp_path):
    import json
    from types import SimpleNamespace
    import pytest
    from evohybrid import checkpoints as cp
    from evohybrid.algorithm import random_search_staged

    args = SimpleNamespace(control=tmp_path / "control.json", resume=False,
                           checkpoint_every=3, fitness_batch=4)
    path = tmp_path / "trial.checkpoint.json"
    for random in (False, True):
        identity = ["test", random]
        calls = []

        def fitness(entries):
            calls.append([(e.operator, e.rung) for e in entries])
            return _fitness()(entries)

        def run(limit, session=None, callback=None):
            p = problem()
            create = lambda: (p.init_chromosome(), {})
            initial, _ = session.start(create) if session else create()
            kwargs = dict(initial=initial, seed=32, generations=limit, checkpoint=session)
            fns = [fitness] * 3
            if random:
                return random_search_staged(p, fns, **kwargs)
            return evolve_staged(p, fns, [4, 1], callback=callback, **kwargs)

        full = run(9)
        expected, calls = calls, []
        args.resume = False
        cp.atomic(args.control, {"every": 3})
        session = cp.Checkpoint(path, identity, args, None)
        if random:
            run(4, session)
            calls = calls[:-2]  # completed shorter run escalates its winner
        else:
            def callback(gen, *_):
                if gen == 2:
                    cp.atomic(args.control, {"every": 3, "batch": 2})
                if gen == 4:
                    assert json.loads(path.read_text())["search"]["generation"] == 3
                    cp.atomic(args.control, {"pause": True, "every": 3, "batch": 2})

            with pytest.raises(cp.Pause):
                run(9, session, callback)
        assert json.loads(path.read_text())["search"]["generation"] == 4
        args.resume = True
        cp.atomic(args.control, {"every": 2, "batch": 2})
        with pytest.raises(ValueError, match="Incompatible"):
            cp.Checkpoint(path, ["different"], args, None)
        resumed = run(9, cp.Checkpoint(path, identity, args, None))
        assert resumed["records"] == full["records"]
        assert resumed["result"].history == full["result"].history
        assert resumed["result"].best.key() == full["result"].best.key()
        assert resumed["result"].mutation_counts == full["result"].mutation_counts
        assert resumed["n_evals_per_stage"] == full["n_evals_per_stage"]
        assert calls == expected


def test_batch_resize_preserves_window_alignment():
    from types import SimpleNamespace
    import torch
    from evohybrid.adapters.qwen import KLFitness

    class Model(torch.nn.Embedding):
        def forward(self, input_ids, use_cache):
            return SimpleNamespace(logits=super().forward(input_ids))

    fn = KLFitness(Model(8, 5), SimpleNamespace(set_dense=lambda: None), None,
                   torch.arange(7).view(-1, 1), cache_dtype="float32")
    for batch in (1, 2, 4):
        fn.set_batch_size(batch)
        assert [len(r) for r in fn.ref] == [len(b) for b in fn._batches()]
        assert abs(fn._kl()) < 1e-6
