"""Fairness tests: static fidelity, shared starts, true random sampling."""

from types import SimpleNamespace

import numpy as np

from evohybrid import algorithm

from test_search_budget import DIMS, FineDB


def db():
    d = FineDB()
    d.dims = DIMS
    d.path = "fake-db"
    d.build_hash = "fake-hash"
    return d


def cfg():
    search = {
        "generations": 2, "lambda": 2, "patience": None,
        "p_op_switch": 0.3, "p_cross_type": 0.3,
        "budget_band_delta": 0.01, "allocation_repair": True,
        "uniform_operator_rule": "alternate", "init": "random",
        "init_restarts": 1, "cross_type": "matched",
    }
    return SimpleNamespace(search=search, search_hash="search", eval_hash="eval",
                           model={}, runtime={})


def test_static_arm_is_scored_at_the_final_fidelity():
    calls = {"screen": 0, "final": 0}

    def screen(_entries):
        calls["screen"] += 1
        return 1.0

    def final(_entries):
        calls["final"] += 1
        return 7.0

    problem, res, meta = algorithm.run(cfg(), db(), 0.03, "uniform_prune", 0,
                                       fitness=screen, stage_fns=[screen, final])
    assert meta["fitness_fidelity"] == "final"
    assert calls["final"] == 1
    assert calls["screen"] == 0
    assert res.best_fitness == 7.0
    assert problem.feasible(res.best)


def test_fixed_rule_baseline_is_searched_with_pinned_operators():
    """The fixed-rule baseline is the searched fixed-operator arm (B04, 2026-12-20)."""
    from evohybrid.algorithm import PRUNE, SVD

    the_db = db()
    p = algorithm.build_problem(cfg(), the_db, 0.03, "fixed_rule")
    for i, b in enumerate(p.blocks):
        want = SVD if b.block_type == "attention" else PRUNE
        assert set(p.allowed[i]) == {want}, (i, b.block_type, p.allowed[i])

    def fit(_entries):
        return 1.0

    problem, res, meta = algorithm.run(cfg(), the_db, 0.03, "fixed_rule", 0,
                                       fitness=fit, stage_fns=[fit, fit], survivors=[1])
    assert meta["strategy"] == "fixed_operator"
    assert meta["requested_strategy"] == "fixed_rule"
    assert meta["staged"] is True
    assert res.n_unique_evals > 1  # it searched, unlike the static uniform pair
    assert problem.feasible(res.best)


def test_fixed_operator_arm_does_level_and_cross_type_moves_only():
    """Operators stay pinned; level and cross-type mutations remain active."""
    from evohybrid.algorithm import PRUNE, SVD

    the_db = db()
    p = algorithm.build_problem(cfg(), the_db, 0.03, "fixed_operator",
                                p_op_switch=1.0, p_cross_type=1.0)
    ch = p.uniform_allocation("fixed_rule")
    assert p.feasible(ch)
    rng = np.random.default_rng(0)
    total = {"level": 0, "operator": 0, "cross_type": 0}
    for _ in range(200):
        child, counts = p.mutate(ch, rng)
        assert p.feasible(child)
        for k in total:
            total[k] += counts[k]
        for i, b in enumerate(p.blocks):
            if child.rungs[i] > 0:
                want = SVD if b.block_type == "attention" else PRUNE
                assert int(child.ops[i]) == want, (i, b.block_type, child.ops[i])
    assert total["level"] > 0
    assert total["cross_type"] > 0
    assert total["operator"] == 0


def test_shared_start_keeps_reference_operators_when_dense_blocks_present():
    """Dense blocks (rung 0, op DENSE) must not force an operator rewrite."""
    from evohybrid.algorithm import DENSE, PRUNE

    the_db = db()
    c = cfg()
    ref = algorithm.build_problem(c, the_db, 0.03, "hybrid")
    rng = np.random.default_rng(0)
    shared = None
    for _ in range(200):
        ch = ref.random_allocation(rng)
        if (ch.rungs == 0).any() and (ch.rungs > 0).any():
            shared = ch
            break
    assert shared is not None, "synthetic start never contained a dense block"

    hybrid = algorithm.build_problem(c, the_db, 0.03, "hybrid")
    adopted = hybrid.adopt_allocation(shared)
    assert np.array_equal(adopted.rungs, shared.rungs)
    assert np.array_equal(adopted.ops, shared.ops)  # reference operators kept

    prune = algorithm.build_problem(c, the_db, 0.03, "prune")
    projected = prune.adopt_allocation(shared)
    assert np.array_equal(projected.rungs, shared.rungs)
    for i in range(prune.N):
        if shared.rungs[i] == 0:
            assert int(projected.ops[i]) == DENSE
        else:
            assert int(projected.ops[i]) == PRUNE


def test_hybrid_fixed_init_ablation_starts_from_the_fixed_rule():
    """Ablation: hybrid search, all three mutations, fixed-rule start, no shared start."""
    from evohybrid.algorithm import PRUNE, SVD

    the_db = db()
    p = algorithm.build_problem(cfg(), the_db, 0.03, "hybrid_fixed_init")
    assert p.init_mode == "fixed" and p.init_restarts == 1
    starts = []
    for seed in (0, 1, 2):
        ch, init_meta = p.start_chromosome(np.random.default_rng([seed, 0x1F17]))
        starts.append(ch)
        assert init_meta["init"] == "fixed"
        for i, b in enumerate(p.blocks):
            want = SVD if b.block_type == "attention" else PRUNE
            assert int(ch.ops[i]) in (0, want), (i, b.block_type, ch.ops[i])
    assert all((a.rungs == starts[0].rungs).all() and (a.ops == starts[0].ops).all()
               for a in starts)

    # The run ignores a shared start for this ablation and keeps both operators
    # and all three mutation probabilities from the hybrid configuration.
    shared = p.uniform_allocation()
    problem, res, meta = algorithm.run(cfg(), the_db, 0.03, "hybrid_fixed_init", 0,
                                       fitness=lambda e: 1.0,
                                       stage_fns=[lambda e: 1.0, lambda e: 1.0],
                                       survivors=[1], shared_start=shared,
                                       generations=1, lam=2)
    assert meta["strategy"] == "hybrid_fixed_init"
    assert meta["shared_start"] is False
    assert meta["init"] == "fixed"
    assert meta["p_op_switch"] > 0 and meta["p_cross_type"] > 0
    assert all(len(a) == 2 for a in problem.allowed)
    assert problem.feasible(res.best)


def test_searching_arms_can_share_one_starting_allocation():
    the_db = db()
    c = cfg()
    ref = algorithm.build_problem(c, the_db, 0.03, "hybrid")
    shared = ref.uniform_allocation()
    problem, res, meta = algorithm.run(c, the_db, 0.03, "prune", 0,
                                       fitness=lambda e: 1.0,
                                       stage_fns=[lambda e: 1.0, lambda e: 1.0],
                                       survivors=[1], shared_start=shared)
    assert meta["init"] == "shared"
    assert meta["shared_start"] is True
    assert problem.feasible(res.best)


def test_random_search_samples_random_allocations_not_a_mutation_shell():
    the_db = db()
    p = algorithm.build_problem(cfg(), the_db, 0.03, "random")
    start = p.uniform_allocation()
    draws = {"n": 0}
    original = p.random_allocation

    def counted(*args, **kwargs):
        draws["n"] += 1
        return original(*args, **kwargs)

    p.random_allocation = counted
    algorithm.random_search(p, lambda e: float(sum(x.rung for x in e)),
                            generations=2, lam=3, seed=0, initial=start)
    assert draws["n"] == 2 * 3


def test_matched_search_is_deterministic_for_a_seed():
    the_db = db()
    c = cfg()

    def run_once():
        ref = algorithm.build_problem(c, the_db, 0.03, "hybrid")
        start = ref.uniform_allocation()
        problem, res, _meta = algorithm.run(
            c, the_db, 0.03, "hybrid", 0, fitness=lambda e: float(sum(x.rung for x in e)),
            stage_fns=[lambda e: float(sum(x.rung for x in e)),
                       lambda e: float(sum(x.rung for x in e)) * 2],
            survivors=[1], shared_start=start,
            p_cross_type=1.0, generations=2)
        return res.best.key(), list(res.history), res.cross_stats

    a = run_once()
    b = run_once()
    assert a[0] == b[0]
    assert a[1] == b[1]
    assert a[2]["attempts"] == b[2]["attempts"]
