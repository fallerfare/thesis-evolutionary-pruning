"""Regression tests that freeze the behaviour of the prototype search (plan step 1.2).

They describe what the per-linear prototype does TODAY, including behaviour the design contract
asks to change (nominal-level budget, operator changes only on touched modules). Phase 3 of the
implementation plan is expected to rewrite them; until then a failure here means a behaviour
change that was not deliberate.
"""

import numpy as np
import pytest

from evohybrid import algorithm as alg


def make_problem(n_layers=4, target=0.30, p_op_switch=0.3, operator_filter=None):
    """Synthetic problem with the prototype's module kinds (down_proj, o_proj, q_proj)."""
    specs = []
    for layer in range(n_layers):
        specs.append(alg.ModuleSpec(f"L{layer}.down_proj", "mlp", 32, 128, ("prune", "svd"), "prune"))
        specs.append(alg.ModuleSpec(f"L{layer}.o_proj", "attention", 32, 32, ("prune", "svd"), "svd"))
        specs.append(alg.ModuleSpec(f"L{layer}.q_proj", "attention", 32, 32, ("prune",), "prune"))
    grid = alg.LevelGrid()
    ladders = [alg.build_module_ladder(s, grid) for s in specs]
    return alg.SearchProblem(specs, ladders, grid, target, operator_filter=operator_filter,
                             p_op_switch=p_op_switch)


def test_init_chromosome_is_uniform_with_default_ops():
    p = make_problem(target=0.30)
    ch = p.init_chromosome()
    assert (ch.levels == 6).all()                       # 0.30 / 0.05
    want = {"down_proj": alg.PRUNE, "o_proj": alg.SVD, "q_proj": alg.PRUNE}
    for s, op in zip(p.specs, ch.ops):
        assert op == want[s.name.split(".")[1]]


def test_init_at_level_zero_is_dense():
    p = make_problem(target=0.0)
    ch = p.init_chromosome()
    assert (ch.levels == 0).all() and (ch.ops == alg.DENSE).all()


def test_mutate_keeps_weighted_levels_constant():
    p = make_problem()
    rng = np.random.default_rng(0)
    ch = p.init_chromosome()
    for _ in range(2000):
        ch = p.mutate(ch, rng)
        assert p.weighted_levels(ch) == p.budget_units
        assert ((ch.levels >= 0) & (ch.levels <= p.grid.max_level)).all()
        # level 0 is always dense, and only level 0 is dense
        assert ((ch.levels == 0) == (ch.ops == alg.DENSE)).all()


def test_mutate_only_swaps_within_a_budget_group():
    p = make_problem()
    rng = np.random.default_rng(1)
    parent = p.init_chromosome()
    for _ in range(500):
        child = p.mutate(parent, rng)
        diff = child.levels - parent.levels
        for g in p.groups:
            assert diff[g].sum() == 0
        parent = child


def test_operator_changes_only_on_touched_modules():
    """Prototype behaviour: the operator is only re-drawn for modules a level swap touches.

    A mutation does 1 to 3 swaps, so at most 6 modules are touched. A module can be touched
    twice (raised, then lowered), so its operator may change while its net level does not;
    the test therefore bounds the number of changed modules instead of comparing levels.
    """
    p = make_problem(p_op_switch=1.0)        # re-draw the operator of every touched module
    rng = np.random.default_rng(2)
    parent = p.init_chromosome()
    seen_op_change = False
    for _ in range(1000):
        child = p.mutate(parent, rng)
        changed = (child.levels != parent.levels) | (child.ops != parent.ops)
        assert changed.sum() <= 6
        seen_op_change |= bool((child.ops != parent.ops).any())
        parent = child
    assert seen_op_change


def test_no_operator_switch_when_probability_is_zero():
    """With p_op_switch = 0 the operator only changes when a module passes through level 0
    (it becomes dense, and leaving level 0 draws a random operator).

    Within one mutation a module can pass through 0 and come back (1 -> 0 -> 1), which takes
    parent_level + child_level touches. With at most 3 swaps that is impossible when both
    levels are >= 2, so only those modules are checked.
    """
    p = make_problem(p_op_switch=0.0)
    rng = np.random.default_rng(5)
    parent = p.init_chromosome()
    checked = 0
    for _ in range(1000):
        child = p.mutate(parent, rng)
        safe = (parent.levels >= 2) & (child.levels >= 2)
        assert (child.ops[safe] == parent.ops[safe]).all()
        checked += int(safe.sum())
        parent = child
    assert checked > 0


def test_operator_filter_restricts_ops_and_falls_back():
    """prune-only filter: every module prunes. svd-only: q_proj has no svd, so it keeps prune."""
    for flt, expect_q in ((("prune",), alg.PRUNE), (("svd",), alg.PRUNE)):
        p = make_problem(operator_filter=flt, p_op_switch=1.0)
        rng = np.random.default_rng(3)
        ch = p.init_chromosome()
        for _ in range(300):
            ch = p.mutate(ch, rng)
            for s, lvl, op in zip(p.specs, ch.levels, ch.ops):
                if lvl == 0:
                    continue
                if s.name.endswith("q_proj"):
                    assert op == expect_q
                else:
                    assert op == alg.OP_CODES[flt[0]]


def test_evolve_is_elitist_and_counts_evaluations_consistently():
    p = make_problem()
    rng = np.random.default_rng(4)
    noise = {}

    def fitness(entries):
        # deterministic per configuration, not monotone in compression
        key = tuple((e.operator, e.level) for e in entries)
        if key not in noise:
            noise[key] = float(rng.random()) + sum(e.level ** 1.5 for e in entries) / 100
        return noise[key]

    logged = []

    def callback(gen, parent, parent_fit, history, n_unique_evals):
        logged.append((gen, n_unique_evals, parent_fit))

    res = alg.evolve(p, fitness, generations=30, lam=8, seed=0, callback=callback)

    assert all(b <= a for a, b in zip(res.history, res.history[1:]))      # never accepts worse
    assert res.best_fitness == res.history[-1] == pytest.approx(fitness(p.entries(res.best)))
    counts = [c for _, c, _ in logged]
    assert all(b >= a for a, b in zip(counts, counts[1:]))                # monotone
    assert counts[-1] == res.n_unique_evals == len(noise)                 # one counter everywhere
    assert [g for g, _, _ in logged] == list(range(1, 31))
    p.check_budget(res.best)


def test_evolve_is_deterministic_given_seed():
    def fitness(entries):
        return sum((i % 5 + 1) * e.level for i, e in enumerate(entries)) + 0.1 * sum(
            e.operator == "svd" for e in entries)

    a = alg.evolve(make_problem(), fitness, generations=20, lam=6, seed=7)
    b = alg.evolve(make_problem(), fitness, generations=20, lam=6, seed=7)
    assert a.history == b.history
    assert (a.best.levels == b.best.levels).all() and (a.best.ops == b.best.ops).all()


def test_result_dict_reports_the_same_count():
    p = make_problem()
    res = alg.evolve(p, lambda es: sum(e.level for e in es[:3]), generations=5, lam=4, seed=0)
    d = alg.result_to_dict(p, res, {"seed": 0})
    assert d["n_unique_evals"] == res.n_unique_evals > 0
