"""Structural tests for the cost-matched cross-type mutation (experimental)."""

import numpy as np
import pytest

from evohybrid import algorithm
from evohybrid.algorithm import SearchProblem

from test_search_budget import DIMS, FineDB


def matched_problem(**kw):
    db = FineDB()
    kw.setdefault("cross_type", "matched")
    kw.setdefault("p_cross_type", 1.0)
    return SearchProblem(db.blocks, db, 0.03, 0.01, dims=DIMS, **kw)


def test_matched_returns_feasible_sign_preserving_children_without_general_repair():
    p = matched_problem()
    parent = p.uniform_allocation()
    rng = np.random.default_rng(3)
    returned = 0
    for _ in range(200):
        child, info = p._cross_type_matched(parent, rng)
        if child is None:
            assert info["reason"] in {"no_candidates", "insufficient_rungs", "band", "sign"}
            continue
        returned += 1
        assert p.feasible(child)
        assert not info["repaired"]
        assert info["residual"] is not None
        att_p, mlp_p = p.type_macs(parent)["attention"], p.type_macs(parent)["mlp"]
        att_c, mlp_c = p.type_macs(child)["attention"], p.type_macs(child)["mlp"]
        if info["direction"] == "attention":
            assert att_c > att_p and mlp_c < mlp_p
        else:
            assert att_c < att_p and mlp_c > mlp_p
        assert info["rung_steps"] >= 1
        assert info["genes_changed"] >= 1
    assert returned > 0


def test_matched_does_not_call_the_general_band_repair():
    p = matched_problem()
    parent = p.uniform_allocation()

    def boom(*_a, **_k):
        raise AssertionError("the matched path must not call _repair")

    p._repair = boom
    rng = np.random.default_rng(7)
    for _ in range(50):
        p._cross_type_matched(parent, rng)


def test_matched_is_deterministic_for_a_seed():
    def run(seed):
        p = matched_problem()
        parent = p.uniform_allocation()
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(20):
            child, _info = p._cross_type_matched(parent, rng)
            out.append(None if child is None else child.key())
        return out

    assert run(11) == run(11)
    assert run(11) != run(12)


def test_original_mutation_remains_selectable_as_control():
    p = matched_problem(cross_type="one_rung")
    assert p.cross_type == "one_rung"
    parent = p.uniform_allocation()
    child = p._cross_type_swap(parent, np.random.default_rng(1))
    # The one-rung control may reject this particular draw; when it returns, its
    # info schema is the control's (k=1, repair flag), not the matched one.
    info = p.last_cross_info
    if child is not None:
        assert info["k"] == 1
        assert info["repaired"] in (True, False)


def test_invalid_cross_type_is_refused():
    with pytest.raises(ValueError):
        matched_problem(cross_type="nope")


def test_shared_start_copies_rungs_and_uses_arm_operators():
    db = FineDB()
    ref = SearchProblem(db.blocks, db, 0.03, 0.01, dims=DIMS)
    start = ref.uniform_allocation()
    prune = SearchProblem(db.blocks, db, 0.03, 0.01, dims=DIMS,
                          operator_filter=("prune",))
    adopted = prune.adopt_allocation(start)
    assert np.array_equal(adopted.rungs, start.rungs)
    assert all(op == algorithm.PRUNE for op in adopted.ops if op != algorithm.DENSE)
    assert prune.feasible(adopted)
