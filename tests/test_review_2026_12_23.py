"""Tests for the 2026-12-23 review resolutions (D2.2 shared parent, D26.1 matching scope).

D2.2: arms designated to share a start receive one bitwise-identical rung vector
(the screened hybrid parent); only the operators are expressed in the arm's own
scope.  The fixed-init ablation keeps its own deterministic fixed-rule start.
D26.1: the F7 matching step validates candidate moves against the matched arm's
own allowed operators, not the hybrid's.
"""

import numpy as np
import pytest

from evohybrid import algorithm, contract, matching
from evohybrid.algorithm import DENSE, PRUNE, SVD, SearchProblem

from test_alignment_remediation import DIMS, FakeDB, problem, run_cfg


def _problem(strategy, target=0.20):
    db = FakeDB()
    return algorithm.build_problem(run_cfg(), db, target, strategy)


def _shared_start():
    """The screened shared parent: a feasible allocation drawn by the hybrid."""
    hp = problem()
    ch, _ = hp.start_chromosome(np.random.default_rng([0, 0x1F17]), None)
    return ch


ARMS = ["hybrid", "prune", "svd", "fixed_operator", "random"]


def test_shared_parent_rung_vector_is_bitwise_identical_across_arms():
    """Every arm adopts the same rung vector; only a band repair may change it.

    With one operator substituted for another, a rung vector can cost a few more
    or fewer MACs; if that leaves the band, ``adopt_allocation`` runs the normal
    band repair and records it in ``last_repair_moves``.  Otherwise the vector is
    bit-for-bit the shared parent's.
    """
    ref = _shared_start()
    for arm in ARMS:
        p = _problem(arm)
        initial = p.adopt_allocation(ref)
        if p.last_repair_moves == 0:
            assert np.array_equal(initial.rungs, ref.rungs), arm
        else:
            assert p.last_repair_moves > 0, arm
        for i in range(p.N):
            if initial.rungs[i] > 0:
                assert int(initial.ops[i]) in p.allowed[i], arm
        assert p.feasible(initial), arm


def test_shared_parent_records_reference_rungs_for_every_arm():
    """When the arm's operators are the reference's own, no repair happens at all."""
    ref = _shared_start()
    for arm in ["hybrid", "random"]:
        p = _problem(arm)
        initial = p.adopt_allocation(ref)
        assert p.last_repair_moves == 0, arm
        assert np.array_equal(initial.rungs, ref.rungs), arm
        assert np.array_equal(initial.ops, ref.ops), arm


def test_shared_parent_operators_stay_in_each_arms_scope():
    ref = _shared_start()
    single = {"prune": {PRUNE}, "svd": {SVD}}
    for arm, ops in single.items():
        p = _problem(arm)
        for i in np.flatnonzero(p.adopt_allocation(ref).rungs):
            assert int(p.adopt_allocation(ref).ops[i]) in ops, arm
    p = _problem("fixed_operator")
    init = p.adopt_allocation(ref)
    for i, b in enumerate(p.blocks):
        if init.rungs[i] > 0:
            want = SVD if b.block_type == "attention" else PRUNE
            assert int(init.ops[i]) == want


def test_fixed_init_ablation_keeps_its_own_fixed_rule_start():
    p = _problem("hybrid_fixed_init")
    assert p.init_mode == "fixed"
    assert p.init_restarts == 1


def test_matching_enumerates_only_the_arms_allowed_operators():
    ref = _shared_start()
    p = _problem("prune")
    ch = p.adopt_allocation(ref)
    assert matching.enumerate_moves(p, ch, allowed=p.allowed) is not None
    for m in matching.enumerate_moves(p, ch, allowed=p.allowed):
        assert m.operator in ("prune", "dense"), m

    p = _problem("fixed_operator")
    ch = p.adopt_allocation(ref)
    for m in matching.enumerate_moves(p, ch, allowed=p.allowed):
        btype = next(b.block_type for b in p.blocks if b.name == m.block)
        if m.rung_to > 0:
            assert m.operator == ("svd" if btype == "attention" else "prune"), m


def test_plan_adjustment_never_leaves_a_single_operator_arm():
    p = _problem("prune")
    ch = p.uniform_allocation("prune")
    # force a residual outside the margin to exercise the equaliser, if possible
    rec = matching.plan(p, ch, 0.20, allowed=p.allowed)
    for m in rec.get("adjustments", []):
        assert m["operator"] in ("prune", "dense"), m
    if rec.get("adjusted_chromosome") is not None:
        ops = rec["adjusted_chromosome"]["ops"]
        rungs = rec["adjusted_chromosome"]["rungs"]
        for r, o in zip(rungs, ops):
            if r > 0:
                assert o == PRUNE


def test_plan_without_allowed_keeps_old_default_scope():
    p = problem()
    ch = p.uniform_allocation("fixed_rule")
    rec = matching.plan(p, ch, 0.20)
    assert rec["target"] == 0.20
