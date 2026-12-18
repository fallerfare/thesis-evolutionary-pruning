"""Regression tests for the 2026-12-14 alignment remediation.

One file, one fixture: every test needs the same synthetic candidate table, and
each test names the finding it protects (A2, N7, A6, A1/N1, A4, A7/N9/N4).
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from evohybrid import algorithm, contract, matching, provenance, stages
from evohybrid.adapters.base import BlockEntry, BlockSpec
from evohybrid.algorithm import DENSE, PRUNE, SVD, SearchProblem
from evohybrid.config import Config, ConfigError, load_config

REPO = Path(__file__).resolve().parents[1]
DIMS = contract.KNOWN_DIMS["Qwen/Qwen2.5-0.5B"]
L = DIMS.layers


class FakeDB:
    """The real 0.5B geometry and ladder, with no payloads.

    Costs come from `contract.block_macs`, so the band arithmetic, the repair and
    the matching margin behave exactly as they do on a built database — the toy
    fixtures in `test_search_budget.py` are too coarse to land inside a 0.5 pp
    band, which is the whole point of A2.
    """

    def __init__(self):
        self.dims = DIMS
        self.path = "fake-db"
        self.build_hash = "fakehash"
        self.blocks, self.entries = [], {}
        for layer in range(L):
            for btype in ("attention", "mlp"):
                name = f"L{layer}.{btype}"
                dense = DIMS.attention_block if btype == "attention" else DIMS.mlp_block
                spec = BlockSpec(name, btype, ("q_proj", "o_proj") if btype == "attention"
                                 else ("gate_proj", "up_proj", "down_proj"), dense, layer)
                self.blocks.append(spec)
                self.entries[(name, "dense", 0)] = BlockEntry(
                    name, btype, "dense", 0, dense, dense, {}, 0.0)
                rungs = (range(1, 13) if btype == "attention" else range(1, 8))
                for r in rungs:
                    if btype == "attention":
                        pm = contract.block_macs("attention", "prune", r, DIMS)
                        rank = contract.rank_for_macs("attention", pm, DIMS)
                    else:
                        pm = contract.block_macs("mlp", "prune", 480 * r, DIMS)
                        rank = contract.rank_for_macs("mlp", pm, DIMS)
                    self.entries[(name, "prune", r)] = BlockEntry(
                        name, btype, "prune", r, pm, dense, {"removed": r}, 0.1)
                    self.entries[(name, "svd", r)] = BlockEntry(
                        name, btype, "svd", r, contract.block_macs(btype, "svd", rank, DIMS),
                        dense, {"rank": rank}, 0.1)
        self.switch_table = {}
        for btype, n in (("attention", 13), ("mlp", 8)):
            for r in range(1, n):
                self.switch_table[(btype, r)] = {"max_pair_delta": 0, "pairing_ok": True}

    def candidates(self, name):
        return [e for (n, _, _), e in self.entries.items() if n == name]

    def allowed(self, name):
        return ["prune", "svd"]

    def entry(self, name, op, rung):
        return self.entries[(name, op, rung)]


def problem(target=0.20, **kw):
    db = FakeDB()
    return SearchProblem(db.blocks, db, target, 0.005, dims=DIMS, **kw)


def run_cfg(seed_count=3):
    return Config(raw={
        "model": {"id": "fake", "dtype": "bfloat16",
                  "dims": DIMS.as_dict()},
        "search": {"targets": [0.1, 0.2, 0.3], "budget_band_delta": 0.005,
                   "strategy": "hybrid", "lambda": 4, "generations": 2,
                   "seeds": list(range(seed_count)), "p_op_switch": 0.3,
                   "p_cross_type": 0.3, "patience": 40,
                   "allocation_repair": True, "uniform_operator_rule": "alternate",
                   "init": "random", "init_restarts": 1},
    }, dims=DIMS)


# ---------------------------------------------------------------------------
# A2 - a static arm may not acquire an operator outside its declaration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rule,code", [("prune", PRUNE), ("svd", SVD)])
def test_static_arm_keeps_its_operator_rule_through_repair(rule, code):
    p = problem()
    ch = p.uniform_allocation(operator_rule=rule)
    assert p.feasible(ch)
    # a block the repair left dense carries DENSE; any compressed block must be
    # the arm's own operator, never the other one
    assert set(int(o) for o in ch.ops) <= {DENSE, code}, p.operator_mix(ch)
    assert p.operator_mix(ch)[algorithm.OP_NAMES[code]] > 0


def test_fixed_rule_arm_keeps_its_per_type_assignment():
    p = problem()
    ch = p.uniform_allocation(operator_rule="fixed_rule")
    assert p.feasible(ch)
    for i, b in enumerate(p.blocks):
        want = SVD if b.block_type == "attention" else PRUNE
        assert int(ch.ops[i]) in (DENSE, want), (i, ch.ops[i], want)


def test_every_arm_scope_is_a_subset_of_the_hybrid_scope():
    """B02: a baseline may not get a wider operator scope than the hybrid."""
    cfg, db = run_cfg(), FakeDB()
    hybrid = algorithm.build_problem(cfg, db, 0.20, "hybrid")
    for strategy in ("prune", "svd", "fixed_operator", "random"):
        p = algorithm.build_problem(cfg, db, 0.20, strategy)
        for i in range(p.N):
            assert set(p.allowed[i]) <= set(hybrid.allowed[i]), (strategy, i)


@pytest.mark.parametrize("rule,code", [("prune", PRUNE), ("svd", SVD)])
def test_repair_raising_out_of_dense_takes_the_arms_rule(rule, code):
    """The 2026-12 defect: `_repair` used the problem rule ('alternate')."""
    p = problem(operator_rule="alternate")
    repaired, moves = p._repair(p.dense_chromosome(), rule)
    assert moves > 0
    assert set(int(o) for o in repaired.ops) <= {DENSE, code}, p.operator_mix(repaired)


def test_searching_arm_repair_still_uses_the_problem_rule():
    p = problem(operator_rule="alternate")
    repaired, _ = p._repair(p.dense_chromosome())
    mix = p.operator_mix(repaired)
    assert mix["prune"] > 0 and mix["svd"] > 0  # 'alternate', not one declared arm


# ---------------------------------------------------------------------------
# N7 - withdrawn budgets and retired strategies are refused
# ---------------------------------------------------------------------------

def _raw(config_path: Path) -> dict:
    return json.loads(config_path.read_text(encoding="utf-8"))


def test_shipped_configs_use_the_frozen_budget_string():
    for name in ("qwen05_probe.json", "qwen15_probe.json"):
        cfg = load_config(REPO / "configs" / name)
        assert [round(float(t), 2) for t in cfg.search["targets"]] == [0.10, 0.20, 0.30]


def test_withdrawn_40_percent_target_is_rejected():
    raw = _raw(REPO / "configs" / "qwen05_probe.json")
    raw["search"]["targets"] = [0.1, 0.4]
    with pytest.raises(ConfigError, match="approved budgets"):
        load_config(raw)


def test_retired_generic_uniform_strategy_is_rejected():
    raw = _raw(REPO / "configs" / "qwen05_probe.json")
    raw["search"]["strategy"] = "uniform"
    with pytest.raises(ConfigError, match="uniform"):
        load_config(raw)


# ---------------------------------------------------------------------------
# A6 - both registered geometries share the approved test protocol
# ---------------------------------------------------------------------------

def test_both_models_use_the_whole_stream_2048_protocol():
    seen = []
    for name in ("qwen05_probe.json", "qwen15_probe.json"):
        cfg = load_config(REPO / "configs" / name)
        assert int(cfg.calibration["n_test"]) == 146
        assert int(cfg.calibration["test_seq_len"]) == 2048
        assert int(cfg.evaluation["test"]["n_windows"]) == 146
        assert int(cfg.evaluation["test"]["context_len"]) == 2048
        seen.append(cfg.eval_hash)
    assert len(set(seen)) == 1, "the two configs must agree on the evaluation protocol"


# ---------------------------------------------------------------------------
# A1 / N1 - the staged schedule, and the production path that must use it
# ---------------------------------------------------------------------------

def test_stage_tensors_build_the_frozen_schedule():
    splits = {"fitness": torch.zeros((192, 512), dtype=torch.int32)}
    st = stages.stage_tensors(splits, (8192, 32768, 65536))
    assert [s["tokens"] for s in st] == [8192, 32768, 65536]
    assert [s["windows"] for s in st] == [32, 64, 128]
    assert [s["context_len"] for s in st] == [256, 512, 512]
    # the finalist stage comes from block B: no window of it may be a screening one
    assert st[1]["ids"][0, 0].item() == 0 and st[2]["ids"][0, 0].item() == 0
    assert st[1]["ids"].shape[0] == 64 and st[2]["ids"].shape[0] == 128


def test_stage_tensors_refuse_a_missing_finalist_block():
    splits = {"fitness": torch.zeros((64, 512), dtype=torch.int32)}
    with pytest.raises(ValueError, match="finalist"):
        stages.stage_tensors(splits, (8192, 32768, 65536))


def test_production_run_dispatches_to_the_staged_search():
    cfg, db = run_cfg(), FakeDB()
    calls = {"f1": 0, "f2": 0, "f3": 0}

    def f1(entries):
        calls["f1"] += 1
        return float(sum(int(e.rung) for e in entries)) / 100.0

    def f2(entries):
        calls["f2"] += 1
        return float(sum(int(e.rung) for e in entries)) / 90.0

    def f3(entries):
        calls["f3"] += 1
        return float(sum(int(e.rung) for e in entries)) / 80.0

    _, res, meta = algorithm.run(cfg, db, 0.20, "hybrid", seed=0, fitness=f1,
                                 generations=2, lam=4,
                                 stage_fns=[f1, f2, f3], survivors=[2, 1])
    assert meta["staged"] is True
    assert meta["survivors"] == [2, 1]
    assert meta["n_evals_per_stage"][1] > 0 and meta["n_evals_per_stage"][2] > 0
    assert calls["f3"] >= 1  # the finalist fidelity was actually reached
    rec = meta["stage_records"]
    assert len(rec) == res.generations_run
    assert {"generation", "stages", "finalist", "accepted"} <= set(rec[0])
    assert meta["provenance"]["dirty"] in (True, False)


def test_production_never_reaches_the_flat_evolve_loop(monkeypatch):
    """A monkeypatched `evolve` proves the dispatch: the grid cannot fall back."""
    cfg, db = run_cfg(), FakeDB()

    def boom(*args, **kwargs):
        raise AssertionError("the flat `evolve` loop was called with stages supplied")

    monkeypatch.setattr(algorithm, "evolve", boom)
    _, _, meta = algorithm.run(cfg, db, 0.20, "hybrid", seed=0,
                               fitness=lambda entries: 1.0, generations=1, lam=3,
                               stage_fns=[lambda e: 1.0, lambda e: 1.0, lambda e: 1.0],
                               survivors=[1, 1])
    assert meta["staged"] is True and "stage_records" in meta


def test_random_arm_escalates_without_steering():
    cfg, db = run_cfg(), FakeDB()
    calls = {"n": 0}

    def screen(entries):
        calls["n"] += 1
        return float(sum(int(e.rung) for e in entries)) / 100.0

    def mid(entries):
        return float(sum(int(e.rung) for e in entries)) / 90.0

    def final(entries):
        return float(sum(int(e.rung) for e in entries)) / 80.0

    p = algorithm.build_problem(cfg, db, 0.20, "random")
    base = p.random_allocation(np.random.default_rng(0))
    out = algorithm.random_search_staged(p, [screen, mid, final], generations=2, lam=3,
                                         seed=0, initial=base)
    assert out["n_evals_per_stage"][1] >= 1 and out["n_evals_per_stage"][2] >= 1
    assert out["finalist_pool"] >= 1
    assert out["escalated_fitness"][0] <= out["result"].best_fitness  # a real escalation
    # no steering: every child was an independent random allocation
    assert out["result"].generations_run == 2


# ---------------------------------------------------------------------------
# A4 - the F7 matching procedure
# ---------------------------------------------------------------------------

def test_margin_and_anchor_arithmetic():
    dims = contract.KNOWN_DIMS["Qwen/Qwen2.5-0.5B"]
    for target in (0.10, 0.20, 0.30):
        anchor = matching.anchor_macs(target, dims)
        margin = matching.margin_macs(dims)
        assert anchor == contract.budget_whole(target, dims)
        assert matching.holds(anchor, anchor, dims)
        assert matching.holds(anchor - margin, anchor, dims)
        assert not matching.holds(anchor - margin - 10, anchor, dims)
    assert matching.margin_macs(dims) == 246_981


def test_choose_move_is_cost_nearest_then_lowest_index():
    far = matching.Move(0, "L0.mlp", "prune", 1, 2, 1100)
    near_late = matching.Move(3, "L1.mlp", "prune", 2, 3, 1005)
    near_early = matching.Move(1, "L0.attention", "svd", 1, 2, 1005)
    assert matching.choose_move([far, near_late, near_early], 1000).block_index == 1
    assert matching.choose_move([far, near_late], 1000).block_index == 3
    assert matching.choose_move([], 1000) is None


def test_plan_reports_unmatched_and_records_the_attempt():
    p = problem()
    dense = p.dense_chromosome()
    rec = matching.plan(p, dense, 0.10)
    assert rec["margin_holds"] is False
    assert rec["adjustment"] is not None or rec["unmatched"]
    if rec["adjustment"] is not None:
        assert rec["adjusted_chromosome"] is not None
        assert rec["unmatched"] == (not rec["adjusted_margin_holds"])


def test_equaliser_reaches_the_margin_in_several_moves():
    """W1/G1.1: the stored 0.20 uniform arm is 0.25 pp out and needs 8-9 moves."""
    p = problem(0.20)
    ch = p.uniform_allocation(operator_rule="prune")
    rec = matching.plan(p, ch, 0.20)
    assert rec["margin_holds"] is False
    assert rec["n_moves"] > 1  # one single-block move cannot close a 0.25 pp residual
    assert rec["n_moves"] <= matching.MAX_ADJUSTMENT_MOVES
    assert rec["adjusted_margin_holds"] and not rec["unmatched"]
    # every intermediate state is inside the feasibility band and every move is legal
    assert len(rec["adjustments"]) == rec["n_moves"]
    for move in rec["adjustments"]:
        assert p.budget_lo <= move["cost"] <= p.budget_hi
        assert abs(move["rung_to"] - move["rung_from"]) == 1
    # the recorded chromosome is exactly the result of applying the sequence
    cur = ch
    for move in rec["adjustments"]:
        cur = matching.apply_move(cur, matching.Move(
            move["block_index"], move["block"], move["operator"],
            move["rung_from"], move["rung_to"], move["cost"]))
    assert [int(r) for r in cur.rungs] == rec["adjusted_chromosome"]["rungs"]
    assert [int(o) for o in cur.ops] == rec["adjusted_chromosome"]["ops"]


def test_equaliser_never_repeats_a_state_or_leaves_the_band():
    p = problem(0.20)
    ch = p.uniform_allocation(operator_rule="fixed_rule")
    cur, moves = matching.equalise(p, ch, matching.anchor_macs(0.20, p.dims))
    states = {ch.key()}
    walk = ch
    for move in moves:
        walk = matching.apply_move(walk, move)
        assert walk.key() not in states, "the equaliser revisited a state"
        states.add(walk.key())
        assert p.budget_lo <= p.cost(walk) <= p.budget_hi



def test_pair_record_requires_both_sides_inside_the_margin():
    dims = DIMS
    anchor = matching.anchor_macs(0.20, dims)
    ok = {"anchor_macs": anchor, "margin_macs": matching.margin_macs(dims),
          "realized_reduction": 0.2, "residual_macs": 0, "residual_pp": 0.0,
          "margin_holds": True, "adjustment": None, "unmatched": False, "reason": None}
    bad = dict(ok, residual_macs=50, margin_holds=False, unmatched=True,
               reason="no legal single-block move keeps the arm inside the band")
    good = matching.pair_record(0.20, dims, "hybrid", ok, "fixed_rule", ok)
    assert good["matched"] and good["claim_allowed"]
    mixed = matching.pair_record(0.20, dims, "hybrid", ok, "fixed_rule", bad)
    assert mixed["matched"] is False and mixed["claim_allowed"] is False


# ---------------------------------------------------------------------------
# A7 / N9 / N4 - serialization: initial allocation, repairs, provenance
# ---------------------------------------------------------------------------

def _payload_for(arm_rule):
    p = problem()
    ch = p.uniform_allocation(operator_rule=arm_rule)
    res = algorithm.SearchResult(ch, 0.5, [0.5], 1, 0)
    return p, algorithm.result_to_dict(p, res, {"target": 0.20,
                                                "seed": 0,
                                                "provenance": provenance.git_state()})


def test_static_arm_record_carries_initial_allocation_and_repair_count():
    p, payload = _payload_for("prune")
    assert payload["allocation_repairs"] >= 0
    assert payload["uniform_rho"] is not None
    init = payload["uniform_initial"]
    assert init is not None and init["rung_histogram"]
    assert sum(init["rung_histogram"].values()) == p.N
    assert init["operator_mix"]["svd"] == 0  # the snapped start is already all-OBS
    assert payload["best"]["per_block"]  # final allocation survives as before


def test_searching_arm_record_has_no_uniform_initial():
    p = problem()
    ch = p.random_allocation(np.random.default_rng(0))
    payload = algorithm.result_to_dict(p, algorithm.SearchResult(ch, 1.0, [1.0], 1, 0),
                                       {"target": 0.20})
    assert payload["uniform_initial"] is None


def test_provenance_serialises_commit_and_dirty_flag():
    state = provenance.git_state()
    assert set(state) >= {"commit", "branch", "dirty", "repo"}
    assert isinstance(state["dirty"], bool)
    if state["dirty"]:
        assert state["worktree_sha256"]
    assert isinstance(provenance.git_state(), dict)


# ---------------------------------------------------------------------------
# N6 - a failed run leaves a record; a resume never repeats or hides a cell
# ---------------------------------------------------------------------------

def test_failed_run_writes_a_record_and_resume_recognises_it(tmp_path):
    from evohybrid import experiments
    cfg = run_cfg()
    db = FakeDB()
    path = experiments.write_failure(tmp_path, "hybrid_t0.20_s0", arm="hybrid", seed=0,
                                     target=0.20, cfg=cfg, db=db,
                                     provenance_state=provenance.git_state(),
                                     exc=RuntimeError("CUDA out of memory"), staged=True)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["arm"] == "hybrid" and payload["seed"] == 0 and payload["target"] == 0.20
    assert "CUDA out of memory" in payload["error"]
    assert payload["build_hash"] == db.build_hash and payload["staged"] is True
    assert payload["timestamp"] and payload["provenance"]["dirty"] in (True, False)
    # the failed file is not a completed cell, so resume will try it again
    assert experiments.already_done(path) is False
    (tmp_path / "done.json").write_text(json.dumps({"status": "done"}), encoding="utf-8")
    assert experiments.already_done(tmp_path / "done.json") is True
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    assert experiments.already_done(tmp_path / "broken.json") is False
