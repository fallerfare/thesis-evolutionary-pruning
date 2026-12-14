"""Audit H1: the stored local error is a functional (block-output) error.

The retired analytic proxy averaged H-weighted errors of every matrix in a
block, including ``gate``/``up`` rows and ``q`` rows whose outputs no longer
exist once the matching ``down`` columns / ``o`` columns are gone.  The stored
``block_error`` is the executed block-output error measured through the real
forward, in-sample on the first covariance windows; these tests pin the
arithmetic, the DB wiring, and the prohibition on treating it as a signal.
"""

import json
import os

import numpy as np
import pytest
import torch

from evohybrid import contract
from evohybrid.adapters.base import BlockEntry, BlockSpec
from evohybrid.algorithm import SearchProblem
from evohybrid.database import block_output_rel_error
from evohybrid.config import ConfigError, load_config, validate_config

DIMS = contract.ModelDims(hidden=8, intermediate=16, vocab=32, layers=2,
                          q_heads=2, kv_heads=1, head_dim=4)
ATTN = [192, 150, 120, 100]
MLP = [384, 285, 220, 180]


# ---------------------------------------------------------------------------
# The metric
# ---------------------------------------------------------------------------

def test_block_output_error_is_relative_l2():
    y = torch.arange(1.0, 9.0).reshape(2, 4)
    assert block_output_rel_error(y, y) == 0.0
    assert block_output_rel_error(2 * y, y) == pytest.approx(1.0, rel=1e-6)
    assert block_output_rel_error(-y, y) == pytest.approx(2.0, rel=1e-6)


# ---------------------------------------------------------------------------
# Local error is a diagnostic and must not place operators (audit F-a)
# ---------------------------------------------------------------------------

class FakeDB:
    """Minimal database whose local errors are deliberately misleading."""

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
                    # the executed local error prefers prune in attention and
                    # svd in MLP (the H1 flip), i.e. it disagrees with model KL,
                    # which is why no rule may read it.
                    executed = (0.02 if op == "prune" else 0.10) if b.block_type == "attention" \
                        else (0.09 if op == "prune" else 0.03)
                    self.entries[(b.name, op, r)] = BlockEntry(
                        b.name, b.block_type, op, r, vals[r], b.dense_macs,
                        {"rank": 4} if op == "svd" else {"channels_removed": 4},
                        executed)
        self.switch_table = {(t, r): {"max_pair_delta": 0, "pairing_ok": True}
                             for t in ("attention", "mlp") for r in range(1, 4)}

    def candidates(self, name):
        return [e for (n, _, _), e in self.entries.items() if n == name]

    def entry(self, name, operator, rung):
        return self.entries[(name, operator, rung)]

    def allowed(self, name):
        return sorted({e.operator for e in self.candidates(name) if e.rung > 0})


def _problem(db, target=0.2):
    return SearchProblem(db.blocks, db, target, 0.019, dims=DIMS)


def test_operator_placement_ignores_local_error():
    """No declared rule may read ``block_error`` (audit F-a).

    The stored number is an in-sample single-block quantity that mis-ranks the
    operators at attention rung 2, so using it for placement makes the arm
    depend on ``block_errors.json``, which is outside ``build_hash``
    (probe 24 / audit F-b).
    """
    db = FakeDB()
    p = _problem(db)
    before = [p._operator_for(i) for i in range(p.N)]

    # invert the local number: if any rule read it, the placement would flip
    for e in db.entries.values():
        if e.block_error is not None:
            e.block_error = 1.0 - e.block_error

    assert [p._operator_for(i) for i in range(p.N)] == before


def test_alternate_rule_is_balanced_and_deterministic():
    db = FakeDB()
    p = _problem(db)
    ops = [p.entry(i, p._operator_for(i, "alternate"), 1).operator for i in range(p.N)]
    per_type = {}
    for i, b in enumerate(p.blocks):
        per_type.setdefault(b.block_type, []).append(ops[i])
    for t, v in per_type.items():
        assert len(set(v)) == 2, (t, v)
        assert abs(v.count("prune") - v.count("svd")) <= 1
    # deterministic: same call, same answer
    assert ops == [p.entry(i, p._operator_for(i, "alternate"), 1).operator
                   for i in range(p.N)]


def test_single_operator_arms_ignore_the_rule():
    db = FakeDB()
    for filt, want in ((("prune",), "prune"), (("svd",), "svd")):
        p = SearchProblem(db.blocks, db, 0.2, 0.019, operator_filter=filt, dims=DIMS)
        for rule in ("prune", "svd", "fixed_rule", "alternate"):
            for i in range(p.N):
                assert p.entry(i, p._operator_for(i, rule), 1).operator == want


# ---------------------------------------------------------------------------
# Random feasible initialisation (audit H3)
# ---------------------------------------------------------------------------

def test_random_init_is_feasible_and_seed_deterministic():
    p = _problem(FakeDB())
    ch = p.random_allocation(np.random.default_rng(0))
    assert p.feasible(ch), p.cost(ch)
    again = p.random_allocation(np.random.default_rng(0))
    assert np.array_equal(ch.rungs, again.rungs) and np.array_equal(ch.ops, again.ops)
    assert not np.array_equal(ch.rungs, p.random_allocation(np.random.default_rng(7)).rungs)


def test_init_modes_are_selectable():
    p = _problem(FakeDB())
    p.init_mode = "fixed"
    ch = p.init_chromosome()
    for i, b in enumerate(p.blocks):
        assert p.entry(i, int(ch.ops[i]), int(ch.rungs[i])).operator in {"dense", "svd", "prune"}
        if b.block_type == "attention" and ch.rungs[i] > 0:
            assert p.entry(i, int(ch.ops[i]), int(ch.rungs[i])).operator == "svd"
        if b.block_type == "mlp" and ch.rungs[i] > 0:
            assert p.entry(i, int(ch.ops[i]), int(ch.rungs[i])).operator == "prune"


def test_init_restarts_keeps_the_best_start():
    p = _problem(FakeDB())
    p.init_mode, p.init_restarts = "random", 3
    seen = []

    def fitness(entries):                      # cheaper error -> larger cost
        seen.append(entries)
        return float(sum(e.actual_macs for e in entries))

    ch, meta = p.start_chromosome(np.random.default_rng(1), fitness)
    assert meta["init"] == "random" and meta["init_restarts"] == 3
    assert len(seen) == 3
    assert meta["init_fitness"] == pytest.approx(min(f for f in
                                                    [sum(e.actual_macs for e in s) for s in seen]))
    assert p.feasible(ch)


def test_config_rejects_unknown_init_mode(tmp_path):
    cfg = load_config("configs/qwen05_smoke.json")
    cfg.raw["search"]["init"] = "surprise"
    with pytest.raises(ConfigError, match="search.init"):
        validate_config(cfg)
    cfg.raw["search"]["init"] = "random"
    cfg.raw["search"]["init_restarts"] = 0
    with pytest.raises(ConfigError, match="init_restarts"):
        validate_config(cfg)
    cfg.raw["search"]["init_restarts"] = 3
    validate_config(cfg)


# ---------------------------------------------------------------------------
# Real checkpoint + built database: the stored number is reproducible
# ---------------------------------------------------------------------------

# Format 3 is required (C80); the default is the rebuilt 0.5B probe database.
DB = os.environ.get("EVOHYBRID_TEST_DB", "outputs/databases/qwen05_probe_v4")
CONFIG = os.environ.get("EVOHYBRID_TEST_CONFIG", "configs/qwen05_probe.json")


@pytest.mark.slow
def test_stored_block_errors_match_a_fresh_forward():
    from evohybrid.adapters import qwen as qm
    from evohybrid.database import HybridDatabase, _capture_block_outputs

    if not os.path.exists(os.path.join(DB, "block_errors.json")):
        pytest.skip("block-output errors not measured for this database")
    cfg = load_config(CONFIG)
    try:
        db = HybridDatabase(DB)
    except (ValueError, FileNotFoundError) as exc:
        pytest.skip(f"database unavailable or stale (rebuild required): {exc}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"],
                              cfg.model.get("revision"))
    except OSError as exc:                       # checkpoint not cached
        pytest.skip(f"checkpoint unavailable: {exc}")
    adapter = qm.Qwen2Adapter(model, cfg)
    compressor = qm.Qwen2BlockCompressor(model, adapter)
    db.preload("cpu")
    ids = db.load_calibration()["cov"][:contract.BLOCK_ERROR_WINDOWS].long()

    dense_entries = [db.entry(b.name, "dense", 0) for b in db.blocks]
    checked = 0
    for b in db.blocks[:2] + db.blocks[-2:]:
        i = db.index[b.name]
        compressor.set_dense()          # the reference must be the truly dense block
        dense = _capture_block_outputs(model, db.blocks, ids, 2, device, only=b.name)[b.name]
        for e in db.candidates(b.name):
            if e.operator == "dense":
                continue
            entries = list(dense_entries)
            entries[i] = e
            compressor.apply(entries, db)
            y = _capture_block_outputs(model, db.blocks, ids, 2, device, only=b.name)[b.name]
            fresh = block_output_rel_error(y, dense)
            stored = db.entry(b.name, e.operator, e.rung).block_error
            assert stored is not None, (b.name, e.operator, e.rung)
            assert fresh == pytest.approx(stored, rel=0.05, abs=1e-6), (b.name, e.operator, e.rung)
            checked += 1
    compressor.set_dense()
    assert checked >= 4


@pytest.mark.slow
def test_block_error_grows_with_the_rung():
    from evohybrid.database import HybridDatabase

    if not os.path.exists(os.path.join(DB, "block_errors.json")):
        pytest.skip("block-output errors not measured for this database")
    try:
        db = HybridDatabase(DB)
    except (ValueError, FileNotFoundError) as exc:
        pytest.skip(f"database unavailable or stale (rebuild required): {exc}")
    for b in db.blocks:
        for op in ("prune", "svd"):
            pairs = [(e.rung, e.block_error) for e in db.candidates(b.name)
                     if e.operator == op and e.rung > 0]
            assert pairs, (b.name, op)
            pairs.sort()
            errs = []
            for _, v in pairs:
                assert v is not None and v > 0, (b.name, op, pairs)
                errs.append(float(v))
            assert all(b2 >= a2 for a2, b2 in zip(errs, errs[1:])), (b.name, op, errs)


def test_entries_carry_no_analytic_proxy():
    """The analytic proxy field is retired; only the executed error remains."""
    import dataclasses

    names = {f.name for f in dataclasses.fields(BlockEntry)}
    assert "block_error" in names
    assert not any("proxy" in n for n in names)
