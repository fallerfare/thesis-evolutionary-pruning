"""The fitness-backend refactor must not change the search.

Every staged search entry point is run twice on the same synthetic problem: once
through the frozen pre-refactor loops (``_reference_search.py``) and once through
the current code, with plain stage callables, with ``LocalBackend``, and with a
backend that evaluates each batch in a scrambled order (as a cluster finishing
tasks out of order would).  Histories, best allocations, per-generation stage
records, evaluation counts and, for the local path, the exact sequence of
fitness calls must be identical.  No checkpoint, no GPU.
"""

from __future__ import annotations

import numpy as np
import pytest
from _fake_search import make_problem, make_stages, stage_value
from _reference_search import reference_evolve_staged, reference_random_search_staged, reference_start_chromosome

from evohybrid import algorithm
from evohybrid.fitness_backend import (
    BackendError,
    FitnessBackend,
    LocalBackend,
    TaskResult,
    as_backend,
    entries_from_spec,
    entry_spec,
    evaluate_many,
)


class ScrambledBackend(FitnessBackend):
    """Evaluates each batch in a seeded random order, returns it in input order."""

    name = "scrambled"

    def __init__(self, n_stages: int = 3, seed: int = 0):
        self._n = n_stages
        self.rng = np.random.default_rng(seed)
        self.batches = []

    @property
    def n_stages(self):
        return self._n

    def evaluate(self, stage, batch):
        order = self.rng.permutation(len(batch))
        done = {}
        for j in order:  # "completion order"
            done[int(j)] = TaskResult(stage_value(stage, batch[j]), 0.0, f"w{int(j) % 3}")
        self.batches.append((stage, len(batch)))
        return [done[i] for i in range(len(batch))]


class FailingBackend(FitnessBackend):
    """Raises on the n-th batch, like a cluster that cannot recover."""

    name = "failing"

    def __init__(self, fail_on_batch: int):
        self.fail_on = fail_on_batch
        self.n = 0

    @property
    def n_stages(self):
        return 3

    def evaluate(self, stage, batch):
        self.n += 1
        if self.n >= self.fail_on:
            raise BackendError("injected: task could not be completed")
        return [TaskResult(stage_value(stage, e), 0.0) for e in batch]


def _same_search(a: dict, b: dict) -> None:
    ra, rb = a["result"], b["result"]
    assert ra.history == rb.history
    assert ra.best.rungs.tolist() == rb.best.rungs.tolist()
    assert ra.best.ops.tolist() == rb.best.ops.tolist()
    assert ra.best_fitness == rb.best_fitness
    assert ra.n_unique_evals == rb.n_unique_evals
    assert ra.generations_run == rb.generations_run
    assert ra.mutation_counts == rb.mutation_counts
    assert len(ra.eval_seconds) == len(rb.eval_seconds)
    assert a["records"] == b["records"]
    assert a["n_evals_per_stage"] == b["n_evals_per_stage"]
    assert a.get("escalated_fitness") == b.get("escalated_fitness")


def _initial(p, seed):
    return p.init_chromosome(rng=np.random.default_rng([seed, 0x1F17]))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7])
@pytest.mark.parametrize("schedule", [(3, [4, 1]), (3, [2, 1]), (2, [4]), (1, [])])
def test_evolve_staged_local_equals_reference(seed, schedule):
    n_stages, survivors = schedule
    p = make_problem()
    ref_log, new_log, bk_log = [], [], []
    ref = reference_evolve_staged(p, make_stages(n_stages, ref_log), survivors, generations=15,
                                  lam=16, seed=seed, initial=_initial(p, seed))
    new = algorithm.evolve_staged(p, make_stages(n_stages, new_log), survivors, generations=15,
                                  lam=16, seed=seed, initial=_initial(p, seed))
    bk = algorithm.evolve_staged(p, LocalBackend(make_stages(n_stages, bk_log)), survivors,
                                 generations=15, lam=16, seed=seed, initial=_initial(p, seed))
    _same_search(ref, new)
    _same_search(ref, bk)
    # the local path calls the fitness functions in exactly the former order
    assert new_log == ref_log
    assert bk_log == ref_log


@pytest.mark.parametrize("seed", [0, 4, 11])
def test_completion_order_cannot_change_the_search(seed):
    p = make_problem()
    ref = reference_evolve_staged(p, make_stages(3), [4, 1], generations=20, lam=16, seed=seed,
                                  initial=_initial(p, seed))
    scrambled = ScrambledBackend(3, seed=seed + 100)
    new = algorithm.evolve_staged(p, scrambled, [4, 1], generations=20, lam=16, seed=seed,
                                  initial=_initial(p, seed))
    _same_search(ref, new)
    # at most one batch per stage per generation (plus the parent's initial scoring);
    # fully cached stages send no batch at all
    stage1 = [n for k, n in scrambled.batches if k == 0]
    assert stage1 and max(stage1) <= 16 and len(stage1) <= 21


def test_ties_are_exercised():
    """The synthetic fitness must produce ties, or the tie-break test proves nothing."""
    p = make_problem()
    out = algorithm.evolve_staged(p, make_stages(3), [4, 1], generations=20, lam=16, seed=0,
                                  initial=_initial(p, 0))
    # rebuild stage-1 values of one generation and look for equal fitness values
    vals = [stage_value(0, p.entries(p.mutate(p.init_chromosome(), np.random.default_rng(s))[0]))
            for s in range(64)]
    assert len(set(vals)) < len(vals)
    assert out["records"]


@pytest.mark.parametrize("seed", [0, 5])
def test_random_search_staged_equals_reference(seed):
    p = make_problem()
    ref_log, new_log = [], []
    ref = reference_random_search_staged(p, make_stages(3, ref_log), generations=12, lam=16,
                                         seed=seed, initial=_initial(p, seed))
    new = algorithm.random_search_staged(p, LocalBackend(make_stages(3, new_log)), generations=12,
                                         lam=16, seed=seed, initial=_initial(p, seed))
    _same_search(ref, new)
    assert new_log == ref_log
    scr = algorithm.random_search_staged(p, ScrambledBackend(3, seed=seed), generations=12,
                                         lam=16, seed=seed, initial=_initial(p, seed))
    _same_search(ref, scr)


def _feasible_random_seeds(p, n=4):
    """Seeds whose three random draws all repair into the (tiny) fake's band."""
    out = []
    for seed in range(200):
        try:
            reference_start_chromosome(p, np.random.default_rng([seed, 0x1F17]),
                                       make_stages(1)[0])
        except algorithm.InfeasibleTarget:
            continue
        out.append(seed)
        if len(out) == n:
            break
    assert len(out) == n
    return out


@pytest.mark.parametrize("which", range(4))
def test_start_chromosome_equals_reference(which):
    p = make_problem(0.10, init_mode="random", init_restarts=3)
    seed = _feasible_random_seeds(p)[which]
    ref_log, new_log = [], []
    ref_ch, ref_meta = reference_start_chromosome(p, np.random.default_rng([seed, 0x1F17]),
                                                  make_stages(1, ref_log)[0])
    new_ch, new_meta = p.start_chromosome(np.random.default_rng([seed, 0x1F17]),
                                          make_stages(1, new_log)[0])
    assert ref_ch.key() == new_ch.key()
    assert ref_meta == new_meta
    assert new_log == ref_log
    # through a backend stage: one batch of three, same winner
    bk = ScrambledBackend(1, seed=seed)
    b_ch, b_meta = p.start_chromosome(np.random.default_rng([seed, 0x1F17]), bk.stage_fn(0))
    assert b_ch.key() == ref_ch.key() and b_meta == ref_meta
    assert len(bk.batches) == 1 and bk.batches[0][0] == 0
    assert bk.batches[0][1] == 3


def test_backend_failure_stops_before_acceptance():
    p = make_problem()
    seen = []
    with pytest.raises(BackendError):
        algorithm.evolve_staged(p, FailingBackend(fail_on_batch=5), [4, 1], generations=50,
                                lam=16, seed=0, initial=_initial(p, 0),
                                callback=lambda gen, *a: seen.append(gen))
    # batches 1-2 score the parent, generation 1 sends batches 3-4 (its third stage
    # is cached) and batch 5 belongs to generation 2.  That generation never reaches
    # its callback: the search stopped inside it, before ranking or acceptance.
    assert seen == [1]


def test_run_accepts_backend_and_list_identically():
    from types import SimpleNamespace

    p = make_problem()
    db = p.db
    db.path, db.build_hash, db.dims = "fake", "fake", p.dims
    cfg = SimpleNamespace(search={"budget_band_delta": 0.005, "generations": 6, "lambda": 8,
                                  "p_op_switch": 0.3, "p_cross_type": 0.3, "init": "uniform"},
                          search_hash="s", eval_hash="e")
    a = algorithm.run(cfg, db, 0.20, "hybrid", seed=3, stage_fns=make_stages(3),
                      survivors=[4, 1])
    b = algorithm.run(cfg, db, 0.20, "hybrid", seed=3, stage_fns=LocalBackend(make_stages(3)),
                      survivors=[4, 1])
    c = algorithm.run(cfg, db, 0.20, "hybrid", seed=3, stage_fns=ScrambledBackend(3, seed=1),
                      survivors=[4, 1])
    for other in (b, c):
        assert a[1].history == other[1].history
        assert a[1].best.key() == other[1].best.key()
        assert a[2]["stage_records"] == other[2]["stage_records"]
        assert a[2]["n_evals_per_stage"] == other[2]["n_evals_per_stage"]
    # static arm through a backend stage
    s1 = algorithm.run(cfg, db, 0.20, "fixed_rule", seed=0, fitness=make_stages(1)[0])
    s2 = algorithm.run(cfg, db, 0.20, "fixed_rule", seed=0,
                       fitness=ScrambledBackend(3).stage_fn(0))
    assert s1[1].best_fitness == s2[1].best_fitness


def test_entry_spec_round_trip_and_helpers():
    p = make_problem()
    ch = p.init_chromosome()
    entries = p.entries(ch)
    spec = entry_spec(entries)
    assert all(isinstance(t, tuple) and len(t) == 3 for t in spec)
    assert entries_from_spec(p.db, spec) == entries
    fns = make_stages(2)
    assert as_backend(fns).n_stages == 2
    lb = LocalBackend(fns)
    assert as_backend(lb) is lb and lb[0] is fns[0] and len(lb) == 2
    assert evaluate_many(fns[1], [entries, entries]) == [stage_value(1, entries)] * 2
    assert evaluate_many(lb.stage_fn(1), [entries]) == [stage_value(1, entries)]


def test_runtime_backend_settings_are_validated_and_unhashed():
    import json
    from pathlib import Path

    from evohybrid.config import ConfigError, load_config

    path = Path(__file__).resolve().parents[1] / "configs" / "qwen05_probe.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = load_config(raw)
    raw["runtime"] = dict(raw.get("runtime") or {}, backend="ray",
                          ray={"scheduler": "adaptive", "scheduler_alpha": 0.5, "address": "192.168.1.100:6379", "num_workers": 2,
                               "task_timeout_s": [600, 1200, 1800], "max_retries": 2})
    with_ray = load_config(raw)
    # where fitness is evaluated is not part of the search protocol
    assert with_ray.search_hash == base.search_hash
    assert with_ray.build_hash == base.build_hash and with_ray.eval_hash == base.eval_hash
    for bad in ({"ray": {"scheduler": "other"}}, {"ray": {"scheduler_alpha": 0}},
                {"backend": "mpi"}, {"ray": {"workers": 2}}, {"ray": {"num_workers": 0}},
                {"ray": {"task_timeout_s": [600, -1]}}, {"ray": {"require_same_code": "yes"}}):
        raw["runtime"] = bad
        with pytest.raises(ConfigError):
            load_config(raw)


def test_resume_grid_preserves_completed_rows(tmp_path):
    import json
    from types import SimpleNamespace
    from evohybrid import experiments, checkpoints as cp

    p = make_problem()
    db = p.db
    db.path, db.build_hash, db.dims = tmp_path, "fake", p.dims
    cfg = SimpleNamespace(search={"budget_band_delta": 0.005, "generations": 4, "lambda": 8,
                                  "p_op_switch": 0.3, "p_cross_type": 0.3, "init": "uniform",
                                  "fitness": {"batch_size": 4}},
                          search_hash="s", eval_hash="e", runtime={})
    args = experiments.parse_args(["--db", "fake", "--config", "fake", "--out-dir", str(tmp_path),
                                   "--control", str(tmp_path / "control.json")])
    fns = make_stages(3)
    resets = []

    def reset():
        resets.append(1)
        if len(resets) == 1:
            cp.atomic(args.control, {"pause": True})

    def run():
        experiments._run_grid(args, cfg, db, tmp_path, ["hybrid", "random"], [0.2], [0], {},
                              fitness=fns[0], stage_fns=fns, stage_meta={}, test_eval=None,
                              reset=reset, backend=None)

    with pytest.raises(cp.Pause):
        run()
    args.resume = True
    cp.atomic(args.control, {"pause": False})
    run()
    rows = json.loads((tmp_path / "summary.json").read_text())["rows"]
    assert [row["arm"] for row in rows] == ["hybrid", "random"]
    assert len(resets) == 2


def test_trial_extends_saved_search_with_same_initial_draws(tmp_path):
    import json
    from types import SimpleNamespace
    from evohybrid import staged_run

    p = make_problem(layers=6)
    db = p.db
    db.path, db.build_hash, db.dims = tmp_path, "fake", p.dims
    cfg = SimpleNamespace(search={"budget_band_delta": 0.005, "p_cross_type": 0.3,
                                  "init": "random", "init_restarts": 3,
                                  "fitness": {"batch_size": 4}},
                          search_hash="s", eval_hash="e", runtime={})
    stages = [dict(name=k, windows=4, context_len=8, tokens=32) for k in ("screen", "mid", "finalist")]
    blocks = dict(block_a_windows=[], block_b_windows=[], test_windows=[], checksums={})

    def trial(name, total, resume=False):
        path = tmp_path / name
        args = staged_run.parse_args(["--db", "fake", "--config", "fake", "--mode", "staged",
                                      "--no-test", "--out", str(path)])
        args.resume = resume
        fns = make_stages()
        for fn in fns:
            fn.timings = []
        staged_run._search(args, cfg, db, 0, total, 16, None, [32]*3, [4,1],
                           stages, blocks, fns, fns, None, None, None)
        return json.loads(path.read_text())

    full = trial("full.json", 5)
    earlier = trial("trial.json", 2)
    resumed = trial("trial.json", 5, resume=True)
    assert full["restart_screen_reused"] and not resumed["restart_screen_reused"]
    assert full["session_cache_hits"][0] >= 1
    assert resumed["resume_count"] == 1
    assert resumed["history"][:3] == earlier["history"]
    for key in ("init_chromosome_key", "best", "stage_records", "history", "n_evals_per_stage"):
        assert resumed[key] == full[key]
