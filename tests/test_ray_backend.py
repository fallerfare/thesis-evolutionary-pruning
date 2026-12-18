"""Ray backend on a local CPU-only Ray instance, with injected worker failures.

These tests start a real (single-machine) Ray runtime with CPU workers that
evaluate the synthetic fitness of ``_fake_search.py``.  They check the parts of
the distributed backend that do not need a GPU: the compatibility gate, dynamic
dispatch, stage barriers, deduplication, retries, timeouts, worker retirement
and the safe abort.  A real multi-GPU, multi-machine run is not covered here
(see ``docs/distributed/SETUP.md``, "Validation").

Skipped when Ray is not installed (``pip install -e ".[ray]"``).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

ray = pytest.importorskip("ray")

from _fake_search import make_problem, make_stages  # noqa: E402
from _reference_search import reference_evolve_staged  # noqa: E402

from evohybrid import algorithm  # noqa: E402
from evohybrid.fitness_backend import BackendError  # noqa: E402
from evohybrid.ray_backend import RayBackend, _code_state  # noqa: E402

HERE = Path(__file__).resolve().parent
LAYERS = 6  # large enough that most offspring are new, so every worker gets tasks
SRC = HERE.parent / "src"


@pytest.fixture(scope="module", autouse=True)
def local_ray():
    if ray.is_initialized():
        ray.shutdown()
    ray.init(num_cpus=8, num_gpus=0, include_dashboard=False, log_to_driver=False,
             runtime_env={"env_vars": {"PYTHONPATH": os.pathsep.join([str(SRC), str(HERE)])}})
    yield
    ray.shutdown()


def backend(n_workers=3, fake=None, **settings):
    spec = {"builder": "_fake_ray_worker:build_fake_worker",
            "expect": {"build_hash": "fake-build", "signature": {"fake": True},
                       "code": _code_state()},
            "fake": dict(fake or {}, layers=LAYERS)}
    s = {"num_workers": n_workers, "gpus_per_worker": 0, "task_timeout_s": 20.0,
         "poll_s": 0.02, "startup_timeout_s": 120.0, "max_retries": 2}
    s.update(settings)
    return RayBackend(worker_spec=spec, n_stages=3, settings=s, log=lambda *_: None)


def _initial(p, seed):
    return p.init_chromosome(rng=np.random.default_rng([seed, 0x1F17]))


def _assert_same(ref, out):
    assert out["result"].history == ref["result"].history
    assert out["result"].best.key() == ref["result"].best.key()
    assert out["records"] == ref["records"]
    assert out["n_evals_per_stage"] == ref["n_evals_per_stage"]


@pytest.mark.parametrize("policy", ["legacy", "adaptive"])
def test_distributed_search_equals_local_reference(policy, monkeypatch):
    p = make_problem(layers=LAYERS)
    trace = []
    mutate = p.mutate

    def traced(parent, rng):
        child, counts = mutate(parent, rng)
        trace.append((parent.key(), child.key(), rng.bit_generator.state))
        return child, counts

    monkeypatch.setattr(p, "mutate", traced)
    ref = reference_evolve_staged(p, make_stages(3), [4, 1], generations=12, lam=16, seed=2,
                                  initial=_initial(p, 2))
    expected, trace = trace, []
    with backend(3, scheduler=policy, fake={"fail": {"delay_worker": 0, "delay_s": 0.02}}) as bk:
        out = algorithm.evolve_staged(p, bk, [4, 1], generations=12, lam=16, seed=2,
                                      initial=_initial(p, 2))
        log = bk.pop_task_log()
        desc = bk.describe()
    _assert_same(ref, out)
    assert trace == expected and trace
    ok = [r for r in log if r["status"] == "ok"]
    assert len(ok) == sum(out["n_evals_per_stage"])
    assert len({r["task_id"] for r in ok}) == len(ok)          # every task counted once
    assert len({r["worker"] for r in ok}) >= 2                   # work was spread
    assert desc["n_duplicates"] == 0 and not desc["failures"]
    assert all(w["alive"] for w in desc["workers"])


def test_batch_dedup_and_order():
    p = make_problem(layers=LAYERS)
    a, b = p.entries(p.init_chromosome()), p.entries(p.dense_chromosome())
    with backend(2) as bk:
        res = bk.evaluate(0, [a, b, a, a, b])
        log = bk.pop_task_log()
    vals = [r.fitness for r in res]
    assert vals[0] == vals[2] == vals[3] and vals[1] == vals[4]
    assert len([r for r in log if r["status"] == "ok"]) == 2     # identical candidates run once


@pytest.mark.parametrize("policy", ["legacy", "adaptive"])
def test_worker_death_is_retried_elsewhere(policy):
    p = make_problem(layers=LAYERS)
    ref = reference_evolve_staged(p, make_stages(3), [4, 1], generations=8, lam=16, seed=5,
                                  initial=_initial(p, 5))
    with backend(3, scheduler=policy, fake={"fail": {"worker": 1, "after": 1, "mode": "die"}}) as bk:
        out = algorithm.evolve_staged(p, bk, [4, 1], generations=8, lam=16, seed=5,
                                      initial=_initial(p, 5))
        desc = bk.describe()
    _assert_same(ref, out)
    assert bk.alive_workers() == 2
    assert any(f["event"] == "worker_retired" and f["worker"] == 1 for f in desc["failures"])


def test_timeout_retires_worker_and_retries():
    p = make_problem(layers=LAYERS)
    ref = reference_evolve_staged(p, make_stages(3), [4, 1], generations=6, lam=16, seed=1,
                                  initial=_initial(p, 1))
    with backend(3, fake={"fail": {"worker": 0, "after": 1, "mode": "hang"}},
                 task_timeout_s=2.0) as bk:
        out = algorithm.evolve_staged(p, bk, [4, 1], generations=6, lam=16, seed=1,
                                      initial=_initial(p, 1))
        desc = bk.describe()
    _assert_same(ref, out)
    assert any("exceeded" in (f.get("reason") or "") for f in desc["failures"])


def test_transient_error_is_retried():
    p = make_problem(layers=LAYERS)
    ref = reference_evolve_staged(p, make_stages(3), [4, 1], generations=6, lam=16, seed=3,
                                  initial=_initial(p, 3))
    with backend(3, fake={"fail": {"worker": 2, "after": 1, "mode": "raise"}},
                 max_worker_failures=2) as bk:
        out = algorithm.evolve_staged(p, bk, [4, 1], generations=6, lam=16, seed=3,
                                      initial=_initial(p, 3))
        desc = bk.describe()
    _assert_same(ref, out)
    assert any(f["event"] == "task_failed" for f in desc["failures"])


def test_unrecoverable_failure_aborts_before_acceptance():
    p = make_problem(layers=LAYERS)
    seen = []
    with backend(2, fake={"fail": {"worker": "all", "after": 2, "mode": "raise"}},
                 max_retries=1, max_worker_failures=10) as bk:
        with pytest.raises(BackendError):
            algorithm.evolve_staged(p, bk, [4, 1], generations=20, lam=16, seed=0,
                                    initial=_initial(p, 0),
                                    callback=lambda gen, *a: seen.append(gen))
    assert len(seen) < 20  # stopped inside a generation, never skipped past it


def test_incompatible_worker_is_refused_at_startup():
    with pytest.raises(BackendError, match="build_hash"):
        backend(2, fake={"bad_hash_worker": 1})


def test_code_mismatch_is_refused_unless_allowed():
    spec = {"builder": "_fake_ray_worker:build_fake_worker",
            "expect": {"build_hash": "fake-build", "signature": {"fake": True},
                       "code": {"commit": "0" * 40, "worktree_sha256": None}},
            "fake": {"layers": LAYERS}}
    s = {"num_workers": 1, "gpus_per_worker": 0, "poll_s": 0.02, "startup_timeout_s": 120.0}
    with pytest.raises(BackendError, match="code revision"):
        RayBackend(worker_spec=spec, n_stages=3, settings=s, log=lambda *_: None)
    bk = RayBackend(worker_spec=spec, n_stages=3, settings=dict(s, require_same_code=False),
                    log=lambda *_: None)
    bk.close()


def test_test_eval_and_cross_check_helpers():
    p = make_problem(layers=LAYERS)
    e = p.entries(p.init_chromosome())
    with backend(2) as bk:
        rows = bk.evaluate_on_every_worker(1, e)
        test = bk.evaluate_test(e, context_len=8, batch_size=1)
        stats = bk.worker_stats()
    assert len(rows) == 2 and rows[0]["fitness"] == rows[1]["fitness"]
    assert test["context_len"] == 8 and "worker" in test
    assert len(stats) == 2
