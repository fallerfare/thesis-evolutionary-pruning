"""Distributed fitness evaluation on a Ray cluster (LAN or private VPN).

The search coordinator stays authoritative: it generates offspring, enforces the
MAC band, owns the per-stage caches, ranks with the ``(fitness, index)`` tie-break
and decides acceptance.  This module only evaluates one stage's batch of
candidates on N persistent GPU workers and returns the values **in input order,
after every one of them is complete** (see ``fitness_backend``).

Design
------
* One Ray actor per GPU (``num_gpus=1`` by default).  Each actor loads the model,
  the database and the fitness split from the **local disk of its own machine**,
  builds its own ``KLFitness`` stages once, and keeps them for the whole run.
* Before any task, every worker is checked against the coordinator: database
  ``build_hash``, configuration hashes, the stage signature (window indices,
  shapes and calibration checksums) and, unless disabled, the code revision.  A
  mismatch refuses the worker; the run does not start with inconsistent workers.
* Tasks carry only ``(block, operator, rung)`` tuples and come back as one float
  plus timing metadata.  Dispatch is dynamic: an idle worker takes the next task,
  so a faster GPU evaluates more candidates.
* Failure handling: a task that raises, outlives ``task_timeout_s``, or whose
  worker dies is retried on another worker, up to ``max_retries`` times.  A worker
  that times out is killed and retired (a timed-out evaluation cannot be
  interrupted safely); one that fails ``max_worker_failures`` tasks in a row is
  retired too.  When a task cannot be completed, :class:`BackendError` is raised
  and the search stops **before** the generation is accepted: nothing is skipped,
  no placeholder value is ever ranked.
* Each completed task is counted once.  A second result for an already completed
  task (which the dispatcher never requests) would be logged as a duplicate and
  ignored.

Cross-GPU numerics: different GPU models are not assumed to produce bitwise equal
KL values.  ``python -m evohybrid.ray_backend check`` scores the same candidates
on every worker and reports the spread; record it before quoting distributed
results (``docs/distributed/SETUP.md``).

Not implemented (documented as future work): live joining/leaving of workers,
automatic respawn of a retired worker, splitting one candidate over several
GPUs, and checkpoint/resume of the coordinator's RNG state.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import socket
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .adapters.base import BlockEntry
from .fitness_backend import BackendError, FitnessBackend, TaskResult, candidate_digest, entries_from_spec, entry_spec

DEFAULT_BUILDER = "evohybrid.ray_backend:build_qwen_worker"

# Defaults for ``runtime.ray``; every key can be overridden in the config or on the CLI.
# The keys are validated by ``config._validate_runtime`` (keep the two in step).
RAY_DEFAULTS: Dict[str, Any] = {
    "address": None,             # "auto", "192.168.1.100:6379", "100.x.y.z:6379"; None = local Ray
    "num_workers": None,         # None = one worker per GPU in the cluster
    "gpus_per_worker": 1.0,      # explicit GPU allocation per actor (1 = one actor per GPU)
    "task_timeout_s": 1800.0,    # per task, one value or one per stage
    "startup_timeout_s": 3600.0,  # model load + dense cache on every worker
    "max_retries": 2,            # extra attempts per task after the first
    "max_worker_failures": 3,    # consecutive task failures before a worker is retired
    "require_same_code": True,   # refuse workers on a different git commit / diff
    "scheduler": "legacy", "scheduler_alpha": 0.25,
    "poll_s": 1.0,
}


def ray_settings(cfg_runtime: Optional[dict], **overrides) -> dict:
    """Merge ``runtime.ray`` from the config with CLI overrides (None = keep)."""
    out = dict(RAY_DEFAULTS)
    out.update((cfg_runtime or {}).get("ray", {}) or {})
    for k, v in overrides.items():
        if v is not None:
            out[k] = v
    if out["scheduler"] not in ("legacy", "adaptive"):
        raise ValueError("unknown Ray scheduler")
    return out


# =============================================================================
# Worker side
# =============================================================================

@dataclass
class WorkerState:
    """What a builder returns: everything a worker needs to score candidates."""

    fns: List[Callable[[Sequence[BlockEntry]], float]]
    db: Any
    build_hash: str
    signature: dict
    dense_roundoff: Optional[float] = None
    info: dict = field(default_factory=dict)
    test_fn: Optional[Callable[..., dict]] = None


def _import(path: str):
    mod, _, name = path.partition(":")
    return getattr(importlib.import_module(mod), name)


def _code_state() -> dict:
    try:
        from . import provenance
        g = provenance.git_state()
        return {"commit": g.get("commit"), "dirty": g.get("dirty"),
                "worktree_sha256": g.get("worktree_sha256")}
    except Exception:  # pragma: no cover - git missing
        return {"commit": None, "dirty": None, "worktree_sha256": None}


def _gpu_info() -> dict:
    out: dict = {"cuda": False}
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            out = {"cuda": True, "gpu_name": p.name,
                   "gpu_total_gb": p.total_memory / 2 ** 30,
                   "cuda_runtime": torch.version.cuda,
                   "capability": f"{p.major}.{p.minor}"}
    except Exception:  # pragma: no cover
        pass
    out["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return out


def _peak_vram_gb() -> Optional[float]:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 2 ** 30
    except Exception:  # pragma: no cover
        pass
    return None


class FitnessWorker:
    """Body of the Ray actor (kept plain so it can be tested without Ray)."""

    def __init__(self, index: int, spec: dict):
        t0 = time.time()
        self.index = int(index)
        self.spec = spec
        self.host = socket.gethostname()
        try:
            import ray
            self.node_ip = ray.util.get_node_ip_address()
        except Exception:
            self.node_ip = None
        builder = _import(spec.get("builder") or DEFAULT_BUILDER)
        self.state: WorkerState = builder(dict(spec, worker_index=self.index))
        self.load_s = time.time() - t0
        self.n_tasks = [0] * len(self.state.fns)
        self.busy_s = 0.0
        self._check(spec)

    # -- compatibility gate ------------------------------------------------
    def _check(self, spec: dict) -> None:
        want = spec["expect"]
        problems = []
        if self.state.build_hash != want["build_hash"]:
            problems.append(f"database build_hash {self.state.build_hash[:12]} != "
                            f"coordinator {want['build_hash'][:12]}")
        if self.state.signature != want["signature"]:
            diff = sorted(k for k in set(want["signature"]) | set(self.state.signature)
                          if want["signature"].get(k) != self.state.signature.get(k))
            problems.append(f"fitness split differs from the coordinator in {diff}")
        if len(self.state.fns) != int(want["n_stages"]):
            problems.append(f"{len(self.state.fns)} stages, coordinator expects {want['n_stages']}")
        if spec.get("require_same_code", True):
            mine = _code_state()
            theirs = want.get("code") or {}
            if (mine.get("commit") != theirs.get("commit")
                    or mine.get("worktree_sha256") != theirs.get("worktree_sha256")):
                problems.append(f"code revision {mine} != coordinator {theirs} "
                                f"(check out the same commit, or set require_same_code=false)")
        if problems:
            raise RuntimeError(f"worker {self.index} on {self.host} refused: " + "; ".join(problems))

    # -- remote methods ----------------------------------------------------
    def info(self) -> dict:
        try:
            from . import evaluate as ev
            versions = ev.versions()
        except Exception:
            versions = {}
        try:
            import ray
            ray_version = ray.__version__
        except Exception:  # pragma: no cover
            ray_version = None
        return {"worker": self.index, "host": self.host, "node_ip": self.node_ip,
                "pid": os.getpid(), "gpu": _gpu_info(), "versions": versions,
                "ray": ray_version, "code": _code_state(),
                "build_hash": self.state.build_hash,
                "dense_roundoff": self.state.dense_roundoff,
                "load_s": self.load_s, **self.state.info}

    def set_fitness_batch(self, batch):
        for k, fn in enumerate(self.state.fns):
            fn.set_batch_size(batch if k == 0 else max(1, batch // 2))

    def ping(self) -> int:
        return self.index

    def evaluate(self, task_id: str, stage: int, spec) -> dict:
        entries = entries_from_spec(self.state.db, spec)
        t0 = time.perf_counter()
        value = float(self.state.fns[int(stage)](entries))
        dt = time.perf_counter() - t0
        self.n_tasks[int(stage)] += 1
        self.busy_s += dt
        return {"task_id": task_id, "fitness": value, "seconds": dt,
                "worker": self.index, "host": self.host,
                "peak_vram_gb": _peak_vram_gb()}

    def evaluate_test(self, spec, kwargs: dict) -> dict:
        if self.state.test_fn is None:
            raise RuntimeError("this worker has no test evaluation")
        entries = entries_from_spec(self.state.db, spec)
        out = self.state.test_fn(entries, **kwargs)
        out["worker"] = {"index": self.index, "host": self.host}
        return out

    def stats(self) -> dict:
        timings = {}
        for k, fn in enumerate(self.state.fns):
            t = getattr(fn, "timings", None) or []
            timings[k] = {"n_calls": getattr(fn, "n_calls", self.n_tasks[k]),
                          "sum_s": float(sum(sum(d.values()) for d in t)) if t else None}
        return {"worker": self.index, "host": self.host, "tasks_per_stage": list(self.n_tasks),
                "busy_s": self.busy_s, "peak_vram_gb": _peak_vram_gb(), "stage_timings": timings}


def build_qwen_worker(spec: dict) -> WorkerState:
    """Default builder: the same Qwen model, database and stages as a local run.

    Everything is read from this machine's disk.  ``EVOHYBRID_DB`` (set before
    ``ray start`` on that machine) overrides the database path when it differs
    from the coordinator's.
    """
    import torch

    from . import evaluate as ev
    from . import stages as stage_mod
    from .adapters import qwen as qm
    from .config import load_config
    from .database import HybridDatabase

    cfg = load_config(spec["config_raw"])
    db_path = os.environ.get("EVOHYBRID_DB") or spec["db_path"]
    db = HybridDatabase(db_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # EVOHYBRID_RAY_ALLOW_CPU=1 permits CPU workers: plumbing tests only, never thesis runs
    if os.environ.get("EVOHYBRID_RAY_ALLOW_CPU") != "1" and device != "cuda":
        raise RuntimeError(f"no CUDA device visible on {socket.gethostname()} "
                           f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
    model = qm.load_model(spec.get("model_id") or cfg.model["id"], device,
                          spec.get("dtype") or cfg.model["dtype"], cfg.model.get("revision"))
    db.check_model(model)
    compressor = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    db.preload("cpu")
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    blocks = stage_mod.fitness_blocks(cfg, tokenizer, db, int(spec["n_fitness"]))
    stage_list = stage_mod.stage_tensors(blocks["splits"], spec["schedule"])
    fns = stage_mod.make_stage_fns(cfg, model, compressor, db, stage_list,
                                   chunk_tokens=spec.get("chunk_tokens"),
                                   fitness_batch=spec.get("fitness_batch"))
    stored_test = db.load_calibration().get("test")
    rebuilt_test = blocks["splits"]["test"]

    def test_fn(entries, *, context_len: int, batch_size: int, source: str = "stored") -> dict:
        ids = stored_test if source == "stored" else rebuilt_test
        try:
            return ev.evaluate_test(model, compressor, entries, ids, db=db,
                                    context_len=context_len, batch_size=batch_size)
        finally:
            compressor.set_dense()

    return WorkerState(fns=list(fns), db=db, build_hash=db.build_hash,
                       signature=stage_mod.stage_signature(stage_list, blocks),
                       dense_roundoff=fns[0].dense_roundoff,
                       info={"db_path": str(db_path), "device": device},
                       test_fn=test_fn)


# =============================================================================
# Coordinator side
# =============================================================================

@dataclass
class _Slot:
    index: int
    actor: Any
    alive: bool = True
    busy: bool = False
    consecutive_failures: int = 0
    last_dispatch: int = 0
    info: dict = field(default_factory=dict)
    retired_reason: Optional[str] = None


@dataclass
class _Task:
    pos: int
    task_id: str
    spec: tuple
    attempts: int = 0
    tried: set = field(default_factory=set)
    errors: list = field(default_factory=list)


class RayBackend(FitnessBackend):
    """N persistent GPU workers on a Ray cluster, stage barriers on the coordinator."""

    name = "ray"

    def __init__(self, *, worker_spec: dict, n_stages: int, settings: Optional[dict] = None,
                 ray_init_kwargs: Optional[dict] = None, log: Callable[[str], None] = print):
        import ray

        self.ray = ray
        self.settings = ray_settings(None, **(settings or {}))
        self._n_stages = int(n_stages)
        self.log = log
        self.task_log: List[dict] = []
        self.failures: List[dict] = []
        self.n_batches = 0
        self.n_duplicates = 0
        self._dispatch_seq = 0
        self._closed = False
        if not ray.is_initialized():
            addr = self.settings.get("address")
            ray.init(address=addr, **(ray_init_kwargs or {}))
        self.cluster = {"resources": ray.cluster_resources(),
                        "nodes": [{"node_ip": n.get("NodeManagerAddress"),
                                   "alive": n.get("Alive"),
                                   "resources": n.get("Resources")} for n in ray.nodes()]}
        gpw = float(self.settings["gpus_per_worker"])
        n = self.settings.get("num_workers")
        if n is None:
            n_gpu = float(self.cluster["resources"].get("GPU", 0.0))
            if gpw <= 0:
                raise BackendError("num_workers is required when gpus_per_worker is 0")
            n = int(math.floor(n_gpu / gpw + 1e-9))
        n = int(n)
        if n < 1:
            raise BackendError(f"the Ray cluster has no GPU for a worker "
                               f"(resources {self.cluster['resources']}); start workers with GPUs "
                               f"or set runtime.ray.num_workers")
        spec = dict(worker_spec)
        from .dispatch import Estimates
        self.estimates = Estimates(self.settings["scheduler_alpha"])
        self.phase = "search"
        self.session = 0
        self.chunk_tokens = spec.get("chunk_tokens")
        self.calibration = []
        self.workload = {k: spec.get(k) for k in ("schedule", "model_id", "dtype", "chunk_tokens")}
        self.workload.update({k: spec.get("expect", {}).get(k)
                              for k in ("build_hash", "signature", "search_hash")})
        self.fitness_batch = spec.get("fitness_batch")
        spec["require_same_code"] = bool(self.settings.get("require_same_code", True))
        spec.setdefault("expect", {})["n_stages"] = self._n_stages
        actor_cls = ray.remote(FitnessWorker).options(num_gpus=gpw, max_concurrency=1,
                                                      max_restarts=0)
        self.log(f"[ray] starting {n} worker(s), {gpw:g} GPU each, on "
                 f"{len(self.cluster['nodes'])} node(s)")
        self.slots = [_Slot(i, actor_cls.remote(i, spec)) for i in range(n)]
        refs = {s.actor.info.remote(): s for s in self.slots}
        deadline = time.time() + float(self.settings["startup_timeout_s"])
        errors = []
        pending = list(refs)
        while pending:
            ready, pending = ray.wait(pending, num_returns=1,
                                      timeout=max(0.0, deadline - time.time()))
            if not ready:
                errors.append(f"{len(pending)} worker(s) not ready after "
                              f"{self.settings['startup_timeout_s']} s (not enough free GPUs, "
                              f"or model loading is stuck)")
                break
            slot = refs[ready[0]]
            try:
                slot.info = ray.get(ready[0])
                g = slot.info.get("gpu", {})
                self.log(f"[ray] worker {slot.index}: {slot.info.get('host')} "
                         f"{g.get('gpu_name', 'no GPU')} ready in {slot.info.get('load_s', 0):.0f}s "
                         f"(dense round-off {slot.info.get('dense_roundoff')})")
            except Exception as exc:  # incompatible or failed worker
                errors.append(_short(exc))
        if errors:
            self.close()
            raise BackendError("distributed workers could not start:\n  " + "\n  ".join(errors))

    # -- interface -----------------------------------------------------------
    @property
    def n_stages(self) -> int:
        return self._n_stages

    @property
    def dense_roundoff(self) -> Optional[float]:
        vals = [s.info.get("dense_roundoff") for s in self.slots if s.info]
        return vals[0] if vals else None

    def _timeout(self, stage: int) -> float:
        t = self.settings["task_timeout_s"]
        if isinstance(t, (list, tuple)):
            return float(t[min(stage, len(t) - 1)])
        return float(t)

    def _retire(self, slot: _Slot, reason: str, kill: bool) -> None:
        if not slot.alive:
            return
        slot.alive = False
        slot.busy = False
        slot.retired_reason = reason
        self.log(f"[ray] retiring worker {slot.index} ({slot.info.get('host')}): {reason}")
        self.failures.append({"event": "worker_retired", "worker": slot.index,
                              "host": slot.info.get("host"), "reason": reason,
                              "time": time.time()})
        if kill:
            try:
                self.ray.kill(slot.actor, no_restart=True)
            except Exception:
                pass

    def alive_workers(self) -> int:
        return sum(1 for s in self.slots if s.alive)

    def evaluate(self, stage: int, batch: Sequence[Sequence[BlockEntry]]) -> List[TaskResult]:
        ray = self.ray
        if self._closed:
            raise BackendError("backend is closed")
        stage = int(stage)
        self.n_batches += 1
        bno = self.n_batches
        from .dispatch import legacy_makespan, plan
        started = time.time()
        offset = len(self.task_log)
        policy = self.settings["scheduler"]
        predictions = {}
        live = [s.index for s in self.slots if s.alive]
        if not live and batch:
            raise BackendError("no live workers remain")
        costs = self.estimates.costs(live, stage)
        calibrated = any((i, stage) in self.estimates.samples for i in live)
        specs = [entry_spec(e) for e in batch]
        # dedup identical candidates inside the batch: evaluate once, fan out
        uniq: Dict[tuple, int] = {}
        tasks: List[_Task] = []
        for spec in specs:
            if spec not in uniq:
                uniq[spec] = len(tasks)
                tasks.append(_Task(len(tasks), f"b{bno}.s{stage}.t{len(tasks)}", spec))
        results: Dict[int, TaskResult] = {}
        estimated = None
        if calibrated and policy == "adaptive":
            estimated = plan(costs, {}, len(tasks))[1]
        elif calibrated:
            order = [s.index for s in sorted(self.slots, key=lambda s: s.last_dispatch) if s.alive]
            estimated = legacy_makespan(costs, order, len(tasks))
        queue = deque(tasks)
        inflight: Dict[Any, tuple] = {}
        max_attempts = 1 + int(self.settings["max_retries"])
        timeout = self._timeout(stage)
        poll = float(self.settings["poll_s"])

        def fail_task(task: _Task, slot: _Slot, why: str) -> None:
            task.errors.append({"worker": slot.index, "host": slot.info.get("host"), "error": why})
            self.failures.append({"event": "task_failed", "task_id": task.task_id, "stage": stage,
                                  "worker": slot.index, "host": slot.info.get("host"),
                                  "attempt": task.attempts, "error": why, "time": time.time()})
            self.task_log.append({"batch": bno, "stage": stage, "task_id": task.task_id,
                                  "worker": slot.index, "host": slot.info.get("host"),
                                  "candidate": candidate_digest(task.spec), "phase": self.phase,
                                  "scheduler": policy, "session": self.session,
                                  "attempt": task.attempts, "status": "failed", "error": why})
            if task.attempts >= max_attempts:
                self._abort(inflight)
                raise BackendError(f"task {task.task_id} (stage {stage + 1}) failed "
                                   f"{task.attempts} time(s); refusing to advance the search. "
                                   f"Errors: {task.errors}")
            queue.appendleft(task)

        while queue or inflight:
            # dispatch: next task to an idle worker, preferring one that has not failed it
            # longest-idle worker first, so load spreads over every GPU; a faster
            # GPU simply comes back idle more often and takes more tasks
            idle = sorted((s for s in self.slots if s.alive and not s.busy),
                          key=lambda s: s.last_dispatch)
            if queue and idle and policy == "adaptive" and not queue[0].tried:
                live = [s.index for s in self.slots if s.alive]
                costs = self.estimates.costs(live, stage)
                now = time.time()
                remaining = {s.index: max(0, costs[s.index] - (now - t))
                             for _, s, t in inflight.values()}
                # Replan only the tail. Earlier tasks keep all workers busy.
                if len(queue) <= 2 * len(live):
                    assigned, _ = plan(costs, remaining, len(queue))
                    idle = [s for s in idle if s.index in assigned]
                idle.sort(key=lambda s: costs[s.index])
            while queue and idle:
                task = queue.popleft()
                pick = next((s for s in idle if s.index not in task.tried), idle[0])
                idle.remove(pick)
                predictions[task.pos] = (costs.get(pick.index) if calibrated else
                                         self.estimates.samples.get((pick.index, stage)))
                task.attempts += 1
                task.tried.add(pick.index)
                pick.busy = True
                self._dispatch_seq += 1
                pick.last_dispatch = self._dispatch_seq
                ref = pick.actor.evaluate.remote(task.task_id, stage, task.spec)
                inflight[ref] = (task, pick, time.time())
            if not inflight:
                if queue and self.alive_workers() == 0:
                    raise BackendError("no live workers remain; the search cannot advance "
                                       f"(failures: {self.failures[-5:]})")
                continue
            ready, _ = ray.wait(list(inflight), num_returns=1, timeout=poll)
            for ref in ready:
                task, slot, t_sub = inflight.pop(ref)
                slot.busy = False
                try:
                    out = ray.get(ref)
                except Exception as exc:
                    why = _short(exc)
                    if _is_actor_death(exc):
                        self._retire(slot, f"worker died: {why}", kill=False)
                    else:
                        slot.consecutive_failures += 1
                        if slot.consecutive_failures >= int(self.settings["max_worker_failures"]):
                            self._retire(slot, f"{slot.consecutive_failures} consecutive failures",
                                         kill=True)
                    fail_task(task, slot, why)
                    continue
                if out["task_id"] != task.task_id or out["worker"] != slot.index:
                    self._abort(inflight)
                    raise BackendError("worker returned mismatched task identity")
                self.estimates.observe(slot.index, stage, float(out["seconds"]))
                slot.consecutive_failures = 0
                if task.pos in results:  # never requested twice; guard anyway
                    self.n_duplicates += 1
                    continue
                results[task.pos] = TaskResult(float(out["fitness"]), float(out["seconds"]),
                                               f"{out.get('host')}#{out.get('worker')}",
                                               task.attempts)
                self.task_log.append({"batch": bno, "stage": stage, "task_id": task.task_id,
                                      "worker": slot.index, "host": out.get("host"),
                                      "attempt": task.attempts, "status": "ok",
                                      "candidate": candidate_digest(task.spec),
                                      "scheduler": policy, "phase": self.phase, "session": self.session,
                                      "gpu": (slot.info.get("gpu") or {}).get("gpu_name"),
                                      "batch_size": self.fitness_batch, "chunk_tokens": self.chunk_tokens,
                                      "predicted_s": predictions[task.pos], "queue_s": t_sub - started,
                                      "fitness": float(out["fitness"]),
                                      "seconds": float(out["seconds"]),
                                      "wall_s": time.time() - t_sub,
                                      "peak_vram_gb": out.get("peak_vram_gb")})
            # timeouts: the evaluation cannot be interrupted, so the worker is retired
            now = time.time()
            for ref, (task, slot, t_sub) in list(inflight.items()):
                if now - t_sub > timeout:
                    inflight.pop(ref)
                    self._retire(slot, f"task {task.task_id} exceeded {timeout:.0f} s", kill=True)
                    fail_task(task, slot, f"timeout after {timeout:.0f} s")
            if (queue or inflight) and self.alive_workers() == 0:
                self._abort(inflight)
                raise BackendError("all workers have been retired; the search cannot advance "
                                   f"(failures: {self.failures[-5:]})")

        if len(results) != len(tasks):  # pragma: no cover - loop invariant
            raise BackendError(f"{len(tasks) - len(results)} task(s) missing at the barrier")
        elapsed = time.time() - started
        for row in self.task_log[offset:]:
            row.update(makespan_s=elapsed, estimated_s=estimated)
        return [results[uniq[spec]] for spec in specs]

    def _abort(self, inflight: dict) -> None:
        for ref in list(inflight):
            try:
                self.ray.cancel(ref)
            except Exception:
                pass
        inflight.clear()
        for s in self.slots:
            s.busy = False

    # -- extras ----------------------------------------------------------------
    def evaluate_test(self, entries: Sequence[BlockEntry], **kwargs) -> dict:
        """Held-out test evaluation of one allocation on the first live worker."""
        slot = next((s for s in self.slots if s.alive), None)
        if slot is None:
            raise BackendError("no live worker for the test evaluation")
        return self.ray.get(slot.actor.evaluate_test.remote(entry_spec(entries), kwargs))

    def evaluate_on_every_worker(self, stage: int, entries: Sequence[BlockEntry]) -> List[dict]:
        """Score one candidate on each live worker (cross-GPU consistency check)."""
        spec = entry_spec(entries)
        refs = [(s, s.actor.evaluate.remote(f"xcheck.s{stage}.w{s.index}", int(stage), spec))
                for s in self.slots if s.alive]
        return [dict(self.ray.get(r), gpu=s.info.get("gpu", {}).get("gpu_name")) for s, r in refs]

    def worker_stats(self) -> List[dict]:
        out = []
        for s in self.slots:
            if not s.alive:
                out.append({"worker": s.index, "retired": s.retired_reason})
                continue
            try:
                out.append(self.ray.get(s.actor.stats.remote(), timeout=60))
            except Exception as exc:
                out.append({"worker": s.index, "error": _short(exc)})
        return out

    def load_calibration(self, path):
        """Import timing only. Never transfer check fitness into a search."""
        from .dispatch import calibration_samples
        with open(path, encoding="utf8") as f:
            report = json.load(f)
        for i, k, seconds in calibration_samples(report, self.describe()):
            self.estimates.observe(i, k, seconds)
            self.calibration.append(dict(worker=i, stage=k, seconds=seconds))
        self.log(f"[ray] imported {len(self.calibration)} stage timings from {path}")

    def set_fitness_batch(self, batch):
        if batch == self.fitness_batch:
            return
        self.ray.get([s.actor.set_fitness_batch.remote(batch) for s in self.slots if s.alive])
        self.estimates.reset()
        self.calibration.clear()
        self.fitness_batch = batch
        self.log(f"[ray] fitness batch changed to {batch} screen / {max(1, batch // 2)} streamed")

    def pop_task_log(self) -> List[dict]:
        log, self.task_log = self.task_log, []
        return log

    def describe(self) -> dict:
        from .dispatch import summary
        return {"backend": self.name, "n_stages": self.n_stages,
                "performance": summary(self.task_log),
                "workload": dict(self.workload, fitness_batch=self.fitness_batch),
                "calibration": list(self.calibration),
                "settings": {k: v for k, v in self.settings.items()},
                "cluster": self.cluster,
                "workers": [dict(s.info, alive=s.alive, retired=s.retired_reason)
                            for s in self.slots],
                "n_batches": self.n_batches, "n_duplicates": self.n_duplicates,
                "failures": list(self.failures)}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for s in getattr(self, "slots", []):
            try:
                self.ray.kill(s.actor, no_restart=True)
            except Exception:
                pass


def _short(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return " | ".join(lines[-3:])[:800]


def _is_actor_death(exc: BaseException) -> bool:
    names = {c.__name__ for c in type(exc).__mro__}
    return bool(names & {"RayActorError", "ActorDiedError", "ActorUnavailableError",
                         "WorkerCrashedError", "NodeDiedError"})


# =============================================================================
# Construction from a config (used by the CLIs)
# =============================================================================

def coordinator_expectations(cfg, db, stage_list, blocks_meta) -> dict:
    """What every worker must reproduce before it may score a candidate."""
    from . import stages as stage_mod
    return {"build_hash": db.build_hash, "search_hash": cfg.search_hash,
            "eval_hash": cfg.eval_hash,
            "signature": stage_mod.stage_signature(stage_list, blocks_meta),
            "code": _code_state()}


def make_ray_backend(cfg, db, stage_list, blocks_meta, *, schedule, n_fitness: int,
                     chunk_tokens: Optional[int] = None, fitness_batch=None, model_id: Optional[str] = None,
                     dtype: Optional[str] = None, settings: Optional[dict] = None,
                     builder: Optional[str] = None, log: Callable[[str], None] = print
                     ) -> RayBackend:
    spec = {"builder": builder or DEFAULT_BUILDER,
            "config_raw": json.loads(json.dumps(cfg.raw)),
            "db_path": str(db.path),
            "schedule": [int(s) for s in schedule],
            "n_fitness": int(n_fitness),
            "chunk_tokens": chunk_tokens, "fitness_batch": fitness_batch,
            "model_id": model_id, "dtype": dtype,
            "expect": coordinator_expectations(cfg, db, stage_list, blocks_meta)}
    return RayBackend(worker_spec=spec, n_stages=len(stage_list), settings=settings, log=log)


def coordinator_stages(cfg, db, n_fitness: int, schedule):
    """The coordinator's own view of the stages (CPU only: tokenizer + split rebuild).

    The coordinator never loads the model in Ray mode, so it can share a GPU
    machine with a worker without competing for VRAM.
    """
    from . import stages as stage_mod
    from .adapters import qwen as qm
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    blocks_meta = stage_mod.fitness_blocks(cfg, tokenizer, db, int(n_fitness))
    stage_list = stage_mod.stage_tensors(blocks_meta["splits"], schedule)
    return stage_list, blocks_meta


def check_flat_matches_screen(cfg, stage_list) -> None:
    """In Ray mode the start chromosome is scored on stage 1, not on a separate flat object.

    That is the same computation only if the configured flat fitness sample is
    the screening block (32 x 256 in the frozen schedule); refuse otherwise.
    """
    n = int(cfg.search["fitness"]["n_seqs"])
    L = int(cfg.search["fitness"]["context_len"])
    s0 = stage_list[0]
    if (n, L) != (int(s0["windows"]), int(s0["context_len"])):
        raise SystemExit(f"search.fitness is {n}x{L} but the screening stage is "
                         f"{s0['windows']}x{s0['context_len']}; the Ray backend scores the start "
                         f"chromosome on the screening stage, so the two must match")


# =============================================================================
# `python -m evohybrid.ray_backend check`: connectivity, compatibility, numerics
# =============================================================================

def _check_main(argv=None) -> int:
    from . import algorithm
    from . import stages as stage_mod
    from .config import load_config
    from .database import HybridDatabase

    ap = argparse.ArgumentParser(description="Check a Ray cluster for distributed EvoHybrid search: "
                                             "start one worker per GPU, verify artifacts, and score "
                                             "the same candidates on every worker.")
    ap.add_argument("cmd", choices=("check",))
    ap.add_argument("--config", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--address", default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--target", type=float, default=0.2)
    ap.add_argument("--n-fitness", type=int, default=192)
    ap.add_argument("--chunk-tokens", type=int, default=None)
    ap.add_argument("--fitness-batch", type=int, choices=(1, 2, 4))
    ap.add_argument("--stages", default="0,1,2", help="stage indices to cross-check")
    ap.add_argument("--allow-code-mismatch", action="store_true")
    ap.add_argument("--out", default=None, help="write the report as JSON")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    db = HybridDatabase(args.db)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database")
    settings = ray_settings(cfg.runtime, address=args.address, num_workers=args.num_workers,
                            require_same_code=(False if args.allow_code_mismatch else None))
    schedule = list(stage_mod.DEFAULT_SCHEDULE)
    stage_list, blocks_meta = coordinator_stages(cfg, db, args.n_fitness, schedule)
    backend = make_ray_backend(cfg, db, stage_list, blocks_meta, schedule=schedule,
                               n_fitness=args.n_fitness, chunk_tokens=args.chunk_tokens,
                               settings=settings, fitness_batch=args.fitness_batch or cfg.search["fitness"]["batch_size"])
    report: dict = {"backend": None, "candidates": []}
    try:
        problem = algorithm.build_problem(cfg, db, float(args.target), "hybrid")
        cands = {"dense": problem.dense_chromosome(),
                 "uniform_fixed_rule": problem.uniform_allocation("fixed_rule")}
        for name, ch in cands.items():
            for k in [int(x) for x in args.stages.split(",") if x.strip()]:
                rows = backend.evaluate_on_every_worker(k, problem.entries(ch))
                vals = [r["fitness"] for r in rows]
                spread = max(vals) - min(vals)
                rel = spread / max(abs(min(vals)), 1e-30)
                print(f"{name:20s} stage {k + 1}: " + ", ".join(
                    f"w{r['worker']}({r['gpu']})={r['fitness']:.6g} [{r['seconds']:.1f}s]"
                    for r in rows) + f"  spread {spread:.3e} (rel {rel:.3e})")
                report["candidates"].append({"candidate": name, "stage": k + 1, "rows": rows,
                                             "spread": spread, "relative_spread": rel})
        report["backend"] = backend.describe()
        report["worker_stats"] = backend.worker_stats()
    finally:
        backend.close()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(_check_main())
    except BackendError as exc:
        traceback.print_exc()
        raise SystemExit(f"cluster check failed: {exc}")
