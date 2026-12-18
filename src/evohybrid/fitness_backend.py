"""Fitness-evaluation backends: where a batch of candidates is scored.

The search coordinator (``algorithm.evolve_staged``, ``algorithm.random_search_staged``
and ``SearchProblem.start_chromosome``) owns everything that decides the search:
mutation, the MAC band, the per-stage caches, ranking with the ``(fitness, index)``
tie-break, and the accept rule.  A backend only turns a list of candidates into a
list of fitness values for one stage, and returns them **in the order they were
given**, after all of them are complete (a stage barrier).  Completion order can
therefore never reach ranking or selection.

Two backends exist:

* :class:`LocalBackend` -- the stage functions on this process, evaluated one at a
  time in list order.  This is the original single-GPU path; it calls the same
  ``KLFitness`` objects in the same order as before, so results are identical
  (``tests/test_fitness_backend.py`` checks this against a frozen copy of the
  pre-backend search loop).
* ``ray_backend.RayBackend`` -- one persistent worker per GPU on a Ray cluster
  (LAN or private VPN).  Optional; see ``docs/distributed/SETUP.md``.

Candidates cross the backend boundary as :func:`entry_spec` tuples
``(block, operator, rung)``: a few hundred bytes, never tensors.  Each worker
resolves them against its own local copy of the database.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from .adapters.base import BlockEntry

FitnessFn = Callable[[Sequence[BlockEntry]], float]
EntrySpec = Tuple[Tuple[str, str, int], ...]

BACKENDS = ("local", "ray")


class BackendError(RuntimeError):
    """A required evaluation could not be completed; the search must not advance."""


@dataclass
class TaskResult:
    """One completed evaluation.  ``seconds`` is the evaluation time on the worker."""

    fitness: float
    seconds: float
    worker: str = "local"
    attempts: int = 1


def entry_spec(entries: Sequence[BlockEntry]) -> EntrySpec:
    """The wire form of a candidate: one ``(block, operator, rung)`` per block."""
    return tuple((str(e.block), str(e.operator), int(e.rung)) for e in entries)


def entries_from_spec(db, spec: EntrySpec) -> List[BlockEntry]:
    """Resolve a wire candidate against a (local) database."""
    return [db.entry(block, op, int(rung)) for block, op, rung in spec]


class FitnessBackend:
    """Evaluate batches of candidates for one fitness stage at a time.

    Subclasses implement :meth:`evaluate`.  A backend must

    * return exactly one :class:`TaskResult` per input, in input order;
    * return only after every input is complete, or raise :class:`BackendError`
      (never a partial list, never a placeholder value);
    * leave deduplication of *distinct* chromosomes to the caller: the search
      caches are keyed by chromosome and stay on the coordinator.
    """

    name = "abstract"

    @property
    def n_stages(self) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def evaluate(self, stage: int, batch: Sequence[Sequence[BlockEntry]]) -> List[TaskResult]:
        raise NotImplementedError  # pragma: no cover - interface

    def stage_fn(self, stage: int) -> "StageFn":
        """A single-candidate callable for ``stage`` (static arms, final scoring)."""
        return StageFn(self, stage)

    @property
    def dense_roundoff(self) -> Optional[float]:
        return None

    def describe(self) -> dict:
        return {"backend": self.name, "n_stages": self.n_stages}

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class StageFn:
    """``fitness(entries) -> float`` view of one backend stage.

    It also offers ``evaluate_many`` so :func:`evaluate_many` can send a whole
    list as one batch (used by ``start_chromosome`` for the random restarts).
    """

    def __init__(self, backend: FitnessBackend, stage: int):
        self.backend, self.stage = backend, int(stage)

    def __call__(self, entries: Sequence[BlockEntry]) -> float:
        return float(self.backend.evaluate(self.stage, [entries])[0].fitness)

    def evaluate_many(self, batch: Sequence[Sequence[BlockEntry]]) -> List[float]:
        return [float(r.fitness) for r in self.backend.evaluate(self.stage, batch)]

    @property
    def dense_roundoff(self) -> Optional[float]:
        return self.backend.dense_roundoff


def evaluate_many(fn: FitnessFn, batch: Sequence[Sequence[BlockEntry]]) -> List[float]:
    """Evaluate a list with ``fn``: one backend batch if it supports it, else in order.

    For a plain callable (the local ``KLFitness``) this is exactly the old loop
    ``[float(fn(e)) for e in batch]``.
    """
    many = getattr(fn, "evaluate_many", None)
    if many is not None:
        return [float(v) for v in many(batch)]
    return [float(fn(e)) for e in batch]


class LocalBackend(FitnessBackend):
    """The stage functions of this process, evaluated sequentially in list order.

    It is also a sequence of its stage functions (``backend[0]``, ``len(backend)``)
    so code written against the former ``list[KLFitness]`` keeps working.
    """

    name = "local"

    def __init__(self, stage_fns: Sequence[FitnessFn], worker: str = "local"):
        if len(stage_fns) < 1:
            raise ValueError("a backend needs at least one stage")
        self.fns = list(stage_fns)
        self.worker = worker
        self.n_tasks = [0] * len(self.fns)

    @property
    def n_stages(self) -> int:
        return len(self.fns)

    def __len__(self) -> int:
        return len(self.fns)

    def __getitem__(self, i):
        return self.fns[i]

    def __iter__(self):
        return iter(self.fns)

    def evaluate(self, stage: int, batch: Sequence[Sequence[BlockEntry]]) -> List[TaskResult]:
        fn = self.fns[stage]
        out = []
        for entries in batch:
            t0 = time.perf_counter()
            value = float(fn(entries))
            out.append(TaskResult(value, time.perf_counter() - t0, self.worker))
            self.n_tasks[stage] += 1
        return out

    @property
    def dense_roundoff(self) -> Optional[float]:
        return getattr(self.fns[0], "dense_roundoff", None)

    def describe(self) -> dict:
        return {"backend": self.name, "n_stages": self.n_stages,
                "tasks_per_stage": list(self.n_tasks)}


def as_backend(stages) -> FitnessBackend:
    """Accept a backend or a plain sequence of stage functions."""
    if isinstance(stages, FitnessBackend):
        return stages
    return LocalBackend(list(stages))


def candidate_digest(spec: EntrySpec) -> str:
    """Stable ordered (block, operator, rung) identifier within a database."""
    import hashlib
    return hashlib.sha256(repr(spec).encode()).hexdigest()
