"""Frozen copy of the pre-backend search loops (commit 9767e21), for regression tests only.

``tests/test_fitness_backend.py`` runs these next to the current code and asserts
that the backend refactor changed nothing: same history, same best allocation,
same stage records, same evaluation counts and the same order of fitness calls.
Do not edit these functions to follow later changes of ``algorithm.py``; they
are the reference the refactor is measured against.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from evohybrid.algorithm import Chromosome, SearchProblem, SearchResult

FitnessFn = Callable


def reference_start_chromosome(problem: SearchProblem, rng, fitness=None):
    self = problem
    if self.init_mode != "random" or self.init_restarts <= 1 or fitness is None:
        return self.init_chromosome(rng=rng), {"init": self.init_mode,
                                               "init_restarts": 1, "init_fitness": None}
    best, best_fit = None, float("inf")
    for _ in range(self.init_restarts):
        ch = self.random_allocation(rng)
        f = float(fitness(self.entries(ch)))
        if best is None or f < best_fit:
            best, best_fit = ch, f
    assert best is not None
    return best, {"init": "random", "init_restarts": self.init_restarts,
                  "init_fitness": best_fit}


def reference_evolve_staged(problem: SearchProblem, stages: Sequence[FitnessFn], survivors: Sequence[int],
                  *, generations: int = 200, lam: int = 16, seed: int = 0,
                  patience: Optional[int] = None, log_every: int = 0,
                  callback: Optional[Callable] = None,
                  initial: Optional[Chromosome] = None) -> dict:
    """(1+lambda) search under a multi-fidelity fitness schedule.

    ``stages`` is ordered by increasing fidelity; ``survivors[k]`` is how many
    candidates are kept out of stage ``k`` (so ``len(survivors) ==
    len(stages) - 1`` and the last stage only needs its winner).  The final
    stage holds the parent-versus-finalist comparison.  Mutation, budget
    feasibility and the accept rule (``kid < parent - 1e-12``) are identical to
    :func:`evolve`, so a one-stage schedule reproduces it exactly.

    Every stage keeps its own cache keyed by chromosome, so a chromosome
    re-evaluated at a higher fidelity does not lose its cheaper number and the
    parent is not re-measured at the final stage until it changes.  The return
    value is a dict: the :class:`SearchResult` plus the per-generation record of
    stage-1 ranking, survivors, finalist and the accept decision.
    """
    if len(stages) < 1:
        raise ValueError("a staged search needs at least one stage")
    if len(survivors) != len(stages) - 1:
        raise ValueError("survivors must have one entry per stage transition")
    rng = np.random.default_rng(seed)
    caches: List[Dict[bytes, float]] = [{} for _ in stages]
    n_evals = [0] * len(stages)
    eval_seconds: List[float] = []
    mutation_counts = {"level": 0, "operator": 0, "cross_type": 0}
    last = len(stages) - 1

    def fit(k: int, ch: Chromosome) -> float:
        key = ch.key()
        if key not in caches[k]:
            t0 = time.perf_counter()
            caches[k][key] = float(stages[k](problem.entries(ch)))
            eval_seconds.append(time.perf_counter() - t0)
            n_evals[k] += 1
        return caches[k][key]

    parent = initial.copy() if initial is not None else problem.init_chromosome()
    parent_fit = fit(last, parent)
    if last > 0:
        # the screening number is needed every generation to say what the flat
        # 8K search would have decided about this same pair
        fit(0, parent)
    history = [parent_fit]
    stale = 0
    records: List[dict] = []
    t0 = time.time()
    if log_every:
        print(f"  gen   0  fitness {parent_fit:.5f}  (initial parent, stage {last + 1})")

    gen = 0
    for gen in range(1, generations + 1):
        kids = []
        for _ in range(lam):
            child, _mc = problem.mutate(parent, rng)
            for k, v in _mc.items():
                mutation_counts[k] += v
            kids.append(child)
        cand = list(range(len(kids)))
        cur = cand
        stage_rows = []
        for k in range(0, last + 1):
            fk = {i: fit(k, kids[i]) for i in cur}
            n_keep = survivors[k] if k < len(survivors) else 1
            cur = sorted(cur, key=lambda i: (fk[i], i))[:n_keep]
            stage_rows.append({"stage": k + 1, "n_candidates": len(fk),
                               "best": fk[cur[0]], "kept": [int(i) for i in cur]})
        finalist = cur[0]
        fin_fit = caches[last][kids[finalist].key()]
        # screening-fidelity numbers for the same pair, so the record shows what a
        # flat 8K search would have decided at this generation
        parent_screen = caches[0].get(parent.key())
        finalist_screen = caches[0].get(kids[finalist].key())
        prev_fit = parent_fit
        # E16: the same strict 1e-12 margin as `evolve`, so a one-stage schedule
        # still reproduces the flat search exactly.
        accepted = fin_fit < prev_fit - 1e-12
        if accepted:
            parent, parent_fit = kids[finalist], fin_fit
            stale = 0
        else:
            stale += 1
        history.append(parent_fit)
        records.append({"generation": gen, "stages": stage_rows,
                        "finalist": int(finalist), "finalist_fitness": fin_fit,
                        "parent_fitness": prev_fit, "accepted": bool(accepted),
                        "improved": bool(accepted), "stale": stale,
                        "finalist_fitness_screen": finalist_screen,
                        "parent_fitness_screen": parent_screen,
                        "screen_would_accept": (None if parent_screen is None
                                                or finalist_screen is None
                                                else bool(finalist_screen < parent_screen - 1e-12))})
        if log_every and (gen == 1 or gen % log_every == 0):
            print(f"  gen {gen:3d}  fitness {parent_fit:.5f}  "
                  f"({sum(n_evals)} evals {n_evals}, {time.time() - t0:.0f}s)", flush=True)
        if callback is not None:
            callback(gen, parent, parent_fit, history)
        if patience is not None and stale >= patience:
            break

    if not problem.feasible(parent):
        raise AssertionError("best chromosome left the budget band")
    res = SearchResult(parent, parent_fit, history, int(sum(n_evals)), gen, eval_seconds,
                       dict(mutation_counts))
    return {"result": res, "records": records, "n_evals_per_stage": n_evals,
            "stages": len(stages), "survivors": list(survivors)}


def reference_random_search_staged(problem: SearchProblem, stages: Sequence[FitnessFn], *,
                         generations: int = 200, lam: int = 16, seed: int = 0,
                         initial: Optional[Chromosome] = None, log_every: int = 0) -> dict:
    """No-selection control under the same staged schedule as `evolve_staged`.

    Every child is screened at the first fidelity exactly as `random_search`
    screens it, and the parent of every child is the *initial* allocation — so
    nothing the search learns can steer the next generation.  The single best
    screening draw of the whole run is then escalated through the remaining
    fidelities once, after the last generation, and that final value is the arm's
    reported fitness.  The escalation cannot influence selection because it
    happens after selection has finished; without it, the random arm would be the
    only comparator reported at a different fidelity from the arms it is
    compared against.

    Returns the same envelope as `evolve_staged`, so `run` can serialise either.
    """
    if len(stages) < 1:
        raise ValueError("random_search_staged needs at least one stage")
    rng = np.random.default_rng(seed)
    caches: List[Dict[bytes, float]] = [dict() for _ in stages]
    eval_seconds: List[float] = []
    n_evals = [0] * len(stages)

    def fit(k: int, ch: Chromosome) -> float:
        key = ch.key()
        if key not in caches[k]:
            t0 = time.perf_counter()
            caches[k][key] = float(stages[k](problem.entries(ch)))
            eval_seconds.append(time.perf_counter() - t0)
            n_evals[k] += 1
        return caches[k][key]

    base = initial.copy() if initial is not None else problem.init_chromosome()
    base_screen = fit(0, base)
    best, best_screen = base, base_screen
    history = [best_screen]
    mutation_counts = {"level": 0, "operator": 0, "cross_type": 0}
    records = []
    for gen in range(1, generations + 1):
        for _ in range(lam):
            child, mc = problem.mutate(base, rng)
            for k, v in mc.items():
                mutation_counts[k] += v
            f = fit(0, child)
            if f < best_screen:
                best, best_screen = child, f
        history.append(best_screen)
        records.append({"generation": gen, "best_screen": best_screen,
                        "screen_evals": n_evals[0]})
        if log_every and (gen == 1 or gen % log_every == 0):
            print(f"  random gen {gen:3d}  best screen {best_screen:.5f} "
                  f"({n_evals[0]} screen evals)", flush=True)

    escalated = {0: best_screen}
    final = best_screen
    for k in range(1, len(stages)):
        final = fit(k, best)
        escalated[k] = final
    res = SearchResult(best, final, history, int(sum(n_evals)), generations, eval_seconds,
                       dict(mutation_counts))
    return {"result": res, "records": records, "n_evals_per_stage": n_evals,
            "stages": len(stages), "escalated_fitness": escalated,
            "survivors": []}
