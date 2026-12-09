#!/usr/bin/env python3
"""
Angle 2: Hybrid Operator-Choice Database (EvoHybrid-SLM) on Qwen2.5-0.5B
========================================================================

Follows the DarwinLM Research Companion, Angle 2:

  * Database entries per sub-module: A = OBS structured pruning,
    B = whitened (SVD-LLM style) SVD, C = dense.
  * MAC-equivalent level spacing: level L means "MAC reduction = L * step"
    for EVERY sub-module and EVERY operator.  The level grid is shared; the
    operator parameters (channels kept / SVD rank) are derived per sub-module
    from its own (d_out, d_in).
  * (1 + lambda) ES, lambda = 16, 200 generations, 1-3 level-switch mutations
    per offspring (Poisson(2) clipped to [1, 3]), mutations only within the same
    block type, elitist selection, one-shot fitness (no fine-tuning in the loop).

What changed relative to the demo version
-----------------------------------------
  * The synthetic layers / proxy fitness are gone.  The search now runs on the
    real Qwen2.5-0.5B: the fitness is the one-shot KL(dense || compressed) on
    held-out calibration sequences (qwen_model.KLFitness).
  * The database is built ONCE by `database.py` and stored on disk
    (safetensors + manifest.json).  This file only reads it.
  * The operator numerics (OBS pruning, whitened SVD) moved to `database.py`
    and now run in torch (GPU) on the model's real Hessians.
  * The search core below (grid, ladder, SearchProblem, evolve) is unchanged,
    except that `evolve` accepts an optional per-generation callback.

Scope (Phase 1): down_proj and o_proj get {prune, svd, dense}, q_proj gets
{prune, dense}; k/v (and gate/up) are not searched.  The MAC budget therefore
refers to the searched modules, not to the whole network.

Usage
-----
    python database.py build --model Qwen/Qwen2.5-0.5B --out qwen_db     # once
    python algorithm.py --db qwen_db --target 0.30                       # search
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Operator codes stored in the chromosome's `ops` gene.
DENSE, PRUNE, SVD = 0, 1, 2
OP_NAMES = {DENSE: "dense", PRUNE: "prune", SVD: "svd"}
OP_CODES = {"dense": DENSE, "prune": PRUNE, "svd": SVD}


# =============================================================================
# Data structures
# =============================================================================

@dataclass(frozen=True)
class ModuleSpec:
    """One searchable sub-module (a linear layer W in R^{d_out x d_in})."""
    name: str
    block_type: str                       # 'mlp' or 'attention'
    d_out: int
    d_in: int
    allowed_ops: Tuple[str, ...] = ("prune", "svd")   # dense is always implicit
    default_op: str = "prune"             # used by the uniform initialisation

    @property
    def base_macs(self) -> int:
        return self.d_out * self.d_in

    @property
    def budget_group(self) -> Tuple[str, int, int]:
        """Modules in one group have identical MAC weight and block type, so a
        +1 / -1 level swap between them preserves the budget exactly."""
        return (self.block_type, self.d_out, self.d_in)


@dataclass
class DBEntry:
    """One database entry: module x operator x MAC level.

    The heavy payload (pruned weights + kept-channel indices, or SVD factors)
    lives on disk and is fetched with `HybridDatabase.payload(...)`; `payload`
    here stays None.  `proxy_error` is the layer-wise relative output error
    ||(W - W_hat) X||^2 / ||W X||^2 measured on held-out activations at build
    time (a diagnostic / cheap surrogate, NOT the model-level KL)."""
    module: str
    operator: str
    level: int
    nominal_reduction: float      # level * step (the ladder value)
    actual_macs: int              # integer MACs after rounding channels / rank
    base_macs: int
    param: int                    # channels kept (prune), rank (svd), d_in (dense)
    proxy_error: float = 0.0
    payload: Optional[object] = None

    @property
    def actual_reduction(self) -> float:
        return 1.0 - self.actual_macs / self.base_macs


@dataclass
class Chromosome:
    levels: np.ndarray            # (N,) int  - level index per module (0 = dense)
    ops: np.ndarray               # (N,) int8 - PRUNE / SVD, forced to DENSE at level 0

    def key(self) -> bytes:
        return self.levels.astype(np.int16).tobytes() + self.ops.astype(np.int8).tobytes()

    def copy(self) -> "Chromosome":
        return Chromosome(self.levels.copy(), self.ops.copy())


# A fitness function receives the chosen DBEntry per module (module order) and
# returns a scalar to MINIMISE.  The real one is qwen_model.KLFitness: it builds
# the compressed model from the entries, runs the held-out calibration
# sequences and returns KL(dense || compressed).
FitnessFn = Callable[[Sequence[DBEntry]], float]


# =============================================================================
# MAC ladder (shared grid of MAC-reduction levels)
# =============================================================================

@dataclass(frozen=True)
class LevelGrid:
    step: float = 0.05            # MAC reduction per level
    max_level: int = 18           # 18 * 0.05 = 90%

    def __post_init__(self):
        # Spec: adjacent levels must differ by <= 10% MAC reduction.
        if self.step > 0.10 + 1e-12:
            raise ValueError("Ladder gap > 10%: use a finer step (spec: insert intermediate levels).")

    def reduction(self, level: int) -> float:
        return level * self.step

    def level_for(self, target: float) -> int:
        lvl = int(round(target / self.step))
        if abs(lvl * self.step - target) > 1e-9:
            warnings.warn(f"Target {target:.4f} is not on the grid (step {self.step}); "
                          f"snapped to {lvl * self.step:.4f}.")
        if not 0 <= lvl <= self.max_level:
            raise ValueError("Target outside ladder range.")
        return lvl


def pruning_params(spec: ModuleSpec, reduction: float) -> Tuple[int, int]:
    """Return (channels_kept, macs) for structured pruning at a MAC reduction.
    Removing a fraction s of input channels (or output channels / heads) scales
    MACs linearly: MACs = (1 - s) * d_out * d_in."""
    n_removed = int(round(reduction * spec.d_in))
    n_removed = min(n_removed, spec.d_in - 1)
    n_keep = spec.d_in - n_removed
    return n_keep, spec.d_out * n_keep


def svd_params(spec: ModuleSpec, reduction: float) -> Tuple[int, int]:
    """Return (rank, macs) so that r (d_out + d_in) <= (1 - reduction) d_out d_in.
    The rank is floored, so the realised reduction is >= the nominal one."""
    r = int(np.floor((1.0 - reduction) * spec.d_out * spec.d_in / (spec.d_out + spec.d_in)))
    r = max(1, min(r, min(spec.d_out, spec.d_in)))
    return r, r * (spec.d_out + spec.d_in)


def build_module_ladder(spec: ModuleSpec, grid: LevelGrid) -> Dict[Tuple[str, int], DBEntry]:
    """Per-module ladder: {(operator, level): DBEntry}.  Level 0 is dense only."""
    entries: Dict[Tuple[str, int], DBEntry] = {}
    entries[("dense", 0)] = DBEntry(spec.name, "dense", 0, 0.0, spec.base_macs,
                                    spec.base_macs, spec.d_in)
    for lvl in range(1, grid.max_level + 1):
        red = grid.reduction(lvl)
        if "prune" in spec.allowed_ops:
            keep, macs = pruning_params(spec, red)
            entries[("prune", lvl)] = DBEntry(spec.name, "prune", lvl, red, macs,
                                              spec.base_macs, keep)
        if "svd" in spec.allowed_ops:
            r, macs = svd_params(spec, red)
            entries[("svd", lvl)] = DBEntry(spec.name, "svd", lvl, red, macs,
                                            spec.base_macs, r)
    return entries


# =============================================================================
# Search problem
# =============================================================================

class SearchProblem:
    """Binds modules, databases, the budget and the operator filter together."""

    def __init__(self, specs: Sequence[ModuleSpec],
                 dbs: Sequence[Dict[Tuple[str, int], DBEntry]],
                 grid: LevelGrid, target_reduction: float,
                 operator_filter: Optional[Sequence[str]] = None,
                 p_op_switch: float = 0.3):
        self.specs, self.dbs, self.grid = list(specs), list(dbs), grid
        self.N = len(specs)
        self.target_level = grid.level_for(target_reduction)
        self.p_op_switch = p_op_switch

        # Allowed (non-dense) operators per module, after the optional filter
        # (used for the prune-only / SVD-only baselines).  If the filter would
        # leave a module with nothing, fall back to its own allowed set.
        self.allowed: List[List[int]] = []
        for s in specs:
            ops = [o for o in s.allowed_ops if operator_filter is None or o in operator_filter]
            if not ops:
                ops = list(s.allowed_ops)
            self.allowed.append([OP_CODES[o] for o in ops])

        # Budget (exact, integer): sum_i base_macs_i * level_i is invariant.
        self.weights = np.array([s.base_macs for s in specs], dtype=np.int64)
        self.budget_units = int(self.weights.sum()) * self.target_level

        # Mutation groups: modules sharing (block_type, d_out, d_in).
        groups: Dict[Tuple, List[int]] = {}
        for i, s in enumerate(specs):
            groups.setdefault(s.budget_group, []).append(i)
        self.groups = [np.array(g) for g in groups.values() if len(g) >= 2]
        if not self.groups:
            raise ValueError("Need at least two same-shaped modules in one block type to mutate.")

    # -- helpers ------------------------------------------------------------
    def weighted_levels(self, ch: Chromosome) -> int:
        return int((self.weights * ch.levels).sum())

    def check_budget(self, ch: Chromosome) -> None:
        assert self.weighted_levels(ch) == self.budget_units, "budget drift"

    def entries(self, ch: Chromosome) -> List[DBEntry]:
        return [self.dbs[i][(OP_NAMES[int(ch.ops[i])], int(ch.levels[i]))]
                if ch.levels[i] > 0 else self.dbs[i][("dense", 0)]
                for i in range(self.N)]

    def realised_reduction(self, ch: Chromosome) -> float:
        es = self.entries(ch)
        return 1.0 - sum(e.actual_macs for e in es) / sum(e.base_macs for e in es)

    # -- initialisation: uniform level, default operator per block type -----
    def init_chromosome(self) -> Chromosome:
        levels = np.full(self.N, self.target_level, dtype=np.int64)
        ops = np.zeros(self.N, dtype=np.int8)
        for i, s in enumerate(self.specs):
            if self.target_level == 0:
                continue
            want = OP_CODES[s.default_op]
            ops[i] = want if want in self.allowed[i] else self.allowed[i][0]
        ch = Chromosome(levels, ops)
        self.check_budget(ch)
        return ch

    # -- mutation: level switch, one up / one down inside a block type ------
    def _pick_op(self, i: int, level: int, current: int, rng) -> int:
        if level == 0:
            return DENSE
        if current in self.allowed[i] and rng.random() > self.p_op_switch:
            return current
        return int(rng.choice(self.allowed[i]))

    def mutate(self, parent: Chromosome, rng: np.random.Generator) -> Chromosome:
        child = parent.copy()
        k = int(np.clip(rng.poisson(2), 1, 3))
        done, attempts = 0, 0
        while done < k and attempts < 50:
            attempts += 1
            grp = self.groups[rng.integers(len(self.groups))]
            a, b = rng.choice(grp, size=2, replace=False)
            if child.levels[a] >= self.grid.max_level or child.levels[b] <= 0:
                continue
            child.levels[a] += 1       # more compression
            child.levels[b] -= 1       # less compression (same MAC weight -> exact)
            child.ops[a] = self._pick_op(a, child.levels[a], child.ops[a], rng)
            child.ops[b] = self._pick_op(b, child.levels[b], child.ops[b], rng)
            done += 1
        self.check_budget(child)
        return child


# =============================================================================
# (1 + lambda) evolutionary search
# =============================================================================

@dataclass
class SearchResult:
    best: Chromosome
    best_fitness: float
    history: List[float]
    n_unique_evals: int
    generations_run: int


def evolve(problem: SearchProblem, fitness_fn: FitnessFn,
           generations: int = 200, lam: int = 16, seed: int = 0,
           patience: Optional[int] = None, log_every: int = 0,
           callback: Optional[Callable[[int, Chromosome, float, List[float], int], None]] = None
           ) -> SearchResult:
    """`callback(gen, parent, parent_fitness, history, n_unique_evals)` is invoked
    after every generation (used for checkpointing long runs).  `n_unique_evals`
    is the same counter that the log and the final SearchResult report."""
    rng = np.random.default_rng(seed)
    cache: Dict[bytes, float] = {}
    t0 = time.time()

    def fit(ch: Chromosome) -> float:
        k = ch.key()
        if k not in cache:
            cache[k] = float(fitness_fn(problem.entries(ch)))
        return cache[k]

    parent = problem.init_chromosome()
    parent_fit = fit(parent)
    history = [parent_fit]
    stale = 0
    if log_every:
        print(f"  gen   0  fitness {parent_fit:.5f}  (uniform start)")

    gen = 0
    for gen in range(1, generations + 1):
        kids = [problem.mutate(parent, rng) for _ in range(lam)]
        kid_fits = [fit(c) for c in kids]
        j = int(np.argmin(kid_fits))
        if kid_fits[j] <= parent_fit:          # elitist: never accept a worse parent
            improved = kid_fits[j] < parent_fit - 1e-12
            parent, parent_fit = kids[j], kid_fits[j]
            stale = 0 if improved else stale + 1
        else:
            stale += 1
        history.append(parent_fit)
        if log_every and (gen == 1 or gen % log_every == 0):
            print(f"  gen {gen:3d}  fitness {parent_fit:.5f}  "
                  f"({len(cache)} unique evals, {time.time() - t0:.0f}s)", flush=True)
        if callback is not None:
            callback(gen, parent, parent_fit, history, len(cache))
        if patience is not None and stale >= patience:
            break

    problem.check_budget(parent)
    return SearchResult(parent, parent_fit, history, len(cache), gen)


# =============================================================================
# Helpers to persist / re-apply a search result
# =============================================================================

def entries_from_result(result, db) -> List[DBEntry]:
    """Turn a saved search result (dict or path to the JSON) back into the list
    of database entries, one per module, ready for ModelCompressor.apply()."""
    if isinstance(result, (str, os.PathLike)):
        with open(result) as f:
            result = json.load(f)
    best = result["best"]
    names = [s.name for s in db.specs]
    if best["modules"] != names:
        raise ValueError("Result and database describe different modules "
                         "(were they built with the same --layers / model?).")
    out = []
    for i, (lvl, op) in enumerate(zip(best["levels"], best["operators"])):
        out.append(db.ladders[i][("dense", 0)] if int(lvl) == 0
                   else db.ladders[i][(op, int(lvl))])
    return out


def result_to_dict(problem: SearchProblem, res: SearchResult, meta: dict,
                   status: str = "done") -> dict:
    ents = problem.entries(res.best)
    return {
        "status": status,
        **meta,
        "generations_run": res.generations_run,
        "n_unique_evals": res.n_unique_evals,
        "best": {
            "fitness": res.best_fitness,
            "realised_mac_reduction": problem.realised_reduction(res.best),
            "modules": [s.name for s in problem.specs],
            "levels": [int(x) for x in res.best.levels],
            "operators": [OP_NAMES[int(x)] for x in res.best.ops],
            "params": [int(e.param) for e in ents],
        },
        "history": res.history,
    }


def _allocation_table(problem: SearchProblem, ch: Chromosome) -> str:
    """Compact per-layer view of an allocation, e.g.  L3 | svd@7 | prune@4 | prune@6."""
    ents = problem.entries(ch)
    rows: Dict[str, Dict[str, str]] = {}
    kinds: List[str] = []
    for s, e in zip(problem.specs, ents):
        layer, _, kind = s.name.partition(".")
        if kind not in kinds:
            kinds.append(kind)
        rows.setdefault(layer, {})[kind] = "dense" if e.level == 0 else f"{e.operator}@{e.level}"
    head = f"  {'layer':6s}" + "".join(f"{k:>12s}" for k in kinds)
    lines = [head]
    for layer, d in rows.items():
        lines.append(f"  {layer:6s}" + "".join(f"{d.get(k, '-'):>12s}" for k in kinds))
    return "\n".join(lines)


# =============================================================================
# Command line: run the search on Qwen2.5-0.5B using a database built on disk
# =============================================================================

OPERATOR_FILTERS = {"hybrid": None, "prune": ("prune",), "svd": ("svd",)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="EvoHybrid-SLM search on Qwen2.5-0.5B (reads a database made by database.py).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--db", required=True, help="database directory created by `database.py build`")
    ap.add_argument("--target", type=float, default=0.30,
                    help="MAC reduction over the searched modules (must lie on the level grid)")
    ap.add_argument("--generations", type=int, default=200)
    ap.add_argument("--lam", type=int, default=16, help="offspring per generation (lambda)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strategy", choices=list(OPERATOR_FILTERS), default="hybrid",
                    help="hybrid = prune+svd+dense; prune / svd = single-operator baselines")
    ap.add_argument("--fitness", choices=["kl", "proxy"], default="kl",
                    help="kl = one-shot KL(dense||compressed) on held-out sequences (the real method); "
                         "proxy = sum of stored layer-wise errors (very fast, rough sanity check only)")
    ap.add_argument("--p-op-switch", type=float, default=0.3,
                    help="probability that a mutation re-draws the operator of a touched module")
    ap.add_argument("--patience", type=int, default=None, help="stop after this many generations without improvement")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--out", default="search_result.json", help="result JSON (also used for checkpoints)")
    ap.add_argument("--checkpoint-every", type=int, default=10, help="rewrite --out every N generations (0 = off)")
    # model / devices
    ap.add_argument("--model", default=None, help="override the model id/path stored in the database")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--db-device", default=None,
                    help="where to keep database payloads: a device name, or 'lazy' to read from disk "
                         "on every swap (default: same as --device)")
    # fitness data
    ap.add_argument("--eval-seqs", type=int, default=32, help="held-out sequences used by the KL fitness")
    ap.add_argument("--eval-seq-len", type=int, default=256, help="tokens per evaluation sequence (<= build seq-len)")
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--cache-device", default=None,
                    help="where to keep the dense reference log-probs (default: same as --device; use cpu to save VRAM)")
    # final report
    ap.add_argument("--no-final-eval", action="store_true", help="skip the perplexity report at the end")
    ap.add_argument("--test-batch-size", type=int, default=4)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # Imported here (not at module top) so that the search core above stays
    # importable without torch, and to avoid a circular import: both modules
    # import the data structures defined in this file.
    import torch
    from .database import HybridDatabase
    from . import qwen_model as qm

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    db = HybridDatabase(args.db)
    print(db.summary())

    problem = SearchProblem(db.specs, db.ladders, db.grid, args.target,
                            operator_filter=OPERATOR_FILTERS[args.strategy],
                            p_op_switch=args.p_op_switch)
    print(f"\nTarget MAC reduction {args.target:.0%} (level {problem.target_level}) over "
          f"{problem.N} modules | strategy={args.strategy} | fitness={args.fitness} | "
          f"lambda={args.lam} | generations={args.generations} | seed={args.seed}")

    need_model = args.fitness == "kl" or not args.no_final_eval
    model = compressor = calib = None
    if need_model:
        model_id = args.model or db.manifest["model_id"]
        print(f"Loading {model_id} ({args.dtype}) on {device} ...")
        model = qm.load_model(model_id, device, args.dtype)
        db.check_model(model)
        compressor = qm.ModelCompressor(model, db.specs, db.hf_paths)
        if args.db_device != "lazy":
            db.preload(args.db_device or device)
        calib = db.load_calibration()

    if args.fitness == "kl":
        n = min(args.eval_seqs, calib["eval"].shape[0])
        L = min(args.eval_seq_len, calib["eval"].shape[1])
        fitness_fn = qm.KLFitness(model, compressor, db, calib["eval"][:n, :L],
                                  batch_size=args.eval_batch_size,
                                  cache_device=args.cache_device or device)
        print(f"KL fitness on {n} held-out sequences x {L} tokens "
              f"(cache noise floor at dense config: {fitness_fn.noise_floor:.2e})")
    else:
        def fitness_fn(entries: Sequence[DBEntry]) -> float:
            return float(sum(e.proxy_error for e in entries))

    meta = {
        "model_id": args.model or db.manifest["model_id"], "database": os.path.abspath(args.db),
        "target_mac_reduction": args.target, "strategy": args.strategy, "fitness": args.fitness,
        "seed": args.seed, "lambda": args.lam, "generations": args.generations,
        "p_op_switch": args.p_op_switch,
    }

    def checkpoint(gen, parent, parent_fit, history, n_unique_evals):
        if args.checkpoint_every and gen % args.checkpoint_every == 0:
            partial = SearchResult(parent, parent_fit, history, n_unique_evals, gen)
            with open(args.out, "w") as f:
                json.dump(result_to_dict(problem, partial, meta, status="running"), f, indent=2)

    print("\nSearching ...")
    t0 = time.time()
    res = evolve(problem, fitness_fn, generations=args.generations, lam=args.lam, seed=args.seed,
                 patience=args.patience, log_every=args.log_every, callback=checkpoint)
    elapsed = time.time() - t0

    uniform = problem.init_chromosome()
    uniform_fit = res.history[0]
    print(f"\nDone in {elapsed:.0f}s | {res.n_unique_evals} unique evaluations "
          f"({res.n_unique_evals / max(elapsed, 1e-9):.2f}/s) | generations run: {res.generations_run}")
    print(f"Fitness ({args.fitness}): uniform start {uniform_fit:.5f}  ->  best {res.best_fitness:.5f}")
    print(f"Realised MAC reduction: uniform {problem.realised_reduction(uniform):.2%}, "
          f"best {problem.realised_reduction(res.best):.2%}")
    print("\nBest allocation:")
    print(_allocation_table(problem, res.best))

    out = result_to_dict(problem, res, meta, status="done")
    out["uniform"] = {
        "fitness": uniform_fit,
        "realised_mac_reduction": problem.realised_reduction(uniform),
        "levels": [int(x) for x in uniform.levels],
        "operators": [OP_NAMES[int(x)] for x in uniform.ops],
    }
    out["elapsed_seconds"] = elapsed

    if not args.no_final_eval:
        print("\nFinal check: perplexity on held-out test windows")
        dense = [lad[("dense", 0)] for lad in db.ladders]
        rows = {}
        for name, entries in [("dense", dense),
                              ("uniform start", problem.entries(uniform)),
                              ("search best", problem.entries(res.best))]:
            compressor.apply(entries, db)
            rows[name] = qm.perplexity(model, calib["test"], args.test_batch_size)
            print(f"  {name:14s} perplexity {rows[name]:9.3f}")
        out["test_perplexity"] = rows
        compressor.set_dense()

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
