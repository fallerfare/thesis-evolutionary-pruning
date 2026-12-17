"""Block-level (1+lambda) evolutionary search with a two-sided MAC band.

The chromosome has one ``(operator, rung)`` gene per searchable block: one
attention block (q+o) and one MLP block (gate+up+down) per decoder layer.  Level
switches swap rungs inside one block type; a cross-type move raises one block
type and lowers the other, with the band repair absorbing the remainder, so the
attention/MLP MAC split is a searched quantity (E11, R10).  Operator switches
change the operator at the same rung and are counted separately.  Every accepted
allocation stays inside

    B_lo(R) <= lm_head + sum(actual_block_macs) <= B(R).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import contract
from .adapters.base import BlockEntry, BlockSpec

DENSE, PRUNE, SVD = 0, 1, 2
OP_NAMES = {DENSE: "dense", PRUNE: "prune", SVD: "svd"}
OP_CODES = {"dense": DENSE, "prune": PRUNE, "svd": SVD}
FitnessFn = Callable[[Sequence[BlockEntry]], float]
INIT_MODES = {"uniform", "fixed", "random"}
CROSS_TYPE_MODES = {"one_rung", "matched"}
CROSS_ADJUST_MODES = {"rung", "k", "reject"}
# Bumped when the *search* code changes behaviour without a configuration change.
# `search_hash` is the configuration hash only, so this is what a run record uses
# to say which mutation produced it (see provenance.git_state for the commit).
SEARCH_CODE_VERSION = 3
# Operator-assignment rules for the *unsearched* arms and for any block that a
# mutation or the band repair raises out of the dense state.  These are declared
# rules only: no rule may read a measured error, so the search's only objective
# is the model-level KL fitness.  "proxy" was retired for that reason -- it
# ranked operators by a local reconstruction error that is not comparable across
# operators (see docs/audit/probes/out/probe_22_operator_local_errors.json).
OPERATOR_RULES = {"prune", "svd", "fixed_rule", "alternate"}


class InfeasibleTarget(RuntimeError):
    """No allocation of this database can reach the requested band."""

    def __init__(self, target: float, nearest_whole: float, nearest_cost: int, band: tuple[int, int]):
        self.target, self.nearest_whole, self.nearest_cost, self.band = target, nearest_whole, nearest_cost, band
        super().__init__(f"target {target:.4f} is infeasible: nearest realized whole-model reduction "
                         f"{nearest_whole:.4f} (cost {nearest_cost:,}, band {band[0]:,}..{band[1]:,})")


@dataclass
class Chromosome:
    rungs: np.ndarray
    ops: np.ndarray

    def key(self) -> bytes:
        return self.rungs.astype(np.int16).tobytes() + self.ops.astype(np.int8).tobytes()

    def copy(self) -> "Chromosome":
        return Chromosome(self.rungs.copy(), self.ops.copy())


@dataclass
class SearchResult:
    best: Chromosome
    best_fitness: float
    history: List[float]
    n_unique_evals: int
    generations_run: int
    eval_seconds: List[float] = field(default_factory=list)
    mutation_counts: Dict[str, int] = field(default_factory=dict)
    generation_records: List[dict] = field(default_factory=list)
    cross_stats: Dict[str, object] = field(default_factory=dict)


# =============================================================================
# Search problem
# =============================================================================

class SearchProblem:
    def __init__(self, blocks: Sequence[BlockSpec], db, target: float, band_delta: float,
                 operator_filter: Optional[Sequence[str]] = None, p_op_switch: float = 0.3,
                 p_cross_type: float = 0.3,
                 fixed_operators: Optional[Dict[str, str]] = None,
                 repair: bool = True, operator_rule: str = "alternate",
                 init_mode: str = "uniform", init_restarts: int = 1,
                 dims: contract.ModelDims | None = None,
                 cross_type: str = "one_rung", cross_adjust: str = "rung"):
        self.blocks = list(blocks)
        self.db = db
        self.target = float(target)
        self.band_delta = float(band_delta)
        dims = dims if dims is not None else getattr(db, "dims", None)
        if dims is None:
            raise ValueError("SearchProblem needs the model geometry: pass dims= or use a "
                             "database whose manifest records model_dims")
        self.dims = dims
        self.N = len(self.blocks)
        self.p_op_switch = float(p_op_switch)
        if not 0.0 <= float(p_cross_type) <= 1.0:
            raise ValueError(f"p_cross_type must be in [0, 1]; got {p_cross_type}")
        self.p_cross_type = float(p_cross_type)
        if cross_type not in CROSS_TYPE_MODES:
            raise ValueError(f"cross_type must be one of {sorted(CROSS_TYPE_MODES)}; "
                             f"got {cross_type!r}")
        self.cross_type = str(cross_type)
        if cross_adjust not in CROSS_ADJUST_MODES:
            raise ValueError(f"cross_adjust must be one of {sorted(CROSS_ADJUST_MODES)}; "
                             f"got {cross_adjust!r}")
        self.cross_adjust = str(cross_adjust)
        self.repair = bool(repair)
        if operator_rule not in OPERATOR_RULES:
            raise ValueError(f"operator_rule must be one of {sorted(OPERATOR_RULES)}; "
                             f"got {operator_rule!r}")
        self.operator_rule = operator_rule
        if init_mode not in INIT_MODES:
            raise ValueError(f"init_mode must be one of {sorted(INIT_MODES)}")
        self.init_mode = init_mode
        self.init_restarts = max(1, int(init_restarts))
        self.last_repair_moves = 0
        self.last_rho = None
        self.last_initial = None
        self.last_cross_info: Optional[dict] = None
        self.last_mutation_info: Optional[dict] = None
        self.cross_stats = self._new_cross_stats()

        self.allowed: List[List[int]] = []
        for b in self.blocks:
            if fixed_operators is not None and b.block_type in fixed_operators:
                ops = [OP_CODES[fixed_operators[b.block_type]]]
            else:
                ops = [OP_CODES[o] for o in db.allowed(b.name)]
                if operator_filter is not None:
                    ops = [o for o in ops if OP_NAMES[o] in operator_filter] or ops
            self.allowed.append(sorted(set(ops)))

        self.budget_hi = contract.budget_whole(self.target, dims)
        self.budget_lo = contract.budget_band(self.target, self.band_delta, dims)[0]
        self.budget_blocks = contract.budget_blocks(self.target, dims)
        self._max_rung = [max(e.rung for e in db.candidates(b.name)) for b in self.blocks]
        self._by_type = {"attention": [], "mlp": []}
        for i, b in enumerate(self.blocks):
            self._by_type[b.block_type].append(i)
        # position of each block inside its own type, used by the "alternate" rule
        self._type_pos = [0] * self.N
        for idx in self._by_type.values():
            for pos, i in enumerate(idx):
                self._type_pos[i] = pos
        for t, idx in self._by_type.items():
            if len(idx) < 2:
                raise ValueError(f"need at least two blocks of type {t} for level swaps")

    # -- lookups -----------------------------------------------------------
    def entry(self, i: int, op: int, rung: int) -> BlockEntry:
        b = self.blocks[i]
        if op == DENSE or rung == 0:
            return self.db.entry(b.name, "dense", 0)
        return self.db.entry(b.name, OP_NAMES[op], rung)

    def entries(self, ch: Chromosome) -> List[BlockEntry]:
        return [self.entry(i, int(ch.ops[i]), int(ch.rungs[i])) for i in range(self.N)]

    def cost(self, ch: Chromosome) -> int:
        return self.dims.lm_head + sum(e.actual_macs for e in self.entries(ch))

    def cost_from(self, ch: Chromosome) -> int:
        return self.cost(ch)

    def feasible(self, ch: Chromosome) -> bool:
        c = self.cost(ch)
        return self.budget_lo <= c <= self.budget_hi

    def band(self) -> Tuple[int, int]:
        return self.budget_lo, self.budget_hi

    def realised(self, ch: Chromosome) -> Tuple[float, float]:
        cost = self.cost(ch)
        whole = 1.0 - cost / self.dims.whole_model
        block_cost = cost - self.dims.lm_head
        target_block = 1.0 - block_cost / self.dims.target_blocks_macs
        return whole, target_block

    def operator_mix(self, ch: Chromosome) -> Dict[str, int]:
        out = {"dense": 0, "prune": 0, "svd": 0}
        for i in range(self.N):
            out[OP_NAMES[int(ch.ops[i])]] += 1
        return out

    # -- attention / MLP split ---------------------------------------------
    def type_macs(self, ch: Chromosome) -> Dict[str, int]:
        """Actual counted MACs per block type; the quantity the search trades."""
        out = {"attention": 0, "mlp": 0}
        for b, e in zip(self.blocks, self.entries(ch)):
            out[b.block_type] += int(e.actual_macs)
        return out

    def per_type(self, ch: Chromosome) -> dict:
        """The attention/MLP split of a realised allocation (E11, R10).

        ``share`` is the fraction of the *actual* target-block MACs that the type
        receives, so it is the quantity the chromosome controls; the dense
        baseline is reported next to it so a reader can see whether the search
        moved away from the model's own geometry.  Before E11 this number was
        constant for the whole run by construction, which is why it is now
        recorded in every result JSON instead of being recomputed by hand.
        """
        macs = self.type_macs(ch)
        dense: Dict[str, int] = {"attention": 0, "mlp": 0}
        for b in self.blocks:
            dense[b.block_type] += int(b.dense_macs)
        total = macs["attention"] + macs["mlp"]
        out: dict = {"target_block_macs": total}
        for t in ("attention", "mlp"):
            out[t] = {
                "macs": macs[t],
                "dense_macs": dense[t],
                "share": (macs[t] / total) if total else 0.0,
                "share_dense": (dense[t] / (dense["attention"] + dense["mlp"]))
                if (dense["attention"] + dense["mlp"]) else 0.0,
                "reduction": (1.0 - macs[t] / dense[t]) if dense[t] else 0.0,
            }
        return out

    # -- cross-type instrumentation ---------------------------------------
    def _new_cross_stats(self) -> dict:
        return {
            "version": self.cross_type if hasattr(self, "cross_type") else "one_rung",
            "adjust": self.cross_adjust if hasattr(self, "cross_adjust") else "rung",
            "attempts": 0, "returned": 0, "accepted": 0,
            "rejected": {}, "rejected_by_direction": {},
            "by_direction": {"attention": 0, "mlp": 0},
            "attempts_by_direction": {"attention": 0, "mlp": 0},
            "accepted_by_direction": {"attention": 0, "mlp": 0},
            "adjusted": 0, "residual_abs_max": 0,
            "residual_sum": 0, "rung_steps_sum": 0, "genes_sum": 0,
        }

    def reset_cross_stats(self) -> None:
        self.cross_stats = self._new_cross_stats()

    def _note_cross(self, info: dict | None) -> None:
        if info is None:
            return
        self.cross_stats["attempts"] += 1
        direction = info.get("direction")
        if direction in self.cross_stats["by_direction"]:
            self.cross_stats["attempts_by_direction"][direction] += 1
        if info.get("feasible"):
            self.cross_stats["returned"] += 1
            if direction in self.cross_stats["by_direction"]:
                self.cross_stats["by_direction"][direction] += 1
            residual = info.get("residual")
            if residual is not None:
                self.cross_stats["residual_abs_max"] = max(
                    self.cross_stats["residual_abs_max"], abs(int(residual)))
                self.cross_stats["residual_sum"] += int(residual)
            self.cross_stats["adjusted"] += int(bool(info.get("adjusted")))
            self.cross_stats["rung_steps_sum"] += int(info.get("rung_steps") or 0)
            self.cross_stats["genes_sum"] += int(info.get("genes_changed") or 0)
        else:
            reason = info.get("reason") or "unknown"
            self.cross_stats["rejected"][reason] = \
                self.cross_stats["rejected"].get(reason, 0) + 1
            # Attribute the rejection to the direction that was attempted, so a
            # rejection can never be counted without saying which side it was on
            # (the 50-generation pilot recorded 9 control rejects and could not
            # say which direction they came from).
            if direction in self.cross_stats["by_direction"]:
                per = self.cross_stats["rejected_by_direction"]
                per[direction] = per.get(direction, 0) + 1

    def note_accepted(self, info: dict | None) -> None:
        """Mark a cross-type move as accepted by the (1+lambda) comparison."""
        if info and info.get("feasible") and info.get("direction"):
            self.cross_stats["accepted"] += 1
            d = info["direction"]
            if d in self.cross_stats["accepted_by_direction"]:
                self.cross_stats["accepted_by_direction"][d] += 1

    def cross_stats_summary(self) -> dict:
        out = dict(self.cross_stats)
        out["rejected"] = dict(out["rejected"])
        out["rejected_by_direction"] = dict(out["rejected_by_direction"])
        out["by_direction"] = dict(out["by_direction"])
        out["attempts_by_direction"] = dict(out["attempts_by_direction"])
        out["accepted_by_direction"] = dict(out["accepted_by_direction"])
        returned = max(1, out["returned"])
        out["residual_abs_mean"] = out["residual_sum"] / returned
        out["rung_steps_mean"] = out["rung_steps_sum"] / returned
        out["genes_mean"] = out["genes_sum"] / returned
        return out
    def _operator_for(self, i: int, rule: Optional[str] = None,
                      per_type_fixed: Optional[Dict[str, str]] = None) -> int:
        """Operator for block ``i`` from a *declared* rule.

        This never reads ``block_error``.  That number is a stored diagnostic:
        a single-block quantity that mis-ranks the operators at rung 2 (probe 22)
        and is measured in-sample on the covariance split.  Using it to place
        operators made the arms depend on a derived file that is outside
        ``build_hash`` (probe 24 / audit F-b).  The analytic proxy that preceded
        it was retired for the same reason plus a bias (audit H1).

        Rules (``OPERATOR_RULES``):

        * ``prune`` / ``svd`` -- that operator in every block where it exists;
        * ``fixed_rule`` (or an explicit ``per_type_fixed`` map) -- SVD in
          attention, prune in MLP;
        * ``alternate`` -- deterministic 50/50 inside each block type by block
          position, so neither operator is favoured and the arm is reproducible.

        Single-operator arms (prune-only, SVD-only, fixed-operator) return their
        only allowed operator for every rule, so the rule has no effect there.
        """
        allowed = self.allowed[i]
        if len(allowed) == 1:
            return allowed[0]
        rule = self.operator_rule if rule is None else rule
        if per_type_fixed is not None:
            code = OP_CODES[per_type_fixed[self.blocks[i].block_type]]
            return code if code in allowed else allowed[0]
        if rule in ("prune", "svd"):
            code = OP_CODES[rule]
            return code if code in allowed else allowed[0]
        if rule == "fixed_rule":
            code = OP_CODES["svd" if self.blocks[i].block_type == "attention" else "prune"]
            return code if code in allowed else allowed[0]
        if rule == "alternate":
            return allowed[self._type_pos[i] % len(allowed)]
        raise ValueError(f"unknown operator rule {rule!r}")

    def _snap(self, rho: float, operator_rule: Optional[str] = None,
              per_type_fixed: Optional[Dict[str, str]] = None) -> Chromosome:
        rungs = np.zeros(self.N, dtype=np.int64)
        ops = np.zeros(self.N, dtype=np.int8)
        for i, b in enumerate(self.blocks):
            best_r = 0
            for e in self.db.candidates(b.name):
                if e.rung == 0:
                    continue
                if e.block_reduction <= rho + 1e-12 and e.rung > best_r:
                    best_r = e.rung
            rungs[i] = best_r
            if best_r == 0:
                ops[i] = DENSE
            else:
                ops[i] = self._operator_for(i, operator_rule, per_type_fixed)
        return Chromosome(rungs, ops)

    def _rho_candidates(self) -> List[float]:
        vals = {0.0}
        for b in self.blocks:
            for e in self.db.candidates(b.name):
                if e.rung > 0:
                    vals.add(float(e.block_reduction))
        return sorted(vals)

    def _repair(self, ch: Chromosome, operator_rule: Optional[str] = None,
                per_type_fixed: Optional[Dict[str, str]] = None) -> Tuple[Chromosome, int]:
        """Minimal greedy block moves toward the band.

        A shared compression fraction has no in-band point on this ladder: every
        block of a type moves together, so the reachable staircase is spaced
        0.5572 pp (one head on every attention block) or 6.2689 pp (one rung on
        every MLP block), and its nearest point is 1.0-2.1 pp from the ceiling at
        every target.  The repair is therefore always exercised, and is implemented
        as single-block rung moves that preserve each block's operator rule.  The
        size of the last move an accounted repair can take is what sets the band's
        lower bound (0.2612 pp inset + 0.2380 pp cross-type residual = 0.4992 pp;
        audit `feasibility_band_0p5_defense_2026-12-16`).

        ``operator_rule``/``per_type_fixed`` name the rule a block takes when the
        repair raises it out of the dense state (F7 step 5, E13).  A static arm
        passes its own rule, so an all-OBS row cannot acquire an SVD block; a
        searching arm leaves them None and the problem-level rule applies, since
        a search may legally flip that operator on the next generation anyway.
        """
        out = ch.copy()
        moves = 0
        for _ in range(4 * self.N):
            cost = self.cost(out)
            if self.budget_lo <= cost <= self.budget_hi:
                return out, moves
            if cost > self.budget_hi:
                moves_list = []
                for i in range(self.N):
                    if out.rungs[i] >= self._max_rung[i]:
                        continue
                    cand = out.copy()
                    was_dense = cand.rungs[i] == 0
                    cand.rungs[i] += 1
                    if was_dense:
                        cand.ops[i] = self._operator_for(i, operator_rule, per_type_fixed)
                    new = self.cost(cand)
                    if new < self.budget_lo:
                        continue
                    moves_list.append((new, i, cand))
                if not moves_list:
                    break
                # Prefer the move that lands closest to the ceiling; never below the floor.
                _, i, cand = min(moves_list, key=lambda t: abs(t[0] - self.budget_hi))
            else:
                moves_list = []
                for i in range(self.N):
                    if out.rungs[i] <= 0:
                        continue
                    cand = out.copy()
                    cand.rungs[i] -= 1
                    if cand.rungs[i] == 0:
                        cand.ops[i] = DENSE
                    new = self.cost(cand)
                    if new > self.budget_hi:
                        continue
                    moves_list.append((new, i, cand))
                if not moves_list:
                    break
                _, i, cand = min(moves_list, key=lambda t: abs(t[0] - self.budget_hi))
            out = cand
            moves += 1
        return out, moves

    def uniform_allocation(self, operator_rule: Optional[str] = None,
                           per_type_fixed: Optional[Dict[str, str]] = None,
                           repair: Optional[bool] = None) -> Chromosome:
        operator_rule = self.operator_rule if operator_rule is None else operator_rule
        if operator_rule not in OPERATOR_RULES:
            raise ValueError(f"operator_rule must be one of {sorted(OPERATOR_RULES)}; "
                             f"got {operator_rule!r}")
        repair = self.repair if repair is None else repair
        if operator_rule == "fixed_rule" and per_type_fixed is None:
            per_type_fixed = {"attention": "svd", "mlp": "prune"}
        best: "tuple[int, Chromosome] | None" = None
        nearest: "tuple[int, Chromosome] | None" = None
        best_rho = nearest_rho = None
        self.last_rho = None
        self.last_repair_moves = 0
        self.last_initial = None
        for rho in self._rho_candidates():
            ch = self._snap(rho, operator_rule, per_type_fixed)
            cost = self.cost(ch)
            if nearest is None or abs(cost - self.budget_hi) < abs(nearest[0] - self.budget_hi):
                nearest = (cost, ch)
                nearest_rho = rho
            if self.budget_lo <= cost <= self.budget_hi:
                if best is None or cost > best[0]:
                    best = (cost, ch)
                    best_rho = rho
        if best is not None:
            self.last_rho = best_rho
            self.last_initial = best[1].copy()
            return best[1]
        self.last_rho = nearest_rho
        self.last_initial = nearest[1].copy()
        if not repair:
            cost, ch = nearest
            whole, _ = self.realised(ch)
            raise InfeasibleTarget(self.target, whole, cost, self.band())
        repaired, moves = self._repair(nearest[1], operator_rule, per_type_fixed)
        if not self.feasible(repaired):
            whole, _ = self.realised(repaired)
            raise InfeasibleTarget(self.target, whole, self.cost(repaired), self.band())
        self.last_repair_moves = moves
        return repaired

    def fixed_rule_allocation(self) -> Chromosome:
        return self.uniform_allocation("fixed_rule")

    def fixed_operator_allocation(self) -> Chromosome:
        return self.uniform_allocation("fixed_rule")

    # -- mutations ---------------------------------------------------------
    def _choose_op_after_raise(self, i: int, rng) -> int:
        """Operator for a block raised out of dense during a mutation.

        Uniformly random among the block's allowed operators: no measured error
        enters a search decision.  A wrongly-operated child simply loses the
        (1+lambda) comparison, which costs at most one evaluation.
        """
        allowed = self.allowed[i]
        if len(allowed) == 1:
            return allowed[0]
        return int(rng.choice(allowed))

    def _level_swap(self, parent: Chromosome, rng) -> Optional[Chromosome]:
        btype = "attention" if rng.random() < 0.5 else "mlp"
        idx = self._by_type[btype]
        raisable = [i for i in idx if parent.rungs[i] < self._max_rung[i]]
        lowerable = [i for i in idx if parent.rungs[i] > 0]
        if not raisable or not lowerable:
            return None
        a, b = int(rng.choice(raisable)), int(rng.choice(lowerable))
        if a == b:
            return None
        child = parent.copy()
        was_dense = child.rungs[a] == 0
        child.rungs[a] += 1
        if was_dense:
            child.ops[a] = self._choose_op_after_raise(a, rng)
        child.rungs[b] -= 1
        if child.rungs[b] == 0:
            child.ops[b] = DENSE
        return child if self.feasible(child) else None

    def _cross_entry_cost(self, i: int, op: int, rung: int) -> int:
        return int(self.entry(i, op, rung).actual_macs)

    def _compress_one(self, ch: Chromosome, i: int, rng):
        """One rung up (more compression).  Returns (child, step) or None."""
        r = int(ch.rungs[i])
        op = int(ch.ops[i])
        if r >= self._max_rung[i]:
            return None
        new_r = r + 1
        new_op = op if r > 0 else int(rng.choice(self.allowed[i]))
        step = self._cross_entry_cost(i, new_op, new_r) - self._cross_entry_cost(i, op, r)
        out = ch.copy()
        out.rungs[i] = new_r
        out.ops[i] = new_op
        return out, step

    def _decompress_one(self, ch: Chromosome, i: int):
        """One rung down (less compression).  Returns (child, step) or None."""
        r = int(ch.rungs[i])
        if r <= 0:
            return None
        new_r = r - 1
        new_op = DENSE if new_r == 0 else int(ch.ops[i])
        step = self._cross_entry_cost(i, new_op, new_r) - self._cross_entry_cost(i, int(ch.ops[i]), r)
        out = ch.copy()
        out.rungs[i] = new_r
        out.ops[i] = new_op
        return out, step

    def _allocate_cross_rungs(self, ch: Chromosome, indices, k: int, mode: str, rng):
        """Allocate k rungs across blocks with capacity; repeats allowed."""
        cap = {}
        for i in indices:
            c = (self._max_rung[i] - int(ch.rungs[i])) if mode == "compress" else int(ch.rungs[i])
            if c > 0:
                cap[i] = c
        if sum(cap.values()) < k:
            return None
        order = list(cap)
        rng.shuffle(order)
        plan = []
        while k > 0:
            progress = False
            for i in order:
                if k == 0:
                    break
                if cap[i] > 0:
                    plan.append(i)
                    cap[i] -= 1
                    k -= 1
                    progress = True
            if not progress:
                return None
        return plan

    def _choose_cross_k(self, mlp_step: int, att_step: float, max_k: int):
        if att_step == 0 or max_k <= 0:
            return None
        return max(1, min(int(round(abs(mlp_step) / abs(att_step))), max_k))

    def _matched_context(self, parent: Chromosome, rng, direction: str):
        """Pick the MLP exchange and the attention rung pool once per draw."""
        att = list(self._by_type["attention"])
        mlp = list(self._by_type["mlp"])
        att_steps = []
        if direction == "attention":
            comp = [i for i in mlp if parent.rungs[i] < self._max_rung[i]]
            decomp = [i for i in att if parent.rungs[i] > 0]
            if not comp or not decomp:
                return None, {"direction": direction, "feasible": False,
                              "reason": "no_candidates", "residual": None,
                              "adjusted": 0, "rung_steps": 0, "genes_changed": 0}
            m = int(rng.choice(comp))
            base, mlp_step = self._compress_one(parent, m, rng)
            for i in decomp:
                d = self._decompress_one(parent, i)
                if d is not None:
                    att_steps.append(d[1])
            if not att_steps:
                return None, {"direction": direction, "feasible": False,
                              "reason": "no_candidates", "residual": None,
                              "adjusted": 0, "rung_steps": 0, "genes_changed": 0}
            return {"direction": direction, "base": base, "mlp_step": mlp_step,
                    "pool": decomp, "att_steps": att_steps, "mode": "decompress",
                    "capacity": sum(int(parent.rungs[i]) for i in decomp)}, None
        comp = [i for i in att if parent.rungs[i] < self._max_rung[i]]
        decomp = [i for i in mlp if parent.rungs[i] > 0]
        if not comp or not decomp:
            return None, {"direction": direction, "feasible": False,
                          "reason": "no_candidates", "residual": None,
                          "adjusted": 0, "rung_steps": 0, "genes_changed": 0}
        d = int(rng.choice(decomp))
        base, mlp_step = self._decompress_one(parent, d)
        for i in comp:
            c = self._compress_one(parent, i, rng)
            if c is not None:
                att_steps.append(c[1])
        if not att_steps:
            return None, {"direction": direction, "feasible": False,
                          "reason": "no_candidates", "residual": None,
                          "adjusted": 0, "rung_steps": 0, "genes_changed": 0}
        return {"direction": direction, "base": base, "mlp_step": mlp_step,
                "pool": comp, "att_steps": att_steps, "mode": "compress",
                "capacity": sum(self._max_rung[i] - int(parent.rungs[i]) for i in comp)}, None

    def _matched_build(self, parent: Chromosome, ctx: dict, k: int, rng):
        """Build one k-for-1 child; no band adjustment."""
        plan = self._allocate_cross_rungs(parent, ctx["pool"], k, ctx["mode"], rng) if k else None
        if plan is None:
            return None, {"direction": ctx["direction"], "k": int(k), "feasible": False,
                          "reason": "insufficient_rungs", "residual": None,
                          "adjusted": 0, "rung_steps": 0, "genes_changed": 0}
        child = ctx["base"].copy()
        att_total = 0
        for i in plan:
            if ctx["mode"] == "decompress":
                child, step = self._decompress_one(child, i)
            else:
                child, step = self._compress_one(child, i, rng)
            att_total += step
        residual = att_total + ctx["mlp_step"]
        if ctx["direction"] == "attention":
            sign_ok = (self.type_macs(child)["attention"] > self.type_macs(parent)["attention"]
                       and self.type_macs(child)["mlp"] < self.type_macs(parent)["mlp"])
        else:
            sign_ok = (self.type_macs(child)["attention"] < self.type_macs(parent)["attention"]
                       and self.type_macs(child)["mlp"] > self.type_macs(parent)["mlp"])
        legal = self.budget_lo <= self.cost(child) <= self.budget_hi
        info = {
            "direction": ctx["direction"], "k": int(k),
            "residual": int(residual), "residual_total": int(residual),
            "adjustment_step": 0, "adjusted": 0,
            "rung_steps": int(np.abs(child.rungs.astype(np.int64) - parent.rungs.astype(np.int64)).sum()),
            "genes_changed": int(np.sum(child.rungs != parent.rungs)),
            "feasible": bool(legal and sign_ok), "repaired": False,
            "reason": ("band" if not legal else None if sign_ok else "sign"),
        }
        return child, info

    def _matched_adjust(self, parent: Chromosome, child: Chromosome, direction: str,
                        residual: int, rng):
        """At most one same-direction rung to return to the band."""
        c0 = self.cost(child)
        if self.budget_lo <= c0 <= self.budget_hi:
            return child, 0, 0, residual
        att = list(self._by_type["attention"])
        mlp = list(self._by_type["mlp"])
        if c0 < self.budget_lo:
            pool = [i for i in (att if direction == "attention" else mlp)
                    if child.rungs[i] > 0]
            for i in pool:
                cand, step = self._decompress_one(child, i)
                if step > 0 and self.budget_lo <= self.cost(cand) <= self.budget_hi:
                    return cand, 1, step, residual + step
        else:
            pool = [i for i in (mlp if direction == "attention" else att)
                    if child.rungs[i] < self._max_rung[i]]
            for i in pool:
                cand, step = self._compress_one(child, i, rng)
                if step < 0 and self.budget_lo <= self.cost(cand) <= self.budget_hi:
                    return cand, 1, step, residual + step
        return child, 0, 0, residual

    def _cross_type_matched(self, parent: Chromosome, rng, direction: Optional[str] = None):
        """Cost-matched k-for-1 exchange (experimental cross_type='matched').

        Direction 'attention' compresses one MLP block by one rung and
        decompresses k attention rungs; direction 'mlp' is the mirror.  k comes
        from the *actual* stored rung costs.  ``cross_adjust`` chooses the
        out-of-band policy:

        * ``rung``  — one same-direction rung (the current production behaviour);
        * ``k``     — try k-2…k+2 and keep the in-band candidate with the
                      smallest |constructed residual|;
        * ``reject``— reject any child outside the band.

        The general band repair is never called on this path.
        """
        if direction is None:
            direction = "attention" if rng.random() < 0.5 else "mlp"
        if direction not in ("attention", "mlp"):
            raise ValueError("direction must be 'attention' or 'mlp'")
        ctx, err = self._matched_context(parent, rng, direction)
        if ctx is None:
            return None, err
        k0 = self._choose_cross_k(ctx["mlp_step"], statistics.median(ctx["att_steps"]),
                                  ctx["capacity"])
        if k0 is None:
            return None, {"direction": direction, "feasible": False,
                          "reason": "insufficient_rungs", "residual": None,
                          "adjusted": 0, "rung_steps": 0, "genes_changed": 0}

        if self.cross_adjust == "k":
            options = []
            lo, hi = max(1, k0 - 2), min(ctx["capacity"], k0 + 2)
            for k in range(lo, hi + 1):
                child, info = self._matched_build(parent, ctx, k, rng)
                if info["feasible"]:
                    options.append((abs(info["residual"]), abs(k - k0), k, child, info))
            if not options:
                return None, {"direction": direction, "feasible": False,
                              "reason": "band", "residual": None, "adjusted": 0,
                              "rung_steps": 0, "genes_changed": 0}
            _, _, _, child, info = min(options, key=lambda t: (t[0], t[1], t[2]))
            info["k_alternatives"] = [int(x[2]) for x in options]
            return child, info

        child, info = self._matched_build(parent, ctx, k0, rng)
        if child is None:
            return None, info
        if info.get("reason") == "sign":
            return None, info
        if self.cross_adjust == "reject":
            return (child if info["feasible"] else None), info
        if info["feasible"]:
            return child, info

        child, adjusted, step, total = self._matched_adjust(
            parent, child, direction, info["residual"], rng)
        info["adjusted"] = int(adjusted)
        info["adjustment_step"] = int(step)
        info["residual_total"] = int(total)
        if not self.feasible(child):
            info["feasible"] = False
            info["reason"] = "band"
            return None, info
        return child, info

    def _cross_type_one_rung(self, parent: Chromosome, rng):
        """The original one-rung exchange, kept as the experimental control."""
        raise_type = "attention" if rng.random() < 0.5 else "mlp"
        lower_type = "mlp" if raise_type == "attention" else "attention"
        raisable = [i for i in self._by_type[raise_type] if parent.rungs[i] < self._max_rung[i]]
        lowerable = [i for i in self._by_type[lower_type] if parent.rungs[i] > 0]
        if not raisable or not lowerable:
            return None, {"direction": "attention" if raise_type == "mlp" else "mlp",
                          "feasible": False, "reason": "no_candidates", "residual": None,
                          "adjusted": 0, "rung_steps": 0, "genes_changed": 0,
                          "repaired": False}
        a, b = int(rng.choice(raisable)), int(rng.choice(lowerable))
        child = parent.copy()
        was_dense = child.rungs[a] == 0
        child.rungs[a] += 1
        if was_dense:
            child.ops[a] = self._choose_op_after_raise(a, rng)
        child.rungs[b] -= 1
        if child.rungs[b] == 0:
            child.ops[b] = DENSE
        moves = 0
        if not self.feasible(child):
            if not self.repair:
                return None, {"direction": "attention" if raise_type == "mlp" else "mlp",
                              "feasible": False, "reason": "band", "residual": None,
                              "adjusted": 0, "rung_steps": 0, "genes_changed": 0,
                              "repaired": False}
            child, moves = self._repair(child)
            if not self.feasible(child):
                return None, {"direction": "attention" if raise_type == "mlp" else "mlp",
                              "feasible": False, "reason": "band_after_repair",
                              "residual": None, "adjusted": 0, "rung_steps": 0,
                              "genes_changed": 0, "repaired": True}
        if self.type_macs(child)[raise_type] == self.type_macs(parent)[raise_type]:
            return None, {"direction": "attention" if raise_type == "mlp" else "mlp",
                          "feasible": False, "reason": "no_split_move", "residual": None,
                          "adjusted": 0, "rung_steps": 0, "genes_changed": 0,
                          "repaired": bool(moves)}
        return child, {
            "direction": "attention" if raise_type == "mlp" else "mlp",
            "k": 1,
            "residual": int(self.cost(child) - self.cost(parent)),
            "adjusted": 0,
            "repaired": bool(moves),
            "repair_moves": int(moves),
            "rung_steps": int(np.abs(child.rungs.astype(np.int64) - parent.rungs.astype(np.int64)).sum()),
            "genes_changed": int(np.sum(child.rungs != parent.rungs)),
            "feasible": True, "reason": None,
        }

    def _cross_type_swap(self, parent: Chromosome, rng) -> Optional[Chromosome]:
        """Dispatch to the selected cross-type mutation.

        ``cross_type='one_rung'`` is the original exchange (experimental
        control); ``'matched'`` is the cost-matched k-for-1 exchange.  Both
        report an info record for the instrumentation; the general band repair
        is used by the one-rung control only, never by the matched path.
        """
        if self.cross_type == "matched":
            child, info = self._cross_type_matched(parent, rng)
        else:
            child, info = self._cross_type_one_rung(parent, rng)
        self.last_cross_info = info
        self._note_cross(info)
        return child

    def _op_swap(self, parent: Chromosome, rng) -> Optional[Chromosome]:
        movable = [i for i in range(self.N)
                   if parent.rungs[i] > 0 and len(self.allowed[i]) > 1]
        if not movable:
            return None
        rng.shuffle(movable)
        for i in movable:
            alt = [op for op in self.allowed[i] if op != int(parent.ops[i])]
            rng.shuffle(alt)
            for op in alt:
                sw = self.db.switch_table.get((self.blocks[i].block_type, int(parent.rungs[i])))
                if sw is not None and not sw.get("pairing_ok", True):
                    continue
                child = parent.copy()
                child.ops[i] = op
                if self.feasible(child):
                    return child
        return None

    def mutate(self, parent: Chromosome, rng) -> Tuple[Chromosome, Dict[str, int]]:
        counts = {"level": 0, "operator": 0, "cross_type": 0}
        cross_info = None
        cross_attempted = False
        child = parent
        target_k = int(np.clip(rng.poisson(2), 1, 3))
        for _ in range(target_k):
            for _try in range(40):
                cand = self._level_swap(child, rng)
                if cand is not None:
                    child = cand
                    counts["level"] += 1
                    break
        if self.p_cross_type > 0.0 and rng.random() < self.p_cross_type:
            cross_attempted = True
            for _try in range(40):
                cand = self._cross_type_swap(child, rng)
                if cand is not None:
                    child = cand
                    counts["cross_type"] += 1
                    cross_info = self.last_cross_info
                    break
            if cross_info is None:
                cross_info = self.last_cross_info
        if rng.random() < self.p_op_switch:
            for _try in range(40):
                cand = self._op_swap(child, rng)
                if cand is not None:
                    child = cand
                    counts["operator"] += 1
                    break
        self.last_mutation_info = {
            "cross_type": cross_info,
            "cross_type_attempted": bool(cross_attempted),
            "counts": dict(counts),
            "child_key": child.key(),
        }
        return child, counts

    def random_allocation(self, rng=None, repair: Optional[bool] = None) -> Chromosome:
        """Uniformly random start: one rung and one operator per block.

        EvoPress samples its initial allocation uniformly; the architecture-aware
        ladder almost never lands inside the 0.5 pp band by chance, so the same
        band repair as ``uniform_allocation`` closes the gap.  Every accepted
        start is inside the band like any other chromosome.
        """
        rng = np.random.default_rng() if rng is None else rng
        repair = self.repair if repair is None else repair
        rungs = np.zeros(self.N, dtype=np.int64)
        ops = np.zeros(self.N, dtype=np.int8)
        for i, _b in enumerate(self.blocks):
            r = int(rng.integers(0, self._max_rung[i] + 1))
            rungs[i] = r
            ops[i] = DENSE if r == 0 else int(rng.choice(self.allowed[i]))
        ch = Chromosome(rungs, ops)
        if self.feasible(ch):
            return ch
        if not repair:
            cost = self.cost(ch)
            whole, _ = self.realised(ch)
            raise InfeasibleTarget(self.target, whole, cost, self.band())
        repaired, moves = self._repair(ch)
        if not self.feasible(repaired):
            whole, _ = self.realised(repaired)
            raise InfeasibleTarget(self.target, whole, self.cost(repaired), self.band())
        self.last_repair_moves = moves
        return repaired

    def adopt_allocation(self, reference: Chromosome,
                         operator_rule: Optional[str] = None) -> Chromosome:
        """A common starting rung vector, expressed in this arm's operators.

        Used so every searching arm starts from the same allocation (S4).  The
        rungs are copied from ``reference``; an operator that this arm cannot
        use is replaced by the arm's declared rule.  If the arm's actual MACs
        make that start infeasible, the normal band repair closes the gap and
        the repair count is recorded.
        """
        out = reference.copy()
        keep = all(int(op) in self.allowed[i] for i, op in enumerate(out.ops))
        if not keep:
            for i in range(self.N):
                out.ops[i] = (DENSE if out.rungs[i] == 0
                              else self._operator_for(i, operator_rule or self.operator_rule))
        self.last_repair_moves = 0
        if not self.feasible(out):
            out, moves = self._repair(out)
            self.last_repair_moves = moves
            if not self.feasible(out):
                whole, _ = self.realised(out)
                raise InfeasibleTarget(self.target, whole, self.cost(out), self.band())
        return out

    def init_chromosome(self, mode: Optional[str] = None, rng=None) -> Chromosome:
        mode = self.init_mode if mode is None else mode
        if mode not in INIT_MODES:
            raise ValueError(f"init mode must be one of {sorted(INIT_MODES)}")
        if mode == "random":
            return self.random_allocation(rng)
        if mode == "fixed":
            return self.uniform_allocation("fixed_rule")
        return self.uniform_allocation(operator_rule=self.operator_rule, repair=self.repair)

    def start_chromosome(self, rng, fitness: Optional[FitnessFn] = None
                         ) -> Tuple[Chromosome, dict]:
        """Search start plus the record of how it was drawn.

        ``init_restarts > 1`` draws that many random feasible starts and keeps the
        one with the lowest fitness; the other modes are deterministic, so the
        restart count is reported as 1 for them.
        """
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

    def dense_chromosome(self) -> Chromosome:
        return Chromosome(np.zeros(self.N, dtype=np.int64), np.zeros(self.N, dtype=np.int8))

    def chromosome_from_entries(self, entries: Sequence[BlockEntry]) -> Chromosome:
        if len(entries) != self.N:
            raise ValueError("one entry per block is required")
        rungs = np.zeros(self.N, dtype=np.int64)
        ops = np.zeros(self.N, dtype=np.int8)
        for i, e in enumerate(entries):
            if e.block != self.blocks[i].name:
                raise ValueError("entry order does not match the blocks")
            rungs[i] = e.rung
            ops[i] = OP_CODES[e.operator]
        return Chromosome(rungs, ops)


# =============================================================================
# Evolutionary search
# =============================================================================

def _generation_record(problem: SearchProblem, gen: int, ch: Chromosome, fitness: float,
                       accepted: bool, info: dict | None, stale: int,
                       mutation_counts: dict | None = None,
                       cross_infos: Sequence[dict | None] | None = None) -> dict:
    """One generation's allocation, budget position and cross-type outcome."""
    cost = problem.cost(ch)
    width = max(1, problem.budget_hi - problem.budget_lo)
    info = info or {}
    batch = {"attempted": 0, "returned": 0, "by_direction": {}, "rejected": {},
             "rejected_by_direction": {}}
    for row in cross_infos or []:
        if not row or not row.get("cross_type_attempted"):
            continue
        batch["attempted"] += 1
        ci = row.get("cross_type") or {}
        if ci.get("feasible"):
            batch["returned"] += 1
            d = ci.get("direction")
            batch["by_direction"][d] = batch["by_direction"].get(d, 0) + 1
        else:
            reason = ci.get("reason") or "unknown"
            batch["rejected"][reason] = batch["rejected"].get(reason, 0) + 1
            d = ci.get("direction")
            if d:
                per = batch["rejected_by_direction"]
                per[d] = per.get(d, 0) + 1
    return {
        "generation": int(gen),
        "fitness": float(fitness),
        "accepted": bool(accepted),
        "stale": int(stale),
        "cost": int(cost),
        "remaining_macs": int(cost),
        "budget_headroom": int(problem.budget_hi - cost),
        "band_lo": int(problem.budget_lo),
        "band_hi": int(problem.budget_hi),
        "band_position": float((cost - problem.budget_lo) / width),
        "per_type": problem.per_type(ch),
        "cross_type": info.get("cross_type"),
        "cross_type_attempted": bool(info.get("cross_type_attempted")),
        "cross_type_batch": batch,
        "mutation_counts": dict(mutation_counts or {}),
    }


def evolve(problem: SearchProblem, fitness_fn: FitnessFn, *, generations: int = 200,
           lam: int = 16, seed: int = 0, patience: Optional[int] = None,
           log_every: int = 0, callback: Optional[Callable] = None,
           initial: Optional[Chromosome] = None) -> SearchResult:
    rng = np.random.default_rng(seed)
    cache: Dict[bytes, float] = {}
    eval_seconds: List[float] = []
    mutation_counts = {"level": 0, "operator": 0, "cross_type": 0}
    records: List[dict] = []
    problem.reset_cross_stats()

    def fit(ch: Chromosome) -> float:
        k = ch.key()
        if k not in cache:
            t0 = time.perf_counter()
            cache[k] = float(fitness_fn(problem.entries(ch)))
            eval_seconds.append(time.perf_counter() - t0)
        return cache[k]

    parent = initial.copy() if initial is not None else problem.init_chromosome()
    parent_fit = fit(parent)
    history = [parent_fit]
    stale = 0
    t0 = time.time()
    if log_every:
        print(f"  gen   0  fitness {parent_fit:.5f}  (initial parent)")

    gen = 0
    for gen in range(1, generations + 1):
        kids = []
        infos = []
        for _ in range(lam):
            child, mc = problem.mutate(parent, rng)
            infos.append(problem.last_mutation_info)
            for k, v in mc.items():
                mutation_counts[k] += v
            kids.append(child)
        kid_fits = [fit(c) for c in kids]
        j = int(np.argmin(kid_fits))
        # E16: strict elitism with the 1e-12 margin (Chapter 3, Algorithm 3.5).
        # With "<=" a child equal within round-off replaces the parent and the walk
        # diffuses along a plateau; the parent is otherwise retained.
        accepted = kid_fits[j] < parent_fit - 1e-12
        if accepted:
            parent, parent_fit = kids[j], kid_fits[j]
            stale = 0
            problem.note_accepted((infos[j] or {}).get("cross_type"))
        else:
            stale += 1
        history.append(parent_fit)
        records.append(_generation_record(problem, gen, parent, parent_fit, accepted,
                                          infos[j], stale, mutation_counts, infos))
        if log_every and (gen == 1 or gen % log_every == 0):
            print(f"  gen {gen:3d}  fitness {parent_fit:.5f}  "
                  f"({len(cache)} unique evals, {time.time() - t0:.0f}s)", flush=True)
        if callback is not None:
            callback(gen, parent, parent_fit, history)
        if patience is not None and stale >= patience:
            break

    if not problem.feasible(parent):
        raise AssertionError("best chromosome left the budget band")
    return SearchResult(parent, parent_fit, history, len(cache), gen, eval_seconds,
                        dict(mutation_counts), records, problem.cross_stats_summary())


def evolve_staged(problem: SearchProblem, stages: Sequence[FitnessFn], survivors: Sequence[int],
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
    problem.reset_cross_stats()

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
        infos = []
        for _ in range(lam):
            child, _mc = problem.mutate(parent, rng)
            infos.append(problem.last_mutation_info)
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
            problem.note_accepted((infos[finalist] or {}).get("cross_type"))
        else:
            stale += 1
        history.append(parent_fit)
        gen_rec = _generation_record(problem, gen, parent, parent_fit, accepted,
                                     infos[finalist], stale, mutation_counts, infos)
        gen_rec.update({"stages": stage_rows,
                        "finalist": int(finalist), "finalist_fitness": fin_fit,
                        "parent_fitness": prev_fit,
                        "improved": bool(accepted),
                        "finalist_fitness_screen": finalist_screen,
                        "parent_fitness_screen": parent_screen,
                        "screen_would_accept": (None if parent_screen is None
                                                or finalist_screen is None
                                                else bool(finalist_screen < parent_screen - 1e-12))})
        records.append(gen_rec)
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
                       dict(mutation_counts), records, problem.cross_stats_summary())
    return {"result": res, "records": records, "n_evals_per_stage": n_evals,
            "stages": len(stages), "survivors": list(survivors)}


def random_search(problem: SearchProblem, fitness_fn: FitnessFn, *, generations: int = 200,
                  lam: int = 16, seed: int = 0, initial: Optional[Chromosome] = None,
                  log_every: int = 0) -> SearchResult:
    """Same number of fitness evaluations as `evolve`, without selection.

    Every candidate is an independent uniform random allocation (one rung and
    one operator per block, band-repaired), not a one-step neighbour of the
    start.  The earlier implementation sampled `mutate(start)` and therefore
    explored a one-step shell rather than the feasible space; the name
    ``random`` now matches the mechanism.
    """
    rng = np.random.default_rng(seed)
    cache: Dict[bytes, float] = {}
    eval_seconds: List[float] = []
    base = initial.copy() if initial is not None else problem.init_chromosome()
    problem.reset_cross_stats()

    def fit(ch: Chromosome) -> float:
        k = ch.key()
        if k not in cache:
            t0 = time.perf_counter()
            cache[k] = float(fitness_fn(problem.entries(ch)))
            eval_seconds.append(time.perf_counter() - t0)
        return cache[k]

    base_fit = fit(base)
    best, best_fit = base, base_fit
    history = [best_fit]
    records: List[dict] = []
    mutation_counts = {"level": 0, "operator": 0, "cross_type": 0}
    for gen in range(1, generations + 1):
        for _ in range(lam):
            try:
                child = problem.random_allocation(rng)
            except InfeasibleTarget:
                continue
            f = fit(child)
            if f < best_fit:
                best, best_fit = child, f
        history.append(best_fit)
        records.append(_generation_record(problem, gen, best, best_fit, False, None, 0,
                                          mutation_counts))
        if log_every and (gen == 1 or gen % log_every == 0):
            print(f"  random gen {gen:3d}  best {best_fit:.5f}  ({len(cache)} evals)", flush=True)
    return SearchResult(best, best_fit, history, len(cache), generations, eval_seconds,
                        dict(mutation_counts), records, problem.cross_stats_summary())


def random_search_staged(problem: SearchProblem, stages: Sequence[FitnessFn], *,
                         generations: int = 200, lam: int = 16, seed: int = 0,
                         initial: Optional[Chromosome] = None, log_every: int = 0,
                         pool_size: int = 4) -> dict:
    """No-selection control under the staged schedule.

    Every candidate is an independent uniform random allocation.  Candidates
    are screened at the first fidelity; the best ``pool_size`` screening draws
    of the whole run are escalated through the remaining fidelities once, and
    the arm's reported finalist is the one with the lowest **final-stage**
    fitness in that pool.  This makes the finalist selection use the same
    fidelity as the evolutionary arm (S: consistent finalist selection) while
    keeping the arm selection-free: no draw is ever conditioned on an earlier
    draw's fitness.
    """
    if len(stages) < 1:
        raise ValueError("random_search_staged needs at least one stage")
    rng = np.random.default_rng(seed)
    caches: List[Dict[bytes, float]] = [dict() for _ in stages]
    eval_seconds: List[float] = []
    n_evals = [0] * len(stages)
    last = len(stages) - 1
    problem.reset_cross_stats()

    def fit(k: int, ch: Chromosome) -> float:
        key = ch.key()
        if key not in caches[k]:
            t0 = time.perf_counter()
            caches[k][key] = float(stages[k](problem.entries(ch)))
            eval_seconds.append(time.perf_counter() - t0)
            n_evals[k] += 1
        return caches[k][key]

    base = initial.copy() if initial is not None else problem.init_chromosome()
    pool: List[Tuple[float, Chromosome]] = [(fit(0, base), base)]
    history = [pool[0][0]]
    records = []
    mutation_counts = {"level": 0, "operator": 0, "cross_type": 0}
    for gen in range(1, generations + 1):
        for _ in range(lam):
            try:
                child = problem.random_allocation(rng)
            except InfeasibleTarget:
                continue
            f = fit(0, child)
            pool.append((f, child))
        pool.sort(key=lambda t: t[0])
        pool = pool[:max(1, int(pool_size))]
        history.append(pool[0][0])
        records.append({"generation": gen, "best_screen": pool[0][0],
                        "screen_evals": n_evals[0], "pool_size": len(pool)})
        if log_every and (gen == 1 or gen % log_every == 0):
            print(f"  random gen {gen:3d}  best screen {pool[0][0]:.5f} "
                  f"({n_evals[0]} screen evals)", flush=True)

    # Finalist chosen at the final fidelity from the screening pool.
    escalated = {0: pool[0][0]}
    best, best_final = pool[0][1], fit(last, pool[0][1])
    for _screen, ch in pool[1:]:
        f = fit(last, ch)
        if f < best_final:
            best, best_final = ch, f
    escalated[last] = best_final
    for k in range(1, last):
        escalated[k] = fit(k, best)
    res = SearchResult(best, best_final, history, int(sum(n_evals)), generations,
                       eval_seconds, dict(mutation_counts), records,
                       problem.cross_stats_summary())
    return {"result": res, "records": records, "n_evals_per_stage": n_evals,
            "stages": len(stages), "escalated_fitness": escalated,
            "finalist_pool": len(pool), "survivors": []}


# =============================================================================
# Serialisation
# =============================================================================

def entries_from_result(result, db) -> List[BlockEntry]:
    if isinstance(result, (str, os.PathLike)):
        with open(result, encoding="utf-8") as f:
            result = json.load(f)
    rows = result["best"]["per_block"]
    by_name = {b.name: db.candidates(b.name) for b in db.blocks}
    out = []
    for row in rows:
        key = (row["block"], row["operator"], int(row["rung"]))
        match = next(e for e in by_name[row["block"]]
                     if e.operator == key[1] and e.rung == key[2])
        out.append(match)
    if [e.block for e in out] != [b.name for b in db.blocks]:
        raise ValueError("result block order does not match the database")
    return out


def allocation_dict(problem: SearchProblem, ch: Chromosome) -> dict:
    whole, target_block = problem.realised(ch)
    ents = problem.entries(ch)
    return {
        "fitness": None,
        "whole_model_realized": whole,
        "target_block_realized": target_block,
        "whole_model_cost": problem.cost(ch),
        "operator_mix": problem.operator_mix(ch),
        "per_type": problem.per_type(ch),
        "per_block": [
            {"block": b.name, "block_type": b.block_type, "operator": e.operator,
             "rung": e.rung, "actual_macs": e.actual_macs, "params": e.params,
             "block_error": e.block_error, "block_reduction": e.block_reduction}
            for b, e in zip(problem.blocks, ents)
        ],
    }


def uniform_initial_dict(problem: SearchProblem) -> dict | None:
    """The snapped chromosome a constructed arm started from (B03/A7).

    Recorded separately from the final allocation so a reader can see what the
    repair changed: the rung histogram of the floor-snapped start, the fraction it
    came from, and the operator mix it carried.
    """
    ch = getattr(problem, "last_initial", None)
    if ch is None:
        return None
    hist: Dict[int, int] = {}
    for r in ch.rungs:
        hist[int(r)] = hist.get(int(r), 0) + 1
    return {
        "rho": getattr(problem, "last_rho", None),
        "rung_histogram": {str(k): v for k, v in sorted(hist.items())},
        "operator_mix": problem.operator_mix(ch),
        "per_block_rungs": [int(r) for r in ch.rungs],
        "cost": problem.cost(ch),
        "whole_model_realized": problem.realised(ch)[0],
    }


def result_to_dict(problem: SearchProblem, res: SearchResult, meta: dict,
                   status: str = "done") -> dict:
    alloc = allocation_dict(problem, res.best)
    alloc["fitness"] = res.best_fitness
    target = float(meta.get("target", problem.target))
    # The attention/MLP split is a searched quantity (E11, R10): record where it
    # started and where it ended, so a reader can check that the chromosome
    # really moved budget between the two block types instead of taking it on
    # trust.  Static arms start and end at the same allocation, so their shift is
    # zero by construction — which is the check, not a bug.
    init_per_type = meta.get("init_per_type") or None
    shift = None
    if init_per_type is not None:
        shift = float(alloc["per_type"]["attention"]["share"]
                      - init_per_type["attention"]["share"])
    return {
        "status": status,
        **meta,
        "search_code_version": meta.get("search_code_version", SEARCH_CODE_VERSION),
        "whole_model_target": target,
        "target_block_budget": contract.budget_blocks(target, problem.dims),
        "whole_model_realized": alloc["whole_model_realized"],
        "target_block_realized": alloc["target_block_realized"],
        "allocation_repairs": getattr(problem, "last_repair_moves", 0),
        "uniform_rho": getattr(problem, "last_rho", None),
        "uniform_initial": uniform_initial_dict(problem),
        "generations_run": res.generations_run,
        "n_unique_evals": res.n_unique_evals,
        "mutation_counts": getattr(res, "mutation_counts", None) or {},
        "cross_type_stats": (res.cross_stats or problem.cross_stats_summary()),
        "per_type": alloc["per_type"],
        "init_per_type": init_per_type,
        "attention_share_shift": shift,
        "per_type_changed": (None if shift is None else bool(abs(shift) > 1e-12)),
        "best": alloc,
        "history": res.history,
        "generation_records": getattr(res, "generation_records", []),
        "eval_seconds": res.eval_seconds,
        "seeds": [meta.get("seed")],
    }


# =============================================================================
# CLI
# =============================================================================

STRATEGIES = ("hybrid", "prune", "svd", "fixed_rule", "uniform_prune",
              "uniform_svd", "fixed_operator", "random")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Block-level EvoHybrid search.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--target", type=float, default=None)
    ap.add_argument("--strategy", choices=STRATEGIES, default=None)
    ap.add_argument("--arm", default=None, help="alias for --strategy")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--lam", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--p-op-switch", type=float, default=None)
    ap.add_argument("--p-cross-type", type=float, default=None)
    ap.add_argument("--cross-type", choices=("one_rung", "matched"), default=None)
    ap.add_argument("--out", default="search_result.json")
    ap.add_argument("--checkpoint-every", type=int, default=None)
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--db-device", default=None)
    ap.add_argument("--cache-device", default=None)
    ap.add_argument("--log-every", type=int, default=10)
    return ap.parse_args(argv)


def build_problem(cfg, db, target: float, strategy: str, **kwargs) -> SearchProblem:
    delta = float(cfg.search["budget_band_delta"])
    kwargs.setdefault("dims", db.dims)
    kwargs.setdefault("repair", bool(cfg.search.get("allocation_repair", True)))
    kwargs.setdefault("operator_rule", cfg.search.get("uniform_operator_rule", "alternate"))
    kwargs.setdefault("init_mode", cfg.search.get("init", "uniform"))
    kwargs.setdefault("init_restarts", int(cfg.search.get("init_restarts", 1) or 1))
    kwargs.setdefault("p_cross_type", float(cfg.search.get("p_cross_type", 0.3)))
    kwargs.setdefault("cross_type", str(cfg.search.get("cross_type", "one_rung")))
    kwargs.setdefault("cross_adjust", str(cfg.search.get("cross_adjust", "rung")))
    if strategy == "prune":
        return SearchProblem(db.blocks, db, target, delta, operator_filter=("prune",), **kwargs)
    if strategy == "svd":
        return SearchProblem(db.blocks, db, target, delta, operator_filter=("svd",), **kwargs)
    if strategy == "fixed_operator":
        return SearchProblem(db.blocks, db, target, delta,
                             fixed_operators={"attention": "svd", "mlp": "prune"}, **kwargs)
    return SearchProblem(db.blocks, db, target, delta, **kwargs)


def run(cfg, db, target: float, strategy: str, seed: int = 0, *,
        model=None, compressor=None, fitness=None, generations: int | None = None,
        lam: int | None = None, patience: int | None = None, p_op_switch: float | None = None,
        p_cross_type: float | None = None, cross_type: str | None = None,
        cross_adjust: str | None = None,
        shared_start: Chromosome | None = None,
        log_every: int = 0, callback=None, holder: dict | None = None,
        stage_fns: Optional[Sequence[FitnessFn]] = None,
        survivors: Optional[Sequence[int]] = None,
        stage_meta: Optional[dict] = None,
        ) -> Tuple[SearchProblem, SearchResult, dict]:
    from . import evaluate as ev
    from . import provenance

    generations = int(cfg.search["generations"] if generations is None else generations)
    lam = int(cfg.search["lambda"] if lam is None else lam)
    patience = cfg.search.get("patience") if patience is None else patience
    p_op_switch = float(cfg.search["p_op_switch"] if p_op_switch is None else p_op_switch)
    p_cross_type = float(cfg.search.get("p_cross_type", 0.3)
                         if p_cross_type is None else p_cross_type)
    cross_type = str(cfg.search.get("cross_type", "one_rung")
                     if cross_type is None else cross_type)
    cross_adjust = str(cfg.search.get("cross_adjust", "rung")
                       if cross_adjust is None else cross_adjust)
    problem = build_problem(cfg, db, target, strategy, p_op_switch=p_op_switch,
                            p_cross_type=p_cross_type, cross_type=cross_type,
                            cross_adjust=cross_adjust)
    if fitness is None and stage_fns:
        fitness = stage_fns[0]
    meta = {
        "db": str(db.path),
        "db_hash": db.build_hash,
        "build_hash": db.build_hash,
        "search_hash": cfg.search_hash,
        "eval_hash": cfg.eval_hash,
        "search_code_version": SEARCH_CODE_VERSION,
        "mutation_version": f"{problem.cross_type}:{problem.cross_adjust}",
        "effective_search": {
            "cross_type": problem.cross_type,
            "cross_adjust": problem.cross_adjust,
            "p_cross_type": problem.p_cross_type,
            "p_op_switch": problem.p_op_switch,
            "lambda": lam,
            "generations": generations,
            "patience": patience,
            "band_delta": problem.band_delta,
            "repair": problem.repair,
        },
        "target": target,
        "band": {"lo": problem.budget_lo, "hi": problem.budget_hi,
                 "delta": problem.band_delta},
        "strategy": strategy,
        "seed": seed,
        "lambda": lam,
        "generations": generations,
        "p_op_switch": p_op_switch,
        "p_cross_type": problem.p_cross_type,
        "cross_type": problem.cross_type,
        "cross_adjust": problem.cross_adjust,
        "allocation_repair": problem.repair,
        "uniform_operator_rule": (
            "fixed_rule" if strategy in {"fixed_rule", "fixed_operator"}
            else strategy.split("_", 1)[1] if strategy.startswith("uniform_")
            else problem.operator_rule),
        "dense_roundoff": getattr(fitness, "dense_roundoff", None),
        "staged": bool(stage_fns) and strategy not in ("fixed_rule", "uniform_prune",
                                                       "uniform_svd", "uniform"),
        "shared_start": shared_start is not None,
        "fitness_fidelity": ("final" if stage_fns else
                             "flat" if strategy not in ("fixed_rule", "uniform_prune",
                                                        "uniform_svd", "uniform")
                             else "static"),
        "provenance": provenance.git_state(),
        "versions": ev.versions(),
    }
    if holder is not None:
        holder["problem"] = problem
        holder["meta"] = meta
    if strategy == "fixed_rule" or strategy.startswith("uniform_"):
        if strategy == "fixed_rule":
            ch = problem.fixed_rule_allocation()
        else:
            # uniform_prune / uniform_svd: the operator-neutral pair.  One operator
            # in every block at one common level isolates allocation from operator
            # placement, which a mixed or locally-chosen assignment cannot do.
            rule = strategy.split("_", 1)[1]
            ch = problem.uniform_allocation(operator_rule=rule, repair=problem.repair)
        # S2: static arms are scored at the same fidelity as the searching arms
        # when a staged schedule exists.  The old path used `fitness` (stage 0,
        # 8K) while every searching arm reported the 64K finalist.
        static_fit = stage_fns[-1] if stage_fns else fitness
        fit = float(static_fit(problem.entries(ch))) if static_fit is not None else float("nan")
        res = SearchResult(ch, fit, [fit], 1 if static_fit is not None else 0, 0, [],
                           generation_records=[], cross_stats=problem.cross_stats_summary())
        meta["init_per_type"] = problem.per_type(ch)
    else:
        if shared_start is not None:
            initial = problem.adopt_allocation(shared_start)
            init_meta = {"init": "shared", "init_restarts": 1, "init_fitness": None,
                         "start_repair_moves": problem.last_repair_moves}
        else:
            initial, init_meta = problem.start_chromosome(np.random.default_rng([seed, 0x1F17]),
                                                          fitness)
        meta.update(init_meta)
        meta["init_per_type"] = problem.per_type(initial)
        meta["init_repair_moves"] = getattr(problem, "last_repair_moves", 0)
        if fitness is not None and init_meta.get("init_fitness") is not None:
            print(f"  init: {init_meta['init']} x{init_meta['init_restarts']} "
                  f"-> start fitness {init_meta['init_fitness']:.5f}")
        if stage_fns:
            # E14/D05: the production search is the staged one.  The flat path below
            # is kept only for `--flat` diagnostics and for callers that pass a
            # single fitness object on purpose; it is never reached by the grid.
            surv = list(survivors) if survivors else [4, 1]
            if strategy == "random":
                out = random_search_staged(problem, stage_fns, generations=generations,
                                           lam=lam, seed=seed, initial=initial,
                                           log_every=log_every,
                                           pool_size=(surv[0] if surv else 4))
            else:
                out = evolve_staged(problem, stage_fns, surv, generations=generations,
                                    lam=lam, seed=seed, patience=patience,
                                    log_every=log_every, callback=callback,
                                    initial=initial)
            res = out["result"]
            meta["staged"] = True
            meta["survivors"] = out.get("survivors", surv)
            meta["n_evals_per_stage"] = out.get("n_evals_per_stage")
            meta["stage_records"] = out.get("records")
            if "escalated_fitness" in out:
                meta["escalated_fitness"] = out["escalated_fitness"]
            if "finalist_pool" in out:
                meta["finalist_pool"] = out["finalist_pool"]
            if stage_meta:
                meta["stages"] = stage_meta
        elif strategy == "random":
            res = random_search(problem, fitness, generations=generations, lam=lam,
                                seed=seed, initial=initial, log_every=log_every)
        else:
            res = evolve(problem, fitness, generations=generations, lam=lam, seed=seed,
                         patience=patience, log_every=log_every, callback=callback,
                         initial=initial)
    return problem, res, meta


def main(argv=None):
    args = parse_args(argv)
    from .adapters import qwen as qm
    from .config import load_config
    from .database import HybridDatabase
    from . import evaluate as ev

    cfg = load_config(args.config)
    db = HybridDatabase(args.db)
    if db.manifest["build_hash"] != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database; rebuild or fix the config")
    target = float(cfg.search["targets"][0] if args.target is None else args.target)
    strategy = args.strategy or args.arm or cfg.search["strategy"]
    seed = int(cfg.search["seeds"][0] if args.seed is None else args.seed)
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = qm.load_model(args.model or cfg.model["id"], device, args.dtype or cfg.model["dtype"],
                          cfg.model.get("revision"))
    db.preload(args.db_device or "cpu")
    compressor = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    splits = db.load_calibration()
    n = int(cfg.search["fitness"]["n_seqs"])
    L = int(cfg.search["fitness"]["context_len"])
    fitness = qm.KLFitness(model, compressor, db, splits["fitness"][:n, :L],
                           batch_size=int(cfg.search["fitness"]["batch_size"]),
                           cache_device=args.cache_device or cfg.search["fitness"]["cache_device"],
                           cache_dtype=cfg.search["fitness"]["cache_dtype"])
    print(f"fitness dense round-off {fitness.dense_roundoff:.3e}")

    holder = {"problem": None}
    def checkpoint(gen, parent, parent_fit, history):
        every = int(cfg.runtime.get("checkpoint_every", 10) if args.checkpoint_every is None
                    else args.checkpoint_every)
        if every and gen % every == 0 and holder["problem"] is not None:
            partial = SearchResult(parent, parent_fit, history, -1, gen)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(result_to_dict(holder["problem"], partial, holder["meta"], status="running"), f, indent=2)

    t0 = time.time()
    problem, res, meta = run(cfg, db, target, strategy, seed, model=model, compressor=compressor,
                             fitness=fitness, generations=args.generations, lam=args.lam,
                             patience=args.patience, p_op_switch=args.p_op_switch,
                             p_cross_type=args.p_cross_type, cross_type=args.cross_type,
                             log_every=args.log_every, callback=checkpoint, holder=holder)
    holder["problem"] = problem
    meta["timings"] = {"search_s": time.time() - t0,
                       "eval_median_s": float(np.median(res.eval_seconds)) if res.eval_seconds else None,
                       "n_eval_times": len(res.eval_seconds)}
    out = result_to_dict(problem, res, meta)
    whole, tblock = problem.realised(res.best)
    print(f"\nBest: fitness {res.best_fitness:.5f} | whole {whole:.4f} | target-block {tblock:.4f} | "
          f"{res.n_unique_evals} evals | {out['timings']['search_s']:.0f}s")

    if not args.no_final_eval:
        print("Final test evaluation (streamed) ...")
        out["test"] = ev.evaluate_test(model, compressor, problem.entries(res.best), splits["test"],
                                       db=db, context_len=int(cfg.evaluation["test"]["context_len"]),
                                       batch_size=int(cfg.evaluation["test"]["batch_size"]))
        out["test"]["dense_roundoff"] = fitness.dense_roundoff
        out["test_kl"] = out["test"]["kl"]
        out["test_perplexity"] = out["test"]["ppl"]
        out["dense_perplexity"] = out["test"]["dense_ppl"]
        out["test_context_len"] = out["test"]["context_len"]
        print(f"  test KL {out['test']['kl']:.5f} | test PPL {out['test']['ppl']:.3f} | "
              f"dense PPL {out['test']['dense_ppl']:.3f}")
    compressor.set_dense()
    _sanitize(out)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(f"Saved {args.out}")


def _sanitize(obj):
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if isinstance(v, float) and not np.isfinite(v):
                obj[k] = None
            else:
                _sanitize(v)
    elif isinstance(obj, list):
        for v in obj:
            _sanitize(v)


if __name__ == "__main__":
    main()
