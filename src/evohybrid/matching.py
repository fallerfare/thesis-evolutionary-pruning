"""F7 matched-budget procedure (B08/M09, Chapter 3 §3.6.3).

Two requirements that are easy to confuse:

* the **band** (``budget_band``, delta = 0.005) decides whether a candidate is
  *feasible* — it is an admission rule;
* the **margin** decides whether two arms are *comparable* — 0.05 percentage
  points of the dense whole-model count against one common anchor, the target
  budget itself (10.00 / 20.00 / 30.00 %).

This module implements only the second.  It is fitness-blind by construction:
nothing here receives, reads or stores a KL, a perplexity or a fitness value.
The procedure, exactly as frozen (the multi-move equaliser replaced the
single-move version on 2026-12-14, audit W1/G1.1; ``MAX_ADJUSTMENT_MOVES`` is
the pre-registered cap):

1. the anchor is the target's MAC ceiling, ``⌊(1−R)·M⌋``;
2. an arm inside ``0.0005·M`` of the anchor is matched, with no adjustment;
3. otherwise a bounded sequence of at most ``K = 24`` deterministic single-block
   rung moves is applied, each chosen by cost distance to the anchor, ties
   broken by lowest block index and then by the smaller move; the sequence stops
   at the first state inside the margin, never revisits a state, never changes an
   arm's operator restriction, and never leaves the feasibility band;
4. the adjusted arm must land inside the margin; if no sequence of at most K
   moves does, the pair is **unmatched** and no claim is drawn;
5. every compared pair records both sides' realised costs, residuals, every
   move of the adjustment (if any), and whether the margin holds.

One move could not close the residuals the stored plans actually had (0.25–0.46
pp need 8–9 moves), so the equaliser is a sequence, not a single step.  The cap
is finite because the procedure must terminate; at K=24 every measured residual
is reachable from inside the band, and K is small relative to the 48–56 blocks.

An adjusted configuration is a *new* measurement: it must be re-evaluated under
the full test protocol before it enters a table.  ``--reevaluate`` does that and
writes a separate record; the original result files are never overwritten.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from . import algorithm, contract

MARGIN_FRACTION = 0.0005  # 0.05 percentage points of the dense whole-model count
MAX_ADJUSTMENT_MOVES = 24  # pre-registered cap on the deterministic equaliser (G1.1)

_OP_CODE = {name: code for code, name in algorithm.OP_NAMES.items()}


def anchor_macs(target: float, dims: contract.ModelDims) -> int:
    """The single number every arm is matched against: the target's MAC ceiling."""
    return contract.budget_whole(float(target), dims)


def margin_macs(dims: contract.ModelDims) -> int:
    return int(round(MARGIN_FRACTION * dims.whole_model))


def residual_pp(cost: int, anchor: int, dims: contract.ModelDims) -> float:
    return (cost - anchor) / dims.whole_model


def holds(cost: int, anchor: int, dims: contract.ModelDims) -> bool:
    """Inside the margin, using the same rounded MAC count that is reported."""
    return abs(cost - anchor) <= margin_macs(dims)


@dataclass(frozen=True)
class Move:
    """One legal single-block rung move, with its resulting whole-model cost."""

    block_index: int
    block: str
    operator: str
    rung_from: int
    rung_to: int
    cost: int

    def as_dict(self) -> dict:
        return {"block_index": self.block_index, "block": self.block,
                "operator": self.operator, "rung_from": self.rung_from,
                "rung_to": self.rung_to, "cost": self.cost}


def enumerate_moves(problem, ch, allowed=None) -> List[Move]:
    """Every legal ±1 rung move on one block that keeps the arm feasible.

    ``allowed`` is the per-block operator list of the arm being matched (its own
    ``SearchProblem.allowed``); passing it keeps the adjustment inside that
    arm's operator scope.  Without it the list falls back to ``problem.allowed``,
    which is the hybrid scope.
    """
    out: List[Move] = []
    for i in range(problem.N):
        cur = int(ch.ops[i])
        # A dense block has no operator yet; raising it takes any operator the arm
        # allows.  Every other block keeps its operator, as F7 step 5 requires.
        ops = list((allowed[i] if allowed is not None else problem.allowed[i])) \
            if cur == 0 else [cur]
        for step in (-1, 1):
            rung = int(ch.rungs[i]) + step
            if rung < 0 or rung > problem._max_rung[i]:
                continue
            for op in ops:
                try:
                    problem.entry(i, op, rung)
                except (KeyError, StopIteration):
                    continue  # that operator is not offered at that rung
                cand = ch.copy()
                cand.rungs[i] = rung
                cand.ops[i] = op if rung > 0 else 0
                cost = problem.cost(cand)
                if not (problem.budget_lo <= cost <= problem.budget_hi):
                    continue
                out.append(Move(i, problem.blocks[i].name, algorithm.OP_NAMES[op],
                                int(ch.rungs[i]), rung, cost))
    return out


def choose_move(moves: Iterable[Move], anchor: int) -> Optional[Move]:
    """Deterministic: nearest cost to the anchor, then lowest block index, then smaller move.

    No fitness value can influence this ordering because none is passed in.
    """
    moves = list(moves)
    if not moves:
        return None
    return min(moves, key=lambda m: (abs(m.cost - anchor), m.block_index, abs(m.rung_to - m.rung_from)))


def apply_move(ch, move: Move):
    """The chromosome after one move; a block raised out of dense takes the move's operator."""
    cand = ch.copy()
    cand.rungs[move.block_index] = move.rung_to
    if move.rung_to == 0:
        cand.ops[move.block_index] = int(algorithm.DENSE)
    else:
        cur = int(ch.ops[move.block_index])
        cand.ops[move.block_index] = cur if cur else _OP_CODE[move.operator]
    return cand


def equalise(problem, ch, anchor: int, max_moves: int = MAX_ADJUSTMENT_MOVES,
             allowed=None):
    """Apply up to ``max_moves`` deterministic legal moves toward the anchor.

    Returns the final chromosome and the ordered list of moves.  The loop stops
    at the first state inside the margin, when no legal unvisited move exists, or
    at the cap.  Every intermediate state is inside the feasibility band because
    ``enumerate_moves`` filters on it; no fitness value is read anywhere.
    ``allowed`` is the matched arm's own per-block operator list.
    """
    moves: List[Move] = []
    cur = ch
    seen = {cur.key()}
    while not holds(problem.cost(cur), anchor, problem.dims) and len(moves) < max_moves:
        fresh = [m for m in enumerate_moves(problem, cur, allowed)
                 if apply_move(cur, m).key() not in seen]
        move = choose_move(fresh, anchor)
        if move is None:
            break
        cur = apply_move(cur, move)
        seen.add(cur.key())
        moves.append(move)
    return cur, moves


def plan(problem, ch, target: float, allowed=None) -> dict:
    """Decide whether one arm is matched, and if not, the adjustment sequence to try.

    ``allowed`` is the matched arm's own per-block operator list (its
    ``SearchProblem.allowed``), so an adjustment cannot hand a single-operator
    or fixed-rule arm an operator it does not permit.
    """
    dims = problem.dims
    anchor = anchor_macs(target, dims)
    cost = problem.cost(ch)
    rec = {
        "target": float(target),
        "anchor_macs": int(anchor),
        "margin_macs": margin_macs(dims),
        "margin_pp": MARGIN_FRACTION * 100,
        "max_adjustment_moves": MAX_ADJUSTMENT_MOVES,
        "realized_reduction": 1.0 - cost / dims.whole_model,
        "residual_macs": int(cost - anchor),
        "residual_pp": residual_pp(cost, anchor, dims) * 100,
        "margin_holds": bool(holds(cost, anchor, dims)),
        "adjustment": None,
        "adjustments": [],
        "n_moves": 0,
        "unmatched": False,
        "reason": None,
        "adjusted_chromosome": None,
    }
    if rec["margin_holds"]:
        return rec
    cand, moves = equalise(problem, ch, anchor, allowed=allowed)
    rec["adjustments"] = [m.as_dict() for m in moves]
    rec["n_moves"] = len(moves)
    if not moves:
        rec.update(unmatched=True,
                   reason="no legal sequence of moves keeps the arm inside the band")
        return rec
    rec["adjustment"] = moves[0].as_dict()  # first move, kept for older readers
    new_cost = problem.cost(cand)
    rec["adjusted_reduction"] = 1.0 - new_cost / dims.whole_model
    rec["adjusted_residual_macs"] = int(new_cost - anchor)
    rec["adjusted_residual_pp"] = residual_pp(new_cost, anchor, dims) * 100
    rec["adjusted_margin_holds"] = bool(holds(new_cost, anchor, dims))
    rec["adjusted_chromosome"] = {"rungs": [int(r) for r in cand.rungs],
                                  "ops": [int(o) for o in cand.ops]}
    if not rec["adjusted_margin_holds"]:
        rec.update(unmatched=True,
                   reason=(f"no sequence of at most {MAX_ADJUSTMENT_MOVES} legal moves "
                           "reaches the margin from this arm"))
    return rec


def pair_record(target: float, dims: contract.ModelDims,
                a: str, a_plan: dict, b: str, b_plan: dict) -> dict:
    """One compared pair, in the fields F7 §3 asks for."""
    both_matched = (a_plan["margin_holds"] or a_plan.get("adjusted_margin_holds", False)) and \
                   (b_plan["margin_holds"] or b_plan.get("adjusted_margin_holds", False))
    return {
        "target": float(target),
        "anchor_macs": int(a_plan["anchor_macs"]),
        "margin_macs": int(a_plan["margin_macs"]),
        "a": {"arm": a, "realized_reduction": a_plan["realized_reduction"],
              "residual_macs": a_plan["residual_macs"],
              "residual_pp": a_plan["residual_pp"],
              "margin_holds": a_plan["margin_holds"],
              "adjustment": a_plan["adjustment"],
              "n_moves": a_plan.get("n_moves", 0),
              "adjustments": a_plan.get("adjustments", []),
              "adjusted_reduction": a_plan.get("adjusted_reduction"),
              "unmatched": a_plan["unmatched"], "reason": a_plan["reason"]},
        "b": {"arm": b, "realized_reduction": b_plan["realized_reduction"],
              "residual_macs": b_plan["residual_macs"],
              "residual_pp": b_plan["residual_pp"],
              "margin_holds": b_plan["margin_holds"],
              "adjustment": b_plan["adjustment"],
              "n_moves": b_plan.get("n_moves", 0),
              "adjustments": b_plan.get("adjustments", []),
              "adjusted_reduction": b_plan.get("adjusted_reduction"),
              "unmatched": b_plan["unmatched"], "reason": b_plan["reason"]},
        "matched": bool(both_matched),
        "claim_allowed": bool(both_matched),
    }


def plan_from_result(problem, payload: dict, target: float, allowed=None) -> dict:
    """Plan for one run record (``best.per_block`` as written by the runner).

    Pass the arm's own ``allowed`` list (from the SearchProblem built for the
    record's strategy) so the adjustment keeps that arm's operator restriction.
    """
    entries = algorithm.entries_from_result(payload, problem.db)
    ch = problem.chromosome_from_entries(entries)
    return plan(problem, ch, target, allowed=allowed)


# --------------------------------------------------------------------------
# CLI: plan a directory of results; optionally re-evaluate the adjustments
# --------------------------------------------------------------------------

def _load_results(paths: Sequence[Path]) -> List[dict]:
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            payload = json.load(f)
        payload["_file"] = str(p)
        out.append(payload)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="F7 matched-budget planning over run records.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--results", nargs="+", required=True, help="result JSON files or directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=float, default=None,
                    help="only plan this target (default: every target found)")
    ap.add_argument("--reevaluate", action="store_true",
                    help="re-measure every adjusted configuration under the test protocol")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    from .config import load_config
    from .database import HybridDatabase

    cfg = load_config(args.config)
    db = HybridDatabase(args.db)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database")

    files: List[Path] = []
    for r in args.results:
        p = Path(r)
        files.extend(sorted(p.glob("*.json")) if p.is_dir() else [p])
    records = _load_results([f for f in files if not f.name.startswith("summary")])

    plans = []
    for payload in records:
        target = float(payload.get("target", args.target or 0.20))
        if args.target is not None and abs(target - args.target) > 1e-9:
            continue
        arm = payload.get("strategy") or payload.get("arm") or "unknown"
        seed = payload.get("seed")
        try:
            # The matching step must see the record's OWN SearchProblem: its
            # per-block ``allowed`` operators (F7 step 5 / D26.1), not the hybrid
            # scope that every arm was previously validated against.
            arm_problem = algorithm.build_problem(cfg, db, target, arm)
            rec = plan_from_result(arm_problem, payload, target,
                                   allowed=arm_problem.allowed)
        except Exception as exc:  # a record that cannot be rebuilt is reported, not skipped
            rec = {"target": target, "unmatched": True, "reason": f"cannot rebuild: {exc}"}
        rec.update({"arm": arm, "seed": seed, "file": payload["_file"]})
        plans.append(rec)

    pairs = []
    hybrids = [p for p in plans if p.get("arm") == "hybrid"]
    for arm_plan in plans:
        if arm_plan.get("arm") == "hybrid":
            continue
        for h in hybrids:
            if abs(arm_plan["target"] - h["target"]) > 1e-9:
                continue
            pairs.append(pair_record(arm_plan["target"], db.dims,
                                     arm_plan.get("arm", "?"), arm_plan,
                                     h.get("arm", "?"), h))

    out = {"config": args.config, "build_hash": db.build_hash,
           "margin_fraction": MARGIN_FRACTION, "plans": plans, "pairs": pairs}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{len(plans)} arm records planned, {len(pairs)} pairs written to {args.out}")
    for p in pairs:
        print(f"  target {p['target']:.2f}  {p['a']['arm'][:18]:18s} vs {p['b']['arm'][:18]:18s}"
              f"  matched={p['matched']}")
    if args.reevaluate:
        _reevaluate(cfg, db, args, out)
    return 0


def _reevaluate(cfg, db, args, plan_obj: dict) -> None:
    """Re-measure every adjusted configuration under the full test protocol.

    The adjusted chromosome is a *new* model: it is evaluated here, written to its
    own record next to the plan, and never substituted for the original result.
    """
    import torch
    from . import evaluate as ev
    from . import provenance
    from .adapters import qwen as qm

    todo = [p for p in plan_obj["plans"] if p.get("adjusted_chromosome")]
    if not todo:
        print("--reevaluate: nothing to re-measure (no adjustments planned)")
        return
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"],
                          cfg.model.get("revision"))
    compressor = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    db.preload("cpu")
    splits = db.load_calibration()
    out_dir = Path(args.out).with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in todo:
        ch = algorithm.Chromosome(
            np.asarray(p["adjusted_chromosome"]["rungs"], dtype=np.int64),
            np.asarray(p["adjusted_chromosome"]["ops"], dtype=np.int8))
        problem = algorithm.build_problem(cfg, db, float(p["target"]), "hybrid")
        entries = problem.entries(ch)
        res = ev.evaluate_test(model, compressor, entries, splits["test"], db=db,
                               context_len=int(cfg.evaluation["test"]["context_len"]),
                               batch_size=int(cfg.evaluation["test"]["batch_size"]))
        tag = f"re_{p.get('arm','arm')}_t{float(p['target']):.2f}_s{p.get('seed')}"
        payload = {"arm": p.get("arm"), "seed": p.get("seed"), "target": p["target"],
                   "source": p.get("file"), "adjustment": p.get("adjustment"),
                   "realized_reduction": p.get("adjusted_reduction"),
                   "margin_holds": p.get("adjusted_margin_holds"), "test": res,
                   "provenance": provenance.git_state()}
        (out_dir / f"{tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  re-evaluated {tag}: KL {res['kl']:.5f} PPL {res['ppl']:.3f}")
    compressor.set_dense()


if __name__ == "__main__":
    raise SystemExit(main())
