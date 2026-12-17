"""Probe: audit of the proposed cost-matched cross-type mutation (2026-12-17).

Run from the repository root, no model / no GPU:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_cross_type_redesign.py

It implements a *reference* cost-matched exchange in this file (subclassing the
production SearchProblem) and audits it against the current database.  The
production code in src/evohybrid is not modified.

Reference rule
--------------
Direction A ("toward attention"): compress one MLP block by one rung and
decompress k attention blocks by one rung each.  Direction B is the mirror.
k is chosen from the *actual* stored rung costs (not nominal constants), and the
mutation then measures its own residual.  If the child is out of band, at most
one same-direction rung adjustment is applied; otherwise the draw is rejected.
No general ``_repair`` call is made on this path.

Outputs
-------
  docs/audit/probes/out/probe_cross_type_redesign.json
  docs/audit/probes/out/probe_cross_type_redesign.txt (summary)
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parent
while not (ROOT / "pyproject.toml").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from evohybrid import algorithm  # noqa: E402
from evohybrid.config import load_config  # noqa: E402
from evohybrid.database import HybridDatabase  # noqa: E402

DB = ROOT / "outputs" / "databases" / "qwen05_probe_v4"
CFG = ROOT / "configs" / "qwen05_probe.json"
TARGETS = (0.10, 0.20, 0.30)
OUT = _HERE.parent / "out" / "probe_cross_type_redesign.json"


def _dec(x):
    return None if x is None else float(f"{x:.10g}")


class MatchedProblem(algorithm.SearchProblem):
    """Production search problem with a reference cost-matched cross-type move."""

    def _cost(self, i, op, rung):
        name = self.blocks[i].name
        oname = "dense" if rung == 0 else algorithm.OP_NAMES[int(op)]
        return int(self.db.entry(name, oname, rung).actual_macs)

    def _compress(self, ch, i, rng):
        """One rung up (more compression).  Returns (new_ch, step) or None."""
        r = int(ch.rungs[i])
        op = int(ch.ops[i])
        if r >= self._max_rung[i]:
            return None
        new_r = r + 1
        new_op = op if r > 0 else int(rng.choice(self.allowed[i]))
        step = self._cost(i, new_op, new_r) - self._cost(i, op, r)
        out = ch.copy()
        out.rungs[i] = new_r
        out.ops[i] = new_op
        return out, step

    def _decompress(self, ch, i):
        """One rung down (less compression).  Returns (new_ch, step) or None."""
        r = int(ch.rungs[i])
        if r <= 0:
            return None
        new_r = r - 1
        new_op = algorithm.DENSE if new_r == 0 else int(ch.ops[i])
        step = self._cost(i, new_op, new_r) - self._cost(i, int(ch.ops[i]), r)
        out = ch.copy()
        out.rungs[i] = new_r
        out.ops[i] = new_op
        return out, step

    def _choose_k(self, mlp_step, att_step, max_k):
        if att_step == 0 or max_k <= 0:
            return None
        k = int(round(abs(mlp_step) / abs(att_step)))
        return max(1, min(k, max_k))

    def _allocate_rungs(self, ch, indices, k, mode, rng):
        """Allocate k rungs across blocks with capacity; repeats allowed.

        mode='compress' uses max_rung - rung; mode='decompress' uses rung.
        Returns a list of block indices (length k), or None if capacity is short.
        """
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

    def draw(self, parent, rng, direction=None):
        """Return (child, metadata, reject_reason).  direction: 'attention' or 'mlp'."""
        if direction is None:
            direction = "attention" if rng.random() < 0.5 else "mlp"
        att = [i for i in self._by_type["attention"]]
        mlp = [i for i in self._by_type["mlp"]]

        if direction == "attention":
            # compress one MLP block, decompress k attention rungs (repeats allowed)
            comp = [i for i in mlp if parent.rungs[i] < self._max_rung[i]]
            decomp = [i for i in att if parent.rungs[i] > 0]
            if not comp or not decomp:
                return None, None, "no_candidates"
            m = int(rng.choice(comp))
            c1, mlp_step = self._compress(parent, m, rng)
            att_steps = []
            for i in decomp:
                d = self._decompress(parent, i)
                if d is not None:
                    att_steps.append(d[1])
            if not att_steps:
                return None, None, "no_candidates"
            k = self._choose_k(mlp_step, statistics.median(att_steps), sum(decomp))
            plan = self._allocate_rungs(parent, decomp, k, "decompress", rng) if k else None
            if plan is None:
                return None, None, "insufficient_rungs"
            child = c1
            att_total = 0
            for i in plan:
                child, step = self._decompress(child, i)
                att_total += step
            mlp_delta = mlp_step
            residual = att_total + mlp_delta
            sign_ok = lambda c: (self.type_macs(c)["attention"] > self.type_macs(parent)["attention"]
                                 and self.type_macs(c)["mlp"] < self.type_macs(parent)["mlp"])
        else:
            # compress k attention rungs (repeats allowed), decompress one MLP block
            comp = [i for i in att if parent.rungs[i] < self._max_rung[i]]
            decomp = [i for i in mlp if parent.rungs[i] > 0]
            if not comp or not decomp:
                return None, None, "no_candidates"
            d = int(rng.choice(decomp))
            c1, mlp_step = self._decompress(parent, d)
            att_steps = []
            for i in comp:
                c = self._compress(parent, i, rng)
                if c is not None:
                    att_steps.append(c[1])
            if not att_steps:
                return None, None, "no_candidates"
            k = self._choose_k(mlp_step, statistics.median(att_steps), sum(comp))
            plan = self._allocate_rungs(parent, comp, k, "compress", rng) if k else None
            if plan is None:
                return None, None, "insufficient_rungs"
            child = c1
            att_total = 0
            for i in plan:
                child, step = self._compress(child, i, rng)
                att_total += step
            residual = att_total + mlp_step
            sign_ok = lambda c: (self.type_macs(c)["attention"] < self.type_macs(parent)["attention"]
                                 and self.type_macs(c)["mlp"] > self.type_macs(parent)["mlp"])

        c0 = self.cost(child)
        adjusted = 0
        if not (self.budget_lo <= c0 <= self.budget_hi):
            # one same-direction adjustment only
            if c0 < self.budget_lo:
                # need more cost, same split direction: decompress one more of the
                # type we already decompressed
                pool = [i for i in (att if direction == "attention" else mlp)
                        if child.rungs[i] > 0]
                for i in pool:
                    cand, step = self._decompress(child, i)
                    if step > 0 and self.budget_lo <= self.cost(cand) <= self.budget_hi:
                        child, adjusted = cand, 1
                        residual += step
                        break
            else:
                # need less cost: compress one more of the type we already compressed
                pool = [i for i in (mlp if direction == "attention" else att)
                        if child.rungs[i] < self._max_rung[i]]
                for i in pool:
                    cand, step = self._compress(child, i, rng)
                    if step < 0 and self.budget_lo <= self.cost(cand) <= self.budget_hi:
                        child, adjusted = cand, 1
                        residual += step
                        break

        if not (self.budget_lo <= self.cost(child) <= self.budget_hi):
            return None, None, "band"
        if not sign_ok(child):
            return None, None, "sign"
        meta = {
            "direction": direction,
            "k": int(k),
            "mlp_step": int(mlp_step),
            "attention_step_median": int(statistics.median(att_steps)),
            "residual": int(residual),
            "adjusted": adjusted,
            "cost_offset": int(self.cost(child) - self.budget_hi),
            "blocks_changed": int(np.sum(child.rungs != parent.rungs)),
            "rung_steps": int(np.abs(child.rungs.astype(np.int64) - parent.rungs.astype(np.int64)).sum()),
        }
        return child, meta, None

    def _cross_type_swap(self, parent, rng):
        child, meta, reason = self.draw(parent, rng)
        self.last_cross_meta = meta
        self.last_cross_reason = reason
        return child


def fidelity_section(problem, out):
    rows = []
    for target in TARGETS:
        for direction in ("attention", "mlp"):
            p = MatchedProblem(problem.blocks, problem.db, target, 0.005,
                               init_mode="random", init_restarts=3)
            init = p.start_chromosome(np.random.default_rng([0, 0x1F17]))[0]
            rng = np.random.default_rng(7)
            metas, reasons = [], collections.Counter()
            for _ in range(2000):
                child, meta, reason = p.draw(init, rng, direction)
                if child is None:
                    reasons[reason] += 1
                else:
                    metas.append(meta)
            res = [m["residual"] for m in metas]
            rows.append({
                "target": target,
                "direction": direction,
                "draws": 2000,
                "returned": len(metas),
                "rejected": dict(reasons),
                "k_values": dict(collections.Counter(m["k"] for m in metas)),
                "residual_min": min(res) if res else None,
                "residual_mean": _dec(statistics.fmean(res)) if res else None,
                "residual_max": max(res) if res else None,
                "max_abs_residual": max((abs(x) for x in res), default=None),
                "adjusted": sum(m["adjusted"] for m in metas),
                "rung_steps_mean": _dec(statistics.fmean(m["rung_steps"] for m in metas)) if metas else None,
                "blocks_changed_mean": _dec(statistics.fmean(m["blocks_changed"] for m in metas)) if metas else None,
                "offset_min": min((m["cost_offset"] for m in metas), default=None),
                "offset_max": max((m["cost_offset"] for m in metas), default=None),
            })
    out["fidelity"] = rows


def fuzz_section(problem, out):
    rows = []
    for target in TARGETS:
        p = MatchedProblem(problem.blocks, problem.db, target, 0.005,
                           init_mode="random", init_restarts=3)
        rng = np.random.default_rng(11)
        starts = [p.random_allocation(rng) for _ in range(200)]
        reasons = collections.Counter()
        checked = 0
        out_of_band = 0
        sign_fail = 0
        metas = []
        for st in starts:
            for _ in range(50):
                child, meta, reason = p.draw(st, rng)
                checked += 1
                if child is None:
                    reasons[reason] += 1
                    continue
                if not p.feasible(child):
                    out_of_band += 1
                if not (p.type_macs(child)["attention"] != p.type_macs(st)["attention"]
                        and p.type_macs(child)["mlp"] != p.type_macs(st)["mlp"]):
                    sign_fail += 1
                metas.append(meta)
        rows.append({
            "target": target,
            "starts": len(starts),
            "draws": checked,
            "returned": len(metas),
            "rejected": dict(reasons),
            "out_of_band": out_of_band,
            "sign_fail": sign_fail,
            "adjusted": sum(m["adjusted"] for m in metas),
            "direction_counts": dict(collections.Counter(m["direction"] for m in metas)),
        })
    out["fuzz"] = rows


def reachability_section(problem, out):
    rows = []
    for target in TARGETS:
        p = MatchedProblem(problem.blocks, problem.db, target, 0.005,
                           init_mode="random", init_restarts=3)
        rng = np.random.default_rng(13)
        starts = [p.random_allocation(rng) for _ in range(1000)]
        per_dir = {}
        for direction in ("attention", "mlp"):
            ok = 0
            shift = []
            for st in starts:
                child, meta, reason = p.draw(st, rng, direction)
                if child is not None:
                    ok += 1
                    shift.append(p.per_type(child)["attention"]["share"]
                                 - p.per_type(st)["attention"]["share"])
            per_dir[direction] = {
                "returned": ok,
                "fraction": _dec(ok / len(starts)),
                "share_shift_min": _dec(min(shift) if shift else None),
                "share_shift_max": _dec(max(shift) if shift else None),
                "share_shift_mean": _dec(statistics.fmean(shift) if shift else None),
            }
        rows.append({"target": target, "starts": len(starts), "directions": per_dir})
    out["reachability"] = rows


def control_section(problem, out):
    rows = []
    for target in TARGETS:
        p = MatchedProblem(problem.blocks, problem.db, target, 0.005,
                           init_mode="random", init_restarts=3, p_op_switch=0.0,
                           p_cross_type=1.0)
        init = p.start_chromosome(np.random.default_rng([0, 0x1F17]))[0]
        s0 = p.per_type(init)["attention"]["share"]
        for label, sign in (("maximise_share", -1.0), ("minimise_share", 1.0)):
            def fit(entries, sign=sign):
                return sign * p.per_type(p.chromosome_from_entries(entries))["attention"]["share"]
            res = algorithm.evolve(p, fit, generations=80, lam=16, seed=0, initial=init)
            rows.append({
                "target": target,
                "objective": label,
                "start_share": _dec(s0),
                "final_share": _dec(p.per_type(res.best)["attention"]["share"]),
                "generations": res.generations_run,
                "mutation_counts": res.mutation_counts,
                "offset_from_ceiling": int(p.cost(res.best) - p.budget_hi),
            })
    out["control"] = rows


def surrogate_section(problem, out):
    """Search-dynamics check on the in-sample block-error surrogate.

    This is NOT a KL result and must not be read as one; it shows only whether the
    larger move changes the trajectory/acceptance pattern.  The model-dependent
    p_cross selection is a separate run.
    """
    rows = []
    for label, p_cross, cls in (
        ("control_0.30", 0.30, algorithm.SearchProblem),
        ("matched_0.05", 0.05, MatchedProblem),
        ("matched_0.15", 0.15, MatchedProblem),
        ("matched_0.30", 0.30, MatchedProblem),
    ):
        p = cls(problem.blocks, problem.db, 0.20, 0.005,
                init_mode="random", init_restarts=3, p_cross_type=p_cross)
        init = p.start_chromosome(np.random.default_rng([0, 0x1F17]))[0]
        def fit(entries):
            return float(sum(e.block_error or 0.0 for e in entries))
        res = algorithm.evolve(p, fit, generations=50, lam=16, seed=0, initial=init)
        rows.append({
            "variant": label,
            "p_cross_type": p_cross,
            "generations": res.generations_run,
            "final_surrogate": _dec(res.best_fitness),
            "start_surrogate": _dec(fit(p.entries(init))),
            "split_shift": _dec(p.per_type(res.best)["attention"]["share"]
                                - p.per_type(init)["attention"]["share"]),
            "mutation_counts": res.mutation_counts,
            "n_unique_evals": res.n_unique_evals,
            "note": "block-error surrogate; search-dynamics only, not a KL result",
        })
    out["surrogate_dynamics"] = rows


def main():
    db = HybridDatabase(DB)
    cfg = load_config(CFG)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config/database build_hash mismatch")
    problem = algorithm.build_problem(cfg, db, 0.20, "hybrid")
    out = {"probe": "cost-matched cross-type redesign audit", "date": "2026-12-17",
           "build_hash": db.build_hash, "dims": db.dims.as_dict(),
           "blocks": len(db.blocks)}
    fidelity_section(problem, out)
    fuzz_section(problem, out)
    reachability_section(problem, out)
    control_section(problem, out)
    surrogate_section(problem, out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2)[:16000])
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
