"""Structural audit of the production cost-matched cross-type mutation.

Runs the *production* ``SearchProblem(cross_type='matched')`` on both registered
geometries, all three budgets, and the four operator configurations.  No model,
no GPU.

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_cross_type_models.py

Outputs ``docs/audit/probes/out/probe_cross_type_models.json`` (full) and a
short text summary on stdout.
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

OUT = _HERE.parent / "out" / "probe_cross_type_models.json"
GEOMS = (
    ("0.5B", ROOT / "outputs" / "databases" / "qwen05_probe_v4",
     ROOT / "configs" / "qwen05_probe.json"),
    ("1.5B", ROOT / "outputs" / "databases" / "qwen15_probe_v4",
     ROOT / "configs" / "qwen15_probe.json"),
)
TARGETS = (0.10, 0.20, 0.30)
MODES = ("hybrid", "prune", "svd", "fixed_operator")
DIRS = ("attention", "mlp")


def _dec(x):
    return None if x is None else float(f"{x:.10g}")


def _problem(cfg, db, target, mode):
    return algorithm.build_problem(
        cfg, db, target, mode, cross_type="matched", p_cross_type=1.0,
        p_op_switch=0.0, init_mode="random", init_restarts=1)


def _start(p, rng):
    try:
        return p.start_chromosome(rng)[0]
    except algorithm.InfeasibleTarget:
        return p.uniform_allocation()


def fidelity(p, target, mode, n=500):
    rng = np.random.default_rng(7)
    parent = _start(p, np.random.default_rng([0, 0x1F17]))
    out = []
    for direction in DIRS:
        metas, reasons = [], collections.Counter()
        for _ in range(n):
            child, info = p._cross_type_matched(parent, rng, direction)
            if child is None:
                reasons[info.get("reason") or "unknown"] += 1
            else:
                metas.append(info)
        res = [m["residual"] for m in metas]
        out.append({
            "direction": direction,
            "draws": n,
            "returned": len(metas),
            "rejected": dict(reasons),
            "k": dict(collections.Counter(m["k"] for m in metas)),
            "residual_min": min(res) if res else None,
            "residual_max": max(res) if res else None,
            "residual_mean": _dec(statistics.fmean(res)) if res else None,
            "max_abs_residual": max((abs(x) for x in res), default=None),
            "max_abs_residual_total": max((abs(m["residual_total"]) for m in metas), default=None),
            "max_abs_adjustment_step": max((abs(m["adjustment_step"]) for m in metas), default=None),
            "adjusted": sum(m["adjusted"] for m in metas),
            "rung_steps_mean": _dec(statistics.fmean(m["rung_steps"] for m in metas)) if metas else None,
            "genes_mean": _dec(statistics.fmean(m["genes_changed"] for m in metas)) if metas else None,
        })
    return out


def fuzz(p, target, mode, starts_n=100, draws=50, seed=11):
    rng = np.random.default_rng(seed)
    starts = []
    while len(starts) < starts_n:
        try:
            starts.append(p.random_allocation(rng))
        except algorithm.InfeasibleTarget:
            starts.append(p.uniform_allocation())
    reasons = collections.Counter()
    out_of_band = sign_fail = adjusted = 0
    returned = 0
    directions = collections.Counter()
    metas = []
    for st in starts:
        for _ in range(draws):
            child, info = p._cross_type_matched(st, rng)
            if child is None:
                reasons[info.get("reason") or "unknown"] += 1
                continue
            returned += 1
            directions[info["direction"]] += 1
            adjusted += int(info["adjusted"])
            metas.append(info)
            if not p.feasible(child):
                out_of_band += 1
            if info["direction"] == "attention":
                ok = (p.type_macs(child)["attention"] > p.type_macs(st)["attention"]
                      and p.type_macs(child)["mlp"] < p.type_macs(st)["mlp"])
            else:
                ok = (p.type_macs(child)["attention"] < p.type_macs(st)["attention"]
                      and p.type_macs(child)["mlp"] > p.type_macs(st)["mlp"])
            if not ok:
                sign_fail += 1
    return {"starts": len(starts), "draws": starts_n * draws, "returned": returned,
            "rejected": dict(reasons), "out_of_band": out_of_band,
            "sign_fail": sign_fail, "adjusted": adjusted,
            "directions": dict(directions),
            "residual_max_abs": max((abs(m["residual"]) for m in metas), default=None)}


def reachability(p, target, mode, starts_n=200, seed=13):
    rng = np.random.default_rng(seed)
    starts = []
    while len(starts) < starts_n:
        try:
            starts.append(p.random_allocation(rng))
        except algorithm.InfeasibleTarget:
            starts.append(p.uniform_allocation())
    out = {}
    for direction in DIRS:
        ok, shifts = 0, []
        for st in starts:
            child, _info = p._cross_type_matched(st, rng, direction)
            if child is not None:
                ok += 1
                shifts.append(p.per_type(child)["attention"]["share"]
                              - p.per_type(st)["attention"]["share"])
        out[direction] = {"returned": ok, "fraction": _dec(ok / len(starts)),
                          "shift_min": _dec(min(shifts) if shifts else None),
                          "shift_max": _dec(max(shifts) if shifts else None),
                          "shift_mean": _dec(statistics.fmean(shifts) if shifts else None)}
    return {"starts": len(starts), "directions": out}


def main():
    out = {"probe": "production matched cross-type structural audit", "date": "2026-12-17",
           "search_code_version": algorithm.SEARCH_CODE_VERSION, "geometries": {}}
    for label, db_path, cfg_path in GEOMS:
        if not db_path.exists():
            print(f"missing database {db_path}; skipped")
            continue
        db = HybridDatabase(db_path)
        cfg = load_config(cfg_path)
        if db.build_hash != cfg.build_hash:
            raise SystemExit(f"{label}: config/database build_hash mismatch")
        entry = {"build_hash": db.build_hash, "dims": db.dims.as_dict(),
                 "blocks": len(db.blocks), "targets": {}}
        for target in TARGETS:
            trow = {}
            for mode in MODES:
                p = _problem(cfg, db, target, mode)
                trow[mode] = {
                    "fidelity": fidelity(p, target, mode),
                    "fuzz": fuzz(p, target, mode),
                    "reachability": reachability(p, target, mode),
                }
            entry["targets"][str(target)] = trow
            print(f"{label} target {target:.2f} done")
        out["geometries"][label] = entry
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for label, entry in out["geometries"].items():
        print(f"\n== {label} ==")
        for target, modes in entry["targets"].items():
            for mode, rows in modes.items():
                fz = rows["fuzz"]
                reach = rows["reachability"]["directions"]
                print(f"  t{target} {mode:15s} fuzz returned {fz['returned']}/{fz['draws']} "
                      f"oob={fz['out_of_band']} sign={fz['sign_fail']} adj={fz['adjusted']} "
                      f"reach a={reach['attention']['fraction']} m={reach['mlp']['fraction']}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
