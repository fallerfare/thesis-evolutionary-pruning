"""Compare matched cross-type adjustment policies on both geometries.

Policies: one-rung adjustment (current), alternative k (k-2..k+2), reject.
No model/GPU.

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_cross_adjust.py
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

OUT = _HERE.parent / "out" / "probe_cross_adjust.json"
GEOMS = (
    ("0.5B", ROOT / "outputs" / "databases" / "qwen05_probe_v4",
     ROOT / "configs" / "qwen05_probe.json"),
    ("1.5B", ROOT / "outputs" / "databases" / "qwen15_probe_v4",
     ROOT / "configs" / "qwen15_probe.json"),
)
TARGETS = (0.10, 0.20, 0.30)
MODES = ("hybrid", "prune", "svd", "fixed_operator")
ADJUST = ("rung", "k", "reject")
DIRS = ("attention", "mlp")


def _dec(x):
    return None if x is None else float(f"{x:.10g}")


def _problem(cfg, db, target, mode, adjust):
    return algorithm.build_problem(
        cfg, db, target, mode, cross_type="matched", cross_adjust=adjust,
        p_cross_type=1.0, p_op_switch=0.0, init_mode="random", init_restarts=1)


def _starts(p, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        try:
            out.append(p.random_allocation(rng))
        except algorithm.InfeasibleTarget:
            out.append(p.uniform_allocation())
    return out


def _stats(metas):
    if not metas:
        return {"n": 0}
    totals = [m["residual_total"] for m in metas]
    constructed = [m["residual"] for m in metas]
    return {
        "n": len(metas),
        "k": dict(collections.Counter(m["k"] for m in metas)),
        "max_abs_constructed": max(abs(x) for x in constructed),
        "max_abs_total": max(abs(x) for x in totals),
        "mean_abs_total": _dec(statistics.fmean(abs(x) for x in totals)),
        "adjusted": sum(m["adjusted"] for m in metas),
        "max_abs_adjustment": max((abs(m["adjustment_step"]) for m in metas), default=0),
        "rung_steps_mean": _dec(statistics.fmean(m["rung_steps"] for m in metas)),
        "rung_steps_max": max(m["rung_steps"] for m in metas),
        "genes_mean": _dec(statistics.fmean(m["genes_changed"] for m in metas)),
        "genes_max": max(m["genes_changed"] for m in metas),
        "max_band_offset": max((m.get("band_offset", 0) for m in metas), default=None),
    }


def run_cell(p, target, mode, adjust, seed=17):
    rng = np.random.default_rng(seed)
    starts = _starts(p, 50, seed)
    reasons = collections.Counter()
    returned = []
    for st in starts:
        for _ in range(20):
            child, info = p._cross_type_matched(st, rng)
            if child is None:
                reasons[info.get("reason") or "unknown"] += 1
            else:
                info["band_offset"] = int(p.cost(child) - p.budget_hi)
                returned.append(info)
    by_dir = {}
    for direction in DIRS:
        dir_rng = np.random.default_rng(seed + 1)
        dir_starts = _starts(p, 50, seed + 2)
        ok, dir_reasons, dir_metas = 0, collections.Counter(), []
        for st in dir_starts:
            child, info = p._cross_type_matched(st, dir_rng, direction)
            if child is None:
                dir_reasons[info.get("reason") or "unknown"] += 1
            else:
                ok += 1
                info["band_offset"] = int(p.cost(child) - p.budget_hi)
                dir_metas.append(info)
        by_dir[direction] = {"returned": ok, "starts": len(dir_starts),
                             "fraction": _dec(ok / len(dir_starts)),
                             "rejected": dict(dir_reasons), "locality": _stats(dir_metas)}
    return {"fuzz": {"draws": len(starts) * 20, "returned": len(returned),
                     "rejected": dict(reasons), "locality": _stats(returned)},
            "directions": by_dir}


def main():
    out = {"probe": "cross-type adjustment comparison", "date": "2026-12-17",
           "search_code_version": algorithm.SEARCH_CODE_VERSION, "geometries": {}}
    for label, db_path, cfg_path in GEOMS:
        if not db_path.exists():
            print(f"missing {db_path}")
            continue
        db = HybridDatabase(db_path)
        cfg = load_config(cfg_path)
        if db.build_hash != cfg.build_hash:
            raise SystemExit(f"{label}: hash mismatch")
        entry = {"build_hash": db.build_hash, "dims": db.dims.as_dict(), "targets": {}}
        for target in TARGETS:
            trow = {}
            for mode in MODES:
                trow[mode] = {}
                for adjust in ADJUST:
                    p = _problem(cfg, db, target, mode, adjust)
                    trow[mode][adjust] = run_cell(p, target, mode, adjust)
                print(f"{label} t{target} {mode} done")
            entry["targets"][str(target)] = trow
        out["geometries"][label] = entry
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for label, entry in out["geometries"].items():
        print(f"\n== {label} ==")
        for target, modes in entry["targets"].items():
            for mode in MODES:
                for adjust in ADJUST:
                    c = modes[mode][adjust]
                    f = c["fuzz"]
                    a = c["directions"]["attention"]
                    m = c["directions"]["mlp"]
                    print(f"  t{target} {mode:15s} {adjust:6s} "
                          f"ret {f['returned']}/{f['draws']} rej {f['rejected']} "
                          f"tot<={f['locality'].get('max_abs_total')} adj={f['locality'].get('adjusted')} "
                          f"dir A {a['fraction']} M {m['fraction']}")
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
