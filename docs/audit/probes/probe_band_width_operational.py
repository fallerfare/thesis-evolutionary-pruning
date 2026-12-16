"""How narrow may the budget band be before the search stops moving?

`M11` fixes delta = 0.5 pp.  The measured constraint it has to satisfy is the
granularity of the uniform allocator, not a quality criterion: a shared
compression fraction applied to all blocks of a type moves the whole model in
steps of 0.5572 pp (one query head on every attention block) or 6.2689 pp (one
rung on every MLP block), and no point of that staircase lies within 1.0-2.1 pp
of the ceiling at any target, so the repair is required at every delta.  delta
then sets how tightly the repair has to land: it must exceed one MLP rung
(0.2612 pp) for the last move to be a block-level move, and it must stay below
the staircase spacing (0.5572 pp) so that at most one uniform level can satisfy
the band.  This probe measures the operational cost of shrinking delta: the
fraction of mutations that return the parent unchanged (every retry rejected or
repaired back to the parent) and the mean repair moves per accepted mutation, for
each candidate delta and target.

No model, no database tensors of consequence: allocations only.

Run:
    ./.venv/Scripts/python.exe docs/audit/probes/probe_band_width_operational.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evohybrid import algorithm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v4"
DELTAS = (0.005, 0.0025, 0.001, 0.0005)
TARGETS = (0.10, 0.20, 0.30)
MUTATIONS = 2000
OUT = Path("outputs/runtime/probe_band_width_operational_v4.json")


def main() -> None:
    cfg = load_config(CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("db hash mismatch")
    db.preload("cpu")

    att_i = problem_head = None
    rows = []
    for target in TARGETS:
        for delta in DELTAS:
            p = algorithm.SearchProblem(db.blocks, db, target, delta,
                                       operator_rule="fixed_rule",
                                       p_op_switch=float(cfg.search["p_op_switch"]),
                                       p_cross_type=float(cfg.search["p_cross_type"]))
            base = p.uniform_allocation()
            _, start_repairs = p._repair(base)
            rng = np.random.default_rng(0)
            unchanged = 0
            repairs = []
            costs = []
            for _ in range(MUTATIONS):
                child, counts = p.mutate(base, rng)
                repairs.append(int(p.last_repair_moves))
                costs.append(p.cost(child))
                if all(int(child.rungs[i]) == int(base.rungs[i]) and int(child.ops[i]) == int(base.ops[i])
                       for i in range(p.N)):
                    unchanged += 1
            att_i = p._by_type["attention"][0]
            mlp_i = p._by_type["mlp"][0]
            head_step = (p.entry(att_i, algorithm.DENSE, 0).actual_macs
                         - p.entry(att_i, algorithm.PRUNE, 1).actual_macs)
            mlp_step = (p.entry(mlp_i, algorithm.DENSE, 0).actual_macs
                        - p.entry(mlp_i, algorithm.PRUNE, 1).actual_macs)
            rows.append({
                "target": target, "delta_pp": delta * 100,
                "band_macs": int(p.budget_hi - p.budget_lo),
                "band_macs_per_head": (p.budget_hi - p.budget_lo) / head_step,
                "band_macs_per_mlp_rung": (p.budget_hi - p.budget_lo) / mlp_step,
                "start_repairs": int(start_repairs),
                "unchanged_fraction": unchanged / MUTATIONS,
                "repair_moves_mean": float(np.mean(repairs)),
                "repair_moves_max": int(np.max(repairs)),
                "realised_spread_pp": float((np.max(costs) - np.min(costs)) / db.dims.whole_model * 100),
            })
            r = rows[-1]
            print(f"t{target:.2f} delta {delta * 100:.2f} pp | band {r['band_macs']:,} MACs "
                  f"({r['band_macs_per_head']:.1f} heads / {r['band_macs_per_mlp_rung']:.2f} MLP rungs) | start repairs {r['start_repairs']:2d} | "
                  f"unchanged {r['unchanged_fraction']:.3f} | repairs mean {r['repair_moves_mean']:.2f} "
                  f"max {r['repair_moves_max']} | realised spread {r['realised_spread_pp']:.3f} pp")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"config": CONFIG, "db": DB, "build_hash": db.build_hash,
                               "mutations": MUTATIONS, "rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
