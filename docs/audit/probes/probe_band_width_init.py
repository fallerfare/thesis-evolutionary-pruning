"""Repair cost of the *initial* draw as a function of the band width.

`probe_band_width_operational` measures repair from the uniform start.  The
search does not start there: Section 3.5.4 draws three uniformly random
allocations (one rung and one operator per block) and repairs each into the
band.  A uniformly random allocation is far from the ceiling by construction, so
the init repair is the place where a narrow band becomes a *feasibility* limit
rather than a cost: ``_repair`` stops after ``4 * N`` single-block moves and
returns a chromosome that ``random_allocation`` refuses with InfeasibleTarget.

This probe reports, per target and delta, the fraction of random draws that
cannot be repaired into the band and the repair-move distribution of the ones
that can.

No model, no database tensors of consequence: allocations only.

Run:
    ./.venv/Scripts/python.exe docs/audit/probes/probe_band_width_init.py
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
DRAWS = 200
SEED = 0
OUT = Path("outputs/runtime/probe_band_width_init_v4.json")


def main() -> None:
    cfg = load_config(CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("db hash mismatch")
    db.preload("cpu")

    rows = []
    for target in TARGETS:
        for delta in DELTAS:
            p = algorithm.SearchProblem(db.blocks, db, target, delta,
                                        operator_rule="fixed_rule",
                                        p_op_switch=float(cfg.search["p_op_switch"]),
                                        p_cross_type=float(cfg.search["p_cross_type"]))
            rng = np.random.default_rng(SEED)
            moves, failed = [], 0
            for _ in range(DRAWS):
                try:
                    p.random_allocation(rng)
                except algorithm.InfeasibleTarget:
                    failed += 1
                    continue
                moves.append(int(p.last_repair_moves))
            rows.append({
                "target": target,
                "delta_pp": delta * 100,
                "band_macs": int(p.budget_hi - p.budget_lo),
                "draws": DRAWS,
                "unrepairable_fraction": failed / DRAWS,
                "repair_moves_mean": float(np.mean(moves)) if moves else None,
                "repair_moves_p95": float(np.percentile(moves, 95)) if moves else None,
                "repair_moves_max": int(np.max(moves)) if moves else None,
            })
            r = rows[-1]
            print(f"t{target:.2f} delta {delta * 100:.2f} pp | band {r['band_macs']:>9,} MACs | "
                  f"unrepairable {r['unrepairable_fraction']:.3f} | "
                  f"moves mean {r['repair_moves_mean']} p95 {r['repair_moves_p95']} "
                  f"max {r['repair_moves_max']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"config": CONFIG, "db": DB, "build_hash": db.build_hash,
                               "seed": SEED, "rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
