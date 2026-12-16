"""Where does the band width become a *feasibility* limit? The cross-type draw.

`_cross_type_swap` moves one block one rung up in one block type and one block
one rung down in the other.  A single such pair does not cancel: one MLP rung is
0.2612 pp of the whole model and one query head is 0.0232 pp, so the child lands
0.2380 pp away from the parent, and the band has to absorb the remainder.  The
draw is rejected when the repair cancels the cross-type part (the type's MAC
total comes back unchanged) -- and this is the *only* mutation that moves counted
MACs between attention and MLP, i.e. the one that RQ2 reports as `per_type` /
`attention_share_shift` (E11).  A band too narrow therefore removes the
reallocation the thesis searches for, without raising any other error.

Two quantities decide the threshold, and both are recorded per cell:

* ``base_inset_pp`` -- where the repaired uniform start sits below the ceiling.
  A repair stops at the first legal single-block move, so this is at most one MLP
  rung (0.2612 pp at 0.5B) but in practice depends on where the staircase forces
  the repair to land (0.03 / 0.25 / 0.02 pp at the 10 / 20 / 30 % budgets);
* ``required_pp`` = ``base_inset_pp`` + the cross-type residual -- the band width
  at which every draw survives.  The probe measures survival above and below it,
  so the threshold is tested rather than asserted.

No model, no database tensors of consequence: allocations only (the manifest
carries the entry MACs, so no preload is needed).

Run:
    ./.venv/Scripts/python.exe docs/audit/probes/probe_band_width_cross_type.py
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
# 0.40-0.50 brackets the derived threshold 0.2612 + 0.2380 = 0.4992 pp
DELTAS = (0.0050, 0.0049, 0.0048, 0.0045, 0.0040, 0.0030, 0.0025, 0.0010, 0.0005)
TARGETS = (0.10, 0.20, 0.30)
DRAWS = 400
SEED = 0
OUT = Path("outputs/runtime/probe_band_width_cross_type_v4.json")


def main() -> None:
    cfg = load_config(CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("db hash mismatch")

    rows = []
    for target in TARGETS:
        for delta in DELTAS:
            p = algorithm.SearchProblem(db.blocks, db, target, delta,
                                        operator_rule="fixed_rule",
                                        p_op_switch=float(cfg.search["p_op_switch"]),
                                        p_cross_type=float(cfg.search["p_cross_type"]))
            base = p.uniform_allocation()
            inset_pp = (p.budget_hi - p.cost(base)) / db.dims.whole_model * 100.0
            att_i = p._by_type["attention"][0]
            mlp_i = p._by_type["mlp"][0]
            head = (p.entry(att_i, algorithm.DENSE, 0).actual_macs
                    - p.entry(att_i, algorithm.PRUNE, 1).actual_macs)
            mlp = (p.entry(mlp_i, algorithm.DENSE, 0).actual_macs
                   - p.entry(mlp_i, algorithm.PRUNE, 1).actual_macs)
            residual_pp = (mlp - head) / db.dims.whole_model * 100.0

            rng = np.random.default_rng(SEED)
            moved = moves = 0
            for _ in range(DRAWS):
                child = p._cross_type_swap(base, rng)
                if child is None:
                    continue
                moved += 1
                moves += int(p.last_repair_moves)
            rows.append({
                "target": target,
                "delta_pp": delta * 100,
                "band_macs": int(p.budget_hi - p.budget_lo),
                "base_inset_pp": float(inset_pp),
                "cross_type_residual_pp": float(residual_pp),
                "required_pp": float(inset_pp + residual_pp),
                "draws": DRAWS,
                "surviving_fraction": moved / DRAWS,
                "repair_moves_mean": (moves / moved) if moved else None,
            })
            r = rows[-1]
            print(f"t{target:.2f} delta {delta * 100:.2f} pp | band {r['band_macs']:>9,} MACs | "
                  f"inset {inset_pp:+.4f} + residual {residual_pp:.4f} = {r['required_pp']:.4f} pp | "
                  f"survivors {r['surviving_fraction']:.3f} | repair moves {r['repair_moves_mean']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"config": CONFIG, "db": DB, "build_hash": db.build_hash,
                               "seed": SEED, "rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
