"""MAC-tolerance slope probe: what does one budget-band width of compression cost in KL?

Motivation. `M11` admits any allocation whose realised counted MACs lie in a
two-sided band of 0.5 pp of the whole model. `M09`/`B08` then need a *smaller*
matching margin for cross-arm comparison. Both numbers are currently round
numbers, not measured bounds. This probe measures the local slope dKL/d(reduction)
at a fixed operating point so the band's worst-case quality exposure can be
stated in nats:

    Delta KL(0.5 pp)  =  slope * 0.50      [must be compared with the paired SE]
    Delta KL(0.05 pp) =  slope * 0.05

Method. Build the fixed-rule allocation (attention SVD / MLP prune) at the 10 %
whole-model target, then move 1 or 2 randomly chosen MLP prune blocks one rung
(+/-0.2612 pp of the whole model at 0.5B each) and evaluate on the *fitness*
split with the same KLFitness the search uses. Two far points (all 24 MLP blocks
+/-1 rung, ~+/-6.3 pp) bracket the local fit and expose curvature. Operators are
held fixed, so the measured slope is the level-only response, not an operator
effect.

Run:
    ./.venv/Scripts/python.exe docs/audit/probes/probe_mac_tolerance_slope.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from evohybrid import algorithm, contract
from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v3"
DRAWS = 4          # random block choices per (k, sign) cell


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Measure dKL/d(reduction) inside the budget band.")
    ap.add_argument("--target", type=float, default=0.10)
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    target = float(args.target)
    out = Path(args.out or f"outputs/runtime/probe_mac_tolerance_slope_t{target:.2f}.json")
    cfg = load_config(CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit(f"db hash {db.build_hash[:12]} != config {cfg.build_hash[:12]}")
    dims = db.dims
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    compressor = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    db.preload("cpu")
    splits = db.load_calibration()
    n = int(cfg.search["fitness"]["n_seqs"])
    L = int(cfg.search["fitness"]["context_len"])
    fitness = qm.KLFitness(model, compressor, db, splits["fitness"][:n, :L],
                           batch_size=int(cfg.search["fitness"]["batch_size"]),
                           cache_device=cfg.search["fitness"]["cache_device"],
                           cache_dtype=cfg.search["fitness"]["cache_dtype"])
    print(f"fitness dense round-off {fitness.dense_roundoff:.3e}  ({n} x {L} fitness split)")

    problem = algorithm.SearchProblem(db.blocks, db, target,
                                      float(cfg.search["budget_band_delta"]),
                                      operator_rule="fixed_rule")
    base = problem.fixed_rule_allocation()
    lo, hi = problem.band()
    print(f"band {lo:,}..{hi:,}  width {(hi - lo) / dims.whole_model:.4%} of the model")
    # a rung's *step* is what the dense block can shed, not what the rung keeps
    mlp_i, att_i = problem._by_type["mlp"][0], problem._by_type["attention"][0]
    mlp_step = (problem.entry(mlp_i, algorithm.DENSE, 0).actual_macs
                - problem.entry(mlp_i, algorithm.PRUNE, 1).actual_macs)
    att_step = (problem.entry(att_i, algorithm.DENSE, 0).actual_macs
                - problem.entry(att_i, algorithm.PRUNE, 1).actual_macs)
    print(f"one MLP rung step {mlp_step:,} = {mlp_step / dims.whole_model:.4%} of the model")
    print(f"one head step     {att_step:,} = {att_step / dims.whole_model:.4%} of the model")

    mlp = [i for i in problem._by_type["mlp"] if int(base.ops[i]) == algorithm.PRUNE]
    max_rung = {i: problem._max_rung[i] for i in mlp}
    print(f"{len(mlp)} MLP prune blocks available to move; base realised "
          f"{problem.realised(base)[0]:.4%}")

    rows = []

    def record(tag: str, ch) -> None:
        macs = problem.cost(ch)
        red = 1.0 - macs / dims.whole_model
        kl = float(fitness(problem.entries(ch)))
        rows.append({"tag": tag, "whole_macs": macs, "reduction": red,
                     "kl": kl, "in_band": lo <= macs <= hi})
        print(f"  {tag:28s} red {red:.4%}  kl {kl:.6f}  {'in band' if lo <= macs <= hi else 'out'}")

    compressor.set_dense()
    record("dense", problem.dense_chromosome())
    record("base_fixed_rule", base)

    rng = random.Random(0)
    for k in (1, 2):
        for sign in (+1, -1):
            for draw in range(DRAWS):
                ch = base.copy()
                pool = list(mlp)
                rng.shuffle(pool)
                moved = 0
                for i in pool:
                    r = int(ch.rungs[i]) + sign
                    if 0 <= r <= max_rung[i]:
                        ch.rungs[i] = r
                        moved += 1
                    if moved == k:
                        break
                if moved:
                    record(f"k{k}_sign{sign:+d}_draw{draw}", ch)

    # far points: all MLP blocks one rung in the same direction (curvature check)
    for sign in (+1, -1):
        ch = base.copy()
        moved = 0
        for i in mlp:
            r = int(ch.rungs[i]) + sign
            if 0 <= r <= max_rung[i]:
                ch.rungs[i] = r
                moved += 1
        if moved == len(mlp):
            record(f"all_mlp_sign{sign:+d}", ch)

    compressor.set_dense()

    local = [r for r in rows if r["tag"].startswith("k")]
    # x in percentage points of the whole model, so the slope is KL per pp
    x = np.array([r["reduction"] * 100 for r in local], dtype=float)
    y = np.array([r["kl"] for r in local], dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    r2 = 1 - resid.var() / y.var()
    cells: dict[str, list[float]] = {}
    for r in local:
        cells.setdefault(r["tag"].split("_draw")[0], []).append(r["kl"])
    cell_means = {k: [float(v) for v in (np.mean(vs), np.std(vs))] for k, vs in cells.items()}
    cell_red = {}
    for r in local:
        cell_red[r["tag"].split("_draw")[0]] = float(r["reduction"] * 100)
    cell_means = {k: {"reduction_pp": cell_red[k], "kl_mean": v[0], "kl_sd": v[1]} for k, v in cell_means.items()}
    dense_kl = next(r["kl"] for r in rows if r["tag"] == "dense")

    summary = {
        "config": CONFIG, "db": DB, "build_hash": db.build_hash,
        "target": target, "band_delta": float(cfg.search["budget_band_delta"]),
        "band_width_pp": (hi - lo) / dims.whole_model * 100,
        "one_mlp_step_pp": mlp_step / dims.whole_model * 100,
        "one_head_step_pp": att_step / dims.whole_model * 100,
        "dense_kl": dense_kl,
        "local_slope_kl_per_pp": float(slope),
        "local_fit_r2": float(r2),
        "local_x_range_pp": float(np.ptp(x)),
        "cell_means": cell_means,
        "kl_at_band_width_0.50pp": float(slope * 0.50),
        "kl_at_band_width_0.05pp": float(slope * 0.05),
        "rows": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nlocal slope {slope:.5f} KL/pp over a {np.ptp(x):.2f} pp span (R2 {r2:.3f})")
    for k, v in cell_means.items():
        print(f"  {k:14s} red {v['reduction_pp']:.3f}%  kl {v['kl_mean']:.5f} +- {v['kl_sd']:.5f}")
    print(f"0.50 pp of the model costs ~{slope * 0.50:.5f} KL")
    print(f"0.05 pp of the model costs ~{slope * 0.05:.5f} KL")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
