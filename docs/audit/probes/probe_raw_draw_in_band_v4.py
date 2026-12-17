"""Exact probability that a uniformly random rung draw lands inside the MAC band.

No model, no GPU, no sampling: the draw is uniform over each block's ladder and
(above rung 0) over the arm's allowed operators, so the distribution of the
whole-model count is an exact convolution over 48 blocks on a 128-MAC lattice
(every stored cost is a multiple of 128). Used to replace the hand-waved
"a raw draw rarely lands inside the band" in Chapter 3 §3.5.4.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v4"
Q = 128  # every actual_macs is a multiple of 128
OUT = Path("docs/audit/probes/out/probe_raw_draw_in_band_v4.json")


def block_distribution(db, block, allowed_ops):
    """{macs: probability} for one block under the initialization draw."""
    max_rung = 0
    for e in db.entries.values():
        if e.block == block.name:
            max_rung = max(max_rung, e.rung)
    per_rung = 1.0 / (max_rung + 1)
    dist = {}
    for r in range(max_rung + 1):
        if r == 0:
            key = [e.actual_macs for e in db.entries.values()
                   if e.block == block.name and e.rung == 0][0]
            dist[key] = dist.get(key, 0.0) + per_rung
            continue
        ops = [e for e in db.entries.values()
               if e.block == block.name and e.rung == r and e.operator in allowed_ops]
        if not ops:
            continue
        share = per_rung / len(ops)
        for e in ops:
            dist[e.actual_macs] = dist.get(e.actual_macs, 0.0) + share
    return dist


def main() -> int:
    cfg = load_config(CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit(f"config {cfg.build_hash[:12]} != db {db.build_hash[:12]}")
    dims = db.dims
    blocks = {b.name: b for b in db.blocks}
    allowed = {"prune", "svd"}  # the hybrid arm: both operators in every block

    n_cells = int(dims.target_blocks_macs // Q) + 2
    pdf = np.zeros(n_cells, dtype=np.float64)
    pdf[0] = 1.0
    for name, b in blocks.items():
        dist = block_distribution(db, b, allowed)
        new = np.zeros_like(pdf)
        for macs, p in dist.items():
            k = int(macs // Q)
            new[k:] += p * pdf[: n_cells - k]
        pdf = new
    total = pdf.sum()

    mean = float((np.arange(n_cells) * Q * pdf).sum())
    var = float(((np.arange(n_cells) * Q - mean) ** 2 * pdf).sum())
    print(f"draw distribution: mean {mean:,.0f} MACs, sd {var ** 0.5:,.0f}, mass {total:.6f}")
    print(f"dense block total {dims.target_blocks_macs:,}\n")

    rec = {"build_hash": db.build_hash, "config": CONFIG, "db": DB,
           "mean_blocks_macs": mean, "sd_blocks_macs": var ** 0.5, "targets": {}}
    for target in (0.10, 0.20, 0.30):
        m_max = (1 - target) * dims.lm_head if False else (1 - target) * (
            dims.target_blocks_macs + dims.lm_head)
        hi = int(np.floor(m_max))
        lo = hi - int(round(0.005 * (dims.target_blocks_macs + dims.lm_head)))
        b_lo, b_hi = lo - dims.lm_head, hi - dims.lm_head
        k_lo, k_hi = int(np.ceil(b_lo / Q)), int(np.floor(b_hi / Q))
        p = float(pdf[k_lo:k_hi + 1].sum())
        # one MLP rung of slack either side
        rung = 1_290_240
        p_wide = float(pdf[max(0, int(np.ceil((b_lo - rung) / Q))):
                           int(np.floor((b_hi + rung) / Q)) + 1].sum())
        print(f"target {target:.0%}: block window [{b_lo:,.0f}, {b_hi:,.0f}]  "
              f"P(draw in band) = {p:.4%}   P(within one MLP rung) = {p_wide:.4%}")
        rec["targets"][f"{target:.2f}"] = {
            "block_window": [b_lo, b_hi], "p_in_band": p,
            "p_within_one_mlp_rung": p_wide}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
