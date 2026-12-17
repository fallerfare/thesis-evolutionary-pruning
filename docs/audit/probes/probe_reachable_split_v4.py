"""Recompute probe 20's part 1 (reachable attention share) on the CURRENT database.

Pure ladder arithmetic: the block ladders are shared per type, so the set of
achievable per-type MAC totals is an exact sum-set over 24 blocks x rungs.
No model, no GPU, no search. Mirrors docs/audit/probes/probe_20_cross_type_split.py
lines 49-111 exactly, but against the v4 build and at all three targets.
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path

from evohybrid import algorithm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

CONFIG = "configs/qwen05_probe.json"
OUT = Path("docs/audit/probes/out/probe_reachable_split_v4.json")


def sum_set(values_per_block):
    sums = {0}
    for vals in values_per_block:
        sums = {s + v for s in sums for v in vals}
    return sorted(sums)


def reachable_split(problem, block_type):
    macs = []
    for i, b in enumerate(problem.blocks):
        if b.block_type != block_type:
            continue
        macs.append(sorted({int(problem.entry(i, op, r).actual_macs)
                            for op in problem.allowed[i]
                            for r in range(problem._max_rung[i] + 1)}))
    return sum_set(macs)


def main() -> int:
    cfg = load_config(CONFIG)
    db = HybridDatabase("outputs/databases/qwen05_probe_v4")
    if db.build_hash != cfg.build_hash:
        raise SystemExit(f"config build_hash {cfg.build_hash[:12]} != db {db.build_hash[:12]}")
    dims = db.dims
    print(f"db qwen05_probe_v4  build_hash {db.build_hash[:12]}")
    print(f"dense: attention block {dims.attention_block:,}  mlp block {dims.mlp_block:,}  "
          f"lm_head {dims.lm_head:,}\n")

    rec = {"build_hash": db.build_hash, "config": CONFIG, "targets": {}}
    for target in (0.10, 0.20, 0.30):
        problem = algorithm.build_problem(cfg, db, target, "hybrid")
        lo_blocks = problem.budget_lo - dims.lm_head
        hi_blocks = problem.budget_hi - dims.lm_head
        a_sums = reachable_split(problem, "attention")
        m_sums = reachable_split(problem, "mlp")
        shares = []
        for a in a_sums:
            lo, hi = lo_blocks - a, hi_blocks - a
            j = bisect.bisect_left(m_sums, lo)
            if j >= len(m_sums) or m_sums[j] > hi:
                continue
            k = bisect.bisect_right(m_sums, hi) - 1
            for m in (m_sums[j], m_sums[k]):
                shares.append((a / (a + m), a, m))
        if not shares:
            print(f"target {target:.0%}: NO split fits the band")
            continue
        shares.sort()
        dense_share = (dims.attention_block * dims.layers) / dims.target_blocks_macs
        print(f"target {target:.0%}: band {problem.budget_lo:,}..{problem.budget_hi:,} "
              f"(width {problem.budget_hi - problem.budget_lo:,})")
        print(f"  reachable attention share of target-block MACs: "
              f"{shares[0][0]:.4%} .. {shares[-1][0]:.4%}   (dense {dense_share:.4%})")
        print(f"  min-share split: attention {shares[0][1]:,} / MLP {shares[0][2]:,}")
        print(f"  max-share split: attention {shares[-1][1]:,} / MLP {shares[-1][2]:,}")
        rec["targets"][f"{target:.2f}"] = {
            "band": [problem.budget_lo, problem.budget_hi],
            "min_share": shares[0][0], "max_share": shares[-1][0],
            "dense_share": dense_share,
            "min_split": [shares[0][1], shares[0][2]],
            "max_split": [shares[-1][1], shares[-1][2]],
            "n_distinct_attention_totals": len(a_sums),
            "n_distinct_mlp_totals": len(m_sums),
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
