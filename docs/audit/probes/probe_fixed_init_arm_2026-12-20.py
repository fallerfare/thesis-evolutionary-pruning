"""Probe: proposed fixed-operator-initialised hybrid arm (CPU, synthetic database).

Verifies, without a GPU or model:
  1. init_mode="fixed" on the hybrid problem is exactly the fixed-rule allocation
     (attention SVD / MLP prune, shared-fraction snap + band repair).
  2. It is deterministic across seeds; init_restarts is reported as 1.
  3. The hybrid problem with fixed init still permits all three mutation types,
     including operator switches (which the fixed_operator arm forbids).
  4. The current fixed_operator baseline, under the grid's shared_start, does not
     start from the fixed-rule allocation: it adopts the shared random rung vector
     and only projects the operators onto the pinned rule.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))

from test_run_fairness import cfg, db  # noqa: E402
from test_search_budget import DIMS  # noqa: E402
from evohybrid import algorithm  # noqa: E402
from evohybrid.algorithm import PRUNE, SVD  # noqa: E402


def main() -> None:
    the_db = db()
    c = cfg()
    out = {"dims": DIMS.__dict__, "targets": {}}

    for target in (0.04, 0.08):
        p = algorithm.build_problem(c, the_db, target, "hybrid", init_mode="fixed")
        a, ma = p.start_chromosome(np.random.default_rng([0, 0x1F17]), None)
        b, mb = p.start_chromosome(np.random.default_rng([1, 0x1F17]), None)
        u = p.uniform_allocation("fixed_rule")
        row = {
            "init_meta": ma,
            "same_start_across_seeds": bool(np.array_equal(a.rungs, b.rungs)
                                            and np.array_equal(a.ops, b.ops)),
            "equals_fixed_rule_uniform": bool(np.array_equal(a.rungs, u.rungs)
                                              and np.array_equal(a.ops, u.ops)),
            "feasible": bool(p.feasible(a)),
            "start_rungs": a.rungs.tolist(),
            "start_ops": a.ops.tolist(),
            "ops_match_attention_svd_mlp_prune": bool(
                all(int(a.ops[i]) == (SVD if blk.block_type == "attention" else PRUNE)
                    for i, blk in enumerate(p.blocks) if a.rungs[i] > 0)),
        }

        # Mutation activity on the fixed-initialised hybrid (all three enabled).
        p.p_op_switch = 1.0
        p.p_cross_type = 1.0
        rng = np.random.default_rng(0)
        counts = {"level": 0, "operator": 0, "cross_type": 0}
        for _ in range(200):
            child, mc = p.mutate(a, rng)
            for k in counts:
                counts[k] += int(mc[k])
        row["hybrid_fixed_init_mutation_counts_200"] = counts

        # Same start on the fixed_operator arm: operator switch must stay inert.
        pf = algorithm.build_problem(c, the_db, target, "fixed_operator",
                                     init_mode="fixed", p_op_switch=1.0,
                                     p_cross_type=1.0)
        chf, _ = pf.start_chromosome(np.random.default_rng([0, 0x1F17]), None)
        rng = np.random.default_rng(0)
        counts_f = {"level": 0, "operator": 0, "cross_type": 0}
        for _ in range(200):
            child, mc = pf.mutate(chf, rng)
            for k in counts_f:
                counts_f[k] += int(mc[k])
        row["fixed_operator_fixed_init_mutation_counts_200"] = counts_f

        # Grid path: what fixed_operator *currently* starts from (shared random rungs).
        ref = algorithm.build_problem(c, the_db, target, "hybrid")
        shared, ms = ref.start_chromosome(
            np.random.default_rng([0, 0x1F17]),
            lambda entries: float(sum(x.rung for x in entries)))
        adopt = pf.adopt_allocation(shared)
        row["current_fixed_operator_shared_start"] = {
            "meta": ms,
            "shared_rungs": shared.rungs.tolist(),
            "shared_ops": shared.ops.tolist(),
            "adopted_rungs_equal_shared": bool(np.array_equal(adopt.rungs, shared.rungs)),
            "adopted_ops": adopt.ops.tolist(),
            "l1_rung_distance_fixed_vs_shared": int(np.abs(a.rungs - shared.rungs).sum()),
        }
        out["targets"][f"{target:.2f}"] = row

    dest = Path(__file__).resolve().parent / "out" / "probe_fixed_init_arm_2026-12-20.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
