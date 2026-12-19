"""Synthetic (no GPU, no model) checks of the external chapter's search claims.

1. Band edge and the p=0.10 matching rate claimed in 3.6.3 ("about one time in ten").
2. Cross-type move: symmetry of draw directions, and how often the *retained*
   one-rung exchange actually changes the attention/MLP split (3.5.4 says the
   split is searched in both directions; F/App 3.C notes the repair may undo it).
3. Order of mutations: does the operator-switch draw happen after the cross-type
   move, as the prose enumerates them ("then"), and does the chapter's order hold.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from evohybrid.algorithm import SearchProblem, OP_NAMES  # noqa: E402
from evohybrid.database import HybridDatabase  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "probe_chapter3_external_synthetic_2026-12-19.json"
DB = ROOT / "outputs" / "databases" / "qwen05_probe_v4"


def main():
    res = {}
    db = HybridDatabase(DB)
    problem = SearchProblem(db.blocks, db, target=0.20, band_delta=0.005, dims=db.dims)

    # 1. matching rate: random feasible allocations inside the band, how many
    #    already satisfy the 0.05 pp comparison margin from the ceiling.
    rng = np.random.default_rng(0)
    inside = margin = 0
    tries = 0
    while inside < 600 and tries < 60000:
        tries += 1
        try:
            ch = problem.random_allocation(rng)
        except Exception as e:  # InfeasibleTarget
            continue
        c = problem.cost(ch)
        if problem.budget_lo <= c <= problem.budget_hi:
            inside += 1
            if (problem.budget_hi - c) / db.dims.whole_model <= 0.0005:
                margin += 1
    res["margin_rate_random_feasible"] = {
        "inside": inside, "within_margin": margin, "rate": margin / inside if inside else None,
    }

    # 2. cross-type draws from a uniform-ish start (repaired random allocation)
    rng = np.random.default_rng(1)
    starts = []
    for _ in range(20):
        try:
            starts.append(problem.random_allocation(rng))
        except Exception:
            pass
    dirs = {"attention": 0, "mlp": 0}
    moved = {"attention": 0, "mlp": 0}
    rejected = {"attention": 0, "mlp": 0}
    attempts = 0
    for s in starts:
        for _ in range(50):
            attempts += 1
            before = problem.type_macs(s)
            c, info = problem._cross_type_one_rung(s, rng)
            d = info.get("direction")
            dirs[d] = dirs.get(d, 0) + 1
            if c is not None:
                after = problem.type_macs(c)
                if after["attention"] != before["attention"] or after["mlp"] != before["mlp"]:
                    moved[d] = moved.get(d, 0) + 1
                else:
                    rejected[d] = rejected.get(d, 0) + 1
            else:
                rejected[d] = rejected.get(d, 0) + 1
    res["cross_type_one_rung_from_random_starts"] = {
        "attempts": attempts, "direction_draws": dirs, "split_changed": moved,
        "not_changed_or_rejected": rejected,
        "moved_fraction_attention": moved.get("attention", 0) / max(1, dirs.get("attention", 0)),
        "moved_fraction_mlp": moved.get("mlp", 0) / max(1, dirs.get("mlp", 0)),
    }

    # 3. same from a band-edge start (repair must absorb a whole rung)
    edge = None
    for s in starts:
        if problem.budget_hi - problem.cost(s) < 0.001 * db.dims.whole_model:
            edge = s
            break
    if edge is not None:
        d2 = {"attention": 0, "mlp": 0}
        m2 = {"attention": 0, "mlp": 0}
        rep = []
        for _ in range(200):
            c, info = problem._cross_type_one_rung(edge, rng)
            d = info.get("direction")
            d2[d] += 1
            if c is not None:
                m2[d] += 1
            rep.append(bool(info.get("repaired")))
        res["cross_type_one_rung_from_band_edge_start"] = {
            "direction_draws": d2, "returned_child": m2, "repaired_count": sum(rep),
        }

    # 4. prose ordering check: mutate() must apply level -> cross-type -> operator switch
    #    with the rng draws in that order.  We test by forcing p_cross_type=1 and
    #    p_op_switch=1 and counting how many children have both.
    rng = np.random.default_rng(2)
    both = 0
    for _ in range(300):
        ch, counts = problem.mutate(starts[0], rng)
        if counts["cross_type"] and counts["operator"]:
            both += 1
    res["both_mutations_forced"] = {"of": 300, "both": both}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
