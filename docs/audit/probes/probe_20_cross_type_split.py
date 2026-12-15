"""Freeze-gate F1 / E11 / R10: does the chromosome move MACs between block types?

Two questions, both answerable without the model:

  1. What attention/MLP split is *reachable* at a fixed whole-model budget?  The
     block ladders are shared per type, so the set of per-type MAC totals is an
     exact sum-set over 24 blocks x ladder rungs; the probe enumerates it and
     reports the minimum and maximum attention share that fits the band.
  2. Does the search actually walk to a different split?  Two 24-generation
     runs from the same random x3 start, identical in everything except
     ``p_cross_type`` (0.3 vs 0), on a surrogate fitness read from the database
     (summed executed block-output error).  The surrogate is a searchability
     check, not a quality result: this probe reports the split, not KL.

The KL-backed certification run needs the model and is a separate invocation:

    PYTHONPATH=src .venv/Scripts/python.exe -m evohybrid.algorithm \
        --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
        --target 0.2 --strategy hybrid --seed 0 --generations 20 \
        --log-every 5 --out outputs/results/f1_cross_type_t020_s0.json

Run this probe from the repo root:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_20_cross_type_split.py
"""

from __future__ import annotations

import bisect
import json
import sys
from pathlib import Path

import numpy as np

from evohybrid import algorithm, contract
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

BASE_CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v2"
TARGET = 0.20
GENERATIONS = 24
LAM = 16
SEED = 0
OUT = Path("docs/audit/probes/out/probe_20_cross_type_split.json")


def sum_set(values_per_block):
    """All achievable sums of one value chosen per block."""
    sums = {0}
    for vals in values_per_block:
        sums = {s + v for s in sums for v in vals}
    return sorted(sums)


def reachable_split(problem, block_type):
    """Exact set of achievable per-type MAC totals inside the band."""
    macs = []
    for i, b in enumerate(problem.blocks):
        if b.block_type != block_type:
            continue
        macs.append(sorted({int(problem.entry(i, op, r).actual_macs)
                            for op in problem.allowed[i] for r in range(problem._max_rung[i] + 1)}))
    return sum_set(macs)


def main() -> int:
    cfg = load_config(BASE_CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database")

    problem = algorithm.build_problem(cfg, db, TARGET, "hybrid")
    dims = db.dims
    print(f"db {DB}  build_hash {db.build_hash[:12]}  target {TARGET:.0%}")
    print(f"band {problem.budget_lo:,}..{problem.budget_hi:,} whole-model MACs "
          f"(width {problem.budget_hi - problem.budget_lo:,})")

    # -- 1. what the ladder can express ---------------------------------
    attn_steps = sorted({dims.attention_block - problem.entry(i, op, r).actual_macs
                         for i, b in enumerate(problem.blocks) if b.block_type == "attention"
                         for op in problem.allowed[i] for r in range(1, 3)})
    mlp_steps = sorted({dims.mlp_block - problem.entry(i, op, r).actual_macs
                        for i, b in enumerate(problem.blocks) if b.block_type == "mlp"
                        for op in problem.allowed[i] for r in range(1, 3)})
    print(f"\none attention rung ~ {attn_steps[0]:,} MACs (one query head); "
          f"one MLP rung ~ {mlp_steps[0]:,} MACs; ratio {mlp_steps[0] / attn_steps[0]:.1f}x")

    lo_blocks = problem.budget_lo - dims.lm_head
    hi_blocks = problem.budget_hi - dims.lm_head
    a_sums = reachable_split(problem, "attention")
    m_sums = reachable_split(problem, "mlp")
    feasible = [(a, lo_blocks - a, hi_blocks - a) for a in a_sums]
    shares = []
    for a, lo, hi in feasible:
        # smallest MLP total at or above lo, largest at or below hi
        j = bisect.bisect_left(m_sums, lo)
        if j >= len(m_sums) or m_sums[j] > hi:
            continue
        k = bisect.bisect_right(m_sums, hi) - 1
        for m in (m_sums[j], m_sums[k]):
            shares.append((a / (a + m), a, m))
    if not shares:
        raise SystemExit("no attention/MLP split fits the band at this target")
    shares.sort()
    print(f"reachable attention share of target-block MACs: "
          f"{shares[0][0]:.4%} .. {shares[-1][0]:.4%} "
          f"(dense {dims.attention_block * dims.layers / dims.target_blocks_macs:.4%})")
    print(f"  e.g. min-share split: attention {shares[0][1]:,} / MLP {shares[0][2]:,}")
    print(f"       max-share split: attention {shares[-1][1]:,} / MLP {shares[-1][2]:,}")

    # -- 2. does the search walk the split? -----------------------------
    exact = {f"{e.block}|{e.operator}|{e.rung}": e
             for e in db.entries.values()}

    def surrogate(entries):
        total = 0.0
        for e in entries:
            if e.rung == 0:
                continue
            v = db.block_errors.get(f"{e.block}|{e.operator}|{e.rung}")
            if v is None:
                raise SystemExit("block_errors.json is required for this surrogate")
            total += float(v)
        return total

    runs = {}
    for p_cross in (0.0, problem.p_cross_type):
        prob = algorithm.build_problem(cfg, db, TARGET, "hybrid", p_cross_type=p_cross)
        init, init_meta = prob.start_chromosome(np.random.default_rng([SEED, 0x1F17]), surrogate)
        res = algorithm.evolve(prob, surrogate, generations=GENERATIONS, lam=LAM, seed=SEED,
                              initial=init)
        before, after = prob.per_type(init), prob.per_type(res.best)
        runs[f"p_cross_type_{p_cross:g}"] = {
            "p_cross_type": p_cross,
            "init_chromosome": init.key().hex(),
            "init_fitness": init_meta["init_fitness"],
            "final_fitness": res.best_fitness,
            "generations_run": res.generations_run,
            "n_unique_evals": res.n_unique_evals,
            "mutation_counts": res.mutation_counts,
            "init_per_type": before,
            "final_per_type": after,
            "attention_share_shift": after["attention"]["share"] - before["attention"]["share"],
            "attention_macs_shift": after["attention"]["macs"] - before["attention"]["macs"],
            "in_band": bool(prob.feasible(res.best)),
        }
        print(f"\n-- evolve, p_cross_type {p_cross:g}, {res.generations_run} gens, "
              f"{res.n_unique_evals} evals")
        print(f"   attention share {before['attention']['share']:.4%} -> "
              f"{after['attention']['share']:.4%} "
              f"({after['attention']['macs'] - before['attention']['macs']:+,} MACs)")
        print(f"   mutations {res.mutation_counts}")

    # -- 3. how often a single cross-type draw is feasible ---------------
    rng = np.random.default_rng(SEED)
    init = problem.start_chromosome(np.random.default_rng([SEED, 0x1F17]))[0]
    draws = attempts = 0
    for _ in range(400):
        if problem._cross_type_swap(init, rng) is not None:
            draws += 1
        attempts += 1
    print(f"\ncross-type draws accepted from the init parent: {draws}/{attempts}")

    payload = {
        "probe": "F1 / E11 / R10 cross-type budget mutation",
        "config": BASE_CONFIG,
        "db": DB,
        "build_hash": db.build_hash,
        "search_hash": cfg.search_hash,
        "target": TARGET,
        "dims": dims.as_dict(),
        "band": {"lo": problem.budget_lo, "hi": problem.budget_hi,
                 "width": problem.budget_hi - problem.budget_lo, "delta": problem.band_delta},
        "rung_steps": {"attention_min": attn_steps[0], "attention_all": attn_steps,
                       "mlp_min": mlp_steps[0], "mlp_all": mlp_steps},
        "reachable_attention_share": {
            "min": shares[0][0], "max": shares[-1][0],
            "dense_share": dims.attention_block * dims.layers / dims.target_blocks_macs,
            "min_example": {"attention_macs": shares[0][1], "mlp_macs": shares[0][2]},
            "max_example": {"attention_macs": shares[-1][1], "mlp_macs": shares[-1][2]},
        },
        "runs": runs,
        "surrogate": "summed executed block-output error from the database "
                     "(searchability check, not a KL result)",
        "cross_type_draws_accepted": {"accepted": draws, "attempts": attempts},
        "note": "the KL-backed run is the separate search invocation in the module docstring",
        "note_control_share_drift": "with p_cross_type 0 the attention MAC total is exactly constant; "
                                    "the reported share still drifts by ~3e-5 because an MLP operator "
                                    "switch moves that block's cost by up to a few thousand MACs (R9)",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
