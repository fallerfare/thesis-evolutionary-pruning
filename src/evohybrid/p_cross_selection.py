"""Pre-registered p_cross_type selection for the matched cross-type mutation.

This runner is deliberately separate from the confirmatory grid.  It compares
the four variants on the **common 64K finalist fitness** only and never reads
test KL or perplexity.  The 8K screening number is reported but is not the
selection metric.

    # plan and cost only, no model/GPU
    PYTHONPATH=src .venv/Scripts/python.exe -m evohybrid.p_cross_selection --dry-run

    # 50-generation pilot (four variants)
    PYTHONPATH=src .venv/Scripts/python.exe -m evohybrid.p_cross_selection \\
        --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v4 \\
        --target 0.20 --seed 0 --generations 50 \\
        --out outputs/results/p_cross_pilot.json

The design is frozen in docs/audit/methodology/p_cross_preregistration_2026-12-17.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import algorithm
from . import provenance
from . import stages as stage_mod
from .config import load_config
from .database import HybridDatabase

VARIANTS = (
    ("original_0.30", "one_rung", 0.30),
    ("matched_0.05", "matched", 0.05),
    ("matched_0.15", "matched", 0.15),
    ("matched_0.30", "matched", 0.30),
)
COST_50_GEN_H = 0.78       # per variant, 0.5B, staged, from the 10-generation profile
COST_200_GEN_H = 3.1       # per arm, 0.5B, staged


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="p_cross_type selection pilot (preliminary fitness only).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--target", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=50)
    ap.add_argument("--lam", type=int, default=None)
    ap.add_argument("--n-fitness", type=int, default=192)
    ap.add_argument("--out", default="outputs/results/p_cross_pilot.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def plan(generations: int):
    print("p_cross_type selection plan")
    print(f"  variants: {', '.join(v[0] for v in VARIANTS)}")
    print("  selection metric: common 64K finalist fitness; 8K screening reported only; test never read")
    print(f"  generations: {generations}")
    est = len(VARIANTS) * (COST_50_GEN_H if generations <= 50 else COST_200_GEN_H)
    print(f"  estimated GPU time: {est:.2f} h (0.5B, staged)")
    if generations <= 50:
        print(f"  confirmatory 200-gen A/B (selected vs control): "
              f"{2 * COST_200_GEN_H:.2f} h")
    print("  freeze the selected p before the confirmatory grid")


def main(argv=None):
    args = parse_args(argv)
    plan(args.generations)
    if args.dry_run:
        return

    import torch

    from .adapters import qwen as qm

    cfg = load_config(args.config)
    db = HybridDatabase(args.db)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    compressor = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    db.preload("cpu")
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    blocks = stage_mod.fitness_blocks(cfg, tokenizer, db, args.n_fitness)
    stage_list = stage_mod.stage_tensors(blocks["splits"], stage_mod.DEFAULT_SCHEDULE)
    stage_fns = stage_mod.make_stage_fns(cfg, model, compressor, db, stage_list)
    print("stages: " + ", ".join(f"{s['name']} {s['tokens']} tok" for s in stage_list))

    # One common start for all variants: the same allocation the grid uses.
    ref = algorithm.build_problem(cfg, db, args.target, "hybrid")
    start = ref.start_chromosome(np.random.default_rng([args.seed, 0x1F17]), stage_fns[0])[0]
    print(f"shared start key {start.key().hex()[:32]}…")

    rows: list[dict] = []
    t0 = time.time()
    for label, cross_type, p_cross in VARIANTS:
        print(f"\n=== {label} (cross_type={cross_type}, p_cross={p_cross}) ===")
        problem, res, meta = algorithm.run(
            cfg, db, args.target, "hybrid", args.seed,
            model=model, compressor=compressor, fitness=stage_fns[0],
            generations=args.generations, lam=args.lam,
            stage_fns=stage_fns, survivors=stage_mod.DEFAULT_SURVIVORS,
            stage_meta=stage_mod.describe_stages(stage_list, stage_mod.DEFAULT_SURVIVORS, blocks),
            shared_start=start, cross_type=cross_type, p_cross_type=p_cross,
            cross_adjust=("k" if cross_type == "matched" else "rung"), log_every=10)
        prelim = float(stage_fns[0](problem.entries(res.best)))
        row = {
            "variant": label, "cross_type": cross_type, "p_cross_type": p_cross,
            "cross_adjust": ("k" if cross_type == "matched" else "rung"),
            "mutation_version": f"{cross_type}:{'k' if cross_type == 'matched' else 'rung'}",
            "screening_fitness_8k": prelim,
            "finalist_fitness_64k": float(res.best_fitness),
            "finalist_kl_64k": float(res.best_fitness),
            "realized_whole_macs": int(problem.cost(res.best)),
            "realized_whole_reduction": float(problem.realised(res.best)[0]),
            "band": {"lo": int(problem.budget_lo), "hi": int(problem.budget_hi)},
            "per_type": problem.per_type(res.best),
            "attention_share": problem.per_type(res.best)["attention"]["share"],
            "cross_type_stats": res.cross_stats,
            "directional": {
                d: {"attempts": res.cross_stats["attempts_by_direction"].get(d, 0),
                    "returned": res.cross_stats["by_direction"].get(d, 0),
                    "accepted": res.cross_stats["accepted_by_direction"].get(d, 0)}
                for d in ("attention", "mlp")},
            "mutation_counts": res.mutation_counts,
            "history": list(res.history),
            "generation_records": res.generation_records,
            "stage_records": meta.get("stage_records"),
            "generations_run": res.generations_run,
            "n_unique_evals": res.n_unique_evals,
            "search_code_version": algorithm.SEARCH_CODE_VERSION,
            "db_hash": db.build_hash,
            "provenance": provenance.git_state(),
            "last_generation": (res.generation_records[-1] if res.generation_records else None),
        }
        rows.append(row)
        print(f"  screening(8K) {prelim:.6f} | finalist(64K) {res.best_fitness:.6f} | "
              f"whole MACs {row['realized_whole_macs']:,} | "
              f"attention {row['attention_share']:.5f} | "
              f"cross {res.cross_stats.get('returned')}/{res.cross_stats.get('attempts')}")

    # Selection: common 64K finalist fitness only.  Within 1e-4, choose the lower
    # p_cross; a remaining tie keeps the original control.
    best_fit = min(r["finalist_fitness_64k"] for r in rows)
    near = [r for r in rows if r["finalist_fitness_64k"] - best_fit <= 1e-4]
    chosen = min(near, key=lambda r: (r["p_cross_type"],
                                      0 if r["cross_type"] == "one_rung" else 1,
                                      r["variant"]))
    control = next(r for r in rows if r["variant"] == "original_0.30")
    print(f"\nselected (64K finalist): {chosen['variant']}")
    print(f"  control finalist: {control['finalist_fitness_64k']:.6f}")
    payload = {
        "status": "done", "target": args.target, "seed": args.seed,
        "generations": args.generations,
        "selection_metric": "finalist_fitness_64k", "test_read": False,
        "rows": rows, "selected": chosen["variant"],
        "control": control["variant"],
        "elapsed_s": time.time() - t0,
        "provenance": provenance.git_state(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
