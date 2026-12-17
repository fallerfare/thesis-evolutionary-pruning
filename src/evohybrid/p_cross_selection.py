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

# Arm labels whose cross-type mutation is the cost-matched experimental one.
MATCHED_LABELS = tuple(label for label, ct, _ in VARIANTS if ct == "matched")
MAXGENERATED_200 = 200
TIE_MARGIN = 1e-4  # single-seed round-off margin from the pre-registration


def select_matched(rows: list, *, matched_only: bool = True, tie_margin: float = TIE_MARGIN) -> dict:
    """Apply the pre-registered selection rule to a row list.

    The rule chooses the lowest 64K finalist fitness among the *matched*
    variants. Within ``tie_margin`` of the best matched value, the lower
    ``p_cross_type`` wins (the less disruptive move).

    ``matched_only=False`` reproduces the original pilot selector, which let the
    ``original_0.30`` control into the near-set and preferred it on an exact
    ``p_cross_type`` tie. The control is the reference: it is not a candidate for
    choosing ``p_cross``, and the confirmed rule excludes it.

    Returns ``{"variant", "reason", "near"}` so the outcome is auditable even
    when the tie-break does not decide.
    """
    pool = [r for r in rows if (not matched_only or r["cross_type"] == "matched")]
    if not pool:
        raise ValueError("selection pool is empty after filtering matched variants")
    best = min(pool, key=lambda r: r["finalist_fitness_64k"])
    near = [r for r in pool if r["finalist_fitness_64k"] - best["finalist_fitness_64k"] <= tie_margin]
    if matched_only:
        chosen = min(near, key=lambda r: (r["p_cross_type"], r["variant"]))
    else:
        # the pilot's original rule, kept verbatim so the defect it had is
        # reproducible in a test: equal p_cross prefers the one_rung control
        chosen = min(near, key=lambda r: (r["p_cross_type"],
                                          0 if r["cross_type"] == "one_rung" else 1,
                                          r["variant"]))
    reason = ("single best (no tie within %g)" % tie_margin if len(near) == 1
              else "tie within %g, lower p_cross chosen" % tie_margin)
    return {"variant": chosen["variant"], "reason": reason,
            "near": [r["variant"] for r in near]}


COST_50_GEN_H = 0.78       # per variant, 0.5B, staged, from the 10-generation profile
COST_200_GEN_H = 3.1       # per arm, 0.5B, staged
# The pilot's measured wall time for 4 variants x 50 generations; the 10-generation
# profile's 0.78 h/variant was ~25% optimistic at 50 generations.
MEASURED_50_GEN_4_VARIANT_H = 3.08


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
    ap.add_argument("--arms", default=None,
                    help="comma-separated arm labels to run (default: all four pilot variants). "
                         "Use 'matched_0.30,original_0.30' for the confirmatory A/B.")
    ap.add_argument("--selection", choices=("matched", "all"), default="matched",
                    help="'matched' (default) excludes the original control from the "
                         "p_cross tie-break; 'all' reproduces the pilot selector.")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def resolve_arms(spec: str | None) -> tuple:
    """Map an ``--arms`` string to variant tuples, refusing unknown labels."""
    if not spec:
        return VARIANTS
    want = [s.strip() for s in spec.split(",") if s.strip()]
    by_label = {label: (label, ct, p) for label, ct, p in VARIANTS}
    unknown = [w for w in want if w not in by_label]
    if unknown:
        raise SystemExit(f"unknown arm label(s) {unknown}; choose from {sorted(by_label)}")
    if len(set(want)) != len(want):
        raise SystemExit(f"duplicate arm label(s) in {want}")
    return tuple(by_label[w] for w in want)


def plan(variants, generations: int):
    print("p_cross_type selection plan")
    print(f"  arms: {', '.join(v[0] for v in variants)}")
    print("  selection metric: common 64K finalist fitness; 8K screening reported only; test never read")
    print(f"  generations: {generations}")
    if len(variants) == 4:
        est = MEASURED_50_GEN_4_VARIANT_H * (1.0 if generations <= 50 else generations / 50.0)
        print(f"  estimated GPU time: {est:.2f} h (scaled from the pilot's "
              f"{MEASURED_50_GEN_4_VARIANT_H} h for 4 x 50 generations)")
    else:
        per_arm = (MEASURED_50_GEN_4_VARIANT_H / 4.0) * (generations / 50.0)
        est = len(variants) * per_arm
        print(f"  estimated GPU time: {est:.2f} h ({len(variants)} x {generations} gen at "
              f"~{per_arm:.2f} h/arm, scaled from the pilot)")
    print("  freeze the selected p before the confirmatory grid")


def main(argv=None):
    args = parse_args(argv)
    variants = resolve_arms(args.arms)
    plan(variants, args.generations)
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
    for label, cross_type, p_cross in variants:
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
            # Continuation record: what a resume from generation 50 would need.
            # The RNG state is NOT stored; `SearchResult` carries the best
            # chromosome only, not the live parent/RNG, so exact continuation is
            # not possible from this file (see the 200-generation report).
            "continuation": {
                "final_best_alloc": {"rungs": [int(x) for x in res.best.rungs],
                                     "ops": [int(x) for x in res.best.ops]},
                "final_best_key": res.best.key().hex(),
                "final_best_fitness": float(res.best_fitness),
                "generations_run": int(res.generations_run),
                "rng_state_stored": False,
                "parent_state_stored": False,
                "stages_cache_stored": False,
            },
        }
        rows.append(row)
        print(f"  screening(8K) {prelim:.6f} | finalist(64K) {res.best_fitness:.6f} | "
              f"whole MACs {row['realized_whole_macs']:,} | "
              f"attention {row['attention_share']:.5f} | "
              f"cross {res.cross_stats.get('returned')}/{res.cross_stats.get('attempts')}")

    # Selection: common 64K finalist fitness only.  The control is the reference
    # and never enters the p_cross candidate pool (see `select_matched`).  When a
    # confirmatory A/B has already frozen p, `--selection` can still report both
    # rules for the record.
    sel_matched = select_matched(rows, matched_only=True)
    sel_any = select_matched(rows, matched_only=False)
    chosen = next(r for r in rows if r["variant"] == sel_matched["variant"])
    control = next((r for r in rows if r["variant"] == "original_0.30"), None)
    print(f"\nselected (64K finalist, matched-only): {chosen['variant']}  [{sel_matched['reason']}]")
    if sel_any["variant"] != sel_matched["variant"]:
        print(f"  note: the pilot's all-variant selector would have picked {sel_any['variant']}")
    if control is not None:
        print(f"  control finalist: {control['finalist_fitness_64k']:.6f}")
        print(f"  gap (matched - control): {chosen['finalist_fitness_64k'] - control['finalist_fitness_64k']:+.6f} nats")
    else:
        print("  control arm not run: no control gap reported")
    payload = {
        "status": "done", "target": args.target, "seed": args.seed,
        "generations": args.generations,
        "arms_requested": [v[0] for v in variants],
        "selection_mode": args.selection,
        "selection_metric": "finalist_fitness_64k", "test_read": False,
        "rows": rows, "selected": chosen["variant"],
        "selection": {"matched_only": sel_matched, "all_variants": sel_any},
        "control": control["variant"] if control is not None else None,
        "elapsed_s": time.time() - t0,
        "provenance": provenance.git_state(fresh=True),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
