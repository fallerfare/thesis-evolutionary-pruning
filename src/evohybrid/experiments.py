"""Grid runner: arms x targets x seeds with matched budgets.

Writes one JSON per run plus a summary and a matched-realized table.  Searching
arms use the same database, band, population, generations and seeds; the
fixed-rule and uniform arms have a zero evaluation budget by construction.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import algorithm, evaluate as ev
from .adapters import qwen as qm
from .config import load_config
from .database import HybridDatabase

SEARCHING = {"hybrid", "prune", "svd", "fixed_operator", "random"}
STATIC = {"fixed_rule", "uniform", "uniform_prune", "uniform_svd"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run the matched EvoHybrid baseline grid.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--targets", nargs="+", type=float, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--lam", type=int, default=None)
    ap.add_argument("--test-finalists", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--cache-device", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--dtype", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import torch

    cfg = load_config(args.config)
    db = HybridDatabase(args.db)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arms = args.arms or ["hybrid", "prune", "svd", "fixed_rule",
                         "uniform_prune", "uniform_svd", "random"]
    targets = args.targets or [float(t) for t in cfg.search["targets"]]
    seeds = args.seeds or [int(s) for s in cfg.search["seeds"]]

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = qm.load_model(args.model or cfg.model["id"], device,
                          args.dtype or cfg.model["dtype"], cfg.model.get("revision"))
    compressor = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    db.preload("cpu")
    splits = db.load_calibration()
    n = int(cfg.search["fitness"]["n_seqs"])
    L = int(cfg.search["fitness"]["context_len"])
    fitness = qm.KLFitness(model, compressor, db, splits["fitness"][:n, :L],
                           batch_size=int(cfg.search["fitness"]["batch_size"]),
                           cache_device=args.cache_device or cfg.search["fitness"]["cache_device"],
                           cache_dtype=cfg.search["fitness"]["cache_dtype"])
    print(f"fitness dense round-off {fitness.dense_roundoff:.3e}")

    summary = []
    for arm in arms:
        for target in targets:
            arm_seeds = seeds[:1] if arm in STATIC else seeds
            for seed in arm_seeds:
                tag = f"{arm}_t{target:.2f}_s{seed}"
                print(f"\n=== {tag} ===")
                t0 = time.time()
                problem, res, meta = algorithm.run(cfg, db, target, arm, seed,
                                                   model=model, compressor=compressor,
                                                   fitness=fitness, generations=args.generations,
                                                   lam=args.lam, log_every=0)
                meta["timings"] = {"search_s": time.time() - t0,
                                   "eval_median_s": float(np.median(res.eval_seconds))
                                   if res.eval_seconds else None}
                payload = algorithm.result_to_dict(problem, res, meta)
                whole, tblock = problem.realised(res.best)
                print(f"  whole {whole:.4f} target-block {tblock:.4f} fitness {res.best_fitness:.5f} "
                      f"evals {res.n_unique_evals}")
                if args.test_finalists:
                    payload["test"] = ev.evaluate_test(model, compressor, problem.entries(res.best),
                                                       splits["test"], db=db,
                                                       context_len=int(cfg.evaluation["test"]["context_len"]),
                                                       batch_size=int(cfg.evaluation["test"]["batch_size"]))
                    payload["test_kl"] = payload["test"]["kl"]
                    payload["test_perplexity"] = payload["test"]["ppl"]
                    payload["dense_perplexity"] = payload["test"]["dense_ppl"]
                    payload["test_context_len"] = payload["test"]["context_len"]
                compressor.set_dense()
                path = out / f"{tag}.json"
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2, allow_nan=False)
                summary.append({
                    "arm": arm, "target": target, "seed": seed,
                    "whole_model_realized": whole,
                    "target_block_realized": tblock,
                    "whole_model_cost": problem.cost(res.best),
                    "band_lo": problem.budget_lo, "band_hi": problem.budget_hi,
                    "fitness": res.best_fitness,
                    "n_unique_evals": res.n_unique_evals,
                    "generations_run": res.generations_run,
                    "operator_mix": problem.operator_mix(res.best),
                    "per_type": payload.get("per_type"),
                    "attention_share": payload["per_type"]["attention"]["share"],
                    "attention_share_shift": payload.get("attention_share_shift"),
                    "mutation_counts": payload.get("mutation_counts"),
                    "test": payload.get("test"),
                    "file": str(path),
                })

    # Matched-realized summary (mean and spread across seeds for searching arms).
    groups = {}
    for row in summary:
        groups.setdefault((row["arm"], row["target"]), []).append(row)
    table = []
    for (arm, target), rows in sorted(groups.items()):
        whole = np.array([r["whole_model_realized"] for r in rows])
        fit = np.array([r["fitness"] for r in rows])
        attn = np.array([r["attention_share"] for r in rows])
        shift = np.array([r["attention_share_shift"] if r["attention_share_shift"] is not None
                          else np.nan for r in rows], dtype=float)
        entry = {
            "arm": arm, "target": target, "n": len(rows),
            "realized_mean": float(whole.mean()), "realized_min": float(whole.min()),
            "realized_max": float(whole.max()),
            "fitness_mean": float(fit.mean()), "fitness_min": float(fit.min()),
            "fitness_max": float(fit.max()),
            # the attention/MLP split as searched (E11, R10): mean and spread
            # across seeds, plus the mean distance from the initial parent's split
            "attention_share_mean": float(attn.mean()),
            "attention_share_min": float(attn.min()),
            "attention_share_max": float(attn.max()),
            "attention_shift_mean": (None if np.all(np.isnan(shift))
                                     else float(np.nanmean(shift))),
            "in_band": bool(all(r["band_lo"] <= r["whole_model_cost"] <= r["band_hi"] for r in rows)),
            "matched": bool(np.ptp(whole) <= float(cfg.search["budget_band_delta"]) + 1e-12),
        }
        table.append(entry)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"config": str(args.config), "build_hash": db.build_hash,
                   "rows": summary, "matched_table": table}, f, indent=2)
    print(f"\nWrote {len(summary)} runs and summary.json to {out}")


if __name__ == "__main__":
    main()
