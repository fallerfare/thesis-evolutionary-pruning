"""Grid runner: arms x targets x seeds with matched budgets.

Writes one JSON per run plus a summary and a matched-realized table.  Searching
arms use the same database, band, population, generations and seeds.  The
fixed-rule baseline is a searching arm: its operators are pinned (attention
SVD / MLP prune) and its rungs are searched (`fixed_operator`, alias
`fixed_rule`).  The uniform pair (`uniform_prune`, `uniform_svd`) are the only
static arms and have a zero evaluation budget by construction.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import algorithm, evaluate as ev
from . import provenance
from . import stages as stage_mod
from .adapters import qwen as qm
from .config import load_config
from .database import HybridDatabase

EVOLUTIONARY = {"hybrid", "prune", "svd", "fixed_operator", "fixed_rule"}
RANDOM_CONTROL = {"random"}
ABLATION = set(algorithm.ABLATION_STRATEGIES)  # hybrid_fixed_init (not a comparator arm)
SEARCHING = EVOLUTIONARY | RANDOM_CONTROL  # arms given the full seed list and search budget
STATIC = {"uniform", "uniform_prune", "uniform_svd"}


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
    ap.add_argument("--flat", action="store_true",
                    help="diagnostic only: run the flat 8K search instead of the staged schedule")
    ap.add_argument("--n-fitness", type=int, default=192,
                    help="fitness windows to rebuild the split with (block A + finalist block B)")
    ap.add_argument("--force", action="store_true",
                    help="re-run cells whose result JSON already exists (otherwise they are skipped)")
    return ap.parse_args(argv)


def already_done(path: Path) -> bool:
    """True when a completed record exists at `path` (N6: resume must not repeat work)."""
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return payload.get("status", "done") == "done"


def write_failure(out_dir: Path, tag: str, *, arm: str, seed: int, target: float,
                  cfg, db, provenance_state: dict, exc: BaseException,
                  staged: bool) -> Path:
    """Record a failed run instead of leaving a hole in the matrix (N6).

    It records what was attempted and why it stopped; it does not impute a result
    and does not decide what a missing cell means for a comparison — that wording
    belongs to the statistical analysis (decision rule, out of this remediation).
    """
    payload = {"status": "failed", "arm": arm, "seed": seed, "target": float(target),
               "config": str(getattr(cfg, "path", "")), "build_hash": db.build_hash,
               "search_hash": cfg.search_hash, "eval_hash": cfg.eval_hash,
               "error": f"{type(exc).__name__}: {exc}",
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "provenance": provenance_state, "staged": bool(staged)}
    path = out_dir / f"{tag}.failed.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def main(argv=None):
    args = parse_args(argv)
    import torch

    cfg = load_config(args.config)
    prov = provenance.git_state()
    db = HybridDatabase(args.db)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arms = args.arms or ["hybrid", "prune", "svd", "fixed_operator",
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

    # E14/D05: build the staged schedule once, from a split that contains the
    # disjoint finalist block.  The configured 64 fitness windows are block A; the
    # finalist block is appended by rebuilding with `--n-fitness` (default 192) and
    # is verified against the database's stored windows by `fitness_blocks`.
    stage_fns, stage_meta = None, None
    if not args.flat:
        tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
        blocks_meta = stage_mod.fitness_blocks(cfg, tokenizer, db, args.n_fitness)
        stage_list = stage_mod.stage_tensors(blocks_meta["splits"],
                                             stage_mod.DEFAULT_SCHEDULE)
        stage_meta = stage_mod.describe_stages(stage_list, stage_mod.DEFAULT_SURVIVORS,
                                               blocks_meta)
        stage_fns = stage_mod.make_stage_fns(cfg, model, compressor, db, stage_list)
        print("staged fitness: " + ", ".join(
            f"{s['name']} {s['windows']}x{s['context_len']} = {s['tokens']:,} tok"
            for s in stage_list))

    summary = []
    shared_starts = {}
    for arm in arms:
        for target in targets:
            arm_seeds = seeds[:1] if arm in STATIC else seeds
            for seed in arm_seeds:
                tag = f"{arm}_t{target:.2f}_s{seed}"
                done_path = out / f"{tag}.json"
                if done_path.exists() and not args.force:
                    try:
                        prev = json.loads(done_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        prev = {}
                    if prev.get("status", "done") == "done":
                        print(f"\n=== {tag} === already complete, skipping (use --force to rerun)")
                        continue
                print(f"\n=== {tag} ===")
                t0 = time.time()
                searching = arm not in STATIC
                try:
                    shared_start = None
                    if searching and arm not in ABLATION:
                        key = (float(target), int(seed))
                        if key not in shared_starts:
                            ref = algorithm.build_problem(cfg, db, float(target), "hybrid")
                            shared_starts[key] = ref.start_chromosome(
                                np.random.default_rng([seed, 0x1F17]), fitness)[0]
                        shared_start = shared_starts[key]
                    problem, res, meta = algorithm.run(
                        cfg, db, target, arm, seed, model=model, compressor=compressor,
                        fitness=fitness, generations=args.generations, lam=args.lam, log_every=0,
                        stage_fns=stage_fns,
                        survivors=(stage_mod.DEFAULT_SURVIVORS if searching and stage_fns else None),
                        stage_meta=(stage_meta if searching else None),
                        shared_start=shared_start)
                except Exception as exc:  # N6: a failed run leaves a record, never silence
                    path = write_failure(out, tag, arm=arm, seed=seed, target=float(target),
                                         cfg=cfg, db=db, provenance_state=prov, exc=exc,
                                         staged=bool(stage_fns))
                    print(f"  FAILED: {type(exc).__name__}: {exc} -> {path.name}")
                    summary.append({"arm": arm, "target": float(target), "seed": seed,
                                    "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                                    "file": str(path)})
                    continue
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
                    # V19: the dense-vs-dense round-off belongs with every test record,
                    # so a reader can see the float floor the comparison sits above.
                    payload["test"]["dense_roundoff"] = fitness.dense_roundoff
                compressor.set_dense()
                payload["peak_memory"] = provenance.peak_memory()  # E.3/H4: same field as 6.1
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
                    "staged": bool(meta.get("staged")),
                    "n_evals_per_stage": meta.get("n_evals_per_stage"),
                    "stage_tokens": (stage_meta or {}).get("stage_tokens"),
                    "allocation_repairs": payload.get("allocation_repairs"),
                    "uniform_rho": payload.get("uniform_rho"),
                    "operator_mix": problem.operator_mix(res.best),
                    "per_type": payload.get("per_type"),
                    "cross_type": payload.get("cross_type"),
                    "mutation_version": payload.get("mutation_version"),
                    "cross_type_stats": payload.get("cross_type_stats"),
                    "fitness_fidelity": payload.get("fitness_fidelity"),
                    "shared_start": payload.get("shared_start"),
                    "attention_share": payload["per_type"]["attention"]["share"],
                    "attention_share_shift": payload.get("attention_share_shift"),
                    "mutation_counts": payload.get("mutation_counts"),
                    "test": payload.get("test"),
                    "file": str(path),
                })

    # Matched-realized summary (mean and spread across seeds for searching arms).
    failed = [r for r in summary if r.get("status") == "failed"]
    groups = {}
    for row in summary:
        if row.get("status") == "failed":
            continue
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
            # A band-spread check only.  It is NOT the F7 matching rule: matching is
            # decided per pair against the target anchor by `evohybrid.matching`.
            # The field was named `matched` until 2026-12-14 and was mistaken for F7.
            "band_spread_ok": bool(np.ptp(whole) <= float(cfg.search["budget_band_delta"]) + 1e-12),
        }
        table.append(entry)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"config": str(args.config), "build_hash": db.build_hash,
                   "staged": bool(stage_meta),
                   "stages": stage_meta,
                   "provenance": prov,
                   "n_failed": len(failed),
                   "failed": [{"arm": r["arm"], "target": r["target"], "seed": r["seed"],
                               "error": r.get("error")} for r in failed],
                   "rows": summary, "matched_table": table}, f, indent=2)
    print(f"\nWrote {len(summary)} runs and summary.json to {out}")


if __name__ == "__main__":
    main()
