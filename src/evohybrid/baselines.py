"""Matched baseline table: dense, the uniform pair, and saved search results.

All rows are evaluated with the same database, budget, fitness split and test
split.  The fixed-rule baseline is searched (`fixed_operator`), so it enters
this table as a saved result (``--results``), not as a constructed row.  The
uniform pair is static and has a zero search budget by construction; that is
reported, not disguised as a matched search.
"""

from __future__ import annotations

import argparse
import json
from typing import List

from . import algorithm, evaluate as ev
from . import provenance
from .adapters import qwen as qm
from .algorithm import SearchProblem, entries_from_result
from .config import load_config
from .database import HybridDatabase


def _row(problem: SearchProblem, ch, label: str, fitness, model, compressor, db, splits, cfg,
         *, evaluate_test: bool) -> dict:
    entries = problem.entries(ch)
    whole, tblock = problem.realised(ch)
    out = {
        "label": label,
        "whole_model_realized": whole,
        "target_block_realized": tblock,
        "whole_model_cost": problem.cost(ch),
        "operator_mix": problem.operator_mix(ch),
        # the attention/MLP split as searched (E11, R10): a static arm's own split
        # is the reference the searched arms are compared against
        "per_type": problem.per_type(ch),
        # B03/A7: the constructed arms must show what the repair did — the fraction
        # it snapped from, the snapped allocation, and how many moves it needed.
        "allocation_repairs": getattr(problem, "last_repair_moves", 0),
        "uniform_rho": getattr(problem, "last_rho", None),
        "uniform_initial": algorithm.uniform_initial_dict(problem),
        "search_budget": 0 if (label == "dense"
                               or label.startswith("uniform")) else
                          (1 + int(cfg.search["lambda"]) * int(cfg.search["generations"])),
        "kl_fitness": float(fitness(entries)) if fitness is not None and label != "dense" else
                      (float(fitness.dense_roundoff) if fitness is not None else None),
    }
    if evaluate_test:
        out["test"] = ev.evaluate_test(model, compressor, entries, splits["test"], db=db,
                                       context_len=int(cfg.evaluation["test"]["context_len"]),
                                       batch_size=int(cfg.evaluation["test"]["batch_size"]))
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="EvoHybrid matched baseline table.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--target", type=float, default=None)
    ap.add_argument("--results", nargs="*", default=[])
    ap.add_argument("--model", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--cache-device", default=None)
    ap.add_argument("--no-kl", action="store_true")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--out", default="baselines.json")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import torch

    cfg = load_config(args.config)
    db = HybridDatabase(args.db)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database")
    target = float(cfg.search["targets"][0] if args.target is None else args.target)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = qm.load_model(args.model or cfg.model["id"], device,
                          args.dtype or cfg.model["dtype"], cfg.model.get("revision"))
    compressor = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    db.preload("cpu")
    splits = db.load_calibration()

    fitness = None
    if not args.no_kl:
        n = int(cfg.search["fitness"]["n_seqs"])
        L = int(cfg.search["fitness"]["context_len"])
        fitness = qm.KLFitness(model, compressor, db, splits["fitness"][:n, :L],
                               batch_size=int(cfg.search["fitness"]["batch_size"]),
                               cache_device=args.cache_device or cfg.search["fitness"]["cache_device"],
                               cache_dtype=cfg.search["fitness"]["cache_dtype"])

    problem = SearchProblem(db.blocks, db, target, float(cfg.search["budget_band_delta"]),
                            dims=db.dims)
    rows: List[dict] = []
    rows.append(_row(problem, problem.dense_chromosome(), "dense", fitness, model, compressor,
                     db, splits, cfg, evaluate_test=not args.no_test))
    # The uniform-level arm as an operator-neutral *pair*: same common compression
    # level, one operator everywhere.  Reporting only one of them would put a
    # thumb on the scale (audit F-a/F-b).  Neither row reads a local error.
    # The fixed-rule baseline is searched (fixed_operator) and is passed in via
    # --results; it is no longer constructed here as a static uniform row.
    for rule in ("prune", "svd"):
        rows.append(_row(problem, problem.uniform_allocation(operator_rule=rule),
                         f"uniform_{rule}", fitness, model,
                         compressor, db, splits, cfg, evaluate_test=not args.no_test))
    for path in args.results:
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        entries = entries_from_result(res, db)
        ch = problem.chromosome_from_entries(entries)
        rows.append(_row(problem, ch, path, fitness, model, compressor, db, splits, cfg,
                         evaluate_test=not args.no_test))

    compressor.set_dense()
    print(f"{'allocation':34s} {'whole':>7s} {'block':>7s} {'KL(fit)':>9s} {'KL(test)':>9s} {'PPL':>8s}")
    for r in rows:
        t = r.get("test", {})
        fit_s = "-" if r["kl_fitness"] is None else f"{r['kl_fitness']:9.5f}"
        kl_s = "-" if not t else f"{t['kl']:9.5f}"
        ppl_s = "-" if not t else f"{t['ppl']:8.3f}"
        print(f"{r['label'][-34:]:34s} {r['whole_model_realized']:7.3%} "
              f"{r['target_block_realized']:7.3%} {fit_s:>9s} {kl_s:>9s} {ppl_s:>8s}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"target": target, "band": problem.band(),
                   "fitness_fidelity": "flat_8k_diagnostic",
                   "note": "all rows are recomputed with the flat 8K KL object; this table is not the "
                           "finalist-fidelity arm comparison",
                   "rows": rows, "provenance": provenance.git_state()}, f, indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
