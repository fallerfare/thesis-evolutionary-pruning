#!/usr/bin/env python3
"""
Quick baselines for EvoHybrid-SLM (no search, no rebuild)
=========================================================

Evaluates fixed allocations straight from an existing database and prints one
comparison table (realised MAC reduction, held-out KL, test perplexity):

    dense               the unmodified model
    uniform prune-only  every module at the target level, OBS pruning everywhere
    uniform svd-only    every module at the target level, whitened SVD where the
                        module allows it (down_proj, o_proj); q_proj has no SVD
                        entries, so it is pruned (same fallback as --strategy svd)
    uniform default     the search's own starting point (prune / svd / prune)
    <result files>      any search results you pass with --results (e.g. your
                        hybrid, prune-only and svd-only searches)

Cost: one KL pass + one perplexity pass per row.

    python baselines.py --db qwen_db --target 0.30
    python baselines.py --db qwen_db --target 0.30 \
        --results result_hybrid.json result_prune.json result_svd.json

Note: KL is measured on the held-out set the search optimised, so searched
results are slightly flattered on it; test perplexity is the fairer column.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Sequence

import torch

from . import qwen_model as qm
from .algorithm import DBEntry, SearchProblem, entries_from_result
from .database import HybridDatabase


def uniform_entries(db: HybridDatabase, level: int, op: str) -> List[DBEntry]:
    """Every module at `level`; `op` ('prune' or 'svd'), falling back to prune
    for modules that have no SVD entries."""
    out = []
    for lad, spec in zip(db.ladders, db.specs):
        use = op if op in spec.allowed_ops else "prune"
        out.append(lad[(use, level)])
    return out


def realised_reduction(entries: Sequence[DBEntry]) -> float:
    return 1.0 - sum(e.actual_macs for e in entries) / sum(e.base_macs for e in entries)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--target", type=float, default=0.30, help="MAC reduction (must be on the level grid)")
    ap.add_argument("--results", nargs="*", default=[], help="search result JSONs to include in the table")
    ap.add_argument("--model", default=None, help="override the model id/path stored in the database")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--db-device", default=None, help="device name or 'lazy' (default: same as --device)")
    ap.add_argument("--no-kl", action="store_true", help="skip the KL column (perplexity only; saves ~2.5 GB VRAM)")
    ap.add_argument("--eval-seqs", type=int, default=32)
    ap.add_argument("--eval-seq-len", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--cache-device", default=None)
    ap.add_argument("--test-batch-size", type=int, default=4)
    ap.add_argument("--out", default="baselines.json")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    db = HybridDatabase(args.db)
    level = db.grid.level_for(args.target)

    print(f"Loading model on {device} ...")
    model = qm.load_model(args.model or db.manifest["model_id"], device, args.dtype)
    db.check_model(model)
    comp = qm.ModelCompressor(model, db.specs, db.hf_paths)
    if args.db_device != "lazy":
        db.preload(args.db_device or device)
    calib = db.load_calibration()

    kl = None
    if not args.no_kl:
        n = min(args.eval_seqs, calib["eval"].shape[0])
        L = min(args.eval_seq_len, calib["eval"].shape[1])
        kl = qm.KLFitness(model, comp, db, calib["eval"][:n, :L], batch_size=args.eval_batch_size,
                          cache_device=args.cache_device or device)

    problem = SearchProblem(db.specs, db.ladders, db.grid, args.target)   # for the default uniform start
    rows: Dict[str, List[DBEntry]] = {
        "dense": [lad[("dense", 0)] for lad in db.ladders],
        "uniform prune-only": uniform_entries(db, level, "prune"),
        "uniform svd-only": uniform_entries(db, level, "svd"),
        "uniform default": problem.entries(problem.init_chromosome()),
    }
    for path in args.results:
        rows[path] = entries_from_result(path, db)

    table = {}
    print(f"\nTarget MAC reduction {args.target:.0%} over the searched modules\n")
    print(f"{'allocation':28s} {'MAC red.':>9s} {'KL(eval)':>10s} {'test PPL':>10s}")
    for name, entries in rows.items():
        comp.apply(entries, db)
        ppl = qm.perplexity(model, calib["test"], args.test_batch_size)
        k = kl._kl() if kl is not None else None      # model is already configured: no second apply
        table[name] = {"mac_reduction": realised_reduction(entries), "kl_eval": k, "test_ppl": ppl}
        print(f"{name[-28:]:28s} {table[name]['mac_reduction']:9.2%} "
              f"{'-' if k is None else f'{k:10.5f}':>10s} {ppl:10.3f}", flush=True)
    comp.set_dense()

    with open(args.out, "w") as f:
        json.dump({"database": args.db, "target": args.target, "rows": table}, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()