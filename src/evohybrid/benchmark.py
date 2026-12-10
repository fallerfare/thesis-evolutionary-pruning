"""Runtime/memory profiler for the real pipeline.

The certification run pays every fixed cost (model load, splits, covariance,
database build/preload, dense fitness cache) and a short search, then predicts
the complete search cost from the measured per-evaluation distribution:

    predicted_full_search_s = fixed_search_cost + median_eval_s * (1 + G*lambda)

It measures pipeline runtime, not deployed inference latency.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np


def _peak_rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t),
                            ("PrivateUsage", ctypes.c_size_t)]

            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize)
        except Exception:
            return None
    return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Profile the EvoHybrid pipeline.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--db", default=None, help="existing database (skips the build stage)")
    ap.add_argument("--build-out", default=None, help="build the database here if --db is absent")
    ap.add_argument("--target", type=float, default=None)
    ap.add_argument("--strategy", default="hybrid")
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--lam", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile-out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--cache-device", default=None)
    ap.add_argument("--no-final-eval", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import torch

    from . import algorithm, evaluate as ev
    from .adapters import qwen as qm
    from .config import load_config
    from .database import HybridDatabase, build_database, predict_storage

    cfg = load_config(args.config)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    timings: dict = {}
    t_all = time.perf_counter()

    def stage(name):
        class Timer:
            def __enter__(self):
                self.t0 = time.perf_counter()
                return self

            def __exit__(self, *exc):
                timings[name] = time.perf_counter() - self.t0
        return Timer()

    with stage("load_tokenizer"):
        tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    with stage("load_model"):
        model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    with stage("load_calibration"):
        splits, split_meta = qm.load_splits(tokenizer, cfg)
    adapter = qm.Qwen2Adapter(model, cfg)
    pred = predict_storage(adapter.blocks, cfg, adapter.dims)
    print(adapter.validate())
    print(f"predicted database storage {pred['total_gb']:.3f} GB")

    if args.db:
        db = HybridDatabase(args.db)
        if db.build_hash != cfg.build_hash:
            raise SystemExit("config build_hash does not match the database")
    else:
        if not args.build_out:
            raise SystemExit("pass --db or --build-out")
        with stage("collect_covariances"):
            adapter.collect_covariances(splits["cov"], device=device)
            adapter.collect_covariances(splits["diag"], device=device)
        with stage("database_build"):
            db = build_database(cfg, args.build_out, model=model, tokenizer=tokenizer,
                                splits=splits, split_meta=split_meta, device=device,
                                overwrite=True)

    with stage("database_preload"):
        db.preload("cpu")
    compressor = qm.Qwen2BlockCompressor(model, adapter)
    n = int(cfg.search["fitness"]["n_seqs"])
    L = int(cfg.search["fitness"]["context_len"])
    with stage("dense_cache_build"):
        fitness = qm.KLFitness(model, compressor, db, splits["fitness"][:n, :L],
                               batch_size=int(cfg.search["fitness"]["batch_size"]),
                               cache_device=args.cache_device or cfg.search["fitness"]["cache_device"],
                               cache_dtype=cfg.search["fitness"]["cache_dtype"])
    target = float(cfg.search["targets"][0] if args.target is None else args.target)
    t_search = time.perf_counter()
    problem, res, meta = algorithm.run(cfg, db, target, args.strategy, args.seed,
                                       model=model, compressor=compressor, fitness=fitness,
                                       generations=args.generations, lam=args.lam, log_every=0)
    timings["search_total"] = time.perf_counter() - t_search

    if not args.no_final_eval:
        with stage("final_eval_best"):
            ev.evaluate_test(model, compressor, problem.entries(res.best), splits["test"],
                             db=db, context_len=int(cfg.evaluation["test"]["context_len"]),
                             batch_size=int(cfg.evaluation["test"]["batch_size"]))
    compressor.set_dense()

    eval_s = np.array(res.eval_seconds, dtype=float)
    median_eval = float(np.median(eval_s)) if eval_s.size else None
    p95 = float(np.percentile(eval_s, 95)) if eval_s.size else None
    applies = [t["apply_s"] for t in fitness.timings]
    forwards = [t["forward_kl_s"] for t in fitness.timings]
    full_g = int(cfg.search["generations"])
    predicted = None
    if median_eval is not None:
        fixed = timings.get("dense_cache_build", 0.0) + timings.get("database_preload", 0.0)
        predicted = fixed + median_eval * (1 + full_g * int(cfg.search["lambda"]))
    peak_vram = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    peak_ram = _peak_rss_bytes()
    disk = db.size_bytes()
    profile = {
        "config": str(args.config),
        "build_hash": db.build_hash,
        "device": device,
        "versions": ev.versions(),
        "stages": timings,
        "per_eval": {
            "median_s": median_eval, "p95_s": p95, "n": int(eval_s.size),
            "apply_median_s": float(np.median(applies)) if applies else None,
            "forward_kl_median_s": float(np.median(forwards)) if forwards else None,
        },
        "search": {
            "generations": args.generations, "lambda": args.lam, "seed": args.seed,
            "unique_evals": res.n_unique_evals,
            "predicted_full_search_s": predicted,
            "predicted_full_search_h": None if predicted is None else predicted / 3600,
        },
        "memory": {
            "peak_vram_gb": peak_vram,
            "peak_rss_gb": None if peak_ram is None else peak_ram / 1e9,
            "vram_limit_gb": 8.0,
            "vram_compliant": peak_vram <= 8.0,
        },
        "disk": {"database_bytes": disk, "database_gb": disk / 1e9,
                 "predicted_gb": pred["total_gb"]},
        "wall_s": time.perf_counter() - t_all,
    }
    out = Path(args.profile_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print(json.dumps({k: profile[k] for k in ("stages", "per_eval", "search", "memory", "disk")},
                     indent=2))
    if not profile["memory"]["vram_compliant"]:
        print("NON-COMPLIANT: peak VRAM exceeds the 8 GB contract limit")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
