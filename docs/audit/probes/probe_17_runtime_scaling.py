"""Sampling audit probe 4: what does a larger fitness sample cost, measured?

Times one real compressed forward pass at the candidate fitness budgets
(8K ... 128K tokens), then prices the full experimental grid and two multi-fidelity
schedules with the measured number instead of a guessed constant.

Run from the repo root:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_17_runtime_scaling.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evohybrid import algorithm
from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v2"
BUDGETS = [8192, 16384, 32768, 65536, 131072]
OUT = Path("docs/audit/probes/out/probe_17_runtime_scaling.json")
GRID_ARMS = {"searching": 4, "static": 2}   # experiments.py defaults x 3 targets x 3 seeds
TARGETS, SEEDS = 3, 3
GENERATIONS, LAM = 200, 16


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(CONFIG)
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    adapter = qm.Qwen2Adapter(model, cfg)
    db = HybridDatabase(DB)
    db.preload("cpu")
    compressor = qm.Qwen2BlockCompressor(model, adapter)
    splits, _ = qm.load_splits(tokenizer, cfg)

    problem = algorithm.SearchProblem(adapter.blocks, db, 0.20,
                                      float(cfg.search["budget_band_delta"]),
                                      dims=adapter.dims)
    entries = problem.entries(problem.uniform_allocation())
    compressor.apply(entries, db)

    L = 256
    base = splits["fitness"][:, :L]
    out = {"config": CONFIG, "device": device, "context_len": L, "measurements": {}}
    for T in BUDGETS:
        n = T // L
        idx = np.arange(n) % base.shape[0]
        ids = base[idx].long()
        # warm-up
        with torch.no_grad():
            model(input_ids=ids[:2].to(device), use_cache=False)
        torch.cuda.synchronize() if device == "cuda" else None
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, ids.shape[0], 4):
                model(input_ids=ids[i:i + 4].to(device), use_cache=False)
        torch.cuda.synchronize() if device == "cuda" else None
        dt = time.perf_counter() - t0
        # second pass: the real eval cost — forward + log_softmax over the 152k vocab + KL,
        # which is what KLFitness does per candidate (dense reference served from its cache).
        t1 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, ids.shape[0], 4):
                b = ids[i:i + 4].to(device)
                logits = model(input_ids=b, use_cache=False).logits.float()
                lp = F.log_softmax(logits, dim=-1)
                F.kl_div(lp, lp, reduction="sum", log_target=True)
                del logits, lp
        dt_eval = time.perf_counter() - t1
        vocab = cfg.model["dims"]["vocab"]
        out["measurements"][T] = {"tokens": int(ids.numel()), "seconds": dt,
                                  "ms_per_token": 1e3 * dt / ids.numel(),
                                  "eval_seconds": dt_eval,
                                  "dense_cache_gb_fp16": ids.numel() * vocab * 2 / 1e9,
                                  "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1e9
                                                   if device == "cuda" else None)}
        print(f"  T={T:7,d}  forward {dt:7.3f}s  full eval {dt_eval:7.3f}s  "
              f"cache {ids.numel() * vocab * 2 / 1e9:5.2f} GB fp16", flush=True)
    compressor.set_dense()

    # ---- grid arithmetic ---------------------------------------------------
    evals_per_run = GENERATIONS * LAM + 1
    runs = (GRID_ARMS["searching"] * TARGETS * SEEDS) + (GRID_ARMS["static"] * TARGETS * 1)
    grid = {"runs": runs, "evals_per_run": evals_per_run,
            "total_evals": runs * evals_per_run, "by_budget": {}}
    for T, m in out["measurements"].items():
        per_eval = m.get("eval_seconds", m["seconds"]) + 0.02   # + compressor.apply ~16 ms
        hours = grid["total_evals"] * per_eval / 3600
        grid["by_budget"][T] = {"s_per_eval": per_eval, "grid_hours": hours,
                                "grid_days": hours / 24}
    # successive halving: (stage_token, survivors) final stage at the target budget
    for final in (32768, 65536):
        stages = [(final // 8, LAM), (final // 4, 4), (final // 2, 2), (final, 1)]
        tok_per_gen = sum(t * s for t, s in stages)
        flat = final * LAM
        grid.setdefault("multifidelity", {})[final] = {
            "stages": stages, "tokens_per_generation": tok_per_gen,
            "flat_tokens_per_generation": flat, "saving_vs_flat": flat / tok_per_gen,
            "grid_hours": grid["total_evals"] * (tok_per_gen / flat) *
                          (grid["by_budget"][final]["s_per_eval"]) / 3600,
        }
    out["grid"] = grid
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(grid, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
