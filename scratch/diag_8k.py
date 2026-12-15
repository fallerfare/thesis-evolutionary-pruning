"""Scratch: reproduce the production 8K fitness cost exactly, with VRAM probes."""
import time

import numpy as np
import torch

from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

cfg = load_config("configs/qwen05_probe.json")
db = HybridDatabase("outputs/databases/qwen05_probe_v2")
model = qm.load_model(cfg.model["id"], "cuda", cfg.model["dtype"], cfg.model.get("revision"))
comp = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
db.preload("cpu")
splits = db.load_calibration()
n = int(cfg.search["fitness"]["n_seqs"])
L = int(cfg.search["fitness"]["context_len"])
print("fitness ids", splits["fitness"][:n, :L].shape, flush=True)
t0 = time.perf_counter()
fit = qm.KLFitness(model, comp, db, splits["fitness"][:n, :L],
                   batch_size=int(cfg.search["fitness"]["batch_size"]),
                   cache_device=cfg.search["fitness"]["cache_device"],
                   cache_dtype=cfg.search["fitness"]["cache_dtype"])
print(f"build {time.perf_counter()-t0:.1f}s round-off {fit.dense_roundoff:.2e} | "
      f"alloc {torch.cuda.memory_allocated()/2**30:.2f} reserved "
      f"{torch.cuda.memory_reserved()/2**30:.2f} GB", flush=True)

rng = np.random.default_rng(0)
from evohybrid import algorithm
problem = algorithm.build_problem(cfg, db, 0.2, "hybrid")
ts = []
for i in range(8):
    ch = problem.random_allocation(rng)
    t0 = time.perf_counter()
    f = fit(problem.entries(ch))
    ts.append(time.perf_counter() - t0)
    if i < 3:
        print(f"  eval {i}: {ts[-1]:.2f}s kl {f:.4f} | alloc "
              f"{torch.cuda.memory_allocated()/2**30:.2f} reserved "
              f"{torch.cuda.memory_reserved()/2**30:.2f} GB", flush=True)
print("median eval", round(float(np.median(ts)), 2), "s  all", [round(t, 2) for t in ts], flush=True)
print("peak vram", round(torch.cuda.max_memory_allocated()/2**30, 2), "GB", flush=True)
