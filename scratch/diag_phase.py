"""Scratch: per-phase timing of a streamed evaluation, 4 batches only."""
import json
import time

import torch
import torch.nn.functional as F

from evohybrid import algorithm
from evohybrid.adapters import qwen as qm
from evohybrid.config import Config, load_config
from evohybrid.database import HybridDatabase

cfg = load_config("configs/qwen05_probe.json")
db = HybridDatabase("outputs/databases/qwen05_probe_v2")
model = qm.load_model(cfg.model["id"], "cuda", cfg.model["dtype"], cfg.model.get("revision"))
comp = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
splits = db.load_calibration()
problem = algorithm.build_problem(cfg, db, 0.2, "hybrid")
ch = problem.uniform_allocation()
entries = problem.entries(ch)
print("mix", problem.operator_mix(ch), flush=True)
ids = splits["fitness"][:8, :]      # 8 windows x 512 = 4,096 tokens
bs = 2

for i in range(0, ids.shape[0], bs):
    x = ids[i:i + bs].cuda()
    t = time.perf_counter()
    comp.set_dense()
    t1 = time.perf_counter()
    with torch.no_grad():
        logits_d = model(input_ids=x, use_cache=False).logits
    t2 = time.perf_counter()
    lp_d = F.log_softmax(logits_d, dim=-1, dtype=torch.float32)
    t3 = time.perf_counter()
    comp.apply(entries, db)
    t4 = time.perf_counter()
    with torch.no_grad():
        logits_c = model(input_ids=x, use_cache=False).logits
    t5 = time.perf_counter()
    lp_c = F.log_softmax(logits_c, dim=-1, dtype=torch.float32)
    t6 = time.perf_counter()
    kl = F.kl_div(lp_c, lp_d, reduction="sum", log_target=True).item()
    t7 = time.perf_counter()
    print(f"batch {i//bs}: dense_fwd {t2-t1:.3f} softmax_d {t3-t2:.3f} apply {t4-t3:.3f} "
          f"comp_fwd {t5-t4:.3f} softmax_c {t6-t5:.3f} kl {t7-t6:.3f} | kl {kl:.2f} | "
          f"vram {torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
