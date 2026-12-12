"""Scratch: per-batch streamed KL (evaluate_test pattern), no reference storage."""
import json
import time

import torch
import torch.nn.functional as F

from evohybrid import algorithm
from evohybrid.adapters import qwen as qm
from evohybrid.config import Config, load_config
from evohybrid.database import HybridDatabase


def vram(tag):
    print(f"  [{tag}] alloc {torch.cuda.memory_allocated()/2**30:.2f} "
          f"reserved {torch.cuda.memory_reserved()/2**30:.2f} GB", flush=True)


cfg = load_config("configs/qwen05_probe.json")
db = HybridDatabase("outputs/databases/qwen05_probe_v2")
model = qm.load_model(cfg.model["id"], "cuda", cfg.model["dtype"], cfg.model.get("revision"))
comp = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
db.preload("cpu")
raw = json.loads(json.dumps(cfg.raw))
raw["build"]["calibration"]["n_fitness"] = 192
splits, _ = qm.load_splits(qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision")),
                           Config(raw=raw, path=cfg.path))
problem = algorithm.build_problem(cfg, db, 0.2, "hybrid")
entries = problem.entries(problem.uniform_allocation())
a, b = splits["fitness"][:64], splits["fitness"][64:]
vram("after setup")


@torch.no_grad()
def stream_kl(ids, bs):
    total, n = 0.0, int(ids.numel())
    for i in range(0, ids.shape[0], bs):
        x = ids[i:i + bs].cuda()
        comp.set_dense()
        lp_d = F.log_softmax(model(input_ids=x, use_cache=False).logits, dim=-1,
                             dtype=torch.float32)
        comp.apply(entries, db)
        lp_c = F.log_softmax(model(input_ids=x, use_cache=False).logits, dim=-1,
                             dtype=torch.float32)
        total += F.kl_div(lp_c, lp_d, reduction="sum", log_target=True).item()
        del lp_d, lp_c
    return total / n


for name, ids, bs in (("mid 32K bs2", a, 2), ("finalist 64K bs2", b, 2),
                      ("finalist 64K bs4", b, 4)):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    kl = stream_kl(ids.long(), bs)
    dt = time.perf_counter() - t0
    print(f"{name:22s} {dt:6.2f}s  kl {kl:.5f}  peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB",
          flush=True)
