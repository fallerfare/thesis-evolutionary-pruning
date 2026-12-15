"""Scratch diagnostic: where do the 8 seconds per streamed chunk go?"""
import json
import time

import numpy as np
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
db.preload("cpu")
raw = json.loads(json.dumps(cfg.raw))
raw["build"]["calibration"]["n_fitness"] = 192
splits, _ = qm.load_splits(qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision")),
                           Config(raw=raw, path=cfg.path))
probe = algorithm.build_problem(cfg, db, 0.2, "hybrid")
entries = probe.entries(probe.uniform_allocation())
bs = 4
chunk = splits["fitness"][:16, :]          # 16 windows x 512 = 8,192 tokens
print("chunk", chunk.shape, chunk.numel(), "tokens", flush=True)


def batches(ids, bs):
    for i in range(0, ids.shape[0], bs):
        yield ids[i:i + bs].cuda(), i


def run(tag):
    dev = "cuda"
    # 1. dense pass, reference to CPU fp16
    t0 = time.perf_counter()
    comp.set_dense()
    ref = []
    with torch.no_grad():
        for b, _ in batches(chunk, bs):
            lp = F.log_softmax(model(input_ids=b, use_cache=False).logits.float(), dim=-1)
            ref.append(lp.to(torch.float16).to("cpu"))
    t1 = time.perf_counter()
    comp.apply(entries, db)
    t2 = time.perf_counter()
    total = 0.0
    with torch.no_grad():
        for (b, _), r in zip(batches(chunk, bs), ref):
            lp = F.log_softmax(model(input_ids=b, use_cache=False).logits.float(), dim=-1)
            t3 = time.perf_counter()
            total += F.kl_div(lp, r.to(dev).float(), reduction="sum", log_target=True).item()
    t4 = time.perf_counter()
    print(f"{tag}: dense_pass {t1-t0:.2f}s  apply {t2-t1:.2f}s  compressed+kl {t4-t2:.2f}s"
          f"  kl {total/chunk.numel():.5f}", flush=True)


run("batch4")
print("vram", torch.cuda.max_memory_allocated() / 2**30, flush=True)

# batch 1 for comparison
bs = 1
torch.cuda.reset_peak_memory_stats()
run("batch1")
print("vram", torch.cuda.max_memory_allocated() / 2**30, flush=True)

# and with logits cast via dtype= to avoid a full float copy
bs = 4
t0 = time.perf_counter()
comp.set_dense()
with torch.no_grad():
    for b, _ in batches(chunk, bs):
        lp = F.log_softmax(model(input_ids=b, use_cache=False).logits, dim=-1, dtype=torch.float32)
t1 = time.perf_counter()
print(f"dense pass, dtype= kwarg: {t1-t0:.2f}s", flush=True)
print("vram", torch.cuda.max_memory_allocated() / 2**30, flush=True)
