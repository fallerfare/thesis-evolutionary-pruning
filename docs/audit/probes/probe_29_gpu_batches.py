"""Single-GPU replay of one full staged fitness workload at three batch sizes."""
import argparse
import copy
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from evohybrid import algorithm, evaluate, stages
from evohybrid.adapters import qwen
from evohybrid.config import Config, load_config
from evohybrid.database import HybridDatabase
from evohybrid.fitness_backend import entry_spec


PROFILES = (("Current", 4, 1024), ("Moderate", 6, 1536), ("High", 8, 2048))
SEED, TARGET, REPEATS = 0, 0.20, 3
LIMIT = 8_000_000_000


def workload(problem, fns):
    """Freeze promotions using current batches. Keep duplicate slots for equal work."""
    initial, _ = problem.start_chromosome(np.random.default_rng([SEED, 0x1F17]), fns[0])
    rng = np.random.default_rng(SEED)
    children = [problem.mutate(initial, rng)[0] for _ in range(16)]
    groups = [[problem.entries(ch) for ch in children]]
    for k, keep in enumerate(stages.DEFAULT_SURVIVORS):
        scores = [fns[k](entries) for entries in groups[k]]
        if not all(map(math.isfinite, scores)):
            raise ValueError("Non-finite fitness during workload selection")
        order = sorted(range(len(scores)), key=lambda i: (scores[i], i))
        groups.append([groups[k][i] for i in order[:keep]])
    return groups


def replay(fns, groups, sync):
    scores, seconds = [], []
    for fn, group in zip(fns, groups, strict=True):
        sync()
        start = time.perf_counter()
        values = [float(fn(entries)) for entries in group]
        sync()
        seconds.append(time.perf_counter() - start)
        if not all(map(math.isfinite, values)):
            raise ValueError("Non-finite replay fitness")
        scores.extend(values)
    return {"seconds": sum(seconds), "stage_seconds": seconds, "fitness": scores}


def summarize(samples, baseline):
    elapsed = statistics.median(s["seconds"] for s in samples)
    ref = baseline or samples
    reference = np.median([s["fitness"] for s in ref], axis=0)
    drift = np.abs(np.array([s["fitness"] for s in samples]) - reference)
    return dict(median_s=elapsed, speedup=statistics.median(s["seconds"] for s in ref) / elapsed,
                stage_median_s=np.median([s["stage_seconds"] for s in samples], axis=0).tolist(),
                max_abs_kl_delta=float(drift.max()), samples=samples)


def benchmark(build, problem, compressor, cuda, report, save):
    groups = baseline = None
    for name, batch, chunk in PROFILES:
        row = dict(name=name, windows=[batch, batch // 2, batch // 2], chunk_tokens=chunk)
        print(f"{name} {row['windows']}, {chunk} tokens per streamed chunk", flush=True)
        compressor.set_dense()
        gc.collect()
        cuda.empty_cache()
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        fns = None
        try:
            fns = build(batch, chunk)
            if groups is None:
                groups = workload(problem, fns)
                report["candidates"] = [[entry_spec(e) for e in group] for group in groups]
            replay(fns, groups, cuda.synchronize)  # untimed warm-up for each profile
            samples = []
            for i in range(REPEATS):
                sample = replay(fns, groups, cuda.synchronize)
                samples.append(sample)
                print(f"  replay {i+1}/{REPEATS}  {sample['seconds']:.2f} s", flush=True)
            row.update(status="ok", **summarize(samples, baseline))
            if baseline is None:
                baseline = samples
        except torch.cuda.OutOfMemoryError:
            row.update(status="out of memory")
        finally:
            row.update(peak_allocated_gb=cuda.max_memory_allocated() / 1e9,
                       peak_reserved_gb=cuda.max_memory_reserved() / 1e9)
            del fns
        report["profiles"].append(row)
        print(f"  {row['status']}  peak allocated {row['peak_allocated_gb']:.3f} GB  "
              f"reserved {row['peak_reserved_gb']:.3f} GB", flush=True)
        save(report)
        if baseline is None:
            raise RuntimeError("Current batch exceeded GPU memory. No reference workload available.")
    compressor.set_dense()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("EVOHYBRID_DB", "outputs/databases/qwen05_probe_current"))
    parser.add_argument("--out", type=Path, default=Path("docs/audit/probes/out/probe_29_gpu_batches.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    cuda = torch.cuda
    total = cuda.get_device_properties(0).total_memory
    cuda.set_per_process_memory_fraction(min(1.0, LIMIT / total))
    cfg = load_config("configs/qwen05_probe.json")
    db = HybridDatabase(args.db)
    if cfg.build_hash != db.build_hash:
        raise ValueError("Database and configuration differ")
    model_id, revision = cfg.model["id"], cfg.model.get("revision")
    tokenizer = qwen.load_tokenizer(model_id, revision)
    blocks = stages.fitness_blocks(cfg, tokenizer, db, 192)
    plan = stages.stage_tensors(blocks["splits"], stages.DEFAULT_SCHEDULE)
    model = qwen.load_model(model_id, "cuda", cfg.model["dtype"], revision)
    db.check_model(model)
    compressor = qwen.Qwen2BlockCompressor(model, qwen.Qwen2Adapter(model, cfg))
    db.preload("cpu")
    problem = algorithm.build_problem(cfg, db, TARGET, "hybrid")

    def build(batch, chunk):
        # A private config allows diagnostic sizes beyond the dashboard's production choices.
        raw = copy.deepcopy(cfg.raw)
        raw["search"]["fitness"]["batch_size"] = batch
        return stages.make_stage_fns(Config(raw=raw, path=cfg.path), model, compressor, db,
                                     plan, chunk_tokens=chunk)

    report = dict(model=model_id, gpu=cuda.get_device_name(0), versions=evaluate.versions(),
                  build_hash=db.build_hash, search_hash=cfg.search_hash, seed=SEED, target=TARGET,
                  allocator_limit_bytes=min(total, LIMIT), repeats=REPEATS, warmups=1,
                  stages=stages.describe_stages(plan, stages.DEFAULT_SURVIVORS, blocks), profiles=[])
    def save(data):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        tmp.replace(args.out)

    benchmark(build, problem, compressor, cuda, report, save)


if __name__ == "__main__":
    main()
