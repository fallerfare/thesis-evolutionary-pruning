"""Replay a fixed staged trial checkpoint locally, without modifying its results."""
import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from evohybrid import algorithm, checkpoints, evaluate, stages
from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase
from trial_scores import parent_scores


def measure(fn, entries):
    """Observe individual windows alongside the unmodified production reduction."""
    windows = []
    original = F.kl_div

    def observe(lp, ref, **kwargs):
        result = original(lp, ref, **kwargs)
        for x, y in zip(lp, ref):
            windows.append(original(x, y, **kwargs).item() / x.shape[0])
        return result

    start = time.perf_counter()
    with patch.object(F, "kl_div", observe):
        value = fn(entries)
    return dict(kl=value, windows=windows, seconds=time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("database")
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", default="configs/qwen05_probe.json")
    args = parser.parse_args()
    trial = json.loads(args.trial.read_text())
    cp = json.loads(args.trial.with_suffix(".checkpoint.json").read_text())
    print(parent_scores(trial, cp))
    cfg = load_config(args.config)
    db = HybridDatabase(args.database)
    if db.build_hash != trial["build_hash"] or cfg.build_hash != db.build_hash:
        raise ValueError("Build mismatch")
    initial = checkpoints.decode(cp["initial"][0])
    parent = checkpoints.decode(cp["search"]["parent"])
    if (initial.key().hex() != trial["init_chromosome_key"]
            or cp["search"]["history"] != trial["history"]):
        raise ValueError("Checkpoint mismatch")
    problem = algorithm.build_problem(cfg, db, trial["target"], "hybrid")
    revision = cfg.model.get("revision")
    model = qm.load_model(cfg.model["id"], "cuda", cfg.model["dtype"], revision)
    db.check_model(model)
    compressor = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    db.preload("cpu")
    tokenizer = qm.load_tokenizer(cfg.model["id"], revision)
    blocks = stages.fitness_blocks(cfg, tokenizer, db, 192)
    tensors = stages.stage_tensors(blocks["splits"], trial["schedule_tokens"])
    signature = stages.stage_signature(tensors, blocks)
    for key in ("block_a_windows", "block_b_windows", "calibration_checksums"):
        if signature[key] != trial[key]:
            raise ValueError(key)
    batch = trial["checkpoint_settings"][-1]["options"]["batch"]
    fns = stages.make_stage_fns(cfg, model, compressor, db, tensors,
                                chunk_tokens=trial["chunk_tokens"], fitness_batch=batch)
    with args.output.open("x") as out:
        for name, ch, k in [("initial", initial, 0), ("parent", parent, 0),
                            ("parent", parent, 1), ("parent", parent, 2)]:
            fn = fns[k]
            entries = problem.entries(ch)
            first = measure(fn, entries)
            repeat = measure(fn, entries)
            delta = [abs(a-b) for a, b in zip(first["windows"], repeat["windows"], strict=True)]
            row = dict(candidate=name, chromosome=ch.key().hex(), stage=k,
                       gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                       versions=evaluate.versions(), signature=signature, batch=fn.bs,
                       chunk=fn.chunk_tokens, cached=fn.dense_cache, dtype=str(fn.cache_dtype),
                       build=db.build_hash, first=first, repeat=repeat,
                       absolute_delta=abs(first["kl"]-repeat["kl"]), window_delta=delta,
                       peak_bytes=torch.cuda.max_memory_allocated())
            print(json.dumps(row), file=out, flush=True)
            print(name, k, first["kl"], repeat["kl"], max(delta), flush=True)


if __name__ == "__main__":
    main()
