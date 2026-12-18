"""Short A/B/C/D engineering trials on one warm Ray cluster, without held-out data."""
import argparse
import json
import time
from pathlib import Path

from evohybrid import ray_backend as rb, staged_run, stages
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--address", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generations", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--allow-code-mismatch", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    config = "configs/qwen05_probe.json"
    cfg = load_config(config)
    db = HybridDatabase(args.db)
    if cfg.build_hash != db.build_hash:
        raise ValueError("database mismatch")
    schedule = list(stages.DEFAULT_SCHEDULE)
    tensors, blocks = rb.coordinator_stages(cfg, db, 192, schedule)
    settings = rb.ray_settings(cfg.runtime, address=args.address, num_workers=2,
                               require_same_code=not args.allow_code_mismatch)
    with rb.make_ray_backend(cfg, db, tensors, blocks, schedule=schedule, n_fitness=192,
                             chunk_tokens=1024, fitness_batch=4, settings=settings) as backend:
        print("Shared setup seconds", time.monotonic() - start, flush=True)
        initial = None
        for label in "ABCD":
            if backend.alive_workers() != 2:
                raise RuntimeError("worker membership changed")
            policy = "legacy" if label in "AB" else "adaptive"
            backend.settings["scheduler"] = policy
            backend.estimates.reset()
            for slot in backend.slots:
                slot.last_dispatch = 0
            path = args.out / (label + ".json")
            run = staged_run.parse_args(["--config", config, "--db", args.db, "--mode", "staged",
                                         "--out", str(path), "--no-test", "--fitness-batch", "4",
                                         "--chunk-tokens", "1024", "--scheduler", policy,
                                         "--verify-finalist" if label in "AC" else "--no-verify-finalist"])
            run.started = time.monotonic()
            staged_run._search(run, cfg, db, 0, args.generations, cfg.search["lambda"],
                               cfg.search["patience"], schedule, list(stages.DEFAULT_SURVIVORS),
                               tensors, blocks, backend, [backend.stage_fn(k) for k in range(3)],
                               backend, None, None)
            result = json.loads(path.read_text())
            initial = initial or result["init_chromosome_key"]
            if result["init_chromosome_key"] != initial or backend.alive_workers() != 2:
                raise RuntimeError("Unmatched trials")


if __name__ == "__main__":
    main()
