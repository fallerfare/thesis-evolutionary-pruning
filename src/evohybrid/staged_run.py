"""Validation experiment 6.1: flat-8K versus staged multi-fidelity search.

One run per invocation.  ``--mode flat`` uses the unmodified ``algorithm.evolve``
with the 8,192-token fitness sample (the current protocol); ``--mode staged``
uses ``algorithm.evolve_staged`` with the schedule under test.  Everything else
— database, target, band, population, generations, mutation stream, initial
chromosome — is shared, so the two runs differ only in how fitness is measured.

Fidelity blocks (drawn from the same permutation as the database build):

    screen    fitness[ 0: 32, :256]   8,192 tokens   block A, the current sample
    mid       fitness[ 0: 64, :512]  32,768 tokens   block A at full context
    finalist  fitness[64:192, :512]  65,536 tokens   block B, disjoint from A

The project configuration stores 64 fitness windows (``n_fitness``); block B is
computed by rebuilding the split with ``n_fitness = 192``, which appends windows
after the existing block.  ``load_splits`` draws ``fitness = perm[cov+diag:]``,
so the first 64 windows are unchanged and are asserted equal to the database's
stored fitness tensor before anything else runs.

Run from the repository root:

    PYTHONPATH=src .venv/Scripts/python.exe -m evohybrid.staged_run \
        --mode flat --out outputs/results/f61_flat8k_t020_s0.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import algorithm, evaluate as ev
from . import provenance
from . import stages as stage_mod
from .adapters import qwen as qm
from . import checkpoints as cp
from .config import load_config
from .database import HybridDatabase
from .fitness_backend import BACKENDS


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="EvoHybrid flat vs staged fitness (6.1).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--target", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--lam", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--mode", choices=("flat", "staged"), required=True)
    ap.add_argument("--schedule", default="8192,32768,65536",
                    help="fitness tokens per stage, ascending")
    ap.add_argument("--survivors", default="4,1",
                    help="candidates kept out of each non-final stage")
    ap.add_argument("--n-fitness", type=int, default=192,
                    help="stored fitness windows needed for the finalist block")
    ap.add_argument("--chunk-tokens", type=int, default=16384,
                    help="streamed dense-reference chunk for the high-fidelity stages")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--backend", choices=BACKENDS, default=None,
                    help="where fitness is evaluated: this process (local) or a Ray cluster of "
                         "GPU workers (ray, staged mode only); default runtime.backend, else local")
    ap.add_argument("--address", default=None,
                    help="Ray cluster address, e.g. 192.168.1.100:6379 or auto "
                         "(default runtime.ray.address)")
    ap.add_argument("--num-workers", type=int, default=None,
                    help="Ray workers to start (default: one per GPU in the cluster)")
    ap.add_argument("--allow-code-mismatch", action="store_true",
                    help="Ray: accept workers whose git revision differs from the coordinator's")
    cp.arguments(ap)
    from .reporting import arguments
    arguments(ap)
    return ap.parse_args(argv)


# The staged schedule is shared with the production grid: `stages.fitness_blocks`
# rebuilds the split with the finalist block and verifies block A against the
# database; `stages.stage_tensors` slices the three fidelities.  There is one
# implementation so the grid and experiment 6.1 cannot drift apart.


def main(argv=None) -> int:
    args = parse_args(argv)
    args.started = time.monotonic()
    cfg = load_config(args.config)
    if args.mode == "flat" and (args.resume or args.control):
        raise SystemExit("Checkpoint resume requires staged mode")
    batch = cp.settings(args, cfg)[1]
    db = HybridDatabase(args.db)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database")
    generations = int(cfg.search["generations"] if args.generations is None else args.generations)
    lam = int(cfg.search["lambda"] if args.lam is None else args.lam)
    patience = cfg.search.get("patience") if args.patience is None else args.patience
    seed = int(args.seed)
    schedule = [int(x) for x in args.schedule.split(",")]
    survivors = [int(x) for x in args.survivors.split(",")]

    backend_name = args.backend or cfg.runtime.get("backend", "local")
    if backend_name not in BACKENDS:
        raise SystemExit(f"runtime.backend must be one of {BACKENDS}; got {backend_name!r}")
    if backend_name == "ray" and args.mode != "staged":
        raise SystemExit("the Ray backend runs --mode staged only (flat is the local diagnostic)")
    backend = None  # the Ray backend, when used
    model = compressor = None

    if backend_name == "local":
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        t = time.time()
        model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
        adapter = qm.Qwen2Adapter(model, cfg)
        compressor = qm.Qwen2BlockCompressor(model, adapter)
        print(f"[{time.time() - t:6.1f}s] model + compressor", flush=True)
        t = time.time()
        db.preload("cpu")
        print(f"[{time.time() - t:6.1f}s] database preload", flush=True)
        tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))

        t = time.time()
        blocks = stage_mod.fitness_blocks(cfg, tokenizer, db, args.n_fitness)
        print(f"[{time.time() - t:6.1f}s] splits rebuilt and verified against the database",
              flush=True)
        stages = stage_mod.stage_tensors(blocks["splits"], schedule)
    else:
        from . import ray_backend as rb
        t = time.time()
        stages, blocks = rb.coordinator_stages(cfg, db, args.n_fitness, schedule)
        print(f"[{time.time() - t:6.1f}s] splits rebuilt and verified against the database "
              f"(coordinator, CPU)", flush=True)
    print("stage blocks: " + ", ".join(f"{s['name']} {s['windows']}x{s['context_len']} = "
                                      f"{s['tokens']:,} tok" for s in stages), flush=True)

    if backend_name == "local":
        # the high-fidelity stages hold a chunk reference plus two float32 softmax
        # buffers at 152k vocab; two windows per batch keeps the peak near 4 GB
        t = time.time()
        fns = stage_mod.make_stage_fns(cfg, model, compressor, db, stages,
                                       chunk_tokens=args.chunk_tokens, fitness_batch=batch)
        print(f"  stages ready (screen cached, others streamed) [{time.time() - t:.1f}s]",
              flush=True)
        stage_callables = list(fns)
    else:
        settings = rb.ray_settings(cfg.runtime, scheduler=args.scheduler, address=args.address,
                                   num_workers=args.num_workers,
                                   require_same_code=(False if args.allow_code_mismatch else None))
        backend = rb.make_ray_backend(cfg, db, stages, blocks, schedule=schedule,
                                      n_fitness=args.n_fitness, chunk_tokens=args.chunk_tokens,
                                      settings=settings, fitness_batch=batch)
        if args.calibration:
            backend.load_calibration(args.calibration)
        fns = backend
        stage_callables = [backend.stage_fn(k) for k in range(backend.n_stages)]
    try:
        return _search(args, cfg, db, seed, generations, lam, patience, schedule, survivors,
                       stages, blocks, fns, stage_callables, backend, model, compressor)
    finally:
        if backend is not None:
            backend.close()


def _search(args, cfg, db, seed, generations, lam, patience, schedule, survivors,
            stages, blocks, fns, stage_callables, backend, model, compressor) -> int:
    if not hasattr(args, "started"):
        args.started = time.monotonic()
    screen = stage_callables[0]
    print(f"fitness dense round-off {screen.dense_roundoff:.3e} (8,192-token sample)", flush=True)

    problem = algorithm.build_problem(cfg, db, float(args.target), "hybrid")

    def make_initial():
        return problem.start_chromosome(np.random.default_rng([seed, 0x1F17]), screen)

    session = None
    if args.mode == "staged":
        identity = [cp.database_id(db), cfg.search_hash, cfg.eval_hash, args.target, seed, lam,
                    patience, schedule, survivors, args.chunk_tokens, args.n_fitness,
                    blocks["checksums"], provenance.git_state().get("commit"), args.no_test]
        path = Path(args.out).with_suffix(".checkpoint.json")
        if args.resume and not path.is_file():
            raise ValueError("No resumable checkpoint for this trial")
        session = cp.Checkpoint(path, identity, args, cfg, backend)
    if backend is not None:
        backend.phase = "initialization"
    init, init_meta = session.start(make_initial) if session else make_initial()
    if backend is not None:
        backend.phase = "search"
    init_key = init.key().hex()
    print(f"init chromosome {init_key[:32]}… ({init_meta})", flush=True)

    meta = {
        "experiment": "6.1 staged vs flat fitness",
        "mode": args.mode,
        "db": str(db.path), "build_hash": db.build_hash,
        "search_hash": cfg.search_hash, "eval_hash": cfg.eval_hash,
        "target": float(args.target),
        "band": {"lo": problem.budget_lo, "hi": problem.budget_hi,
                 "delta": problem.band_delta},
        "strategy": "hybrid", "seed": seed, "lambda": lam, "generations": generations,
        "patience": patience, "p_op_switch": problem.p_op_switch,
        "p_cross_type": problem.p_cross_type,
        "allocation_repair": problem.repair,
        "uniform_operator_rule": problem.operator_rule,
        "init_mode": problem.init_mode, "init_restarts": problem.init_restarts,
        "init_chromosome_key": init_key, "init_fitness_screen": init_meta.get("init_fitness"),
        "init_per_type": problem.per_type(init),
        "schedule_tokens": schedule, "survivors": survivors if args.mode == "staged" else [],
        "chunk_tokens": args.chunk_tokens,
        "blocks": [{"name": s["name"], "windows": s["windows"],
                    "context_len": s["context_len"], "tokens": s["tokens"]} for s in stages],
        "block_a_windows": blocks["block_a_windows"],
        "block_b_windows": blocks["block_b_windows"],
        "test_windows": blocks["test_windows"],
        "calibration_checksums": blocks["checksums"],
        "n_fitness_stored": int(args.n_fitness),
        "dense_roundoff": screen.dense_roundoff,
        "versions": ev.versions(),
        "backend": backend.describe() if backend is not None else {"backend": "local"},
    }

    def checkpoint(gen, parent, parent_fit, history):
        every = cp.settings(args, cfg)[0]
        if every and gen % every == 0:
            partial = algorithm.SearchResult(parent, parent_fit, history, -1, gen)
            payload = algorithm.result_to_dict(problem, partial, meta, status="running")
            _write(args.out, payload)

    initialization_s = time.monotonic() - args.started
    t0 = time.time()
    records = None
    if args.mode == "flat":
        res = algorithm.evolve(problem, screen, generations=generations, lam=lam, seed=seed,
                               patience=patience, log_every=args.log_every,
                               callback=checkpoint, initial=init)
        n_evals_per_stage = [res.n_unique_evals]
    else:
        session.started = time.monotonic()
        seed_screen = algorithm.reusable_screen(fns, screen, init_meta) if not session.saved else None
        meta["restart_screen_reused"] = seed_screen is not None
        out = algorithm.evolve_staged(problem, fns, survivors, generations=generations,
                                      lam=lam, seed=seed, patience=patience,
                                      log_every=args.log_every, checkpoint=session,
                                      initial=init, initial_screen=seed_screen)
        meta["checkpoint_settings"] = session.changes
        meta["resume_count"] = session.session
        res, records = out["result"], out["records"]
        n_evals_per_stage = out["n_evals_per_stage"]
    search_s = session.seconds() if session else time.time() - t0
    print(f"\nBest search fitness {res.best_fitness:.5f} | whole {problem.realised(res.best)[0]:.4f}"
          f" | {res.n_unique_evals} evals | {search_s:.0f}s")

    payload = algorithm.result_to_dict(problem, res, meta)
    payload["mode"] = args.mode
    payload["search_schedule"] = {"tokens": schedule,
                                  "survivors": survivors if args.mode == "staged" else [],
                                  "stage_names": [s["name"] for s in stages]}
    payload["n_evals_per_stage"] = n_evals_per_stage
    if backend is None:
        payload["stage_eval_seconds"] = {
            s["name"]: {"n_calls": f.n_calls,
                        "median_s": float(np.median([sum(d.values()) for d in f.timings]))
                        if f.timings else None}
            for s, f in zip(stages, fns)}
    else:
        ok = [r for r in backend.task_log if r.get("status") == "ok"]
        payload["stage_eval_seconds"] = {
            s["name"]: {"n_calls": sum(1 for r in ok if r["stage"] == k),
                        "median_s": (float(np.median([r["seconds"] for r in ok if r["stage"] == k]))
                                     if any(r["stage"] == k for r in ok) else None)}
            for k, s in enumerate(stages)}

    from .reporting import report
    scores = [res.best_fitness] + [None] * (len(stages) - 1)
    if session:
        scores = out["parent_scores"]
        payload["generation_s"] = out["generation_s"]
        payload["session_cache_hits"] = out["session_cache_hits"]
        payload["session_cache_misses"] = [n - len(c) for n, c in zip(
            n_evals_per_stage, session.saved["caches"] if session.saved else [[] for _ in stages])]
        if seed_screen is not None:
            payload["session_cache_misses"][0] -= 1
        payload["fitness_database"] = identity[0]
    report(payload, [s["name"] for s in stages], stage_callables, problem.entries(res.best),
           scores, args.verify_finalist, backend)
    reporting = time.monotonic()

    if not args.no_test:
        print("Final test evaluation (streamed, existing 40x512 protocol) ...")
        if backend is None:
            payload["test"] = ev.evaluate_test(
                model, compressor, problem.entries(res.best), blocks["splits"]["test"],
                db=db, context_len=int(cfg.evaluation["test"]["context_len"]),
                batch_size=int(cfg.evaluation["test"]["batch_size"]))
        else:
            payload["test"] = backend.evaluate_test(
                problem.entries(res.best), source="rebuilt",
                context_len=int(cfg.evaluation["test"]["context_len"]),
                batch_size=int(cfg.evaluation["test"]["batch_size"]))
        payload["test_kl"] = payload["test"]["kl"]
        payload["test_perplexity"] = payload["test"]["ppl"]
        payload["dense_perplexity"] = payload["test"]["dense_ppl"]
        payload["test_context_len"] = payload["test"]["context_len"]
        print(f"  test KL {payload['test_kl']:.5f} | test PPL {payload['test_perplexity']:.3f} | "
              f"dense PPL {payload['dense_perplexity']:.3f}")

    if compressor is not None:
        compressor.set_dense()
    payload["timings"] = {"search_s": search_s,
                          "n_eval_times": len(res.eval_seconds),
                          "eval_median_s": float(np.median(res.eval_seconds))
                          if res.eval_seconds else None,
                          "per_stage": ({s["name"]: f.n_calls for s, f in zip(stages, fns)}
                                        if backend is None else
                                        {s["name"]: payload["stage_eval_seconds"][s["name"]]["n_calls"]
                                         for s in stages})}
    payload["peak_memory"] = provenance.peak_memory()
    if backend is not None:
        payload["backend"] = backend.describe()
        payload["worker_stats"] = backend.worker_stats()
        rows = backend.pop_task_log()
        tasks_path = Path(args.out).with_suffix(".tasks.jsonl")
        tasks_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tasks_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        print(f"task log: {tasks_path} ({len(rows)} rows)")
    if records is not None:
        payload["stage_records"] = records
    payload["timings"].update(initialization_s=initialization_s, verification_s=payload["verification_s"],
                              checkpoint_s=session.write_s if session else 0,
                              reporting_and_test_s=time.monotonic() - reporting,
                              session_total_s=time.monotonic() - args.started)
    _write(args.out, payload)
    print(f"Saved {args.out}")
    return 0


def _write(path: str, payload: dict) -> None:
    algorithm._sanitize(payload)
    cp.atomic(path, payload)


if __name__ == "__main__":
    raise SystemExit(main())
