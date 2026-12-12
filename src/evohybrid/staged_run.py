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
from .adapters import qwen as qm
from .config import Config, load_config
from .database import HybridDatabase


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
    return ap.parse_args(argv)


def peak_memory() -> dict:
    out = {}
    try:
        import ctypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        fn = getattr(ctypes.windll.psapi, "GetProcessMemoryInfo", None) or \
            getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo")
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
        fn.restype = ctypes.c_int
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = fn(handle, ctypes.byref(pmc), pmc.cb)
        out["peak_working_set_gb"] = pmc.PeakWorkingSetSize / 2 ** 30 if ok else None
    except Exception:  # non-Windows or blocked API
        out["peak_working_set_gb"] = None
    if torch.cuda.is_available():
        out["peak_vram_alloc_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        out["peak_vram_reserved_gb"] = torch.cuda.max_memory_reserved() / 2 ** 30
    return out


def fitness_blocks(cfg: Config, tokenizer, db: HybridDatabase, n_fitness: int) -> dict:
    """Rebuild the split with more fitness windows and verify block A is intact."""
    raw = json.loads(json.dumps(cfg.raw))
    raw["build"]["calibration"]["n_fitness"] = int(n_fitness)
    derived = Config(raw=raw, path=cfg.path)
    splits, meta = qm.load_splits(tokenizer, derived)

    stored = db.load_calibration()
    n_a = int(stored["fitness"].shape[0])
    if not torch.equal(splits["fitness"][:n_a], stored["fitness"]):
        raise SystemExit("rebuilt fitness block does not reproduce the database's stored fitness "
                         "windows; refusing to run with a different screening sample")
    if "test" in stored and not torch.equal(splits["test"][:stored["test"].shape[0]],
                                            stored["test"]):
        raise SystemExit("rebuilt test split does not match the database's stored test windows")
    windows = meta["windows"]
    cov_set = set(windows["cov"])
    diag_set = set(windows["diag"])
    fit_a = windows["fitness"][:n_a]
    fit_b = windows["fitness"][n_a:]
    if (set(fit_b) & (cov_set | diag_set | set(fit_a))):
        raise SystemExit("finalist fitness block overlaps calibration or screening windows")
    return {"splits": splits, "meta": meta, "block_a_windows": fit_a, "block_b_windows": fit_b,
            "checksums": meta["checksums"], "n_block_a": n_a,
            "test_windows": meta["windows"]["test"]}


def stage_tensors(splits: dict, schedule: list[int], screen_context: int = 256) -> list[dict]:
    """Slice the ascending schedule out of block A, then out of block B."""
    a = splits["fitness"][:64]
    b = splits["fitness"][64:]
    plan = [
        {"name": "screen", "ids": a[:32, :screen_context]},
        {"name": "mid", "ids": a[:, :512]},
        {"name": "finalist", "ids": b[:, :512]},
    ]
    if len(schedule) != 3:
        raise SystemExit("this runner implements the 3-stage schedule only")
    out = []
    for want, spec in zip(schedule, plan):
        ids = spec["ids"]
        got = int(ids.numel())
        if got != want:
            raise SystemExit(f"stage {spec['name']}: {got} tokens available, schedule wants {want}")
        out.append({"name": spec["name"], "ids": ids, "tokens": got,
                    "windows": int(ids.shape[0]), "context_len": int(ids.shape[1])})
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    db = HybridDatabase(args.db)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config build_hash does not match the database")
    generations = int(cfg.search["generations"] if args.generations is None else args.generations)
    lam = int(cfg.search["lambda"] if args.lam is None else args.lam)
    patience = cfg.search.get("patience") if args.patience is None else args.patience
    seed = int(args.seed)
    schedule = [int(x) for x in args.schedule.split(",")]
    survivors = [int(x) for x in args.survivors.split(",")]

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
    blocks = fitness_blocks(cfg, tokenizer, db, args.n_fitness)
    print(f"[{time.time() - t:6.1f}s] splits rebuilt and verified against the database", flush=True)
    stages = stage_tensors(blocks["splits"], schedule)
    print("stage blocks: " + ", ".join(f"{s['name']} {s['windows']}x{s['context_len']} = "
                                      f"{s['tokens']:,} tok" for s in stages), flush=True)

    # the high-fidelity stages hold a chunk reference plus two float32 softmax
    # buffers at 152k vocab; two windows per batch keeps the peak near 4 GB
    bs_screen = int(cfg.search["fitness"]["batch_size"])
    fns = []
    for i, s in enumerate(stages):
        cached = (i == 0)
        bs = bs_screen if cached else max(1, bs_screen // 2)
        t = time.time()
        fns.append(qm.KLFitness(model, compressor, db, s["ids"], batch_size=bs,
                                cache_device=cfg.search["fitness"]["cache_device"],
                                cache_dtype=cfg.search["fitness"]["cache_dtype"],
                                cache=cached, chunk_tokens=args.chunk_tokens,
                                noise_floor=(fns[0].noise_floor if fns else None)))
        print(f"  stage {s['name']:8s} ready ({'cached' if cached else 'streamed'}) "
              f"[{time.time() - t:.1f}s]", flush=True)
    print(f"fitness noise floor {fns[0].noise_floor:.3e} (8,192-token sample)", flush=True)

    problem = algorithm.build_problem(cfg, db, float(args.target), "hybrid")
    init, init_meta = problem.start_chromosome(np.random.default_rng([seed, 0x1F17]), fns[0])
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
        "noise_floor": fns[0].noise_floor,
        "versions": ev.versions(),
    }

    holder: dict = {}
    def checkpoint(gen, parent, parent_fit, history):
        every = int(cfg.runtime.get("checkpoint_every", 10))
        if every and gen % every == 0:
            partial = algorithm.SearchResult(parent, parent_fit, history, -1, gen)
            payload = algorithm.result_to_dict(problem, partial, meta, status="running")
            _write(args.out, payload)

    t0 = time.time()
    records = None
    if args.mode == "flat":
        res = algorithm.evolve(problem, fns[0], generations=generations, lam=lam, seed=seed,
                               patience=patience, log_every=args.log_every,
                               callback=checkpoint, initial=init)
        n_evals_per_stage = [res.n_unique_evals]
    else:
        out = algorithm.evolve_staged(problem, fns, survivors, generations=generations,
                                      lam=lam, seed=seed, patience=patience,
                                      log_every=args.log_every, callback=checkpoint,
                                      initial=init)
        res, records = out["result"], out["records"]
        n_evals_per_stage = out["n_evals_per_stage"]
    search_s = time.time() - t0
    print(f"\nBest search fitness {res.best_fitness:.5f} | whole {problem.realised(res.best)[0]:.4f}"
          f" | {res.n_unique_evals} evals | {search_s:.0f}s")

    payload = algorithm.result_to_dict(problem, res, meta)
    payload["mode"] = args.mode
    payload["search_schedule"] = {"tokens": schedule,
                                  "survivors": survivors if args.mode == "staged" else [],
                                  "stage_names": [s["name"] for s in stages]}
    payload["n_evals_per_stage"] = n_evals_per_stage
    payload["stage_eval_seconds"] = {
        s["name"]: {"n_calls": f.n_calls,
                    "median_s": float(np.median([sum(d.values()) for d in f.timings]))
                    if f.timings else None}
        for s, f in zip(stages, fns)}

    # every finalist is scored on all three fidelities so the two arms can be
    # compared on a common metric afterwards (the histories are not comparable
    # numbers on their own: flat's is 8K, staged's is 64K).
    by_stage = {}
    for s, f in zip(stages, fns):
        t = time.time()
        by_stage[s["name"]] = float(f(problem.entries(res.best)))
        print(f"  finalist on {s['name']:8s} ({s['tokens']:>6,} tok): {by_stage[s['name']]:.5f}"
              f"  [{time.time() - t:.1f}s]")
    payload["finalist_fitness_by_stage"] = by_stage

    if not args.no_test:
        print("Final test evaluation (streamed, existing 40x512 protocol) ...")
        payload["test"] = ev.evaluate_test(
            model, compressor, problem.entries(res.best), blocks["splits"]["test"],
            db=db, context_len=int(cfg.evaluation["test"]["context_len"]),
            batch_size=int(cfg.evaluation["test"]["batch_size"]))
        payload["test_kl"] = payload["test"]["kl"]
        payload["test_perplexity"] = payload["test"]["ppl"]
        payload["dense_perplexity"] = payload["test"]["dense_ppl"]
        payload["test_context_len"] = payload["test"]["context_len"]
        print(f"  test KL {payload['test_kl']:.5f} | test PPL {payload['test_perplexity']:.3f} | "
              f"dense PPL {payload['dense_perplexity']:.3f}")

    compressor.set_dense()
    payload["timings"] = {"search_s": search_s,
                          "n_eval_times": len(res.eval_seconds),
                          "eval_median_s": float(np.median(res.eval_seconds))
                          if res.eval_seconds else None,
                          "per_stage": {s["name"]: f.n_calls for s, f in zip(stages, fns)}}
    payload["peak_memory"] = peak_memory()
    if records is not None:
        payload["stage_records"] = records
    _write(args.out, payload)
    print(f"Saved {args.out}")
    return 0


def _write(path: str, payload: dict) -> None:
    algorithm._sanitize(payload)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    raise SystemExit(main())
