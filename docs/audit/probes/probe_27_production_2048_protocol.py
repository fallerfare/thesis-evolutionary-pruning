"""F5 close-out check: the whole-stream 2,048 protocol through the production path.

Probe 25 measured the protocol with its own evaluation loop.  This check proves the
*pipeline* can now do it: with `build.calibration.test_seq_len = 2048` the database
stores 146 x 2,048 test windows, and `evaluate.evaluate_test` evaluates at 2,048
tokens without bypassing any config validation.

It also verifies the two things that make the change safe:

  * the stored cov / diag / fitness tensors are unchanged from v2 (only the test
    split was re-segmented), so 6.1-6.3's results on v2 still describe this model;
  * the new 2,048-token test split is the same text: its first 40 windows, first
    512 tokens, equal v2's stored 40 x 512 split.

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_27_production_2048_protocol.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from evohybrid import algorithm, evaluate as ev
from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v3"
DB_OLD = "outputs/databases/qwen05_probe_v2"
STAGED = "outputs/results/f61_staged_t020_s0.json"
OUT = Path("docs/audit/probes/out/probe_27_production_2048_protocol.json")


def main() -> int:
    cfg = load_config(CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit(f"config build_hash {cfg.build_hash[:12]} != db {db.build_hash[:12]}")
    old = HybridDatabase(DB_OLD)

    splits, old_splits = db.load_calibration(), old.load_calibration()
    checks = {
        "test_windows": [int(splits["test"].shape[0]), int(splits["test"].shape[1])],
        "old_test_windows": [int(old_splits["test"].shape[0]), int(old_splits["test"].shape[1])],
        "cov_identical": torch.equal(splits["cov"], old_splits["cov"]),
        "diag_identical": torch.equal(splits["diag"], old_splits["diag"]),
        "fitness_identical": torch.equal(splits["fitness"], old_splits["fitness"]),
        # the two segmentations group the same stream differently, so window i cannot be
        # compared to window i: compare the flattened streams over their overlap
        "test_prefix_identical": torch.equal(
            splits["test"].reshape(-1)[:old_splits["test"].numel()],
            old_splits["test"].reshape(-1)),
        "test_prefix_tokens": int(old_splits["test"].numel()),
    }
    print(f"stored test {checks['test_windows'][0]} x {checks['test_windows'][1]} | "
          f"cov/diag/fitness identical to v2: {checks['cov_identical']}/"
          f"{checks['diag_identical']}/{checks['fitness_identical']} | "
          f"test prefix identical: {checks['test_prefix_identical']}", flush=True)
    if not all((checks["cov_identical"], checks["diag_identical"],
                checks["fitness_identical"], checks["test_prefix_identical"])):
        raise SystemExit("the rebuild changed more than the test segmentation")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    comp = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    db.preload("cpu")
    problem = algorithm.build_problem(cfg, db, 0.2, "hybrid")

    configs = {
        "dense": problem.entries(problem.dense_chromosome()),
        "searched_staged_20": algorithm.entries_from_result(STAGED, db),
    }
    ctx = int(cfg.evaluation["test"]["context_len"])
    bs = int(cfg.evaluation["test"]["batch_size"])
    report = {"experiment": "F5 close-out", "config": CONFIG, "db": DB,
              "build_hash": db.build_hash, "old_build_hash": old.build_hash,
              "context_len": ctx, "batch_size": bs, "n_windows": int(cfg.evaluation["test"]["n_windows"]),
              "checks": checks, "results": {}, "timing": {}}
    for name, entries in configs.items():
        t0 = time.perf_counter()
        res = ev.evaluate_test(model, comp, entries, splits["test"], db=db,
                               context_len=ctx, batch_size=bs)
        report["results"][name] = res
        report["timing"][name] = time.perf_counter() - t0
        print(f"  {name:20s} KL {res['kl']:.5f}  PPL {res['ppl']:8.3f}  "
              f"(dense {res['dense_ppl']:8.3f})  {res['n_tokens']:,} tok  "
              f"{report['timing'][name]:.0f}s", flush=True)
    comp.set_dense()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
