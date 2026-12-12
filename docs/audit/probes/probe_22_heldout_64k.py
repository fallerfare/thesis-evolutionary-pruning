"""Held-out comparison of the two 6.1 finalists on a block neither arm selected on.

The staged arm optimised on fitness block B (65,536 tokens) and screened on block
A, so comparing the finalists on either of those favours it by construction.  The
only uncontaminated comparison is the test split (already reported by the two
runs) and this probe: a fourth training block, ``perm[336:464]`` (128 x 512 =
65,536 tokens), appended to the split for the measurement only.

Per-window KL is recorded for both arms on the same windows, so the difference
gets a paired bootstrap interval instead of a comparison of two means.

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_22_heldout_64k.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evohybrid import algorithm
from evohybrid.adapters import qwen as qm
from evohybrid.config import Config, load_config
from evohybrid.database import HybridDatabase

CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v2"
FLAT = "outputs/results/f61_flat8k_t020_s0.json"
STAGED = "outputs/results/f61_staged_t020_s0.json"
OUT = Path("docs/audit/probes/out/probe_22_heldout_64k.json")
BS = 2
BOOT = 20000


@torch.no_grad()
def per_window_kl(model, comp, entries, ids, bs=BS):
    """KL(dense || compressed) summed over the tokens of each window.

    The values are nats *per window* (a 512-token window at KL 0.38 gives ~195),
    not per token; the report converts to nats/token so it can be read beside the
    test-split numbers.
    """
    out = []
    for i in range(0, ids.shape[0], bs):
        x = ids[i:i + bs].cuda()
        comp.set_dense()
        lp_d = F.log_softmax(model(input_ids=x, use_cache=False).logits, dim=-1,
                             dtype=torch.float32)
        comp.apply(entries, _db)
        lp_c = F.log_softmax(model(input_ids=x, use_cache=False).logits, dim=-1,
                             dtype=torch.float32)
        kl = F.kl_div(lp_c, lp_d, reduction="none", log_target=True).sum(dim=(1, 2))
        out.extend(float(v) for v in kl.cpu())
        del lp_d, lp_c, kl
        torch.cuda.empty_cache()
    return out


def bootstrap(diffs, n=BOOT, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, dtype=float)
    draws = rng.choice(d, size=(n, d.size), replace=True).mean(axis=1)
    return {"mean": float(d.mean()), "median": float(np.median(d)),
            "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "se": float(d.std(ddof=1) / math.sqrt(d.size)),
            "frac_staged_better": float((draws > 0).mean())}


_bdb = None
if __name__ == "__main__":
    cfg = load_config(CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config/db mismatch")
    _db = db
    model = qm.load_model(cfg.model["id"], "cuda", cfg.model["dtype"], cfg.model.get("revision"))
    comp = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    db.preload("cpu")

    raw = json.loads(json.dumps(cfg.raw))
    raw["build"]["calibration"]["n_fitness"] = 320          # 64 existing + block B(128) + C(128)
    splits, meta = qm.load_splits(qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision")),
                                  Config(raw=raw, path=cfg.path))
    block_c = splits["fitness"][192:320]
    c_win = meta["windows"]["fitness"][192:320]
    used = set(meta["windows"]["cov"]) | set(meta["windows"]["diag"]) | \
        set(meta["windows"]["fitness"][:192])
    if set(c_win) & used:
        raise SystemExit("held-out block overlaps a block used by either arm")
    print(f"held-out block C: {block_c.shape[0]} x {block_c.shape[1]} = {block_c.numel():,} tokens",
          flush=True)

    arms = {}
    for tag, path in (("flat", FLAT), ("staged", STAGED)):
        entries = algorithm.entries_from_result(path, db)
        t0 = time.perf_counter()
        vals = per_window_kl(model, comp, entries, block_c.long())
        arms[tag] = {"mean_kl_per_token": float(np.mean(vals) / block_c.shape[1]),
                     "per_window_sums": vals, "seconds": time.perf_counter() - t0}
        print(f"  {tag:7s} mean KL {arms[tag]['mean_kl_per_token']:.5f} nats/token over "
              f"{len(vals)} windows [{arms[tag]['seconds']:.0f}s]", flush=True)

    seq_len = int(block_c.shape[1])
    diffs = [a - b for a, b in zip(arms["flat"]["per_window_sums"],
                                   arms["staged"]["per_window_sums"])]
    # positive difference = staged better (lower KL); resample windows, report nats/token
    stats_raw = bootstrap(diffs)
    stats = {**stats_raw,
             "mean_per_token": stats_raw["mean"] / seq_len,
             "ci95_per_token": [c / seq_len for c in stats_raw["ci95"]],
             "se_per_token": stats_raw["se"] / seq_len}
    report = {
        "experiment": "6.1 held-out check",
        "held_out_block": {"start_index": 192, "windows": c_win[:3], "n_windows": int(block_c.shape[0]),
                           "context_len": int(block_c.shape[1]), "tokens": int(block_c.numel())},
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "per_window_sums"}
                 for k, v in arms.items()},
        "per_window_kl_sums": {k: v["per_window_sums"] for k, v in arms.items()},
        "paired_difference_flat_minus_staged": stats,
        "bootstrap_resamples": BOOT,
        "seed": 0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\npaired difference (flat - staged) on {len(diffs)} held-out windows:")
    print(f"  mean {stats['mean_per_token']:+.5f} nats/token  95% CI "
          f"[{stats['ci95_per_token'][0]:+.5f}, {stats['ci95_per_token'][1]:+.5f}]  "
          f"SE {stats['se_per_token']:.5f}")
    print(f"  P(staged better) = {stats['frac_staged_better']:.3f}")
    print(f"wrote {OUT}")
