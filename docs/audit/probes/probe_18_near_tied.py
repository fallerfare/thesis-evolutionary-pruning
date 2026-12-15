"""Sampling audit probe 3: can an 8K-token fitness sample resolve one-rung moves?

The search's last 100 generations compare allocations that differ by a single level
swap.  This probe builds exactly that population — one parent plus children that
raise one block by one rung and lower another block of the same type by one rung —
evaluates every member on 128 x 512 fitness tokens, and reports:

  * the true effect of a one-rung move on KL (full 65,536-token estimate),
  * the standard error of that difference at the 8,192-token budget,
  * the probability that the 8K estimate gets the *sign* right,
  * the probability that 8K selection prefers a child that is truly worse.

Run from the repo root:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_18_near_tied.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evohybrid import algorithm
from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

BASE_CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v2"
TARGET = 0.20
BUDGETS = [2048, 4096, 8192, 16384, 32768, 65536]
RESAMPLES = 400
OUT = Path("docs/audit/probes/out/probe_18_near_tied.json")


def extended_splits(cfg, tokenizer):
    raw = json.loads(json.dumps(cfg.raw))
    raw["build"]["calibration"]["n_fitness"] = 128
    tmp = Path("docs/audit/probes/out/_cfg_fit128.json")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(raw), encoding="utf-8")
    return qm.load_splits(tokenizer, load_config(str(tmp)))


@torch.no_grad()
def per_window_kl(model, compressor, db, entries, ids, bsz=2, device="cuda"):
    out = []
    for i in range(0, ids.shape[0], bsz):
        b = ids[i:i + bsz].long().to(device)
        compressor.set_dense()
        lp_d = F.log_softmax(model(input_ids=b, use_cache=False).logits.float(), dim=-1)
        compressor.apply(entries, db)
        lp_c = F.log_softmax(model(input_ids=b, use_cache=False).logits.float(), dim=-1)
        kl = F.kl_div(lp_c, lp_d, reduction="none", log_target=True).sum(-1)
        for j in range(b.shape[0]):
            out.append(float(kl[j, :-1].sum()))
        del lp_d, lp_c
    compressor.set_dense()
    return np.asarray(out, dtype=np.float64)


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(BASE_CONFIG)
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    adapter = qm.Qwen2Adapter(model, cfg)
    db = HybridDatabase(DB)
    db.preload("cpu")
    compressor = qm.Qwen2BlockCompressor(model, adapter)
    splits, _ = extended_splits(cfg, tokenizer)
    ids = splits["fitness"]
    L, n_win = int(ids.shape[1]), int(ids.shape[0])
    tok_per_win = L - 1

    problem = algorithm.SearchProblem(adapter.blocks, db, TARGET,
                                      float(cfg.search["budget_band_delta"]),
                                      p_op_switch=float(cfg.search["p_op_switch"]),
                                      dims=adapter.dims)
    parent = problem.uniform_allocation()
    rng = np.random.default_rng(5)
    chans, labels = [parent], ["parent"]
    seen = {parent.key()}
    for _ in range(3000):
        ch = problem._level_swap(parent, rng)
        if ch is None or ch.key() in seen:
            continue
        seen.add(ch.key())
        chans.append(ch)
        labels.append("child")
        if len(chans) >= 13:
            break
    print(f"{len(chans)} allocations ({len(chans) - 1} single level swaps)", flush=True)

    t0 = time.perf_counter()
    per = []
    for k, ch in enumerate(chans):
        kl = per_window_kl(model, compressor, db, problem.entries(ch), ids, device=device)
        per.append({"kl": kl / tok_per_win, "whole": problem.realised(ch)[0]})
        print(f"  {k:2d} KL {per[-1]['kl'].mean():.5f} "
              f"(delta {per[-1]['kl'].mean() - np.mean(per[0]['kl']):+.5f}) "
              f"{time.perf_counter() - t0:6.1f}s", flush=True)

    kl = np.stack([p["kl"] for p in per])
    full = kl.mean(axis=1)
    delta_true = full - full[0]
    report = {
        "config": BASE_CONFIG, "db": DB, "target": TARGET, "n_windows": n_win,
        "context_len": L, "tokens": n_win * tok_per_win,
        "parent_kl": float(full[0]), "children": [
            {"index": k, "kl_full": float(full[k]), "delta_vs_parent": float(delta_true[k]),
             "whole_reduction": float(per[k]["whole"])} for k in range(1, len(chans))],
        "budgets": {}, "kl_windows": kl.tolist(),
    }

    for T in BUDGETS:
        n = max(2, T // tok_per_win)
        if n > n_win:
            continue
        r2 = np.random.default_rng(500 + T)
        sign_ok, se_delta, se_paired, wrong_pick, det = [], [], [], [], []
        for _ in range(RESAMPLES):
            idx = r2.choice(n_win, size=n, replace=False)
            m = kl[:, idx].mean(axis=1)
            d_hat = m[1:] - m[0]
            sign_ok.append(np.mean(np.sign(d_hat) == np.sign(delta_true[1:])
                                   ) if np.all(delta_true[1:] != 0) else np.nan)
            se_delta.append(float(np.mean(kl[1:, idx].std(axis=1, ddof=1) / math.sqrt(n))))
            # paired: both candidates scored on the *same* windows, as the implementation does
            paired = kl[1:, idx] - kl[0:1, idx]
            se_paired.append(float(np.mean(paired.std(axis=1, ddof=1) / math.sqrt(n))))
            # a child strictly worse than the parent on the full sample is "truly bad"
            worse = delta_true[1:] > 0
            if worse.any() and T < n_win * tok_per_win:
                wrong_pick.append(int(np.any(m[1:][worse].min() < m[0])))
            det.append(int(np.mean(np.abs(d_hat) > 0)))
        report["budgets"][T] = {
            "windows": n,
            "sign_accuracy": float(np.nanmean(sign_ok)),
            "se_of_delta": float(np.mean(se_delta)),
            "se_of_paired_delta": float(np.mean(se_paired)),
            "p_pick_truly_worse_child": float(np.mean(wrong_pick)) if wrong_pick else None,
            "mean_abs_delta_true": float(np.mean(np.abs(delta_true[1:]))),
        }
        print(f"  T={T:6,d}  sign_acc={np.nanmean(sign_ok):.2f}  "
              f"se(delta)={np.mean(se_delta):.5f}  se(paired)={np.mean(se_paired):.5f}  "
              f"P(worse pick)={np.mean(wrong_pick) if wrong_pick else float('nan'):.2f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({str(k): report["budgets"][k] for k in report["budgets"]}, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
