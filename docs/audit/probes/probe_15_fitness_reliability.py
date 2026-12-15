"""Sampling audit probe 2: how reliably can an 8K-token fitness sample rank candidates?

Evaluates a fixed population of feasible 20 % allocations on a *large* fitness
sample (128 windows x 512 tokens = 65,536 tokens, all drawn from the training
stream outside the cov/diag windows), records the per-window KL divergence to the
dense model, and then answers, by resampling:

  * how the ranking of the population changes as the fitness budget grows,
    T in {2,048 ... 65,536} tokens (Spearman / Kendall / top-1 agreement),
  * the same for the *top-k* candidates only, which is the regime the search is
    actually in by generation 190,
  * the winner's-curse optimism  E[max_k KL_hat_T] - max_k KL_full,
  * the standard error of a candidate mean and of a *difference* between two
    candidates, which is what a matched comparison actually needs.

Run from the repo root:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_15_fitness_reliability.py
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
N_CAND = 24
BUDGETS = [2048, 4096, 8192, 16384, 32768, 65536]
TOPS = [4, 8, 12]
RESAMPLES = 300
OUT = Path("docs/audit/probes/out/probe_15_fitness_reliability.json")


def extended_splits(cfg, tokenizer):
    """128 fitness windows = perm[144:272] of the training stream."""
    raw = json.loads(json.dumps(cfg.raw))
    raw["build"]["calibration"]["n_fitness"] = 128
    tmp = Path("docs/audit/probes/out/_cfg_fit128.json")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(raw), encoding="utf-8")
    cfg2 = load_config(str(tmp))
    splits, meta = qm.load_splits(tokenizer, cfg2)
    return splits, meta, cfg2


@torch.no_grad()
def per_window_kl(model, compressor, db, entries, ids, bsz=2, device="cuda"):
    """KL(dense || compressed) per window, nats/token per window."""
    out = []
    for i in range(0, ids.shape[0], bsz):
        b = ids[i:i + bsz].long().to(device)
        compressor.set_dense()
        lp_d = F.log_softmax(model(input_ids=b, use_cache=False).logits.float(), dim=-1)
        compressor.apply(entries, db)
        lp_c = F.log_softmax(model(input_ids=b, use_cache=False).logits.float(), dim=-1)
        kl = F.kl_div(lp_c, lp_d, reduction="none", log_target=True).sum(-1)  # [B, L]
        for j in range(b.shape[0]):
            out.append(float(kl[j, :-1].sum()))          # exclude the last position
        del lp_d, lp_c
    compressor.set_dense()
    return np.asarray(out, dtype=np.float64)


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ra = (ra - ra.mean()) / (ra.std() or 1.0)
    rb = (rb - rb.mean()) / (rb.std() or 1.0)
    return float((ra * rb).mean())


def kendall_tau(a, b):
    n = len(a)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = a[i] - a[j], b[i] - b[j]
            if da * db > 0:
                conc += 1
            elif da * db < 0:
                disc += 1
    return (conc - disc) / (0.5 * n * (n - 1))


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(BASE_CONFIG)
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    adapter = qm.Qwen2Adapter(model, cfg)
    db = HybridDatabase(DB)
    db.preload("cpu")
    compressor = qm.Qwen2BlockCompressor(model, adapter)
    splits, meta, cfg2 = extended_splits(cfg, tokenizer)
    ids = splits["fitness"]
    L = int(ids.shape[1])
    n_win = int(ids.shape[0])
    tok_per_win = L - 1
    print(f"fitness sample: {n_win} windows x {L} tokens = {n_win * tok_per_win:,} scored tokens",
          flush=True)

    problem = algorithm.SearchProblem(adapter.blocks, db, TARGET,
                                      float(cfg.search["budget_band_delta"]),
                                      p_op_switch=float(cfg.search["p_op_switch"]),
                                      dims=adapter.dims)
    rng = np.random.default_rng(1234)
    chans = []
    seen = set()
    for _ in range(400):
        ch = problem.random_allocation(rng)
        if ch.key() in seen or not problem.feasible(ch):
            continue
        seen.add(ch.key())
        chans.append(ch)
        if len(chans) == N_CAND - 2:
            break
    for ch in (problem.uniform_allocation(), problem.fixed_rule_allocation()):
        if ch.key() not in seen:
            chans.append(ch)
            seen.add(ch.key())
    print(f"{len(chans)} candidates inside the band at target {TARGET}", flush=True)

    t0 = time.perf_counter()
    per = []
    for k, ch in enumerate(chans):
        kl = per_window_kl(model, compressor, db, problem.entries(ch), ids, device=device)
        whole, tblock = problem.realised(ch)
        per.append({"kl_windows": kl / tok_per_win, "whole_reduction": whole,
                    "target_block_reduction": tblock,
                    "n_svd": int((ch.ops == algorithm.SVD).sum()),
                    "n_prune": int((ch.ops == algorithm.PRUNE).sum()),
                    "n_dense": int((ch.ops == algorithm.DENSE).sum())})
        print(f"  cand {k:2d}  KL {per[-1]['kl_windows'].mean():.5f}  "
              f"(svd {per[-1]['n_svd']}, prune {per[-1]['n_prune']})  "
              f"{time.perf_counter() - t0:6.1f}s", flush=True)

    kl_tok = np.stack([p["kl_windows"] for p in per])       # [K, n_win] nats/token
    full_mean = kl_tok.mean(axis=1)
    order_full = np.argsort(full_mean)
    report = {
        "config": BASE_CONFIG, "db": DB, "target": TARGET, "n_windows": n_win,
        "context_len": L, "tokens": n_win * tok_per_win, "candidates": [],
        "budgets": {}, "halves": {}, "topk": {}, "kl_windows": kl_tok.tolist(),
    }
    for k, p in enumerate(per):
        report["candidates"].append({
            "index": k, "kl_full": float(full_mean[k]),
            "sd_across_windows": float(kl_tok[k].std(ddof=1)),
            "whole_reduction": float(p["whole_reduction"]),
            "target_block_reduction": float(p["target_block_reduction"]),
            "n_svd": p["n_svd"], "n_prune": p["n_prune"], "n_dense": p["n_dense"],
        })

    # ---- resampling by token budget ---------------------------------------
    rng = np.random.default_rng(7)
    for T in BUDGETS:
        n = max(2, T // tok_per_win)
        if n > n_win:
            continue
        sp, kt, top1, opt, se_cand = [], [], [], [], []
        for _ in range(RESAMPLES):
            idx = rng.choice(n_win, size=n, replace=False)
            m = kl_tok[:, idx].mean(axis=1)
            sp.append(spearman(full_mean, m))
            kt.append(kendall_tau(full_mean, m))
            top1.append(int(np.argmin(m) == int(order_full[0])))
            opt.append(float(m.min() - full_mean.min()))
            se_cand.append(float(np.mean(kl_tok[:, idx].std(axis=1, ddof=1) / math.sqrt(n))))
        report["budgets"][T] = {
            "windows": n,
            "spearman_mean": float(np.mean(sp)), "spearman_p05": float(np.percentile(sp, 5)),
            "kendall_mean": float(np.mean(kt)),
            "top1_agreement": float(np.mean(top1)),
            "optimism_mean": float(np.mean(opt)), "optimism_p95": float(np.percentile(opt, 95)),
            "se_of_candidate_mean": float(np.mean(se_cand)),
        }
        for kk in TOPS:
            sub = order_full[:kk]
            rhos = []
            r2 = np.random.default_rng(100 + T)
            for _ in range(RESAMPLES):
                idx = r2.choice(n_win, size=n, replace=False)
                m = kl_tok[sub][:, idx].mean(axis=1)
                rhos.append(spearman(full_mean[sub], m))
            report["topk"].setdefault(kk, {})[T] = {
                "spearman_mean": float(np.mean(rhos)),
                "spearman_p05": float(np.percentile(rhos, 5)),
                "top1_agreement": float(np.mean(np.array(rhos) > 0.999)),
            }
        print(f"  T={T:6,d}  windows={n:3d}  spearman={np.mean(sp):.3f}  "
              f"tau={np.mean(kt):.3f}  top1={np.mean(top1):.2f}  "
              f"optimism={np.mean(opt):.5f}  se_cand={np.mean(se_cand):.5f}", flush=True)

    # ---- two disjoint halves of the *current* 8K design --------------------
    half = n_win // 2
    perm = np.random.default_rng(11).permutation(n_win)
    a, b = perm[:half], perm[half:]
    ma, mb = kl_tok[:, a].mean(axis=1), kl_tok[:, b].mean(axis=1)
    report["halves"] = {
        "tokens_per_half": int(half * tok_per_win),
        "kendall_tau": kendall_tau(ma, mb), "spearman": spearman(ma, mb),
        "top1_agree": bool(np.argmin(ma) == np.argmin(mb)),
        "max_kl_gap": float(abs(ma.max() - ma.min())),
    }

    # ---- pairwise resolution ----------------------------------------------
    pairs = []
    for i in range(len(chans)):
        for j in range(i + 1, len(chans)):
            d = kl_tok[i] - kl_tok[j]
            pairs.append((abs(float(d.mean())), float(d.std(ddof=1))))
    pairs.sort()
    close = pairs[: max(1, len(pairs) // 10)]        # the closest 10 % of pairs
    report["resolution"] = {
        "median_pair_sd_of_difference": float(np.median([p[1] for p in pairs])),
        "closest_pairs": [{"abs_mean_diff": p[0], "sd_of_difference": p[1],
                           "se_at_8192_tokens": p[1] / math.sqrt(8192 // tok_per_win),
                           "se_at_65536_tokens": p[1] / math.sqrt(n_win)}
                          for p in close[:5]],
        "tokens_for_se_0.001_median_pair": int(round((pairs[len(pairs) // 2][1] / 0.001) ** 2
                                                     * tok_per_win)),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("halves", "resolution")}, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
