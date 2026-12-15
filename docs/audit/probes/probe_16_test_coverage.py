"""Sampling audit probe 3: does the 40-window / 512-token test protocol represent the test split?

Measures, on the real WikiText-2 test stream and one fixed 20 % allocation:

  * dense perplexity on the full test stream at context 512 / 1024 / 2048 (non-overlapping),
  * dense perplexity on the first 40 x 512 tokens, which is what the current config evaluates,
  * dense perplexity on an evenly spaced 120-window sample (60K tokens),
  * per-window KL(dense || compressed) for the fixed-rule 20 % allocation on the same
    windows, so the standard error and the prefix bias of the *reported* test KL can be
    measured rather than assumed.

Run from the repo root:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_16_test_coverage.py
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

CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v2"
OUT = Path("docs/audit/probes/out/probe_16_test_coverage.json")


def windows(tokens: torch.Tensor, L: int) -> torch.Tensor:
    n = tokens.numel() // L
    return tokens[:n * L].reshape(n, L)


@torch.no_grad()
def dense_ppl(model, ids, L, bsz=None, device="cuda"):
    """Per-window dense NLL (nats/token) on non-overlapping windows of length L.

    bsz is chosen so the float32 logits batch stays under ~1.3 GB: at L=2048 the
    vocabulary projection alone is 1.25 GB per window on this 8 GB card.
    """
    bsz = bsz or (1 if L >= 1024 else 2)
    w = windows(ids, L)
    out = []
    for i in range(0, w.shape[0], bsz):
        b = w[i:i + bsz].long().to(device)
        logits = model(input_ids=b, use_cache=False).logits.float()
        nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1),
                              reduction="none").view(b.shape[0], -1)
        out.extend(nll.mean(-1).tolist())
        del logits
    return np.asarray(out, dtype=np.float64)


@torch.no_grad()
def kl_windows(model, compressor, db, entries, ids, L, bsz=None, device="cuda"):
    bsz = bsz or (1 if L >= 1024 else 2)
    w = windows(ids, L)
    out = []
    for i in range(0, w.shape[0], bsz):
        b = w[i:i + bsz].long().to(device)
        compressor.set_dense()
        lp_d = F.log_softmax(model(input_ids=b, use_cache=False).logits.float(), dim=-1)
        compressor.apply(entries, db)
        lp_c = F.log_softmax(model(input_ids=b, use_cache=False).logits.float(), dim=-1)
        kl = F.kl_div(lp_c, lp_d, reduction="none", log_target=True).sum(-1)
        out.extend(kl[:, :-1].mean(-1).tolist())
        del lp_d, lp_c
    compressor.set_dense()
    return np.asarray(out, dtype=np.float64)


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(CONFIG)
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    adapter = qm.Qwen2Adapter(model, cfg)
    db = HybridDatabase(DB)
    db.preload("cpu")
    compressor = qm.Qwen2BlockCompressor(model, adapter)

    from datasets import load_dataset
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    test_tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    print(f"WikiText-2 raw test: {test_tokens.numel():,} tokens", flush=True)

    t0 = time.perf_counter()
    report = {"tokens_in_test_stream": int(test_tokens.numel()), "dense": {}, "kl": {}}
    for L in (256, 512, 1024, 2048):
        nll = dense_ppl(model, test_tokens, L, device=device)
        ppl = float(np.exp(nll.mean()))
        se_tok = float(nll.std(ddof=1) / math.sqrt(nll.size * (L - 1)))
        # perplexity is exponential in the mean, so bootstrap the mean NLL
        rng = np.random.default_rng(0)
        boots = [float(np.exp(nll[rng.integers(0, nll.size, nll.size)].mean())) for _ in range(400)]
        report["dense"][L] = {
            "n_windows": int(nll.size), "tokens": int(nll.size * (L - 1)),
            "ppl": ppl, "ppl_ci95": [float(np.percentile(boots, 2.5)),
                                     float(np.percentile(boots, 97.5))],
            "nll_per_window_sd": float(nll.std(ddof=1)),
            "se_nll_per_token": se_tok,
        }
        print(f"  dense L={L:5d}: {nll.size:4d} windows, {nll.size * (L - 1):7,d} tokens, "
              f"PPL {ppl:6.3f} [{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]",
              flush=True)

    # the current protocol: first 40 windows of 512 tokens
    first = test_tokens[:40 * 512]
    nll40 = dense_ppl(model, first, 512, device=device)
    report["dense"]["first40x512"] = {
        "n_windows": int(nll40.size), "tokens": int(nll40.size * 511),
        "ppl": float(np.exp(nll40.mean())), "coverage_frac_of_stream":
            float(nll40.size * 511 / test_tokens.numel()),
    }
    print(f"  dense first 40x512: PPL {float(np.exp(nll40.mean())):.3f} "
          f"({100 * nll40.size * 511 / test_tokens.numel():.1f}% of the stream)", flush=True)

    # 120 evenly spaced windows of 512 tokens (the proposal's "spread" alternative)
    w512 = windows(test_tokens, 512)
    idx120 = np.linspace(0, w512.shape[0] - 1, 120).round().astype(int)
    report["dense"]["spread120x512"] = {
        "n_windows": 120, "tokens": 120 * 511,
        "ppl": float(np.exp(nll := dense_ppl(model, w512[idx120].reshape(-1), 512, device=device).mean())),
    }
    print(f"  dense spread 120x512: PPL {float(np.exp(nll)):.3f}", flush=True)

    # ---- KL of one fixed 20 % allocation, prefix vs spread -----------------
    problem = algorithm.SearchProblem(adapter.blocks, db, 0.20,
                                      float(cfg.search["budget_band_delta"]),
                                      dims=adapter.dims)
    ch = problem.fixed_rule_allocation()
    entries = problem.entries(ch)
    whole, tblock = problem.realised(ch)
    print(f"  fixed-rule allocation: whole {whole:.4f} block {tblock:.4f}", flush=True)

    kl40 = kl_windows(model, compressor, db, entries, first, 512, device=device)
    kl120 = kl_windows(model, compressor, db, entries, w512[idx120].reshape(-1), 512, device=device)
    rng = np.random.default_rng(3)
    boots40 = [float(kl40[rng.integers(0, kl40.size, kl40.size)].mean()) for _ in range(2000)]
    boots120 = [float(kl120[rng.integers(0, kl120.size, kl120.size)].mean()) for _ in range(2000)]


    report["kl"] = {
        "allocation": {"whole_reduction": float(whole), "target_block_reduction": float(tblock),
                       "n_svd": int((ch.ops == algorithm.SVD).sum()),
                       "n_prune": int((ch.ops == algorithm.PRUNE).sum())},
        "prefix40": {"mean": float(kl40.mean()), "sd": float(kl40.std(ddof=1)),
                     "ci95": [float(np.percentile(boots40, 2.5)), float(np.percentile(boots40, 97.5))],
                     "se": float(kl40.std(ddof=1) / math.sqrt(kl40.size))},
        "spread120": {"mean": float(kl120.mean()), "sd": float(kl120.std(ddof=1)),
                      "ci95": [float(np.percentile(boots120, 2.5)),
                               float(np.percentile(boots120, 97.5))],
                      "se": float(kl120.std(ddof=1) / math.sqrt(kl120.size))},
        "prefix_vs_spread_gap": float(kl40.mean() - kl120.mean()),
        "windows_for_se_0.001": int(math.ceil((kl40.std(ddof=1) / 0.001) ** 2)),
        "windows_for_se_0.0005": int(math.ceil((kl40.std(ddof=1) / 0.0005) ** 2)),
    }
    print(json.dumps(report["kl"], indent=2))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
