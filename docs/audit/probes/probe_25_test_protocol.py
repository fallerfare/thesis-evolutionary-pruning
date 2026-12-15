"""Validation experiment 6.3: is the 40-window / 512-token test protocol biased?

Three configurations (dense, fixed-rule 20 %, one searched 20 % allocation; a fourth
searched allocation is added for free) are evaluated on three protocols built from
the *same* WikiText-2 test text and the same tokenizer:

    A  current    first 40 windows x 512 tokens            20,440 tokens (6.8 % of the stream)
    B  coverage   all 584 windows x 512 tokens            298,424 tokens
    C  proposed   all 146 windows x 2,048 tokens          298,862 tokens

A -> B isolates *coverage* at a fixed context, B -> C isolates the *context* effect,
and A -> C is what the thesis currently reports against what it should report.

The probe re-derives the test stream itself (the stored split is only 40 x 512, and
`config.py` forbids a 2,048-token test against a 512-token calibration split), then
asserts its own 512-window tensor reproduces the stored split before using it.

Per-window KL and NLL are kept so protocol differences can be paired later (6.4).

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_25_test_protocol.py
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
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v2"
STAGED = "outputs/results/f61_staged_t020_s0.json"
FLAT = "outputs/results/f61_flat8k_t020_s0.json"
OUT = Path("docs/audit/probes/out/probe_25_test_protocol.json")
BS = 2


@torch.no_grad()
def evaluate(model, comp, entries, ids, context_len, bs=BS):
    """KL, PPL and per-window values, following `evaluate.evaluate_test` exactly.

    KL is summed over all tokens and divided by B*(L-1), matching the production
    function; per-window sums are kept so the aggregate can be re-derived and paired.
    """
    ids = ids[:, :context_len].long()
    device = next(model.parameters()).device
    # a 2,048-token window at batch 2 needs two 2x2048x152k float32 softmax buffers per
    # model (~5 GB) — one window at a time keeps the peak inside the 8 GB card
    bs = 1 if context_len > 512 else bs
    kl_window, nll_c_window, nll_d_window = [], [], []
    for i in range(0, ids.shape[0], bs):
        b = ids[i:i + bs].to(device)
        comp.set_dense()
        logits_d = model(input_ids=b, use_cache=False).logits
        nll_d = F.cross_entropy(logits_d[:, :-1].reshape(-1, logits_d.shape[-1]),
                                b[:, 1:].reshape(-1), reduction="none")
        lp_d = F.log_softmax(logits_d, dim=-1, dtype=torch.float32)
        del logits_d          # a 2,048-token window holds ~1.9 GB of logits; free it early
        comp.apply(entries, _db)
        logits_c = model(input_ids=b, use_cache=False).logits
        nll_c = F.cross_entropy(logits_c[:, :-1].reshape(-1, logits_c.shape[-1]),
                                b[:, 1:].reshape(-1), reduction="none")
        lp_c = F.log_softmax(logits_c, dim=-1, dtype=torch.float32)
        del logits_c
        kl = F.kl_div(lp_c, lp_d, reduction="none", log_target=True).sum(dim=(1, 2))
        kl_window.extend(float(v) for v in kl.cpu())
        # accumulate the per-window NLL in float32: summing 511 bf16 values per window
        # loses ~0.1 % of the total and shifts PPL (16.512 vs the pipeline's 16.529)
        nll_c_window.extend(float(v) for v in
                            nll_c.view(b.shape[0], -1).float().sum(dim=1).cpu())
        nll_d_window.extend(float(v) for v in
                            nll_d.view(b.shape[0], -1).float().sum(dim=1).cpu())
        del lp_d, lp_c, kl, nll_c, nll_d
        torch.cuda.empty_cache()
    n_tok = int(ids.shape[0]) * (int(ids.shape[1]) - 1)
    kl_sum = float(np.sum(kl_window))
    nll_c_sum = float(np.sum(nll_c_window))
    nll_d_sum = float(np.sum(nll_d_window))
    return {
        "kl": kl_sum / n_tok,
        "ppl": math.exp(nll_c_sum / n_tok),
        "dense_ppl": math.exp(nll_d_sum / n_tok),
        "n_tokens": n_tok,
        "n_windows": int(ids.shape[0]),
        "context_len": int(ids.shape[1]),
        "per_window_kl": kl_window,
        "per_window_nll_compressed": nll_c_window,
        "per_window_nll_dense": nll_d_window,
    }


def main() -> int:
    cfg = load_config(CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config/db mismatch")
    global _db
    _db = db
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    comp = qm.Qwen2BlockCompressor(model, qm.Qwen2Adapter(model, cfg))
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    db.preload("cpu")

    # ---- rebuild the test stream myself (the stored split is 40 x 512 only) ----
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    tokens = tokenizer("\n\n".join(ds["text"]), return_tensors="pt",
                       add_special_tokens=False)["input_ids"][0]
    test512 = qm._windows(tokens, 512)
    test2048 = qm._windows(tokens, 2048)
    stored = db.load_calibration()["test"]
    if not torch.equal(test512[:stored.shape[0]].to(torch.int32), stored):
        raise SystemExit("rebuilt 512-window test stream does not match the stored test split")
    print(f"test stream {tokens.numel():,} tokens | {test512.shape[0]} x 512 | "
          f"{test2048.shape[0]} x 2048 (stored split reproduced)", flush=True)

    protocols = {
        "current_40x512": (test512[:40], 512),
        "stream_512": (test512, 512),
        "stream_2048": (test2048, 2048),
    }

    problem = algorithm.build_problem(cfg, db, 0.2, "hybrid")
    configs = {
        "dense": problem.entries(problem.dense_chromosome()),
        "fixed_rule_20": problem.entries(problem.fixed_rule_allocation()),
        "searched_staged_20": algorithm.entries_from_result(STAGED, db),
        "searched_flat_20": algorithm.entries_from_result(FLAT, db),
    }
    macros = {k: {"whole_realized": problem.realised(problem.chromosome_from_entries(v))[0],
                  "block_realized": problem.realised(problem.chromosome_from_entries(v))[1],
                  "operator_mix": problem.operator_mix(problem.chromosome_from_entries(v)),
                  "whole_model_cost": problem.cost(problem.chromosome_from_entries(v))}
              for k, v in configs.items()}

    report = {"experiment": "6.3 test protocol bias", "config": CONFIG, "db": DB,
              "build_hash": db.build_hash, "batch_size": BS,
              "test_stream_tokens": int(tokens.numel()),
              "protocols": {k: {"windows": int(ids.shape[0]), "context_len": int(L),
                                "tokens": int(ids.shape[0]) * (int(L) - 1)}
                            for k, (ids, L) in protocols.items()},
              "configurations": macros, "results": {}, "timing": {}}

    for name, entries in configs.items():
        report["results"][name] = {}
        for proto, (ids, L) in protocols.items():
            t0 = time.perf_counter()
            res = evaluate(model, comp, entries, ids, L)
            dt = time.perf_counter() - t0
            report["results"][name][proto] = res
            report["timing"][f"{name}:{proto}"] = dt
            print(f"  {name:20s} {proto:16s} KL {res['kl']:.5f}  PPL {res['ppl']:8.3f}  "
                  f"(dense {res['dense_ppl']:8.3f})  {res['n_tokens']:,} tok  {dt:5.1f}s",
                  flush=True)
            # checkpoint after every protocol so a driver-level failure does not lose
            # the configurations already measured
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    comp.set_dense()

    # ---- the differences the experiment asks for -----------------------------
    diffs = {}
    for name, rows in report["results"].items():
        a, b, c = rows["current_40x512"], rows["stream_512"], rows["stream_2048"]
        diffs[name] = {
            "coverage_512_kl": b["kl"] - a["kl"],
            "coverage_512_ppl": b["ppl"] - a["ppl"],
            "context_2048_ppl": c["ppl"] - b["ppl"],
            "current_vs_proposed_ppl": c["ppl"] - a["ppl"],
            "current_vs_proposed_kl": c["kl"] - a["kl"],
            "coverage_kl_frac": (b["kl"] - a["kl"]) / b["kl"] if b["kl"] else None,
            "coverage_ppl_frac": (b["ppl"] - a["ppl"]) / b["ppl"],
        }
    report["differences"] = diffs
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\ncoverage bias (stream_512 - current), by configuration:")
    for name, d in diffs.items():
        print(f"  {name:20s} KL {d['coverage_512_kl']:+.5f} ({(d['coverage_kl_frac'] or 0)*100:+.1f} %)"
              f"  PPL {d['coverage_512_ppl']:+.3f} ({d['coverage_ppl_frac']*100:+.1f} %)")
    print("\ncontext effect (stream_2048 - stream_512), PPL only:")
    for name, d in diffs.items():
        print(f"  {name:20s} {d['context_2048_ppl']:+.3f}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
