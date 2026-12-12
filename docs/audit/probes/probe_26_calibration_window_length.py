"""Validation experiment 6.5: calibration window length at matched token count.

Two calibration samples of the *same* 65,536 tokens' worth of WikiText-2 train text:

    128 windows x 512   (the current split, perm[0:128] of the stored permutation)
     32 windows x 2048  (a fresh permutation of 2,048-token windows, first 32)

For each: nested half-samples (64x512 / 16x2048) so the within-configuration
doubling drift is measurable, and per module/space the damped condition number,
Cholesky status, the OBS selection at the rung, and the whitened-SVD residual at
the rung rank -- the same quantities probe 19 and probe 14 report.

The question G6 asks is whether window length changes the statistics and the
resulting candidates.  The two samples differ in both length and which tokens
they contain, so the honest test is: are the between-configuration differences
larger than the within-configuration doubling drift (pure sampling noise at fixed
length)?

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_26_calibration_window_length.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase, damped_hessian

CONFIG = "configs/qwen05_probe.json"
DB = "outputs/databases/qwen05_probe_v3"
OUT = Path("docs/audit/probes/out/probe_26_calibration_window_length.json")
LAYERS = [0, 11, 23]
MLP_GROUP, MLP_RUNG, ATTN_RUNG = 32, 960, 3


def group_saliency(W, Hinv, group):
    m, n = W.shape
    out = []
    for start in range(0, n, group):
        idx = slice(start, min(start + group, n))
        Wg, Hg = W[:, idx], Hinv[idx, idx]
        out.append(float(torch.trace(Wg @ torch.linalg.solve(Hg, Wg.t()))))
    return torch.tensor(out)


def chosen(sal, k):
    return set(torch.argsort(sal)[:k].tolist())


def jaccard(a, b):
    return (len(a & b) / len(a | b)) if (a | b) else 1.0


def analyse(cfg, cov, W, n_heads, head_dim, n_tokens, seq_len, tag):
    """Same per-space metrics as probe 19, for one covariance estimate."""
    rec = {}
    for l in LAYERS:
        for space in ("intermediate", "mlp_input", "layer_input", "o_input"):
            key = f"L{l:02d}.{space}"
            H = cov[key].double()
            ent = {"n_tokens": n_tokens, "context_len": seq_len}
            Hd = damped_hessian(H.clone(), 0.01)
            if Hd.shape[0] <= 1024:
                ev = torch.linalg.eigvalsh(Hd)
                ent["cond"] = float(ev[-1] / ev[0].clamp_min(1e-30))
            else:
                ent["cond"] = None
            Lc, info = torch.linalg.cholesky_ex(Hd)
            ent["cholesky_ok"] = bool(int(info) == 0)
            if not ent["cholesky_ok"]:
                rec[key] = ent
                continue
            Hinv = torch.cholesky_inverse(Lc)
            w = W[(l, space)]
            if space == "intermediate":
                sal = group_saliency(w, Hinv, MLP_GROUP)
                ent["removed_groups"] = sorted(chosen(sal, MLP_RUNG // MLP_GROUP))
                ent["group_saliency"] = [round(float(v), 8) for v in sal]
            elif space == "layer_input":
                sal = torch.tensor([
                    float(torch.trace(w[:, h * head_dim:(h + 1) * head_dim]
                                      @ torch.linalg.solve(
                                          Hinv[h * head_dim:(h + 1) * head_dim,
                                               h * head_dim:(h + 1) * head_dim],
                                          w[:, h * head_dim:(h + 1) * head_dim].t())))
                    for h in range(n_heads)])
                ent["removed_heads"] = sorted(chosen(sal, ATTN_RUNG))
                ent["head_saliency"] = [round(float(v), 8) for v in sal]
            sv = torch.linalg.svdvals(w @ Lc)
            m, d = w.shape
            f = (MLP_RUNG / d if space == "intermediate"
                 else ATTN_RUNG * head_dim / d if space in ("layer_input", "o_input") else None)
            if f is not None:
                r = max(1, int((1 - f) * m * d / (m + d)))
                tail = sv[r:]
                ent["svd_rank"] = r
                ent["svd_rel_residual"] = float(torch.sqrt((tail ** 2).sum())
                                                / torch.sqrt((sv ** 2).sum()))
            rec[key] = ent
    return rec


def main() -> int:
    cfg = load_config(CONFIG)
    db = HybridDatabase(DB)
    if db.build_hash != cfg.build_hash:
        raise SystemExit("config/db mismatch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    adapter = qm.Qwen2Adapter(model, cfg)
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))

    d = cfg.model["dims"]
    n_heads, head_dim = d["q_heads"], d["head_dim"]
    W = {}
    for l in LAYERS:
        layer = model.model.layers[l]
        W[(l, "intermediate")] = layer.mlp.down_proj.weight.detach().double().cpu()
        W[(l, "mlp_input")] = layer.mlp.gate_proj.weight.detach().double().cpu()
        W[(l, "layer_input")] = layer.self_attn.q_proj.weight.detach().double().cpu()
        W[(l, "o_input")] = layer.self_attn.o_proj.weight.detach().double().cpu()

    # ---- sample A: the stored 512-token covariance windows -----------------
    splits, meta = qm.load_splits(tokenizer, cfg)
    cov512 = splits["cov"]                      # 128 x 512, perm[0:128]
    print(f"sample A: {cov512.shape[0]} x {cov512.shape[1]} = {cov512.numel():,} tokens",
          flush=True)

    # ---- sample B: 2,048-token windows from the same train stream ----------
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    train_tokens = tokenizer("\n\n".join(ds["text"]), return_tensors="pt",
                             add_special_tokens=False)["input_ids"][0]
    all2048 = qm._windows(train_tokens, 2048)
    seed = int(cfg.calibration.get("split_seed", 0))
    perm = np.random.default_rng([seed, 2048]).permutation(all2048.shape[0])
    idx2048 = perm[:32]
    cov2048 = torch.stack([all2048[int(i)] for i in idx2048]).to(torch.int32).contiguous()
    print(f"sample B: {cov2048.shape[0]} x {cov2048.shape[1]} = {cov2048.numel():,} tokens",
          flush=True)

    report = {"experiment": "6.5 calibration window length", "config": CONFIG, "db": DB,
              "build_hash": db.build_hash, "layers": LAYERS,
              "samples": {"w512": {"windows": 128, "context_len": 512, "tokens": 65536},
                          "w2048": {"windows": 32, "context_len": 2048, "tokens": 65536,
                                    "permutation_seed": [seed, 2048],
                                    "first_windows": [int(i) for i in idx2048[:5]]}},
              "per_config": {}, "timing": {}}

    # covariances at the full sample and at half of it (for the within-config drift)
    t0 = time.perf_counter()
    rec = {}
    for tag, ids, half in (("w512", cov512[:, :], cov512[:64, :]),
                           ("w2048", cov2048[:, :], cov2048[:16, :])):
        full = adapter.collect_covariances(ids, batch_size=4, device=device, layers=LAYERS)
        part = adapter.collect_covariances(half, batch_size=4, device=device, layers=LAYERS)
        full_a = analyse(cfg, full, W, n_heads, head_dim, int(ids.numel()), int(ids.shape[1]), tag)
        part_a = analyse(cfg, part, W, n_heads, head_dim, int(half.numel()),
                         int(half.shape[1]), tag)
        rec[tag] = {"full": full_a, "half": part_a}
        report["timing"][tag] = time.perf_counter() - t0
        print(f"  {tag}: covariance + analysis done [{report['timing'][tag]:.0f}s]", flush=True)

    report["per_config"] = rec

    # ---- comparisons -------------------------------------------------------
    rows = {}
    for key in rec["w512"]["full"]:
        a, b = rec["w512"]["full"][key], rec["w2048"]["full"][key]
        row = {"context_len": [a.get("context_len"), b.get("context_len")],
               "cond": [a.get("cond"), b.get("cond")]}
        if a.get("svd_rel_residual") and b.get("svd_rel_residual"):
            row["svd_residual"] = [a["svd_rel_residual"], b["svd_rel_residual"]]
            row["svd_residual_delta_pct"] = 100.0 * abs(b["svd_rel_residual"]
                                                       - a["svd_rel_residual"]) / b["svd_rel_residual"]
        for sel in ("removed_groups", "removed_heads"):
            if sel in a and sel in b:
                row[sel] = {"len": [len(a[sel]), len(b[sel])],
                            "jaccard": jaccard(set(a[sel]), set(b[sel])),
                            "n_diff": len(set(a[sel]) ^ set(b[sel]))}
        rows[key] = row
    report["between_configs"] = rows

    drift = {}
    for tag in ("w512", "w2048"):
        drift[tag] = {}
        for key, full in rec[tag]["full"].items():
            half = rec[tag]["half"].get(key, {})
            if full.get("svd_rel_residual") and half.get("svd_rel_residual"):
                drift[tag][key] = 100.0 * abs(full["svd_rel_residual"]
                                              - half["svd_rel_residual"]) / full["svd_rel_residual"]
    report["within_config_drift_pct"] = drift

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n module                  cond512    cond2048   resid512  resid2048  delta%   sel J")
    for key, row in rows.items():
        c = row["cond"]
        r = row.get("svd_residual", [float("nan"), float("nan")])
        sel = row.get("removed_groups") or row.get("removed_heads") or {}
        print(f" {key:22s} {(c[0] if c[0] else float('nan')):9.2e} {(c[1] if c[1] else float('nan')):10.2e}"
              f" {r[0]:9.4f} {r[1]:9.4f} {row.get('svd_residual_delta_pct', float('nan')):8.2f}"
              f" {sel.get('jaccard', float('nan')):6.3f}")
    print("\nwithin-configuration doubling drift (128->256 equiv, %):")
    for tag, vals in drift.items():
        print(f"  {tag:6s} " + "  ".join(f"{k.split('.')[-1][:4]}:{v:.2f}" for k, v in vals.items()))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
