"""Sampling audit probe 1: how stable is the OBS/SVD covariance as calibration windows grow?

Nested-subset study on the real Qwen2.5-0.5B checkpoint.  For n in {8,16,32,64,128}
windows of ``build.calibration`` (512 tokens each, the exact permutation stored in
``splits.json``), collect the input-activation covariance and measure

  * relative Frobenius change of the covariance when the subset doubles,
  * spectral condition number of the damped matrix,
  * OBS group-selection stability and the relative output error of the selected groups,
  * whitened-SVD residual error at the MAC-matched rank.

Run from the repo root:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_14_cov_stability.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import damped_hessian

CONFIG = "configs/qwen05_probe.json"
LAYERS = [0, 11, 23]
NS = [8, 16, 32, 64, 128]
OUT = Path("docs/audit/probes/out/probe_14_cov_stability.json")


def rel_frob(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.matrix_norm(b - a) / torch.linalg.matrix_norm(b))


def group_saliency(W: torch.Tensor, Hinv: torch.Tensor, group: int) -> torch.Tensor:
    """tr(W_g Hinv_gg^-1 W_g^T) for every group of ``group`` input channels."""
    m, n = W.shape
    out = []
    for start in range(0, n, group):
        idx = slice(start, min(start + group, n))
        Wg = W[:, idx]
        Hg = Hinv[idx, idx]
        out.append(float(torch.trace(Wg @ torch.linalg.solve(Hg, Wg.t()))))
    return torch.tensor(out)


def chosen_groups(sal: torch.Tensor, k: int) -> set[int]:
    """The OBS removal order removes the *lowest* saliency groups first."""
    order = torch.argsort(sal)
    return set(order[:k].tolist())


def main() -> int:
    torch.manual_seed(0)
    cfg = load_config(CONFIG)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    splits, meta = qm.load_splits(tokenizer, cfg)
    adapter = qm.Qwen2Adapter(model, cfg)
    cov_ids = splits["cov"]
    print(f"cov windows available {cov_ids.shape[0]} x {cov_ids.shape[1]} tokens", flush=True)

    # ---- 1. nested covariance estimates -----------------------------------
    covs: dict[int, dict[str, torch.Tensor]] = {}
    t0 = time.perf_counter()
    for n in NS:
        covs[n] = adapter.collect_covariances(cov_ids[:n], batch_size=8, device=device,
                                              layers=LAYERS)
        print(f"  covariance over {n:3d} windows ({n * cov_ids.shape[1]:6d} tokens) "
              f"{time.perf_counter() - t0:6.1f}s", flush=True)

    report: dict = {"config": CONFIG, "windows": NS, "seq_len": int(cov_ids.shape[1]),
                    "layers": LAYERS, "per_module": {}, "timing": {}}

    # weight matrices we need per layer
    W = {}
    for l in LAYERS:
        layer = model.model.layers[l]
        W[(l, "intermediate")] = layer.mlp.down_proj.weight.detach().double().cpu()
        W[(l, "mlp_input")] = layer.mlp.gate_proj.weight.detach().double().cpu()
        W[(l, "layer_input")] = layer.self_attn.q_proj.weight.detach().double().cpu()

    MLP_GROUP = 32
    MLP_RUNG = 960          # 30 groups removed (10th ladder rung at 0.5B is 960)
    ATTN_RUNG = 3           # 3 query heads removed

    for l in LAYERS:
        for space in ("intermediate", "mlp_input", "layer_input"):
            key = f"L{l:02d}.{space}"
            w = W[(l, space)]
            rec = {"dims": [int(w.shape[0]), int(w.shape[1])], "steps": []}
            prev = None
            ref_sel = None
            ref_err = None
            for n in NS:
                H = covs[n][key].double()
                ent = {"n_windows": n, "n_tokens": n * int(cov_ids.shape[1])}
                if prev is not None:
                    ent["rel_frob_vs_half"] = rel_frob(prev, H)
                Hd = damped_hessian(H.clone(), 0.01)
                if Hd.shape[0] <= 1024:   # 4864^2 eigendecompositions are minutes each
                    evals = torch.linalg.eigvalsh(Hd)
                    ent["cond"] = float(evals[-1] / evals[0].clamp_min(1e-30))
                else:
                    ent["cond"] = None
                ent["trace"] = float(torch.diagonal(Hd).sum())
                Hinv = torch.cholesky_inverse(torch.linalg.cholesky(Hd))
                if space == "intermediate":
                    sal = group_saliency(w, Hinv, MLP_GROUP)
                    k = MLP_RUNG // MLP_GROUP
                    sel = chosen_groups(sal, k)
                    ent["removed_groups"] = sorted(sel)
                    ent["group_saliency"] = [round(float(v), 8) for v in sal]
                elif space == "layer_input":
                    n_heads = cfg.model["dims"]["q_heads"]
                    hd = cfg.model["dims"]["head_dim"]
                    # per-head saliency uses the same grouped form, groups = heads
                    sal = torch.tensor([
                        float(torch.trace(w[:, h * hd:(h + 1) * hd]
                                          @ torch.linalg.solve(Hinv[h * hd:(h + 1) * hd,
                                                                     h * hd:(h + 1) * hd],
                                                               w[:, h * hd:(h + 1) * hd].t())))
                        for h in range(n_heads)])
                    sel = chosen_groups(sal, ATTN_RUNG)
                    ent["removed_heads"] = sorted(sel)
                # whitened SVD residual at the MAC-matched rank of the MLP rung
                S = torch.linalg.cholesky(Hd)
                sv = torch.linalg.svdvals(w @ S)
                m, d = w.shape
                f = MLP_RUNG / d if space == "intermediate" else ATTN_RUNG * hd / d \
                    if space == "layer_input" else None
                if f is not None:
                    r = max(1, int((1 - f) * m * d / (m + d)))
                    ent["svd_rank"] = r
                    tail = sv[r:]
                    ent["svd_rel_residual"] = float(torch.sqrt((tail ** 2).sum())
                                                    / torch.sqrt((sv ** 2).sum()))
                    ent["svd_rel_residual_frac_kept"] = float(
                        torch.sqrt((tail ** 2).sum()) / torch.sqrt((sv[r - 1:] ** 2).sum()))
                rec["steps"].append(ent)
                prev = H
            # agreement of the actual removal decision with the 128-window decision
            sel_key = ("removed_groups" if space == "intermediate"
                       else "removed_heads" if space == "layer_input" else None)
            if sel_key:
                sels = [set(e[sel_key]) for e in rec["steps"]]
                ref = sels[-1]
                for e, s in zip(rec["steps"], sels):
                    e["jaccard_vs_full"] = (len(s & ref) / len(s | ref)) if (s | ref) else 1.0
                for j in range(1, len(sels)):
                    rec["steps"][j]["jaccard_vs_prev"] = (
                        len(sels[j] & sels[j - 1]) / len(sels[j] | sels[j - 1]))
            report["per_module"][key] = rec

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")

    # ---- compact table -----------------------------------------------------
    print("\n module                 n_win  relFrob_vs_half   cond      jaccard  svd_resid")
    for key, rec in report["per_module"].items():
        for ent in rec["steps"]:
            cond = ent["cond"]
            print(f" {key:22s} {ent['n_windows']:5d}  "
                  f"{(ent.get('rel_frob_vs_half') or float('nan')):14.4e}  "
                  f"{(cond if cond is not None else float('nan')):9.2e}  "
                  f"{(ent.get('jaccard_vs_full') if ent.get('jaccard_vs_full') is not None else float('nan')):8.3f}  "
                  f"{(ent.get('svd_rel_residual') or float('nan')):9.4e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
