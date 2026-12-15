"""Validation experiment 6.2: extend probe 14 to 256 calibration windows.

Same layers, same input spaces and same rung choices as
``probe_14_cov_stability.py``; the only change is that the nested-subset study
runs to n = 256 windows so that the *second* doubling (128 -> 256) can be
measured against the first (64 -> 128).

The cov split is a prefix of one permutation (``qwen.load_splits``:
``idx_cov = perm[:n_cov]``), so raising ``n_cov`` from 128 to 256 leaves the
first 128 windows unchanged.  The probe asserts that nestedness by rebuilding
the splits at the project configuration (128) and comparing window hashes
before it does anything else.

Adds to probe 14, per checkpoint:
  * Cholesky status (``cholesky_ex`` info flag, no exception masking) and
    conditioning number where the eigendecomposition is affordable,
  * OBS selection agreement against *both* 128 and 256 windows,
  * the two criteria from the audit: relative Frobenius change on doubling and
    relative reconstruction-residual change on doubling.

Writes ``docs/audit/probes/out/_cfg_cov256.json`` (a private copy of
``configs/qwen05_probe.json`` with ``n_cov = 256``; the project config is not
modified) and ``docs/audit/probes/out/probe_19_cov_stability_256.json``.

Run from the repo root:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_19_cov_stability_256.py
"""

from __future__ import annotations

import argparse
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
CFG256 = Path("docs/audit/probes/out/_cfg_cov256.json")
CFG128 = Path("docs/audit/probes/out/_cfg_cov128.json")
LAYERS = [0, 11, 23]
NS = [8, 16, 32, 64, 128, 256]
OUT = Path("docs/audit/probes/out/probe_19_cov_stability_256.json")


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


def jaccard(a: set[int], b: set[int]) -> float:
    return (len(a & b) / len(a | b)) if (a | b) else 1.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="nested calibration-size study")
    ap.add_argument("--ns", default=",".join(str(n) for n in NS),
                    help="comma-separated window counts (must be ascending, powers of two)")
    ap.add_argument("--out", default=str(OUT), help="output JSON path")
    ap.add_argument("--n-cov", type=int, default=None,
                    help="stored cov windows for the private config (default: max of --ns)")
    args = ap.parse_args(argv)
    ns_list = [int(x) for x in args.ns.split(",") if x.strip()]
    out_path = Path(args.out)
    n_cov = args.n_cov or max(ns_list)

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- 0. private 256-window config (project config untouched) -----------
    raw = json.loads(Path(CONFIG).read_text(encoding="utf-8"))
    raw["build"]["calibration"]["n_cov"] = n_cov
    CFG256.parent.mkdir(parents=True, exist_ok=True)
    CFG256.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    cfg = load_config(str(CFG256))
    # The project config may already store 256 cov windows (it does since the
    # 2026-12-13 rebuild).  The 128-window arm is then a private config whose
    # windows are the prefix of the stored ones, since `load_splits` derives
    # `idx_cov = perm[:n_cov]` from the same seed and the same stream.
    cfg128 = load_config(CONFIG)
    if int(cfg128.calibration["n_cov"]) != 128:
        raw128 = json.loads(Path(CONFIG).read_text(encoding="utf-8"))
        raw128["build"]["calibration"]["n_cov"] = 128
        CFG128.write_text(json.dumps(raw128, indent=2), encoding="utf-8")
        cfg128 = load_config(str(CFG128))

    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    adapter = qm.Qwen2Adapter(model, cfg)

    # ---- 1. nested-subset integrity check ---------------------------------
    split128, meta128 = qm.load_splits(tokenizer, cfg128)
    split256, meta256 = qm.load_splits(tokenizer, cfg)
    same_prefix = bool(torch.equal(split128["cov"], split256["cov"][:128]))
    if not same_prefix:
        raise SystemExit("cov windows at n_cov=256 are not a superset of the n_cov=128 windows; "
                         "the nested-subset design does not hold and the 128 estimate cannot "
                         "be reproduced by construction")
    cov_ids = split256["cov"]
    seq_len = int(cov_ids.shape[1])
    if cov_ids.shape[0] < max(ns_list):
        raise SystemExit(f"only {cov_ids.shape[0]} cov windows available, need {max(ns_list)}")
    print(f"cov windows {cov_ids.shape[0]} x {seq_len} tokens "
          f"(nested prefix preserved: {same_prefix})", flush=True)
    print(f"train windows total {meta256['counts']['cov'] + meta256['counts']['fitness']}"
          f" reserved for cov+diag+fitness", flush=True)

    # ---- 2. nested covariance estimates ----------------------------------
    covs: dict[int, dict[str, torch.Tensor]] = {}
    timing: dict[str, float] = {}
    t0 = time.perf_counter()
    for n in ns_list:
        t1 = time.perf_counter()
        covs[n] = adapter.collect_covariances(cov_ids[:n], batch_size=8, device=device,
                                              layers=LAYERS)
        timing[f"cov_{n}"] = time.perf_counter() - t1
        print(f"  covariance over {n:3d} windows ({n * seq_len:6d} tokens) "
              f"{timing[f'cov_{n}']:6.1f}s (cumulative {time.perf_counter() - t0:6.1f}s)", flush=True)

    report: dict = {
        "experiment": "6.2 calibration stability at 256 windows",
        "probe": "probe_19_cov_stability_256",
        "config": CONFIG,
        "config_used": str(CFG256),
        "model": cfg.model["id"],
        "revision": cfg.model.get("revision"),
        "split_seed": int(cfg.calibration.get("split_seed", 0)),
        "torch_seed": 0,
        "numpy_seed": 0,
        "device": device,
        "damp": float(cfg.calibration["damp"]),
        "windows": ns_list,
        "seq_len": seq_len,
        "layers": LAYERS,
        "nested_prefix_ok": same_prefix,
        "cov_window_indices": meta256["windows"]["cov"],
        "checksum_128_from_project_cfg": meta128["checksums"]["cov"],
        "checksum_256": meta256["checksums"]["cov"],
        "per_module": {},
    }

    W = {}
    for l in LAYERS:
        layer = model.model.layers[l]
        W[(l, "intermediate")] = layer.mlp.down_proj.weight.detach().double().cpu()
        W[(l, "mlp_input")] = layer.mlp.gate_proj.weight.detach().double().cpu()
        W[(l, "layer_input")] = layer.self_attn.q_proj.weight.detach().double().cpu()
        W[(l, "o_input")] = layer.self_attn.o_proj.weight.detach().double().cpu()

    MLP_GROUP = 32
    MLP_RUNG = 960          # 30 groups removed (10th ladder rung at 0.5B is 960)
    ATTN_RUNG = 3           # 3 query heads removed
    n_heads = cfg.model["dims"]["q_heads"]
    head_dim = cfg.model["dims"]["head_dim"]
    sel_key: str | None = None

    for l in LAYERS:
        for space in ("intermediate", "mlp_input", "layer_input", "o_input"):
            key = f"L{l:02d}.{space}"
            w = W[(l, space)]
            rec = {"dims": [int(w.shape[0]), int(w.shape[1])], "steps": []}
            prev = None
            for n in ns_list:
                H = covs[n][key].double()
                ent = {"n_windows": n, "n_tokens": n * seq_len}
                if prev is not None:
                    ent["rel_frob_vs_half"] = rel_frob(prev, H)
                Hd = damped_hessian(H.clone(), float(cfg.calibration["damp"]))
                ent["trace"] = float(torch.diagonal(Hd).sum())
                if Hd.shape[0] <= 1024:   # 4864^2 eigendecompositions are minutes each
                    evals = torch.linalg.eigvalsh(Hd)
                    ent["cond"] = float(evals[-1] / evals[0].clamp_min(1e-30))
                    ent["eig_min"] = float(evals[0])
                    ent["eig_max"] = float(evals[-1])
                else:
                    ent["cond"] = None
                L2, info = torch.linalg.cholesky_ex(Hd)
                ent["cholesky_ok"] = bool(int(info) == 0)
                ent["cholesky_info"] = int(info)
                if not ent["cholesky_ok"]:
                    rec["steps"].append(ent)
                    prev = H
                    continue
                Hinv = torch.cholesky_inverse(L2)
                if space == "intermediate":
                    sal = group_saliency(w, Hinv, MLP_GROUP)
                    k = MLP_RUNG // MLP_GROUP
                    sel = chosen_groups(sal, k)
                    ent["removed_groups"] = sorted(sel)
                    ent["group_saliency"] = [round(float(v), 8) for v in sal]
                    ent["selected_saliency_sum"] = float(sum(sal[g] for g in sel))
                    ent["total_saliency"] = float(sal.sum())
                elif space == "layer_input":
                    sal = torch.tensor([
                        float(torch.trace(w[:, h * head_dim:(h + 1) * head_dim]
                                          @ torch.linalg.solve(Hinv[h * head_dim:(h + 1) * head_dim,
                                                                     h * head_dim:(h + 1) * head_dim],
                                                               w[:, h * head_dim:(h + 1) * head_dim].t())))
                        for h in range(n_heads)])
                    sel = chosen_groups(sal, ATTN_RUNG)
                    ent["removed_heads"] = sorted(sel)
                    ent["head_saliency"] = [round(float(v), 8) for v in sal]
                # whitened SVD residual at the MAC-matched rank of the rung
                S = L2
                sv = torch.linalg.svdvals(w @ S)
                m, d = w.shape
                inter = int(cfg.model["dims"]["intermediate"])
                # the MLP rung is one shared compression fraction, so the gate/up
                # matrix (mlp_input) uses the same fraction as down (intermediate)
                f = MLP_RUNG / inter if space in ("intermediate", "mlp_input") else \
                    ATTN_RUNG * head_dim / d \
                    if space in ("layer_input", "o_input") else None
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

            # agreement of the actual removal decision: vs 128 windows and vs 256
            sel_key = ("removed_groups" if space == "intermediate"
                       else "removed_heads" if space == "layer_input" else None)
            if sel_key:
                sels = {e["n_windows"]: set(e[sel_key]) for e in rec["steps"] if sel_key in e}
                ref128, ref256 = sels.get(128), sels.get(256)
                for e in rec["steps"]:
                    if sel_key not in e:
                        continue
                    s = set(e[sel_key])
                    e["jaccard_vs_128"] = jaccard(s, ref128) if ref128 else None
                    e["jaccard_vs_256"] = jaccard(s, ref256) if ref256 else None
                    if ref256:
                        e["diff_vs_256"] = sorted(s ^ ref256)
                        e["n_diff_vs_256"] = len(s ^ ref256)
                ordered = [e for e in rec["steps"] if sel_key in e]
                for j in range(1, len(ordered)):
                    aj = set(ordered[j][sel_key])
                    bj = set(ordered[j - 1][sel_key])
                    ordered[j]["jaccard_vs_prev"] = jaccard(aj, bj)

            # the two doubling criteria, per module
            by_n = {e["n_windows"]: e for e in rec["steps"]}
            crit = {}
            pairs = list(zip(ns_list[:-1], ns_list[1:]))
            for lo, hi in pairs:
                a, b = by_n.get(lo), by_n.get(hi)
                if not a or not b:
                    continue
                rowc = {}
                if "rel_frob_vs_half" in b:
                    rowc["frobenius_pct"] = 100.0 * b["rel_frob_vs_half"]
                if b.get("svd_rel_residual") and a.get("svd_rel_residual"):
                    rowc["svd_residual_pct_of_new"] = 100.0 * abs(
                        b["svd_rel_residual"] - a["svd_rel_residual"]) / b["svd_rel_residual"]
                    rowc["svd_residual_signed_pct"] = 100.0 * (
                        b["svd_rel_residual"] - a["svd_rel_residual"]) / a["svd_rel_residual"]
                if ref256 is not None and sel_key:
                    rowc["selection_jaccard"] = jaccard(set(a[sel_key]), set(b[sel_key]))
                crit[f"{lo}->{hi}"] = rowc
            rec["doubling"] = crit
            report["per_module"][key] = rec

    report["scope_note"] = (
        "layers 0/11/23 and the four input spaces: intermediate (down_proj), mlp_input "
        "(gate/up, whitened once), layer_input (q) and o_input (o). The gate/up residual was "
        "added on 2026-12-14 so the criterion covers all twelve sampled spaces; rungs fixed at "
        "960 MLP channels removed and 3 query heads removed, i.e. the MLP ladder's 2nd rung "
        "and the attention ladder's 3rd rung at the 480/896 step ladder.")
    report["timing"] = timing
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")

    # ---- compact table -----------------------------------------------------
    print("\n module                 n_win  relFrob_vs_half   cond      jal@128  jal@256  svd_resid")
    for key, rec in report["per_module"].items():
        for ent in rec["steps"]:
            cond = ent["cond"]
            print(f" {key:22s} {ent['n_windows']:5d}  "
                  f"{(ent.get('rel_frob_vs_half') or float('nan')):14.4e}  "
                  f"{(cond if cond is not None else float('nan')):9.2e}  "
                  f"{(ent.get('jaccard_vs_128') if ent.get('jaccard_vs_128') is not None else float('nan')):8.3f}  "
                  f"{(ent.get('jaccard_vs_256') if ent.get('jaccard_vs_256') is not None else float('nan')):8.3f}  "
                  f"{(ent.get('svd_rel_residual') or float('nan')):9.4e}")

    print("\n doubling criteria (percent of the larger-n estimate)")
    print(" module                 pair       dFrob%     dE%   signed dE%   sel J")
    for key, rec in report["per_module"].items():
        for pair, c in rec["doubling"].items():
            jal = c.get("selection_jaccard")
            print(f" {key:22s} {pair:9s} {(c.get('frobenius_pct', float('nan'))):10.2f} "
                  f"{(c.get('svd_residual_pct_of_new', float('nan'))):7.2f} "
                  f"{(c.get('svd_residual_signed_pct', float('nan'))):12.2f} "
                  f"{(jal if jal is not None else float('nan')):7.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
