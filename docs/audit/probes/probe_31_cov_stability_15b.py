"""Probe 31: calibration error-stability assessment on Qwen2.5-1.5B.

Replicates ``probe_19_cov_stability_256.py`` (0.5B) at the other registered
geometry, with the two changes that geometry forces:

  * layers: 0, 13, 27 (the middle and final layer of the 28-layer stack);
  * probe rung: the 1.5B ladder's second MLP rung (1,792 of 8,960 channels =
    56 groups of 32) and its third attention rung (three of 12 query heads).

Everything else is the same measurement: one dense forward pass per sample
size (8, 16, 32, 64, 128, 256, 512 windows of 512 tokens, each a prefix of the
same permutation so the sets are nested), four input spaces per layer
(intermediate, mlp_input, layer_input, o_input), float64 Cholesky after the 1 %
diagonal damping, whitened-SVD residual E(n) = ||sigma_{r+1:}||_2 / ||sigma||_2
at the fixed rank, and the per-doubling residual and Frobenius change.

Outputs (nothing under docs/audit/probes/out is modified):
  <out>           the probe report
  <out>.done      marker path used by the shell wrapper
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

CONFIG = "configs/qwen15_probe.json"
LAYERS = [0, 13, 27]
NS = [8, 16, 32, 64, 128, 256, 512]
OUT = Path("docs/audit/probes/out/probe_31_cov_stability_15b.json")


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
    order = torch.argsort(sal)
    return set(order[:k].tolist())


def jaccard(a: set[int], b: set[int]) -> float:
    return (len(a & b) / len(a | b)) if (a | b) else 1.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="1.5B nested calibration-size study")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--layers", default=",".join(str(l) for l in LAYERS))
    ap.add_argument("--ns", default=",".join(str(n) for n in NS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--mlp-rung", type=int, default=None,
                    help="MLP channels removed at the probe rung (default: ladder rung index 2)")
    ap.add_argument("--attn-rung", type=int, default=3,
                    help="query heads removed at the probe rung (default 3)")
    args = ap.parse_args(argv)

    layers_list = [int(x) for x in args.layers.split(",") if x.strip()]
    ns_list = [int(x) for x in args.ns.split(",") if x.strip()]
    out_path = Path(args.out)
    cfg = load_config(args.config)

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"model {cfg.model['id']} device {device} layers {layers_list} ns {ns_list}",
          flush=True)

    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    adapter = qm.Qwen2Adapter(model, cfg)
    print(adapter.info() if hasattr(adapter, "info") else "adapter ready", flush=True)

    # ---- nested-subset integrity -------------------------------------------
    # The project config stores n_cov = 256.  For the 512-window arm the split is
    # rebuilt with a private config whose n_cov is the largest sample: `load_splits`
    # draws idx_cov = perm[:n_cov] from the same seeded permutation, so the 256
    # windows are a prefix of the 512 and the nested design holds by construction
    # (asserted just below, not assumed).
    import copy
    n_max = max(ns_list)
    cfg_use = cfg
    if n_max > int(cfg.calibration["n_cov"]):
        cfg_use = copy.deepcopy(cfg)
        cfg_use.calibration["n_cov"] = n_max
    split_full, meta_full = qm.load_splits(tokenizer, cfg_use)
    split_proj, meta_proj = qm.load_splits(tokenizer, cfg)
    cov_ids = split_full["cov"]
    seq_len = int(cov_ids.shape[1])
    n_avail = int(cov_ids.shape[0])
    if n_avail < n_max:
        raise SystemExit(f"only {n_avail} cov windows available, need {n_max}")
    print(f"cov windows {n_avail} x {seq_len} tokens (project config stores "
          f"{int(cfg.calibration['n_cov'])})", flush=True)
    # containment: every sample is a prefix of the same permutation by construction
    with torch.no_grad():
        flat = cov_ids.reshape(-1)
        hashes = {}
        for n in ns_list:
            sub = flat[: n * seq_len].contiguous()
            hashes[n] = __import__("hashlib").sha256(sub.numpy().tobytes()).hexdigest()[:16]
    # stronger check: the project config's 256 windows are exactly the first 256
    n_proj = int(cfg.calibration["n_cov"])
    if not torch.equal(cov_ids[:n_proj], split_proj["cov"]):
        raise SystemExit(f"cov windows for n={n_proj} are not a prefix of n={n_max}; "
                         "nested design does not hold")
    for n in ns_list[:-1]:
        if not torch.equal(cov_ids[:n], cov_ids[:n_max][:n]):
            raise SystemExit(f"cov windows for n={n} are not a prefix of n={n_max}")
    print(f"nested prefix ok ({n_proj} in {n_max}); checksums {hashes}", flush=True)

    # ---- nested covariance estimates ---------------------------------------
    covs: dict[int, dict[str, torch.Tensor]] = {}
    timing: dict[str, float] = {}
    peak_vram = 0.0
    t0 = time.perf_counter()
    for n in ns_list:
        t1 = time.perf_counter()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        covs[n] = adapter.collect_covariances(cov_ids[:n], batch_size=args.batch_size,
                                              device=device, layers=layers_list)
        timing[f"cov_{n}"] = time.perf_counter() - t1
        if device == "cuda":
            peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 1e9)
        print(f"  covariance over {n:3d} windows ({n * seq_len:6d} tokens) "
              f"{timing[f'cov_{n}']:7.1f}s (cumulative {time.perf_counter() - t0:7.1f}s)",
              flush=True)

    # ---- ladder-derived probe rung -----------------------------------------
    ladder = cfg.build["ladder"]["mlp_prune"]["rungs"]
    mlp_rung = args.mlp_rung if args.mlp_rung is not None else int(ladder[2])
    mlp_group = 32
    attn_rung = int(args.attn_rung)
    dims = cfg.model["dims"]
    n_heads = int(dims["q_heads"])
    head_dim = int(dims["head_dim"])
    inter = int(dims["intermediate"])
    hidden = int(dims["hidden"])
    print(f"probe rung: MLP channels removed {mlp_rung} of {inter} ({mlp_rung / 32:.0f} groups), "
          f"attention query heads removed {attn_rung} of {n_heads}", flush=True)

    W = {}
    for l in layers_list:
        layer = model.model.layers[l]
        W[(l, "intermediate")] = layer.mlp.down_proj.weight.detach().double().cpu()
        W[(l, "mlp_input")] = layer.mlp.gate_proj.weight.detach().double().cpu()
        W[(l, "layer_input")] = layer.self_attn.q_proj.weight.detach().double().cpu()
        W[(l, "o_input")] = layer.self_attn.o_proj.weight.detach().double().cpu()

    report: dict = {
        "experiment": "calibration error-stability assessment, Qwen2.5-1.5B",
        "probe": "probe_31_cov_stability_15b",
        "config": args.config,
        "model": cfg.model["id"],
        "revision": cfg.model.get("revision"),
        "dims": dims,
        "split_seed": int(cfg.calibration.get("split_seed", 0)),
        "torch_seed": 0,
        "numpy_seed": 0,
        "device": device,
        "damp": float(cfg.calibration["damp"]),
        "windows": ns_list,
        "seq_len": seq_len,
        "layers": layers_list,
        "cov_window_indices_head": meta_full["windows"]["cov"][:10],
        "checksum_first_n": hashes,
        "nested_prefix_ok": True,
        "probe_rung": {"mlp_channels_removed": mlp_rung, "mlp_group": mlp_group,
                       "attn_heads_removed": attn_rung, "n_heads": n_heads,
                       "head_dim": head_dim, "intermediate": inter, "hidden": hidden},
        "per_module": {},
    }

    for l in layers_list:
        for space in ("intermediate", "mlp_input", "layer_input", "o_input"):
            key = f"L{l:02d}.{space}"
            w = W[(l, space)]
            rec = {"dims": [int(w.shape[0]), int(w.shape[1])], "steps": []}
            prev = None
            for n in ns_list:
                t1 = time.perf_counter()
                H = covs[n][key].double()
                ent = {"n_windows": n, "n_tokens": n * seq_len}
                if prev is not None:
                    ent["rel_frob_vs_half"] = rel_frob(prev, H)
                Hd = damped_hessian(H.clone(), float(cfg.calibration["damp"]))
                ent["trace"] = float(torch.diagonal(Hd).sum())
                if Hd.shape[0] <= 1024:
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
                    sal = group_saliency(w, Hinv, mlp_group)
                    k = mlp_rung // mlp_group
                    sel = chosen_groups(sal, k)
                    ent["removed_groups"] = sorted(sel)
                    ent["selected_saliency_sum"] = float(sum(sal[g] for g in sel))
                    ent["total_saliency"] = float(sal.sum())
                elif space == "layer_input":
                    sal = torch.tensor([
                        float(torch.trace(w[:, h * head_dim:(h + 1) * head_dim]
                                          @ torch.linalg.solve(Hinv[h * head_dim:(h + 1) * head_dim,
                                                                     h * head_dim:(h + 1) * head_dim],
                                                               w[:, h * head_dim:(h + 1) * head_dim].t())))
                        for h in range(n_heads)])
                    sel = chosen_groups(sal, attn_rung)
                    ent["removed_heads"] = sorted(sel)
                S = L2
                sv = torch.linalg.svdvals(w @ S)
                m, d = w.shape
                f = mlp_rung / inter if space in ("intermediate", "mlp_input") else \
                    attn_rung * head_dim / d if space in ("layer_input", "o_input") else None
                if f is not None:
                    r = max(1, int((1 - f) * m * d / (m + d)))
                    ent["svd_rank"] = r
                    tail = sv[r:]
                    ent["svd_rel_residual"] = float(torch.sqrt((tail ** 2).sum())
                                                    / torch.sqrt((sv ** 2).sum()))
                ent["step_seconds"] = time.perf_counter() - t1
                rec["steps"].append(ent)
                prev = H
                print(f"    {key:18s} n={n:3d} resid={ent.get('svd_rel_residual', float('nan')):.6f} "
                      f"cholesky_ok={ent['cholesky_ok']}", flush=True)

            sel_key = ("removed_groups" if space == "intermediate"
                       else "removed_heads" if space == "layer_input" else None)
            by_n = {e["n_windows"]: e for e in rec["steps"]}
            if sel_key:
                sels = {e["n_windows"]: set(e[sel_key]) for e in rec["steps"] if sel_key in e}
                ref256, ref128 = sels.get(256), sels.get(128)
                for e in rec["steps"]:
                    if sel_key not in e:
                        continue
                    s = set(e[sel_key])
                    e["jaccard_vs_128"] = jaccard(s, ref128) if ref128 else None
                    e["jaccard_vs_256"] = jaccard(s, ref256) if ref256 else None
                ordered = [e for e in rec["steps"] if sel_key in e]
                for j in range(1, len(ordered)):
                    ordered[j]["jaccard_vs_prev"] = jaccard(set(ordered[j][sel_key]),
                                                            set(ordered[j - 1][sel_key]))
            crit = {}
            for lo, hi in zip(ns_list[:-1], ns_list[1:]):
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
                if sel_key and a.get(sel_key) is not None and b.get(sel_key) is not None:
                    rowc["selection_jaccard"] = jaccard(set(a[sel_key]), set(b[sel_key]))
                crit[f"{lo}->{hi}"] = rowc
            rec["doubling"] = crit
            report["per_module"][key] = rec
            # persist incrementally so a kill mid-run keeps finished modules
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["peak_vram_gb"] = peak_vram
    report["timing_cov"] = timing
    report["total_seconds"] = time.perf_counter() - t0
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}", flush=True)
    print(f"peak VRAM {peak_vram:.2f} GB, total {report['total_seconds']:.0f} s", flush=True)

    print("\n doubling criteria (percent of the larger-n estimate)")
    print(" module                pair       dFrob%     dE%   signed dE%   sel J")
    for key, rec in report["per_module"].items():
        for pair, c in rec["doubling"].items():
            jal = c.get("selection_jaccard")
            print(f" {key:20s} {pair:9s} {(c.get('frobenius_pct', float('nan'))):10.2f} "
                  f"{(c.get('svd_residual_pct_of_new', float('nan'))):7.2f} "
                  f"{(c.get('svd_residual_signed_pct', float('nan'))):12.2f} "
                  f"{(jal if jal is not None else float('nan')):7.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
