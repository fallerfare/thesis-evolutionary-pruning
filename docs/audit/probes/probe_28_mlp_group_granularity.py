"""Probe 28 - MLP channel-group granularity sensitivity (32 vs 8/16/64/128).

Question: `contract.MLP_GROUP = 32` is a declared constant. What does it cost?
This probe re-runs the project's own group-OBS (`database.obs_group_snapshots`) on
three MLP blocks of Qwen2.5-0.5B with the group size varied, at two fixed removal
counts, and reports the executed block-output relative L2 error (the same metric
`measure_block_errors` stores as `block_error`).

Design notes
  * H (intermediate activation covariance, 4864x4864) is rebuilt from the cov split
    of the same database, with the same damping (1% of the mean diagonal) and the
    same float accumulation the build uses. Only the MLP blocks of layers 0/11/23
    are hooked: the forward pass is what costs, not the hooks.
  * The error is measured on the first `BLOCK_ERROR_WINDOWS` (16) cov windows,
    i.e. exactly the set `block_error` uses, so the group=32 row is an anchor
    against the stored in-sample diagnostic at rungs 2 and 4.
  * Everything is paired: all group sizes at one removal count share the same H,
    the same windows and the same dense reference, so the *contrast* is internally
    consistent even where the anchor drifts.
  * `--max-seconds` bounds the covariance pass (16 windows are always captured);
    the number of windows actually used is recorded in the output JSON.

Run from the repository root:
    ./.venv/Scripts/python.exe docs/audit/probes/probe_28_mlp_group_granularity.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))

from evohybrid.database import damped_hessian, obs_group_snapshots  # noqa: E402
from evohybrid.adapters.qwen import load_model  # noqa: E402

DB = ROOT / "outputs" / "databases" / "qwen05_probe_v4"
OUT = ROOT / "docs" / "audit" / "probes" / "probe_28_mlp_group_granularity.json"
LAYERS = [0, 11, 23]
GROUPS = [8, 16, 32, 64, 128]
REMOVED = [960, 1920]          # rungs 2 and 4 of the 480-channel ladder
N_ERR = 16                     # block_error windows
BATCH = 4
DAMP = 0.01


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float(torch.sqrt((a - b).pow(2).sum().clamp_min(0) / b.pow(2).sum().clamp_min(1e-30)))


@torch.no_grad()
def collect(model, ids: torch.Tensor, device: str, max_seconds: float):
    """Capture x_mlp / x_int / y_dense for the first 16 windows and H_int for all
    windows processed. Returns (per-layer buffers, H accumulators, n_windows)."""
    layers = [model.model.layers[i] for i in LAYERS]
    x_mlp = {i: [] for i in LAYERS}
    y_den = {i: [] for i in LAYERS}
    H = {i: torch.zeros(4864, 4864, dtype=torch.float32, device=device) for i in LAYERS}
    handles, n_win, t0 = [], 0, time.time()

    def pre_mlp(i):
        def fn(_m, args):
            if n_win < N_ERR:
                x_mlp[i].append(args[0].detach().to("cpu", torch.bfloat16))
        return fn

    def pre_down(i):
        def fn(_m, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            H[i].add_(x.t() @ x)
        return fn

    def post_mlp(i):
        def fn(_m, _a, out):
            if n_win < N_ERR:
                y_den[i].append(out.detach().to("cpu", torch.bfloat16))
        return fn

    for i, layer in zip(LAYERS, layers):
        handles += [layer.mlp.register_forward_pre_hook(pre_mlp(i)),
                    layer.mlp.down_proj.register_forward_pre_hook(pre_down(i)),
                    layer.mlp.register_forward_hook(post_mlp(i))]
    try:
        for s in range(0, ids.shape[0], BATCH):
            if n_win >= N_ERR and time.time() - t0 > max_seconds:
                print(f"  covariance pass stopped by time budget at {n_win} windows")
                break
            model.model(input_ids=ids[s:s + BATCH].to(device), use_cache=False)
            n_win += ids[s:s + BATCH].shape[0]
            if n_win % 32 < BATCH:
                print(f"  {n_win} windows, {time.time() - t0:.0f}s")
    finally:
        for h in handles:
            h.remove()
    cat = lambda d: {i: torch.cat(d[i], 0) for i in LAYERS}  # noqa: E731
    return cat(x_mlp), cat(y_den), {i: v.cpu() for i, v in H.items()}, n_win


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", help="cpu by default: a run may hold the GPU")
    ap.add_argument("--max-seconds", type=float, default=900.0)
    ap.add_argument("--max-windows", type=int, default=256,
                    help="cap on covariance windows (the build used 256; fewer = cheaper, driftier H)")
    args = ap.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    manifest = json.loads((DB / "manifest.json").read_text())
    stored = json.loads((DB / "block_errors.json").read_text())["entries"]
    from safetensors.torch import load_file
    ids_all = load_file(str(DB / "calibration.safetensors"))["cov"].long()

    print(f"loading {manifest['model']['id']} on {args.device}")
    model = load_model(manifest["model"]["id"], args.device,
                       manifest["model"]["dtype"], manifest["model"].get("revision"))
    t0 = time.time()
    x_mlp, y_den, H, n_win = collect(model, ids_all[: args.max_windows], args.device,
                                     args.max_seconds)
    print(f"covariance pass: {n_win} windows in {time.time() - t0:.0f}s")

    rows = []
    for i in LAYERS:
        mlp = model.model.layers[i].mlp
        gate, up, down = (mlp.gate_proj.weight.detach().float().cpu(),
                          mlp.up_proj.weight.detach().float().cpu(),
                          mlp.down_proj.weight.detach().float().cpu())
        Hd = damped_hessian(H[i], DAMP)
        xm = x_mlp[i].float()
        yd = y_den[i].float()
        # dense reference through the same arithmetic path (noise floor vs the model)
        y_self = (torch.nn.functional.silu(xm @ gate.t()) * (xm @ up.t())) @ down.t()
        print(f"L{i:02d} dense self-recompute rel_l2 vs model bf16: {rel_l2(y_self, yd):.3e}")
        for g in GROUPS:
            t = time.time()
            snaps = obs_group_snapshots(down, Hd, g, REMOVED)
            for removed in REMOVED:
                keep, down_k = snaps[removed]
                keep = keep.sort().values
                gk, uk = gate.index_select(0, keep), up.index_select(0, keep)
                hid = torch.nn.functional.silu(xm @ gk.t()) * (xm @ uk.t())
                y = hid @ down_k.float().t()
                rung = removed // 480
                row = {
                    "layer": i, "group": g, "removed": removed, "rung": rung,
                    "kept": int(keep.numel()),
                    "err_vs_model_dense": rel_l2(y, yd),
                    "err_vs_self_dense": rel_l2(y, y_self),
                    "stored_block_error": stored.get(f"L{i:02d}.mlp|prune|{rung}"),
                }
                rows.append(row)
                print(f"  L{i:02d} g={g:3d} removed={removed:4d} "
                      f"err={row['err_vs_model_dense']:.5f} "
                      f"self={row['err_vs_self_dense']:.5f} "
                      f"stored={row['stored_block_error']}")
            print(f"  L{i:02d} g={g:3d} obs {time.time() - t:0.1f}s")

    payload = {
        "probe": "probe_28_mlp_group_granularity",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "database": str(DB.relative_to(ROOT)),
        "build_hash": manifest["build_hash"],
        "model": manifest["model"]["id"],
        "device": args.device,
        "cov_windows_used": n_win,
        "cov_windows_in_build": manifest["build"]["calibration"]["n_cov"],
        "error_windows": N_ERR,
        "groups": GROUPS,
        "removed": REMOVED,
        "damping": DAMP,
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
