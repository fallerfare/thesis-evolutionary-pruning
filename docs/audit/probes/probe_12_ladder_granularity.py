"""Probe 12: MLP rung granularity, attention units, and SVD rank resolution.

Ladder audit (2026-12-11). Computes, with the repository's own contract/config/
storage functions, what each candidate MLP rung rule yields on both registered
geometries, plus the facts behind the attention and SVD sections of
``docs/audit/methodology/ladder_granularity_audit_2026-12-11.md``.

Run from the repository root:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_12_ladder_granularity.py

No model and no database are needed; everything is arithmetic on the geometry.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from evohybrid import contract                                    # noqa: E402
from evohybrid.adapters.base import BlockSpec                    # noqa: E402
from evohybrid.config import load_config                         # noqa: E402
from evohybrid.database import predict_storage                   # noqa: E402

CONFIGS = {
    "0.5B": ROOT / "configs" / "qwen05_probe.json",
    "1.5B": ROOT / "configs" / "qwen15_probe.json",
}

# One cap rule for every percentage candidate: the deepest rung is the largest
# multiple of the step that leaves at least this fraction of the intermediate
# width.  0.70 -> 7 rungs at both geometries; 0.80 -> 8 (see probe 13).
CAP_KEPT_FRACTION = 0.30


def load(path: Path):
    """load_config with a non-optional geometry (it always resolves one)."""
    cfg = load_config(path)
    dims = cfg.dims
    if dims is None:  # pragma: no cover - resolve_dims always returns a ModelDims
        raise RuntimeError(f"configuration {path} has no resolved geometry")
    return cfg, dims


def round32(x: float) -> int:
    """Round to the nearest multiple of the MLP group (half up)."""
    return int(contract.MLP_GROUP * math.floor(x / contract.MLP_GROUP + 0.5))


def blocks(dims: contract.ModelDims) -> list[BlockSpec]:
    out: list[BlockSpec] = []
    for layer in range(dims.layers):
        out.append(BlockSpec(f"L{layer:02d}.attention", "attention",
                             ("q_proj", "o_proj"), dims.attention_block, layer))
        out.append(BlockSpec(f"L{layer:02d}.mlp", "mlp",
                             ("gate_proj", "up_proj", "down_proj"),
                             dims.mlp_block, layer))
    return out


def with_ladder(cfg, rungs: list[int]):
    """A validated Config carrying `rungs`, with a trivially reachable target.

    ``validate_config`` refuses a target above the ladder envelope, so the
    target list is trimmed for the duration of the experiment; nothing else
    about the build configuration changes.
    """
    raw = json.loads(json.dumps(cfg.raw))
    raw["build"]["ladder"]["mlp_prune"]["rungs"] = rungs
    raw["build"]["ladder"]["mlp_prune"]["min_kept_channels"] = (
        cfg.dims.intermediate - rungs[-1])
    raw["search"]["targets"] = [0.01]
    raw["search"]["conditional_targets"] = []
    return load_config(raw, dims=cfg.dims)


def row(model: str, label: str, cfg, rungs: list[int]) -> dict:
    dims = cfg.dims
    c = with_ladder(cfg, rungs)
    pred = predict_storage(blocks(dims), c, dims)
    step_macs = contract.mlp_prune_macs(0, dims) - contract.mlp_prune_macs(rungs[1], dims)
    return {
        "model": model,
        "rule": label,
        "delta": rungs[1],
        "pct": rungs[1] / dims.intermediate,
        "levels": len(rungs),
        "deepest": rungs[-1],
        "max_pct": rungs[-1] / dims.intermediate,
        "kept": dims.intermediate - rungs[-1],
        "step_macs": step_macs,
        "move_pp": step_macs / dims.whole_model,
        "band_over_move": 0.005 / (step_macs / dims.whole_model),
        "envelope": c.max_whole_reduction(),
        "gb": pred["total_gb"],
        "gb_mlp_prune": pred["per_category_bytes"]["mlp_prune"] / 1e9,
        "gb_svd": pred["per_category_bytes"]["svd"] / 1e9,
        "uniform_steps": all(rungs[i + 1] - rungs[i] == rungs[1]
                             for i in range(len(rungs) - 1)),
        "states_per_block": 2 * (len(rungs) - 1) + 1,
        # a target expressed on the block axis, as a fraction of the deepest rung
        "target_depth": {t: contract.target_block_reduction(t, dims) / (rungs[-1] / dims.intermediate)
                         for t in (0.10, 0.20, 0.30, 0.40)},
        "target_rung_index": {t: contract.target_block_reduction(t, dims) / (rungs[1] / dims.intermediate)
                              for t in (0.10, 0.20, 0.30, 0.40)},
        "reachable": {t: t <= c.max_whole_reduction() for t in (0.10, 0.20, 0.30, 0.40)},
        "rungs": rungs,
        "ranks": c.svd_ranks("mlp"),
    }


def main() -> None:
    print("=" * 108)
    print("MLP rung rules.  'current' = the committed config; percentage rules use one cap rule")
    print(f"(deepest rung keeps >= {CAP_KEPT_FRACTION:.0%} of intermediate).")
    print("=" * 108)
    header = (f"{'model':5s} {'rule':8s} {'delta':>5s} {'pct%':>7s} {'levels':>6s} {'deepest':>7s} "
              f"{'max%':>7s} {'kept':>5s} {'GB':>6s} {'GBmlp':>6s} {'env%':>6s} {'move_pp':>7s} "
              f"{'band/mv':>7s} {'unif':>5s} {'states':>6s}")
    print(header)
    print("-" * len(header))
    rows = []
    for model, path in CONFIGS.items():
        cfg, dims = load(path)
        cands = [("current", cfg.mlp_rungs)]
        for p in (0.05, 0.10, 0.15):
            delta = round32(p * dims.intermediate)
            n = int((dims.intermediate - CAP_KEPT_FRACTION * dims.intermediate) // delta)
            cands.append((f"{int(p * 100)}%", [delta * i for i in range(n + 1)]))
        for label, rungs in cands:
            r = row(model, label, cfg, rungs)
            rows.append(r)
            print(f"{r['model']:5s} {r['rule']:8s} {r['delta']:5d} {100 * r['pct']:7.3f} "
                  f"{r['levels']:6d} {r['deepest']:7d} {100 * r['max_pct']:6.2f}% {r['kept']:5d} "
                  f"{r['gb']:6.2f} {r['gb_mlp_prune']:6.2f} {100 * r['envelope']:6.2f} "
                  f"{100 * r['move_pp']:7.3f} {r['band_over_move']:7.2f} "
                  f"{str(r['uniform_steps']):>5s} {r['states_per_block']:6d}")

    print()
    print("Target reachability and headroom (block reduction required / rung depth):")
    for r in rows:
        ok = ",".join(f"{t:.0%}:{'y' if v else 'n'}" for t, v in r["reachable"].items())
        depth = " ".join(f"{t:.0%}={r['target_depth'][t]:.2f}" for t in (0.10, 0.20, 0.30, 0.40))
        print(f"  {r['model']:5s} {r['rule']:8s} reachable {ok:28s} depth-fraction {depth}")

    print()
    print("=" * 108)
    print("Recommended 10% ladder, per rung (0.5B keeps the committed 480; 1.5B moves 640 -> 896)")
    print("=" * 108)
    for model, path in CONFIGS.items():
        cfg, dims = load(path)
        delta = round32(0.10 * dims.intermediate)
        n = int((dims.intermediate - CAP_KEPT_FRACTION * dims.intermediate) // delta)
        rungs = [delta * i for i in range(n + 1)]
        c = with_ladder(cfg, rungs)
        ranks = c.svd_ranks("mlp")
        print(f"\n{model}: rungs {rungs}  levels {len(rungs)}  envelope {c.max_whole_reduction():.4%}")
        print(f"  {'rung':>4} {'removed':>8} {'%I':>7} {'prune MACs':>13} {'block red':>10} "
              f"{'rank':>5} {'svd MACs':>13} {'delta':>8}")
        for i, removed in enumerate(rungs[1:], 1):
            p = contract.mlp_prune_macs(removed, dims)
            s = contract.mlp_svd_macs(ranks[i], dims)
            print(f"  {i:4d} {removed:8d} {100 * removed / dims.intermediate:7.3f} {p:13,d} "
                  f"{contract.block_reduction('mlp', p, dims):10.4%} {ranks[i]:5d} {s:13,d} "
                  f"{abs(s - p):8,d}")

    print()
    print("=" * 108)
    print("Attention and SVD granularity facts")
    print("=" * 108)
    for model, path in CONFIGS.items():
        cfg, dims = load(path)
        per_head = 2 * dims.head_dim * dims.hidden / dims.attention_block
        width_a = dims.hidden + dims.q_heads * dims.head_dim
        width_m = dims.intermediate + dims.hidden
        print(f"\n{model}: attention {dims.attention_block:,}  mlp {dims.mlp_block:,}  "
              f"whole {dims.whole_model:,}")
        print(f"  attention share of target blocks      {dims.layers * dims.attention_block / dims.target_blocks_macs:.2%}")
        print(f"  irreducible k/v floor of attention   {2 * dims.k_macs / dims.attention_block:.2%}")
        print(f"  one head: {per_head:.4%} of block, {2 * dims.head_dim * dims.hidden / dims.whole_model * 100:.4f} pp of model")
        print(f"  q_heads={dims.q_heads}, kv_heads={dims.kv_heads}, legal floor = q_heads-kv_heads = "
              f"{dims.q_heads - dims.kv_heads} removed, config rungs[-1] = {cfg.attention_rungs[-1]} "
              f"({cfg.attention_rungs[-1] / dims.q_heads:.1%} of heads)")
        for p in (0.05, 0.10, 0.15):
            n = max(1, round(p * dims.q_heads))
            print(f"    p={p:.0%} of q_heads -> {p * dims.q_heads:.2f} heads -> round {n} "
                  f"= {n / dims.q_heads:.2%} of heads")
        print(f"  one SVD rank step: attention {2 * width_a:,} MACs, mlp {3 * width_m:,} MACs "
              f"({3 * width_m / dims.whole_model * 100:.4f} pp)")
        print(f"  one prune rung delta={cfg.mlp_rungs[1]} = {3 * dims.hidden * cfg.mlp_rungs[1]:,} MACs "
              f"= {3 * dims.hidden * cfg.mlp_rungs[1] / (3 * width_m):.1f} SVD ranks wide")
        print(f"  max_rank attention {(dims.hidden * dims.q_heads * dims.head_dim) // width_a}, "
              f"mlp {(dims.intermediate * dims.hidden) // width_m}")


if __name__ == "__main__":
    main()
