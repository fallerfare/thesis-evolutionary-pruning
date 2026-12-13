"""Probe 13: ladder cap variants (70% vs 80% of the MLP intermediate width).

Ladder audit (2026-03-11 companion). Answers the one decision that is coupled to
the still-open budget string: whether the 10% ladder should stop at 7 rungs
(keeps 30% of `intermediate`) or at 8 (keeps 20%). Reports the envelope,
predicted storage, and how much of the ladder each whole-model target consumes.

Run from the repository root:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_13_ladder_cap_variants.py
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
from evohybrid.config import ConfigError, load_config            # noqa: E402
from evohybrid.database import predict_storage                   # noqa: E402

CONFIGS = {
    "0.5B": ROOT / "configs" / "qwen05_probe.json",
    "1.5B": ROOT / "configs" / "qwen15_probe.json",
}


def blocks(dims):
    out = []
    for layer in range(dims.layers):
        out.append(BlockSpec(f"L{layer:02d}.attention", "attention",
                             ("q_proj", "o_proj"), dims.attention_block, layer))
        out.append(BlockSpec(f"L{layer:02d}.mlp", "mlp",
                             ("gate_proj", "up_proj", "down_proj"), dims.mlp_block, layer))
    return out


def load(path: Path):
    """load_config with a non-optional geometry (it always resolves one)."""
    cfg = load_config(path)
    dims = cfg.dims
    if dims is None:  # pragma: no cover - resolve_dims always returns a ModelDims
        raise RuntimeError(f"configuration {path} has no resolved geometry")
    return cfg, dims


def with_ladder(cfg, rungs):
    raw = json.loads(json.dumps(cfg.raw))
    raw["build"]["ladder"]["mlp_prune"]["rungs"] = rungs
    raw["build"]["ladder"]["mlp_prune"]["min_kept_channels"] = cfg.dims.intermediate - rungs[-1]
    raw["search"]["targets"] = [0.01]
    raw["search"]["conditional_targets"] = []
    return load_config(raw, dims=cfg.dims)


def main():
    print("=" * 96)
    print("10% ladder, cap sweep.  attention ladder left as committed (one head per rung).")
    print("=" * 96)
    header = (f"{'model':5s} {'steps':>5s} {'delta':>5s} {'deepest':>7s} {'max%':>7s} {'kept':>5s} "
              f"{'levels':>6s} {'GB':>6s} {'env%':>6s} {'40% depth':>9s} {'30% depth':>9s}")
    print(header)
    print("-" * len(header))
    for model, path in CONFIGS.items():
        cfg, dims = load(path)
        delta = int(contract.MLP_GROUP * math.floor(0.10 * dims.intermediate
                                                    / contract.MLP_GROUP + 0.5))
        for n in (7, 8):
            rungs = [delta * i for i in range(n + 1)]
            try:
                c = with_ladder(cfg, rungs)
            except ConfigError as exc:
                # Since F6 (2026-12-13) the 30 % retention floor is a validation rule, so the
                # 8-step variant can no longer be constructed.  Record the rejection as the result.
                print(f"{model:5s} {n:5d} {delta:5d} {rungs[-1]:7d} "
                      f"{100 * rungs[-1] / dims.intermediate:6.2f}% "
                      f"{dims.intermediate - rungs[-1]:5d} {len(rungs):6d}    "
                      f"REJECTED (C62): {str(exc).splitlines()[-1].strip('- ')}")
                continue
            pred = predict_storage(blocks(dims), c, dims)
            d40 = contract.target_block_reduction(0.40, dims) / (rungs[-1] / dims.intermediate)
            d30 = contract.target_block_reduction(0.30, dims) / (rungs[-1] / dims.intermediate)
            print(f"{model:5s} {n:5d} {delta:5d} {rungs[-1]:7d} {100 * rungs[-1] / dims.intermediate:6.2f}% "
                  f"{dims.intermediate - rungs[-1]:5d} {len(rungs):6d} {pred['total_gb']:6.2f} "
                  f"{100 * c.max_whole_reduction():6.2f} {100 * d40:8.1f}% {100 * d30:8.1f}%")


if __name__ == "__main__":
    main()
