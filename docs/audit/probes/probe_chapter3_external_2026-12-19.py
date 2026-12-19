"""Derive the Chapter 3 arithmetic from the registered geometries.

Checks the numbers the external chapter and its Appendices 3.A-3.G state:
MAC counts, budget bands, targets->block reductions, ladder rung values and
pairing residuals, reachable envelopes, attention-share extrema, matching
margin, storage payload, and the 200/50-generation counts quoted in 3.6.2.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import evohybrid.contract as C  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "probe_chapter3_external_2026-12-19.json"


def dims():
    return dict(C.KNOWN_DIMS)


def model_arith(m, d):
    attn = d.attention_block
    mlp = d.mlp_block
    layers = d.layers * (attn + mlp)
    head = d.hidden * d.vocab
    whole = layers + head
    return {
        "attention_block": attn,
        "mlp_block": mlp,
        "all_layers": layers,
        "lm_head": head,
        "lm_head_pct": 100 * head / whole,
        "whole": whole,
        "block_share_pct": 100 * layers / whole,
    }


def ladder_arith(m, d):
    # MLP ladder: delta = round to 32 of 0.10*I ; floor keeps >=30%
    raw = 0.10 * d.intermediate
    delta = int(round(raw / 32) * 32)
    max_rm = int(0.70 * d.intermediate) // delta  # rungs down to >=30% kept
    # keep >= 30%: kept = I - rung*delta >= 0.30 I
    max_rm = 0
    while (max_rm + 1) * delta <= 0.70 * d.intermediate + 1e-9:
        max_rm += 1
    kept = d.intermediate - max_rm * delta
    mlp_step_macs = 3 * d.hidden * delta
    # attention rungs: query heads removed, at least one kept per kv group -> min kept = kv_heads
    attn_rungs = d.q_heads - d.kv_heads
    head_macs = 2 * d.hidden * d.head_dim
    return {
        "mlp_delta": delta,
        "mlp_delta_frac_pct": 100 * delta / d.intermediate,
        "mlp_rungs": max_rm,
        "mlp_kept_channels": kept,
        "mlp_kept_pct": 100 * kept / d.intermediate,
        "mlp_step_macs": mlp_step_macs,
        "attn_rungs": attn_rungs,
        "head_macs": head_macs,
        "head_step_pct_whole": 100 * head_macs / d.whole_model,
        "mlp_step_pct_whole": 100 * mlp_step_macs / d.whole_model,
    }


def svd_rank_matching(m, d):
    out = []
    delta = int(round(0.10 * d.intermediate / 32) * 32)
    r = 0
    while (r + 1) * delta <= 0.70 * d.intermediate + 1e-9:
        r += 1
        u = r * delta
        # OBS MLP cost: 3*h*(I-u); SVD MLP cost: 3*(h+I)*rank
        obs = 3 * d.hidden * (d.intermediate - u)
        ideal = d.hidden * (d.intermediate - u) / (d.hidden + d.intermediate)
        rank = int(round(ideal))
        svd = 3 * (d.hidden + d.intermediate) * rank
        out.append({
            "rung": r, "removed": u, "rank": rank,
            "residual": svd - obs,
            "abs_pct_block": 100 * abs(svd - obs) / d.mlp_block,
        })
    attn = []
    for j in range(1, d.q_heads - d.kv_heads + 1):
        # attention OBS cost: k/v dense + q/o with (q-j) heads
        # q = (q-j)*d*h? q rows reduced: (q-j)*h*d; o cols (q-j)*d*h ; k,v dense
        obs = 2 * d.hidden * d.kv_heads * d.head_dim + 2 * (d.q_heads - j) * d.hidden * d.head_dim
        r_exact = (d.q_heads - j) * d.head_dim / 2.0
        svd = 2 * d.hidden * d.kv_heads * d.head_dim + 4 * d.hidden * int(round(r_exact))
        attn.append({"rung": j, "residual": svd - obs})
    return out, attn


def main():
    res = {}
    for m, d in dims().items():
        ma = model_arith(m, d)
        la = ladder_arith(m, d)
        mlp_pair, attn_pair = svd_rank_matching(m, d)
        bands = {}
        for R in (0.10, 0.20, 0.30):
            hi = C.budget_whole(R, d)
            lo, _ = C.budget_band(R, 0.005, d)
            band = C.budget_band(R, 0.005, d)
            blk_tot = C.budget_blocks(R, d)
            need = 1 - blk_tot / d.target_blocks_macs
            margin = round(0.0005 * d.whole_model)
            bands[f"{int(R*100)}"] = {
                "ceiling": hi, "floor": lo, "width_macs": hi - lo,
                "block_reduction_at_ceiling_pct": 100 * need,
                "compare_margin_macs": margin,
                "margin_in_head_steps": margin / la["head_macs"],
                "band_in_head_steps": (hi - lo) / la["head_macs"],
            }
        res[m] = {
            "dims": d.__dict__,
            "model": ma,
            "ladder": la,
            "mlp_pairs": mlp_pair,
            "attn_pairs_max_abs": max(abs(x["residual"]) for x in attn_pair),
            "bands": bands,
            "envelope_max_whole_reduction_pct": 100 * C.max_whole_reduction(
                1 - 2 / d.q_heads, 1 - la["mlp_kept_channels"] / d.intermediate, d),
            "svd_max_rank_attention": C.svd_max_rank("attention", d),
            "svd_max_rank_mlp": C.svd_max_rank("mlp", d),
        }

    # payroll arithmetic for 3.6.2
    per_run_h = 3.12
    search_0p5 = 27 * per_run_h          # three searching conditions x 3 budgets x 3 seeds
    search_1p5 = 3 * 9.0
    total = search_0p5 + search_1p5
    ab = 2 * per_run_h
    res["_grid_arithmetic"] = {
        "0p5_searching_h": search_0p5,
        "1p5_searching_h": search_1p5,
        "total_searching_h": total,
        "two_ab_runs_h_at_3p12": ab,
        "configs_0p5": 27 + 9 + 1,
        "configs_1p5": 4,
        "total_configs": 27 + 9 + 1 + 4,
        "prob_two_se_at_three_seeds_14pct": (0.52 ** 3),
        "prob_pair": (0.52 ** 3) ** 2,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
