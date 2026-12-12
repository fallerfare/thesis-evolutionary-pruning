"""Compare the 6.1 flat-8K and staged runs; emit JSON + a markdown fragment.

Reads the two run JSONs produced by ``evohybrid.staged_run`` and reports exactly
what the experiment was asked to compare: final chromosome, per-block operator
and level allocation, realised MACs, held-out test KL/PPL, both finalists scored
at all three fidelities, history/convergence, evaluation counts, runtime, peak
memory, and the generation-level statistics from the staged schedule (how often
the 8,192-token screening would have made a different decision).

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/analyze_61.py \
        --flat outputs/results/f61_flat8k_t020_s0.json \
        --staged outputs/results/f61_staged_t020_s0.json \
        --out outputs/results/f61_comparison.json
"""

from __future__ import annotations

import argparse
import json
import statistics as stats
from pathlib import Path


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def blocks_of(run):
    return {row["block"]: row for row in run["best"]["per_block"]}


def convergence(history, frac=0.9):
    """Generation at which this arm's own metric reached ``frac`` of its total drop."""
    if not history:
        return None
    start, end = history[0], history[-1]
    if start == end:
        return 0
    want = start - frac * (start - end)
    for i, v in enumerate(history):
        if v <= want:
            return i
    return len(history) - 1


def history_stats(history):
    if not history:
        return {}
    start, end = history[0], history[-1]
    return {
        "init": start,
        "final": end,
        "drop": start - end,
        "drop_pct": (100.0 * (start - end) / start) if start else None,
        "improvements": sum(1 for a, b in zip(history, history[1:]) if b < a - 1e-12),
        "gens_to_50pct": convergence(history, 0.5),
        "gens_to_90pct": convergence(history, 0.9),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", required=True)
    ap.add_argument("--staged", required=True)
    ap.add_argument("--out", default="outputs/results/f61_comparison.json")
    args = ap.parse_args(argv)
    flat, staged = load(args.flat), load(args.staged)

    identity = {
        "same_init_chromosome": flat.get("init_chromosome_key") == staged.get("init_chromosome_key"),
        "init_chromosome_key": flat.get("init_chromosome_key"),
        "same_db_build_hash": flat.get("build_hash") == staged.get("build_hash"),
        "same_target": flat.get("target") == staged.get("target"),
        "same_seed": flat.get("seed") == staged.get("seed"),
        "same_lambda": flat.get("lambda") == staged.get("lambda"),
        "same_generations": flat.get("generations") == staged.get("generations"),
        "same_search_hash": flat.get("search_hash") == staged.get("search_hash"),
        "block_b_disjoint_from_a": not (set(staged["block_b_windows"]) & set(staged["block_a_windows"])),
        "test_windows_first": staged["test_windows"][:3],
    }

    bflat, bstaged = blocks_of(flat), blocks_of(staged)
    diff = []
    for name, row in bflat.items():
        other = bstaged[name]
        if row["operator"] != other["operator"] or int(row["rung"]) != int(other["rung"]):
            diff.append({"block": name, "block_type": row["block_type"],
                         "flat": [row["operator"], int(row["rung"])],
                         "staged": [other["operator"], int(other["rung"])],
                         "flat_macs": row["actual_macs"], "staged_macs": other["actual_macs"]})

    def arm(run, tag):
        return {
            "arm": tag,
            "whole_model_realized": run["whole_model_realized"],
            "target_block_realized": run["target_block_realized"],
            "whole_model_cost": run["best"]["whole_model_cost"],
            "operator_mix": run["best"]["operator_mix"],
            "test_kl": run.get("test_kl"),
            "test_perplexity": run.get("test_perplexity"),
            "dense_perplexity": run.get("dense_perplexity"),
            "test_tokens": (run.get("test") or {}).get("n_tokens"),
            "finalist_fitness_by_stage": run.get("finalist_fitness_by_stage"),
            "search_s": (run.get("timings") or {}).get("search_s"),
            "eval_median_s": (run.get("timings") or {}).get("eval_median_s"),
            "n_unique_evals": run.get("n_unique_evals"),
            "n_evals_per_stage": run.get("n_evals_per_stage"),
            "stage_eval_seconds": run.get("stage_eval_seconds"),
            "generations_run": run.get("generations_run"),
            "history_len": len(run.get("history") or []),
            "history": history_stats(run.get("history") or []),
            "peak_memory": run.get("peak_memory"),
        }

    a_flat, a_staged = arm(flat, "flat"), arm(staged, "staged")
    block_changes = {
        "operator_only": sum(1 for r in diff if r["flat"][0] != r["staged"][0]
                             and r["flat"][1] == r["staged"][1]),
        "rung_only": sum(1 for r in diff if r["flat"][0] == r["staged"][0]
                         and r["flat"][1] != r["staged"][1]),
        "both": sum(1 for r in diff if r["flat"][0] != r["staged"][0]
                    and r["flat"][1] != r["staged"][1]),
        "attention": sum(1 for r in diff if r["block_type"] == "attention"),
        "mlp": sum(1 for r in diff if r["block_type"] == "mlp"),
    }

    records = staged.get("stage_records") or []
    n = len(records)
    improving = [r for r in records if r.get("improved")]
    accepted = [r for r in records if r.get("accepted")]
    screen_accepts = [r for r in records if r.get("screen_would_accept") is not None]
    final_accepts = [r for r in screen_accepts if r.get("accepted")]
    would_differ = [r for r in screen_accepts
                    if r["screen_would_accept"] != r["accepted"]]
    winner_flip = [r for r in records if r["stages"][0]["kept"] and
                   r["stages"][0]["kept"][0] != r["finalist"]]
    drops = [r["finalist_fitness"] - r["parent_fitness"] for r in records]
    hist = staged.get("history") or []
    hist_drops = [a - b for a, b in zip(hist, hist[1:]) if b < a - 1e-12]
    stage_stats = {
        "generations_recorded": n,
        "generations_with_screen_reference": len(screen_accepts),
        "n_accepted": len(accepted),
        "n_improved": len(improving),
        # the record's parent_fitness is written after the accept, so the drop has to
        # come from the history, not from finalist - parent inside an accepted record
        "mean_drop_on_improving": float(stats.fmean(hist_drops)) if hist_drops else None,
        "n_improving_generations_from_history": len(hist_drops),
        "accept_rate_final_stage": (len(final_accepts) / len(screen_accepts)) if screen_accepts else None,
        "accepted_but_screen_would_reject": sum(
            1 for r in screen_accepts if r["accepted"] and not r["screen_would_accept"]),
        "rejected_but_screen_would_accept": sum(
            1 for r in screen_accepts if (not r["accepted"]) and r["screen_would_accept"]),
        "decisions_that_differ_from_8k": len(would_differ),
        "fraction_decisions_differs_from_8k": (len(would_differ) / len(screen_accepts))
        if screen_accepts else None,
        "stage1_winner_lost_at_higher_fidelity": len(winner_flip),
        "fraction_stage1_winner_lost": (len(winner_flip) / n) if n else None,
        "mean_finalist_minus_parent": float(stats.fmean(drops)) if drops else None,
        "median_abs_finalist_minus_parent": float(stats.median([abs(d) for d in drops]))
        if drops else None,
    }

    out = {
        "identity_checks": identity,
        "arms": {"flat": a_flat, "staged": a_staged},
        "blocks_differing": diff,
        "n_blocks_differing": len(diff),
        "n_blocks": len(bflat),
        "block_change_breakdown": block_changes,
        "joint_operator_mix_flat": a_flat["operator_mix"],
        "joint_operator_mix_staged": a_staged["operator_mix"],
        "delta_test_kl_flat_minus_staged": (a_flat["test_kl"] - a_staged["test_kl"])
        if a_flat["test_kl"] is not None and a_staged["test_kl"] is not None else None,
        "stage_statistics": stage_stats,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # ---- markdown fragment -------------------------------------------------
    def g(d, k, fmt="{:.4f}"):
        v = d.get(k)
        return fmt.format(v) if isinstance(v, (int, float)) else "—"

    lines = ["| quantity | flat-8K | staged |", "|---|---:|---:|"]
    for k, label, fmt in (
        ("whole_model_realized", "whole-model reduction", "{:.4f}"),
        ("target_block_realized", "target-block reduction", "{:.4f}"),
        ("whole_model_cost", "counted MACs / token", "{:,}"),
        ("test_kl", "test KL (40×512)", "{:.5f}"),
        ("test_perplexity", "test PPL (40×512)", "{:.3f}"),
        ("search_s", "search wall-clock (s)", "{:.0f}"),
        ("eval_median_s", "median s/eval", "{:.2f}"),
        ("n_unique_evals", "unique evaluations", "{:,}"),
        ("generations_run", "generations run", "{:,}"),
    ):
        lines.append(f"| {label} | {g(a_flat, k, fmt)} | {g(a_staged, k, fmt)} |")
    for key, label, fmt in (
        ("init", "initial parent fitness (own metric)", "{:.5f}"),
        ("final", "final fitness (own metric)", "{:.5f}"),
        ("drop_pct", "improvement (%)", "{:.1f}"),
        ("improvements", "improving generations", "{:,}"),
        ("gens_to_50pct", "gen. reaching 50 % of the drop", "{:,}"),
        ("gens_to_90pct", "gen. reaching 90 % of the drop", "{:,}"),
    ):
        lines.append(f"| {label} | {g(a_flat['history'], key, fmt)} | "
                     f"{g(a_staged['history'], key, fmt)} |")

    fs = a_flat.get("finalist_fitness_by_stage") or {}
    ss = a_staged.get("finalist_fitness_by_stage") or {}
    lines += ["", "| finalist scored on | flat-8K arm | staged arm |", "|---|---:|---:|"]
    for stage in ("screen", "mid", "finalist"):
        if stage in fs or stage in ss:
            lines.append(f"| {stage} | "
                         f"{fs.get(stage, float('nan')):.5f} | {ss.get(stage, float('nan')):.5f} |"
                         if stage in fs and stage in ss else f"| {stage} | — | — |")

    lines += ["", f"Blocks differing: **{len(diff)} / {len(bflat)}**", ""]
    if diff:
        lines += ["| block | type | flat (op, rung) | staged (op, rung) |",
                  "|---|---|---|---|"]
        for row in diff:
            lines.append(f"| {row['block']} | {row['block_type']} | "
                         f"{row['flat'][0]}, {row['flat'][1]} | {row['staged'][0]}, {row['staged'][1]} |")
    lines += ["", "Staged decision statistics:", "",
              f"- generations recorded: {n}",
              f"- accepted: {stage_stats['n_accepted']} · improved: {stage_stats['n_improved']} · "
              f"mean drop when improving: {stage_stats['mean_drop_on_improving']}",
              f"- accept rate at the final stage: {stage_stats['accept_rate_final_stage']}",
              f"- accepted although 8K would have rejected: {stage_stats['accepted_but_screen_would_reject']}",
              f"- rejected although 8K would have accepted: {stage_stats['rejected_but_screen_would_accept']}",
              f"- decisions differing from 8K: {stage_stats['decisions_that_differ_from_8k']}"
              f" ({stage_stats['fraction_decisions_differs_from_8k']})",
              f"- stage-1 winner lost at higher fidelity: {stage_stats['stage1_winner_lost_at_higher_fidelity']}"
              f" ({stage_stats['fraction_stage1_winner_lost']})",
              f"- median |finalist − parent| at 64K: {stage_stats['median_abs_finalist_minus_parent']}"]
    md = "\n".join(lines) + "\n"
    Path(args.out).with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
