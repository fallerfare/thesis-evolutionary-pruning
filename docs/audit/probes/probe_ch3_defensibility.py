"""Chapter 3 defensibility probe: recompute every load-bearing number offline.

Runs from the repository root with the project interpreter and needs no GPU and
no model load:

    ./.venv/Scripts/python.exe docs/audit/probes/probe_ch3_defensibility.py \
        --out docs/audit/probes/out/probe_ch3_defensibility.json

Sections
  A  counted-MAC arithmetic (Table 3.2 / 3.3 / 3.5) and the ladder envelope
  B  the three step sizes, the band, the matching margin, and how many
     single-block moves a measured arm needs to reach the margin
  C  recalculation of probe 19 (calibration stability): how many spaces the
     criterion actually covers, and under which denominator
  D  probe 18 stage fidelity against the stage sizes the production schedule uses
  E  what the excluded attention products cost, per pruned head, by context
  F  evaluation budget of the random arm vs the evolutionary arm
  G  recorded-field check: per-window arrays and peak memory in run records
  H  workload arithmetic (0.5B grid + 1.5B scale check)

Every number printed here is recomputed from `src/evohybrid/` or from a stored
artefact; nothing is read from the chapter or the register.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = next(p for p in [Path(__file__).resolve(), *Path(__file__).resolve().parents]
            if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))

from evohybrid import contract as C  # noqa: E402


def sec(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def a_mac_arithmetic(out):
    sec("A  counted-MAC arithmetic (Table 3.2 / 3.3 / 3.5)")
    rows = {}
    for name, d, mlp_step in (("0.5B", C.QWEN25_05B, 480), ("1.5B", C.QWEN25_15B, 896)):
        r = {"whole": d.whole_model, "blocks": d.target_blocks_macs,
             "lm_head": d.lm_head, "lm_head_share": d.lm_head_share,
             "block_share": d.target_block_share,
             "attention_block": d.attention_block, "mlp_block": d.mlp_block,
             "layers_total": d.layers * d.layer_macs}
        for R in (0.10, 0.20, 0.30):
            r[f"budget_{int(R*100)}"] = C.budget_whole(R, d)
            r[f"blocks_{int(R*100)}"] = C.budget_blocks(R, d)
            r[f"blockred_{int(R*100)}"] = C.target_block_reduction(R, d)
        deepest = 3360 if name == "0.5B" else 6272
        heads = 12 if name == "0.5B" else 10
        att_saved = 1 - C.attention_prune_macs(heads, d) / d.attention_block
        mlp_saved = 1 - C.mlp_prune_macs(deepest, d) / d.mlp_block
        r["deepest_mlp_kept"] = (d.intermediate - deepest) / d.intermediate
        r["envelope"] = C.max_whole_reduction(att_saved, mlp_saved, d)
        rows[name] = r
        print(f"{name}: whole {d.whole_model:,} | blocks {d.target_blocks_macs:,} "
              f"({d.target_block_share:.4%}) | lm_head {d.lm_head:,} ({d.lm_head_share:.4%})")
        for R in (0.10, 0.20, 0.30):
            print(f"   R={R:.0%}  ceiling {C.budget_whole(R,d):>13,}  "
                  f"blocks {C.budget_blocks(R,d):>13,}  block reduction {C.target_block_reduction(R,d):8.4%}")
        print(f"   envelope (all blocks at the deepest rung) {r['envelope']:.4%}; "
              f"deepest MLP rung keeps {r['deepest_mlp_kept']:.4%}")
    out["A"] = rows


def b_lattice(out):
    sec("B  step sizes, band, margin, and reachability of the margin")
    res = {}
    for name, d, mlp_step in (("0.5B", C.QWEN25_05B, 480), ("1.5B", C.QWEN25_15B, 896)):
        M = d.whole_model
        head = 2 * d.head_dim * d.hidden          # q rows + o columns of one query head
        mlp = 3 * d.hidden * mlp_step             # gate/up rows + down columns of one rung
        band = 0.005 * M
        margin = 0.0005 * M
        r = {"head_step": head, "head_step_pp": head / M * 100,
             "mlp_rung": mlp, "mlp_rung_pp": mlp / M * 100,
             "band_macs": band, "band_head_steps": band / head,
             "margin_macs": margin, "margin_head_steps": margin / head,
             "lattice_gcd": math.gcd(head, mlp), "lattice_gcd_pp": math.gcd(head, mlp) / M * 100,
             "uniform_attn_move_pp": d.layers * head / M * 100,
             "uniform_mlp_move_pp": d.layers * mlp / M * 100}
        res[name] = r
        print(f"{name}: one head {head:,} ({head/M*100:.4f} pp) | one MLP rung {mlp:,} "
              f"({mlp/M*100:.4f} pp) | lattice gcd {math.gcd(head,mlp):,} ({math.gcd(head,mlp)/M*100:.4f} pp)")
        print(f"   band {band:,.0f} MACs = {band/head:.1f} head steps = {band/mlp:.2f} MLP rungs; "
              f"margin {margin:,.0f} = {margin/head:.2f} head steps")
        print(f"   one uniform attention move {d.layers*head/M*100:.4f} pp; "
              f"one uniform MLP move {d.layers*mlp/M*100:.4f} pp (band = 0.50 pp)")

    # what the stored F7 plan says about the arms it was run on
    mp = ROOT / "outputs" / "results" / "smoke_v4" / "matching.json"
    if mp.exists():
        plan = json.loads(mp.read_text())
        d = C.QWEN25_05B
        M = d.whole_model
        head = 2 * d.head_dim * d.hidden
        mlp = 3 * d.hidden * 480
        rows = []
        print("\n  stored F7 plans (outputs/results/smoke_v4/matching.json):")
        for p in plan["plans"]:
            resid = abs(p["residual_pp"]) / 100 * M      # MACs below the anchor
            # fewest single-block moves that can land inside +-0.05 pp of the anchor:
            # m MLP rungs (0.2612 pp each) and n head steps (0.0232 pp each), total
            # must stay <= the anchor (the band's upper bound).
            need = None
            for m in range(0, 3):
                for n in range(0, 40):
                    total = m * mlp + n * head
                    # two conditions: inside the margin, and never above the anchor
                    # (the band's upper bound forbids less compression than the target)
                    if total <= resid + 1 and abs(resid - total) <= 0.0005 * M:
                        mv = m + n
                        need = mv if need is None else min(need, mv)
            rows.append({"arm": p.get("arm"), "residual_pp": p["residual_pp"],
                         "margin_holds": p["margin_holds"], "unmatched": p["unmatched"],
                         "reason": p.get("reason"), "min_single_block_moves": need})
            print(f"   {p.get('arm'):13s} residual {p['residual_pp']:+.4f} pp  "
                  f"matched={p['margin_holds']}  unmatched={p['unmatched']}  "
                  f"min single-block moves to reach the margin = {need}")
        res["f7_plans"] = rows
    out["B"] = res


def c_calibration(out):
    sec("C  calibration-stability recount (probe 19)")
    p = ROOT / "docs" / "audit" / "probes" / "out" / "probe_19_cov_stability_256.json"
    if not p.exists():
        print("  probe 19 output missing")
        return
    d = json.loads(p.read_text())
    rows, measured, passing, failing = [], 0, 0, []
    for space, v in d["per_module"].items():
        st = {s["n_windows"]: s for s in v["steps"]}
        r128 = st[128].get("svd_rel_residual")
        r256 = st[256].get("svd_rel_residual")
        if r128 and r256:
            measured += 1
            rel_new = abs(r256 - r128) / r256      # denominator = 256-window value (probe_19_run.log)
            rel_old = abs(r256 - r128) / r128      # denominator = 128-window value
            ok = rel_new < 0.03
            passing += int(ok)
            if not ok:
                failing.append((space, rel_new))
            rows.append({"space": space, "res128": r128, "res256": r256,
                         "rel_vs_256": rel_new, "rel_vs_128": rel_old, "pass": ok})
        else:
            rows.append({"space": space, "res128": None, "res256": None,
                         "rel_vs_256": None, "rel_vs_128": None, "pass": None,
                         "frobenius_drift": st[256].get("rel_frob_vs_half")})
    print(f"  spaces measured: {len(rows)}   with an SVD residual: {measured}   pass: {passing}")
    for r in rows:
        if r["rel_vs_256"] is None:
            print(f"   {r['space']:18s} SVD residual NOT computed; Frobenius drift "
                  f"{r['frobenius_drift']:.2%}")
        else:
            print(f"   {r['space']:18s} {r['res128']:.5f} -> {r['res256']:.5f}   "
                  f"{r['rel_vs_256']:6.2%} (vs 256) / {r['rel_vs_128']:6.2%} (vs 128)   pass={r['pass']}")
    ok = [r["rel_vs_256"] for r in rows if r["rel_vs_256"] is not None and r["pass"]]
    print(f"  passing range under the probe's own denominator: {min(ok):.2%}-{max(ok):.2%}")
    print(f"  failing: {[(s, f'{v:.2%}') for s, v in failing]}")
    out["C"] = {"n_spaces": len(rows), "n_measured": measured, "n_pass": passing,
                "rows": rows}


def d_stage_fidelity(out):
    sec("D  probe 18 stage fidelity vs the schedule the production search uses")
    p = ROOT / "docs" / "audit" / "probes" / "out" / "probe_18_near_tied.json"
    if not p.exists():
        print("  probe 18 output missing")
        return
    d = json.loads(p.read_text())
    budgets = d["budgets"]
    sched = {"screen": 8192, "mid": 32768, "finalist": 65536}
    print("  probe 18 measures 512-token windows; the screen stage is 32 x 256:")
    rows = []
    for stage, tok in sched.items():
        key = str(tok)
        b = budgets.get(key)
        if b is None:
            continue
        windows = b["windows"]
        rows.append({"stage": stage, "tokens": tok, "windows": windows,
                     "context": 512, "sign_accuracy": b["sign_accuracy"],
                     "p_pick_worse": b["p_pick_truly_worse_child"],
                     "se_paired": b["se_of_paired_delta"]})
        print(f"   {stage:9s} {tok:>6,} tokens measured as {windows:>3d} x 512  "
              f"sign {b['sign_accuracy']:.4f}  p(pick worse) {b['p_pick_truly_worse_child']}")
    # implied SE at the production decomposition (same tokens, 32 x 256)
    print("   the production screen is 32 x 256 = 8,192 tokens, i.e. 2x the windows at half")
    print("   the context of the probe's 16 x 512 cell; the sign accuracy is not measured there.")
    out["D"] = rows


def e_excluded_attention(out):
    sec("E  excluded attention work per pruned query head, by context length")
    d = C.QWEN25_05B
    rows = []
    for T in (512, 1024, 2048):
        qk = d.head_dim * T          # QK^T rows of one head, per processed token
        av = d.head_dim * T          # attention-weighted value, per processed token
        linear = 2 * d.head_dim * d.hidden
        credited = linear / (linear + qk + av)
        rows.append({"context": T, "linear_credited": linear, "qk_per_token": qk,
                     "av_per_token": av, "credited_fraction": credited})
        print(f"  T={T:5d}: pruned head credits {linear:,} MACs/token; the head also stops "
              f"{qk+av:,} MACs/token of QK^T+AV work -> the metric credits {credited:.1%} of the saving")
    # how much of a layer the excluded work is
    for T in (512, 2048):
        excl = 2 * d.q_heads * d.head_dim * T
        print(f"  T={T:5d}: excluded attention work {excl:,}/token/layer vs counted layer "
              f"{d.layer_macs:,} ({excl/d.layer_macs:.1%} of the counted layer)")
    out["E"] = rows


def f_eval_budget(out):
    sec("F  evaluation budget: random arm vs evolutionary arm (staged schedule)")
    p = ROOT / "outputs" / "results" / "f61_staged_t020_s0.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    ev = d.get("n_evals_per_stage")
    print(f"  stored staged evolutionary run f61_staged_t020_s0: n_evals_per_stage = {ev}")
    if ev:
        evo = {"screen": ev[0], "mid": ev[1], "finalist": ev[2]}
        rnd = {"screen": ev[0], "mid": 1, "finalist": 1}
        print(f"  random_search_staged (algorithm.py:790-853): every child screened, the single")
        print(f"  best screening draw escalated once -> {rnd} (selection uses the screen fidelity only)")
        print(f"  evolutionary arm: {evo}")
        tok = {"screen": 8192, "mid": 32768, "finalist": 65536}
        evo_tok = sum(evo[k] * tok[k] for k in evo)
        rnd_tok = sum(rnd[k] * tok[k] for k in rnd)
        print(f"  scored tokens: evolutionary {evo_tok:,}  random {rnd_tok:,}  "
              f"ratio {rnd_tok/evo_tok:.3f}")
        out["F"] = {"evolutionary": evo, "random": rnd, "tokens_evo": evo_tok,
                    "tokens_random": rnd_tok, "ratio": rnd_tok / evo_tok}


def g_record_fields(out):
    sec("G  recorded fields: per-window arrays and peak memory")
    targets = ["outputs/results/smoke_v4/hybrid_t0.20_s0.json",
               "outputs/results/f61_staged_t020_s0.json",
               "outputs/results/hybrid_t010_s0.json"]
    for rel in targets:
        p = ROOT / rel
        if not p.exists():
            print(f"  {rel}: missing")
            continue
        d = json.loads(p.read_text())
        keys = set(d)
        if "test" in d:
            keys |= {f"test.{k}" for k in d["test"]}
        per_window = sorted(k for k in keys if "per_window" in k or "window_kl" in k
                            or "nll_per_window" in k)
        print(f"  {rel}")
        print(f"    per-window fields: {per_window or 'NONE'}")
        print(f"    peak memory: {'present' if any('peak' in k for k in keys) else 'ABSENT'}")
    eval_src = (ROOT / "src" / "evohybrid" / "evaluate.py").read_text()
    tail = eval_src.split("return {")[-1]
    fields = [line.strip().split(":")[0].strip('"') for line in tail.splitlines()
              if ":" in line and line.strip().startswith('"')]
    print("    evaluate_test returns: " + ", ".join(fields))


def h_workload(out):
    sec("H  workload arithmetic")
    h05 = 3.078              # f61_staged_t020_s0 timings.search_s / 3600
    p = ROOT / "outputs" / "results" / "f61_staged_t020_s0.json"
    if p.exists():
        h05 = json.loads(p.read_text())["timings"]["search_s"] / 3600
    runs05 = 4 * 3 * 3
    h15 = 3.078 * (C.QWEN25_15B.whole_model / C.QWEN25_05B.whole_model)
    runs15 = 3
    print(f"  measured 200-generation staged run (f61_staged_t020_s0): {h05:.3f} h")
    print(f"  0.5B searching runs {runs05} x {h05:.3f} h = {runs05*h05:.1f} h")
    print(f"  1.5B scale check: 3 searching runs, estimated {h15:.2f} h each "
          f"(ratio of counted MACs {C.QWEN25_15B.whole_model/C.QWEN25_05B.whole_model:.3f}) "
          f"= {runs15*h15:.1f} h")
    print(f"  total searching compute = {runs05*h05 + runs15*h15:.0f} h "
          f"(the chapter quotes {runs05*h05:.0f} h for the 0.5B grid only)")
    out["H"] = {"h05": h05, "runs05": runs05, "h15": h15, "runs15": runs15,
                "total_h": runs05 * h05 + runs15 * h15}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = {"repo_root": str(ROOT)}
    a_mac_arithmetic(out)
    b_lattice(out)
    c_calibration(out)
    d_stage_fidelity(out)
    e_excluded_attention(out)
    f_eval_budget(out)
    g_record_fields(out)
    h_workload(out)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
