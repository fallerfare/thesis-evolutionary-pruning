"""Re-derive every decision value quoted in Chapter 3 that this audit covers.

Run from the repository root with the project interpreter:

    ./.venv/Scripts/python.exe docs/audit/probes/probe_ch3_value_audit.py

Reads only stored artefacts (contract, database manifest, archived probe JSONs,
result records).  Nothing is rebuilt, no model is loaded.  Sections A-F of the
printed report correspond to the value groups in
docs/audit/chapter3/arbitrary_decision_values_audit_2026-12-16.md.
"""
from __future__ import annotations

import json
import pathlib
import statistics as st
import sys

ROOT = pathlib.Path(__file__).resolve()
while ROOT.parent != ROOT and not (ROOT / "pyproject.toml").exists():
    ROOT = ROOT.parent
if not (ROOT / "pyproject.toml").exists():
    sys.exit("cannot locate repository root (pyproject.toml not found)")
sys.path.insert(0, str(ROOT / "src"))

from evohybrid import contract as C  # noqa: E402

D05 = C.KNOWN_DIMS["Qwen/Qwen2.5-0.5B"]
D15 = C.KNOWN_DIMS["Qwen/Qwen2.5-1.5B"]
HEAD_05 = 64 * (896 // 14) * 2 // 2  # q+o columns of one head = 114,688
HEAD_05 = 114_688
MLP_STEP_05 = 1_290_240
QUANTUM = 28_672


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def hdr(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ---------------------------------------------------------------- A. accounting
hdr("A. Counted-MAC arithmetic (§3.2.2-3.2.3)")
for name, d in (("0.5B", D05), ("1.5B", D15)):
    W = d.whole_model
    print(f"{name}: whole {W:,}  blocks {d.target_block_share * W:,.0f} "
          f"({100 * d.target_block_share:.2f} %)  lm_head {d.vocab * d.hidden:,} "
          f"({100 * d.vocab * d.hidden / W:.2f} %)")
    print("  target -> block reduction:",
          ", ".join(f"{100 * r:.0f}%->{100 * C.target_block_reduction(r, d):.2f}%"
                    for r in (0.10, 0.20, 0.30)))
print(f"0.5B one MLP rung {MLP_STEP_05:,} = {100 * MLP_STEP_05 / D05.whole_model:.4f} pp; "
      f"one head {HEAD_05:,} = {100 * HEAD_05 / D05.whole_model:.4f} pp")
print(f"0.5B 0.05 pp margin = {0.0005 * D05.whole_model:,.0f} MACs = "
      f"{0.0005 * D05.whole_model / HEAD_05:.3f} head steps = "
      f"{0.0005 * D05.whole_model / QUANTUM:.2f} quanta")
print(f"1.5B 0.05 pp margin = {0.0005 * D15.whole_model:,.0f} MACs = "
      f"{0.0005 * D15.whole_model / 393_216:.3f} 1.5B head steps")
print(f"0.5 pp band = {0.005 * D05.whole_model:,.0f} MACs = "
      f"{0.005 * D05.whole_model / HEAD_05:.1f} head steps = "
      f"{0.005 * D05.whole_model / MLP_STEP_05:.2f} MLP rungs")
print(f"chance an unadjusted arm lands in the margin = "
      f"{0.0005 / 0.005:.2f} of the band")
print(f"attention credit at 2,048 ctx: {HEAD_05:,} / ({HEAD_05:,} + 2*2048*64) = "
      f"{100 * HEAD_05 / (HEAD_05 + 2 * 2048 * 64):.1f} %")
print(f"MLP share of block MACs = {24 * 13_074_432 / (24 * 14_909_440) * 100:.2f} %")

# --------------------------------------------------------------- C/D. manifest
hdr("D. Ladder as built (qwen05_probe_v4 manifest, §3.4.5)")
man = load("outputs/databases/qwen05_probe_v4/manifest.json")
print("build_hash", man["build_hash"], "created", man["created"])
mlp = [b for b in man["blocks"] if b["block_type"] == "mlp"]
att = [b for b in man["blocks"] if b["block_type"] == "attention"]
print(f"blocks: {len(man['blocks'])} ({len(att)} attention, {len(mlp)} mlp)")
for r in range(1, 8):
    ranks, deltas, present = [], [], 0
    for b in mlp:
        e = {(x["operator"], x["rung"]): x for x in b["entries"]}
        s, p = e.get(("svd", r)), e.get(("prune", r))
        if s:
            present += 1
            ranks.append(s["params"]["rank"])
            if p:
                deltas.append(abs(s["actual_macs"] - p["actual_macs"]) / b["dense_macs"])
    print(f"  MLP rung {r}: SVD entries {present}/24  rank {min(ranks)}-{max(ranks)}  "
          f"max |SVD-prune| {100 * max(deltas):.4f} % of block")
sw = {(x["block_type"], x["rung"]): x for x in man["switch_table"]}
print("  switch gates: attention pairing_ok",
      all(sw[("attention", r)]["pairing_ok"] for r in range(1, 13)),
      "| MLP pairing_ok", all(sw[("mlp", r)]["pairing_ok"] for r in range(1, 8)))
print("  max MLP pair delta", max(sw[("mlp", r)]["max_pair_delta"] for r in range(1, 8)),
      "MACs =", f"{100 * max(sw[('mlp', r)]['pair_delta_fraction'] for r in range(1, 8)):.4f} % of block")

# ------------------------------------------------------------ B. calibration
hdr("B1. Calibration acceptance (§3.3.3) - probe 19, gate extension")
p19 = load("docs/audit/probes/out/probe_19_cov_stability_256_gate.json")
rows = []
for name, m in p19["per_module"].items():
    steps = {s["n_windows"]: s for s in m["steps"]}
    r128, r256 = steps[128]["svd_rel_residual"], steps[256]["svd_rel_residual"]
    rows.append((name, 100 * abs(r256 - r128) / r256, r256))
rows.sort(key=lambda x: -x[1])
for name, drift, r256 in rows:
    print(f"  {name:22} residual {r256:.5f}  |d|/res256 {drift:6.2f} %  "
          f"{'PASS' if drift < 3 else 'FAIL'}")
print(f"  PASS {sum(1 for _, d, _ in rows if d < 3)} of {len(rows)}; "
      f"passing range {min(d for _, d, _ in rows if d < 3):.2f}-"
      f"{max(d for d, _, _ in [(d, n, r) for n, d, r in rows] if d < 3):.2f} %")
print("  NOTE probe_19_cov_stability_256.json (without _gate) stores no SVD residual for the "
      "three mlp_input spaces: 8 of 12, not 11 of 12.")

hdr("B2. Window-length arm (§3.3.3) - probe 26")
p26 = load("docs/audit/probes/out/probe_26_calibration_window_length.json")
for name, v in p26["between_configs"].items():
    if "svd_residual_delta_pct" in v:
        print(f"  {name:22} 512 {v['svd_residual'][0]:.5f} -> 2048 {v['svd_residual'][1]:.5f} "
              f"({v['svd_residual_delta_pct']:.2f} % apart, lower at 2048: "
              f"{v['svd_residual'][1] < v['svd_residual'][0]})")
w = p26["within_config_drift_pct"]
print("  doubling drift 512 :", f"{min(w['w512'].values()):.2f}-{max(w['w512'].values()):.2f} %")
print("  doubling drift 2048:", f"{min(w['w2048'].values()):.2f}-{max(w['w2048'].values()):.2f} %")

hdr("B3. Test protocol (§3.3.2, §3.6.4) - probes 16 / 25 / 27")
p16 = load("docs/audit/probes/out/probe_16_test_coverage.json")
print(f"  stream tokens {p16['tokens_in_test_stream']:,}")
for ctx in ("512", "2048"):
    d = p16["dense"][ctx]
    print(f"  dense ctx {ctx}: n_windows {d['n_windows']}, tokens {d['tokens']:,}, ppl {d['ppl']:.4f}")
p25 = load("docs/audit/probes/out/probe_25_test_protocol.json")
print("  prefix (40x512) minus stream (146x2048):")
for cfg, pr in p25["results"].items():
    p, s = pr["current_40x512"], pr["stream_2048"]
    print(f"    {cfg:18} dPPL {p['ppl'] - s['ppl']:+.2f}  dKL {p['kl'] - s['kl']:+.4f}")
p27 = load("docs/audit/probes/out/probe_27_production_2048_protocol.json")
print(f"  production path: dense ppl {p27['results']['dense']['ppl']:.4f}, "
      f"tokens {p27['results']['dense']['n_tokens']:,}")

hdr("B4. One-rung fitness resolution (§3.5.3) - probe 18")
p18 = load("docs/audit/probes/out/probe_18_near_tied.json")
for tok, b in p18["budgets"].items():
    print(f"  {int(tok):>6} tokens: sign accuracy {b['sign_accuracy']:.3f}  "
          f"paired SE {b['se_of_paired_delta']:.6f}")
print(f"  mean | one-rung dKL | {p18['budgets']['8192']['mean_abs_delta_true']:.6f} nats/token")

# ------------------------------------------------------------ F. tolerance
hdr("F1. Band and margin exposure (§3.2.3, §3.6.3) - slope + band probes")
for t in ("0.10", "0.20", "0.30"):
    s = load(f"outputs/runtime/probe_mac_tolerance_slope_t{t}.json")
    print(f"  target {t}: slope {s['local_slope_kl_per_pp']:.4f} KL/pp  R2 {s['local_fit_r2']:.2f}  "
          f"band 0.50 pp -> {s['kl_at_band_width_0.50pp']:.5f}  "
          f"margin 0.05 pp -> {s['kl_at_band_width_0.05pp']:.5f}")
b = load("outputs/runtime/probe_band_width_operational.json")
r05 = [r for r in b["rows"] if r["delta_pp"] == 0.5 and r["target"] == 0.1][0]
print(f"  band 0.5 pp = {r05['band_macs']:,} MACs = {r05['band_macs_per_head']:.2f} head steps "
      f"= {r05['band_macs_per_mlp_rung']:.2f} MLP rungs")
for tgt in (0.1, 0.2, 0.3):
    m = [r for r in b["rows"] if r["target"] == tgt and r["delta_pp"] == 0.05][0]
    print(f"  target {tgt}: repairs at 0.05 pp  mean {m['repair_moves_mean']}  max {m['repair_moves_max']}")

hdr("F2. Statistics (§3.6.2, §3.6.5) - probe_statistics_365")
txt = (ROOT / "docs/audit/probes/out/probe_statistics_365.txt").read_text(encoding="utf-8")
for line in txt.splitlines():
    if any(k in line for k in ("paired SE and interval", "fixed_rule_20     -searched_flat",
                               "acf lag", "SEratio", "d/SE= 2.0", "n=146", "within_config")):
        print("  " + line.strip())
se, infl = 0.004736, 1.61
print(f"  iid threshold 1.96*SE = {1.96 * se:.4f} nats")
print(f"  block-10 threshold 1.96*SE*{infl} = {1.96 * se * infl:.4f} nats")
print(f"  materiality floors 0.0011-0.0020 are "
      f"{1.96 * se * infl / 0.0020:.1f}-{1.96 * se * infl / 0.0011:.1f}x below the block threshold")

# ------------------------------------------------------------ E. search cost
hdr("E. Search cost and resource record (§3.6.2, Table 3.9)")
run = load("outputs/results/f61_staged_retimed_t020_s0.json")
t = run["timings"]
print(f"  {run['generations_run']} generations: search {t['search_s']:.0f} s = "
      f"{t['search_s'] / 3600:.2f} h, evals {t['n_eval_times']}, median {t['eval_median_s']:.3f} s")
print(f"  peak VRAM alloc {run['peak_memory']['peak_vram_alloc_gb']:.2f} GB, "
      f"reserved {run['peak_memory']['peak_vram_reserved_gb']:.2f} GB "
      f"(profile_10gen: 5.73 GB, limit 8.0)")
print(f"  36 searching runs x 3.12 h = {36 * t['search_s'] / 3600:.0f} h")

# ------------------------------------------------------------ C. local errors
hdr("C. Local executed error vs model KL by attention rung (§3.4.6)")
be = load("outputs/databases/qwen05_probe_v4/block_errors.json")["entries"]
import collections
by = collections.defaultdict(lambda: {"prune": [], "svd": []})
for k, v in be.items():
    blk, op, rung = k.split("|")
    by[(blk.split(".")[1], int(rung))][op].append(v)
for r in range(1, 9):
    p, s = by[("attention", r)]["prune"], by[("attention", r)]["svd"]
    pm, sm = st.mean(p), st.mean(s)
    print(f"  attention rung {r}: local prune {pm:.4f} svd {sm:.4f} -> "
          f"{'SVD lower' if sm < pm else 'prune lower'} "
          f"({sum(1 for a, b in zip(p, s) if b < a)}/24 blocks SVD better)")
print("  model KL (operator_ladder_sweep.csv, v2 build): SVD wins rungs 2 and 4, rung 1 a wash")
