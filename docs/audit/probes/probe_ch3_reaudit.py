"""Chapter-3 defensibility RE-audit probe (2026-12-14).

Re-derives every number the re-audit quotes against ``CSC198_Chapter3_Working_Final_v2.docx``
and its reference audit (``docs/audit/chapter3/chapter3_defensibility_audit_2026-12-14.md``).
Offline: no model load, no GPU, no torch forward pass.  Reads only stored artefacts:

  outputs/databases/qwen05_probe_v4/manifest.json      ladder, entries, actual MACs
  outputs/databases/qwen05_probe_v4/block_errors.json  executed block-output errors
  docs/audit/probes/out/probe_19_cov_stability_256_gate.json   calibration recalcs
  docs/audit/probes/out/probe_20_cross_type_split.json         reachable attention share
  docs/audit/probes/out/probe_22_operator_local_errors.json    pilot local-error wins
  docs/audit/chapter3/chapter3_remediation_2026-12-14/probe_slope_t0*.json  materiality floors
  docs/audit/chapter3/chapter3_remediation_2026-12-14/matching_replanned_smoke_v4.json
  outputs/results/f61_staged_retimed_t020_s0.json       re-timed 200-generation run
  outputs/results/**/*.json                            record-provenance coverage

Run from the repository root with the project interpreter:

    ./.venv/Scripts/python.exe docs/audit/probes/probe_ch3_reaudit.py \
        --out docs/audit/probes/out/probe_ch3_reaudit.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").exists())

DB = REPO / "outputs/databases/qwen05_probe_v4"
DB15 = REPO / "outputs/databases/qwen15_probe_v4"
P19 = REPO / "docs/audit/probes/out/probe_19_cov_stability_256_gate.json"
P20 = REPO / "docs/audit/probes/out/probe_20_cross_type_split.json"
P22 = REPO / "docs/audit/probes/out/probe_22_operator_local_errors.json"
REM = REPO / "docs/audit/chapter3/chapter3_remediation_2026-12-14"
RETIMED = REPO / "outputs/results/f61_staged_retimed_t020_s0.json"

GEOM = {
    "0.5B": dict(hidden=896, inter=4864, layers=24, q=14, kv=2, hd=64, vocab=151936),
    "1.5B": dict(hidden=1536, inter=8960, layers=28, q=12, kv=2, hd=128, vocab=151936),
}


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sec(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ----------------------------------------------------------------------------- A
def macs(g):
    q = g["hidden"] * g["q"] * g["hd"]
    k = g["hidden"] * g["kv"] * g["hd"]
    v = k
    o = g["q"] * g["hd"] * g["hidden"]
    gate = g["hidden"] * g["inter"]
    up = gate
    down = gate
    per_layer = q + k + v + o + 3 * gate
    blocks = per_layer * g["layers"]
    head = g["vocab"] * g["hidden"]
    whole = blocks + head
    return dict(q=q, k=k, v=v, o=o, attn=q + k + v + o, mlp=3 * gate,
                per_layer=per_layer, blocks=blocks, head=head, whole=whole)


def part_a():
    sec("A  counted-MAC arithmetic and budget conversion (Tables 3.2 / 3.3)")
    out = {}
    for name, g in GEOM.items():
        m = macs(g)
        print(f"{name}: attn {m['attn']:,} | mlp {m['mlp']:,} | all layers {m['blocks']:,} "
              f"| head {m['head']:,} ({100*m['head']/m['whole']:.4f}%) | whole {m['whole']:,}")
        conv = {}
        for R in (0.10, 0.20, 0.30):
            ceiling = math.floor((1 - R) * m["whole"])
            need = 1 - (ceiling - m["head"]) / m["blocks"]
            conv[f"R={int(R*100)}"] = round(need * 100, 4)
            print(f"   target {int(R*100):2d}%  ceiling {ceiling:,}  block reduction {need*100:.4f}%")
        out[name] = dict(head_share=100 * m["head"] / m["whole"], block_share=100 * m["blocks"] / m["whole"],
                         conversions=conv, whole=m["whole"], blocks=m["blocks"])
    print("\n  chapter Table 3.3: 13.80/27.61/41.41 (0.5B), 11.78/23.56/35.34 (1.5B)")
    return out


# ----------------------------------------------------------------------------- B
def part_b():
    sec("B  ladder as built: rungs, SVD rank, cost match, envelope")
    man = load(DB / "manifest.json")
    print(f"database {DB.name}  build_hash {man['build_hash'][:12]}…  status {man['status']}")
    blocks = man["blocks"]
    rung_max = {}
    worst = (0.0, None)
    att_bad = []
    for b in blocks:
        ent = {(e["operator"], e["rung"]): e for e in b["entries"]}
        rungs = [r for (op, r) in ent if r > 0]
        rung_max[b["block_type"]] = max(rung_max.get(b["block_type"], 0), max(rungs))
        for r in sorted({r for (_, r) in ent if r > 0}):
            p, s = ent.get(("prune", r)), ent.get(("svd", r))
            if not p or not s:
                continue
            d = abs(p["actual_macs"] - s["actual_macs"]) / b["dense_macs"]
            if d > worst[0]:
                worst = (d, (b["name"], r, p["actual_macs"], s["actual_macs"]))
            if b["block_type"] == "attention" and p["actual_macs"] != s["actual_macs"]:
                att_bad.append((b["name"], r))
    print(f"  rungs per block type: {rung_max}")
    print(f"  worst prune-vs-SVD mismatch: {worst[0]*100:.5f}% at {worst[1]}  (chapter: <0.05% MLP, exact attention)")
    print(f"  attention rungs with a nonzero mismatch: {len(att_bad)}")
    # SVD rank coverage down the MLP ladder (tests the "cannot traverse / rank collapse" claim)
    mlp = [b for b in blocks if b["block_type"] == "mlp"]
    print("\n  SVD entries on the MLP ladder (block L00.mlp) and across all 24 MLP blocks:")
    sample = mlp[0]
    ent = {(e["operator"], e["rung"]): e for e in sample["entries"]}
    for r in range(1, rung_max["mlp"] + 1):
        s = ent[("svd", r)]
        print(f"    rung {r}: rank {s['params']['rank']:4d} of 896 ({100*s['params']['rank']/896:5.1f}%)  "
              f"macs {s['actual_macs']:,}")
    have = all(any(e["operator"] == "svd" and e["rung"] == r for e in b["entries"])
               for b in mlp for r in range(1, rung_max["mlp"] + 1))
    min_frac = min(e["params"]["rank"] / 896 for b in mlp for e in b["entries"]
                   if e["operator"] == "svd" and e["rung"] > 0)
    print(f"  every MLP block has an SVD entry at every rung: {have}   "
          f"smallest SVD rank on the MLP ladder: {min_frac*100:.1f}% of the kept dimension")
    # envelope: every block at its deepest rung
    deepest = 0
    for b in blocks:
        r = max(e["rung"] for e in b["entries"])
        deepest += min(e["actual_macs"] for e in b["entries"] if e["rung"] == r)
    dense_blocks = sum(b["dense_macs"] for b in blocks)
    g = GEOM["0.5B"]
    whole = g["layers"] * (g["q"] * g["hd"] * g["hidden"] * 2 + 2 * g["kv"] * g["hd"] * g["hidden"]
                           + 3 * g["hidden"] * g["inter"]) + g["vocab"] * g["hidden"]
    block_env = 1 - deepest / dense_blocks
    whole_env = 1 - (deepest + (whole - dense_blocks)) / whole
    print(f"  dense blocks {dense_blocks:,} | deepest-rung blocks {deepest:,}")
    print(f"  envelope: block-level {100*block_env:.4f}% | whole-model {100*whole_env:.4f}% "
          f"(chapter Table 3.5: 50.57%, a whole-model fraction)")
    return dict(rung_max=rung_max, worst_mismatch_pct=worst[0] * 100, worst_at=worst[1],
                attention_mismatch=len(att_bad), svd_mlp_coverage=have,
                min_svd_rank_frac=min_frac, block_envelope_pct=100 * block_env,
                whole_envelope_pct=100 * whole_env)


# ----------------------------------------------------------------------------- C
def part_c():
    sec("C  executed block-output error, SVD vs prune, per rung (tests §3.6.1 'rank collapse')")
    errs = load(DB / "block_errors.json")
    print(f"  sidecar: method {errs['method']}  split {errs['split']}  "
          f"windows {errs['windows_from']}  in_sample {errs['in_sample']}  build {errs['build_hash'][:12]}…")
    agg = {}
    for k, v in errs["entries"].items():
        block, op, rung = k.split("|")
        btype = "attention" if "attention" in block else "mlp"
        agg.setdefault((btype, op, int(rung)), []).append(v)
    print(f"\n  {'kind':10s} {'rung':>4s} {'prune':>7s} {'svd':>7s} {'svd/prune':>9s} "
          f"{'blocks svd better':>18s}")
    rows = {}
    for btype in ("mlp", "attention"):
        rmax = max(r for (bt, _, r) in agg if bt == btype)
        for r in range(1, rmax + 1):
            p = agg[(btype, "prune", r)]
            s = agg[(btype, "svd", r)]
            better = sum(1 for a, b in zip(p, s) if b < a)
            rows[f"{btype}|{r}"] = dict(prune=st.mean(p), svd=st.mean(s),
                                        ratio=st.mean(s) / st.mean(p), svd_better=better, n=len(p))
            print(f"  {btype:10s} {r:4d} {st.mean(p):7.4f} {st.mean(s):7.4f} "
                  f"{st.mean(s)/st.mean(p):9.2f} {better:10d}/{len(p)}")
    # the pilot the chapter cites
    p22 = load(P22)
    a1 = p22["aggregates_by_rung"]["1"]
    print(f"\n  probe 22 (pilot, build {p22['build_hash'][:12]}…), rung 1 executed wins: "
          f"attention prune {a1['attention']['executed']['wins']['prune']}/24, "
          f"mlp prune {a1['mlp']['executed']['wins']['prune']}/24")
    a3 = p22["aggregates_by_rung"].get("3", {})
    if a3:
        print(f"  probe 22 rung 3 executed wins: attention prune "
              f"{a3['attention']['executed']['wins']['prune']}/24, svd "
              f"{a3['attention']['executed']['wins']['svd']}/24")
    return dict(rows=rows, p22_build=p22["build_hash"], p22_rung1=a1)


# ----------------------------------------------------------------------------- D
def part_d():
    sec("D  calibration acceptance recount (probe 19, gate/up extended)")
    d = load(P19)
    pm = d["per_module"]
    print(f"  scope: {d['scope_note'][:160]}…")
    print(f"\n  {'space':20s} {'rank':>5s} {'res@128':>9s} {'res@256':>9s} {'change':>7s} {'frob':>6s} {'pass':>5s}")
    vals, mlp_in, frobs = [], [], []
    for k, v in pm.items():
        s = {x["n_windows"]: x for x in v["steps"]}
        r256, r128 = s[256], s[128]
        chg = abs(r256["svd_rel_residual"] - r128["svd_rel_residual"]) / r256["svd_rel_residual"] * 100
        ok = chg < 3.0
        frob = r256["rel_frob_vs_half"] * 100
        vals.append((k, chg, ok))
        frobs.append(frob)
        if "mlp_input" in k:
            mlp_in.append(chg)
        print(f"  {k:20s} {r256['svd_rank']:5d} {r128['svd_rel_residual']:9.5f} "
              f"{r256['svd_rel_residual']:9.5f} {chg:6.2f}% {frob:5.2f}% {str(ok):>5s}")
    npass = sum(1 for _, _, ok in vals if ok)
    rng = [c for _, c, ok in vals if ok]
    print(f"\n  measured pairs {len(vals)} | pass {npass} | passing range {min(rng):.2f}-{max(rng):.2f}% "
          f"| exceptions {[k for k, c, ok in vals if not ok]}")
    print(f"  MLP-input spaces {[round(x,2) for x in mlp_in]} | Frobenius 128->256 "
          f"{min(frobs):.2f}-{max(frobs):.2f}% (all >= 1%)")
    print(f"  chapter: 11 of 12, 0.19-2.76%, L23.o_input 7.03%, mlp_input 0.83-2.76%")
    return dict(n=len(vals), npass=npass, passing_range=[min(rng), max(rng)],
                exceptions=[k for k, c, ok in vals if not ok], mlp_input=mlp_in,
                frob_range=[min(frobs), max(frobs)])


# ----------------------------------------------------------------------------- E
def part_e():
    sec("E  materiality floors (KL-vs-MAC slope, fitness split, per budget)")
    out = {}
    print(f"  {'target':>7s} {'slope KL/pp':>12s} {'r2':>6s} {'floor 0.05pp':>13s} {'band 0.50pp':>12s}")
    for t in ("010", "020", "030"):
        d = load(REM / f"probe_slope_t{t}_v4.json")
        out[d["target"]] = dict(slope=d["local_slope_kl_per_pp"], floor=d["kl_at_band_width_0.05pp"],
                                band=d["kl_at_band_width_0.50pp"], r2=d["local_fit_r2"],
                                build=d["build_hash"])
        print(f"  {d['target']*100:6.0f}% {d['local_slope_kl_per_pp']:12.5f} {d['local_fit_r2']:6.3f} "
              f"{d['kl_at_band_width_0.05pp']:13.6f} {d['kl_at_band_width_0.50pp']:12.5f}")
    print(f"  chapter §3.6.2: floors 0.0011 / 0.0020 / 0.0016 nats")
    return out


# ----------------------------------------------------------------------------- F
def part_f():
    sec("F  matching: replanned stored 0.20 pair, bounded equaliser")
    d = load(REM / "matching_replanned_smoke_v4.json")
    print(f"  build {d['build_hash'][:12]}…  margin {d['margin_fraction']} (0.05 pp)")
    for p in d["plans"]:
        print(f"  {p['arm']:14s} residual {p['residual_pp']:+.4f} pp -> {p['n_moves']} moves -> "
              f"adjusted {p['adjusted_residual_pp']:+.4f} pp  holds={p['adjusted_margin_holds']}")
    for pr in d["pairs"]:
        print(f"  pair t={pr['target']}: a={pr['a']['n_moves']} moves, b={pr['b']['n_moves']} moves, "
              f"matched={pr['matched']}, claim_allowed={pr.get('claim_allowed')}")
    first = d["plans"][0]
    print(f"  recorded per plan: adjustments={len(first['adjustments'])} n_moves={first['n_moves']} "
          f"max_adjustment_moves={first['max_adjustment_moves']}")
    return d


# ----------------------------------------------------------------------------- G
def part_g():
    sec("G  runtime arithmetic (re-timed 200-generation staged run)")
    d = load(RETIMED)
    h = d["timings"]["search_s"] / 3600
    ratio = 1_543_569_408 / 493_961_216
    print(f"  record build {d['build_hash'][:12]}… search_hash {d['search_hash'][:8]}… "
          f"generations {d['generations_run']} evals {d['n_unique_evals']}")
    print(f"  search_s {d['timings']['search_s']:.1f} s = {h:.4f} h   median eval {d['timings']['eval_median_s']:.3f} s")
    print(f"  36 searching runs x {h:.2f} h = {36*h:.1f} h  (chapter: ~112 h)")
    per15 = h * ratio
    print(f"  1.5B per-run estimate = {h:.2f} x {ratio:.4f} = {per15:.2f} h  (chapter: 'roughly nine hours each')")
    print(f"  total = {36*h + 3*per15:.1f} h  (chapter: about 140 h)")
    tr, pk = d["test"], d["peak_memory"]
    print(f"  test KL {tr['kl']:.5f}  PPL {tr['ppl']:.3f}  dense PPL {tr['dense_ppl']:.3f}  "
          f"windows {tr['n_windows']}  tokens {tr['n_tokens']}")
    print(f"  peak VRAM {pk['peak_vram_alloc_gb']:.2f} GB alloc / {pk['peak_vram_reserved_gb']:.2f} reserved; "
          f"host working set {pk['peak_working_set_gb']:.2f} GB")
    return dict(search_h=h, per15_h=per15, total_h=36 * h + 3 * per15, ratio=ratio,
                peak_vram=pk["peak_vram_alloc_gb"], peak_host=pk["peak_working_set_gb"])


# ----------------------------------------------------------------------------- H
def part_h():
    sec("H  per-window vectors: present, and their mean equals the aggregate")
    d = load(RETIMED)
    tr = d["test"]
    wk = tr.get("window_kl") or []
    print(f"  arrays: " + ", ".join(f"{k}={len(v)}" for k, v in tr.items() if isinstance(v, list)))
    if wk:
        mean_kl = sum(wk) / len(wk)
        print(f"  mean(window_kl) {mean_kl:.12f}  aggregate kl {tr['kl']:.12f}  "
              f"abs diff {abs(mean_kl-tr['kl']):.2e}")
        nll = tr["window_nll"]
        print(f"  mean(window_nll) {sum(nll)/len(nll):.8f}  log(ppl) {math.log(tr['ppl']):.8f}")
    return dict(n_windows=len(wk), mean_kl=sum(wk) / len(wk) if wk else None, kl=tr["kl"])


# ----------------------------------------------------------------------------- I
def part_i():
    sec("I  record provenance: does every record carry a code revision?")
    fs = sorted((REPO / "outputs/results").rglob("*.json"))
    have, miss = [], []
    for f in fs:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        commit = (d.get("provenance") or {}).get("commit") if isinstance(d.get("provenance"), dict) else None
        (have if commit else miss).append(f.relative_to(REPO).as_posix())
    print(f"  result files {len(have)+len(miss)} | with provenance.commit {len(have)} | without {len(miss)}")
    print(f"  with: {have}")
    print(f"  the re-timed record the runtime is quoted from: "
          f"{'has' if any('retimed' in m for m in have) else 'has NO'} commit field")
    return dict(with_commit=have, without_commit=len(miss))


# ----------------------------------------------------------------------------- J
def part_j():
    sec("J  power of the declared decision rule (2-SE effect, conjunction x intersection)")
    def phi(z):
        return 0.5 * (1 + math.erf(z / math.sqrt(2)))
    rows = []
    for dz in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        p1 = 1 - phi(1.96 - dz)
        conj = p1 ** 3
        both = conj ** 2
        rows.append((dz, p1, conj, both))
        print(f"  Delta/SE {dz:4.1f} | per seed {p1:5.3f} | all three seeds {conj:5.3f} | "
              f"x both comparators {both:5.4f}")
    print("\n  chapter §3.6.5 states the 2-SE conjunction (0.14) only; the confirmatory sentence is"
          "\n  'beats both comparators', whose power at 2 SE is the last column (~0.02).")
    return dict(rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/audit/probes/out/probe_ch3_reaudit.json")
    args = ap.parse_args(argv)
    res = {
        "probe": "chapter3 defensibility re-audit",
        "object": "docs/misc/CSC198_Chapter3_Working_Final_v2.docx",
        "reference": "docs/audit/chapter3/chapter3_defensibility_audit_2026-12-14.md",
        "database": DB.name,
        "build_hash": load(DB / "manifest.json")["build_hash"],
        "A_macs": part_a(),
        "B_ladder": part_b(),
        "C_block_errors": part_c(),
        "D_calibration": part_d(),
        "E_floors": part_e(),
        "F_matching": {k: v for k, v in part_f().items() if k != "plans"},
        "G_runtime": part_g(),
        "H_per_window": part_h(),
        "I_provenance": part_i(),
        "J_power": part_j(),
    }
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
