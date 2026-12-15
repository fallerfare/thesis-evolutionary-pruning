"""6.3 analysis: protocol table, coverage/context deltas, paired intervals.

Reads `probe_25_test_protocol.json` and reports (a) the four configurations on the
three protocols, (b) the coverage delta at fixed context, (c) the context delta at
fixed coverage, (d) the marginal SE of each mean KL, and (e) a paired bootstrap of
the searched arms at each protocol — which is what decides whether the current
protocol can resolve an arm difference at all.

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/analyze_63.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

PROTOCOLS = ("current_40x512", "stream_512", "stream_2048")
BOOT = 20000


def per_token(res):
    """Per-window KL converted to nats/token (the aggregate divides by n*(L-1))."""
    L = int(res["context_len"])
    return np.array(res["per_window_kl"], dtype=float) / (L - 1)


def bootstrap(diffs, n=BOOT, seed=0):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(d, size=(n, d.size), replace=True).mean(axis=1)
    return {"mean": float(d.mean()),
            "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "se": float(d.std(ddof=1) / math.sqrt(d.size)),
            "p_staged_better": float((draws > 0).mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default="docs/audit/probes/out/probe_25_test_protocol.json")
    ap.add_argument("--out", default="outputs/results/f63_comparison.json")
    a = ap.parse_args(argv)
    d = json.load(open(a.src, encoding="utf-8"))
    res = d["results"]
    names = list(res)

    lines = ["| configuration | protocol | windows | tokens | KL | PPL | dense PPL |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name in names:
        for p in PROTOCOLS:
            r = res[name][p]
            lines.append(f"| {name} | {p} | {r['n_windows']} | {r['n_tokens']:,} | "
                         f"{r['kl']:.5f} | {r['ppl']:.3f} | {r['dense_ppl']:.3f} |")

    lines += ["", "**Coverage delta** (stream@512 − current 40×512, same context):", "",
              "| configuration | ΔKL | ΔKL % | ΔPPL | ΔPPL % |", "|---|---:|---:|---:|---:|"]
    cov = {}
    for name in names:
        cur, st = res[name]["current_40x512"], res[name]["stream_512"]
        dk, dp = st["kl"] - cur["kl"], st["ppl"] - cur["ppl"]
        cov[name] = {"dkl": dk, "dkl_pct": 100 * dk / st["kl"] if st["kl"] else None,
                     "dppl": dp, "dppl_pct": 100 * dp / st["ppl"]}
        lines.append(f"| {name} | {dk:+.5f} | {cov[name]['dkl_pct'] or 0:+.1f} | "
                     f"{dp:+.3f} | {cov[name]['dppl_pct']:+.1f} |")

    lines += ["", "**Context delta** (stream@2,048 − stream@512, same coverage):", "",
              "| configuration | ΔPPL | ΔPPL % | ΔKL (different estimand) |", "|---|---:|---:|---:|"]
    ctx = {}
    for name in names:
        st, w = res[name]["stream_512"], res[name]["stream_2048"]
        dp = w["ppl"] - st["ppl"]
        ctx[name] = {"dppl": dp, "dppl_pct": 100 * dp / st["ppl"],
                     "dkl": w["kl"] - st["kl"]}
        lines.append(f"| {name} | {dp:+.3f} | {ctx[name]['dppl_pct']:+.1f} | {ctx[name]['dkl']:+.5f} |")

    lines += ["", "**Marginal and paired resolution of the searched arms:**", "",
              "| protocol | mean KL staged | marginal SE | mean KL flat | flat − staged | 95 % CI | "
              "P(staged better) |", "|---|---:|---:|---:|---:|---|---:|"]
    paired = {}
    for p in PROTOCOLS:
        for name in names:
            if name.startswith("searched"):
                pass
        st, fl = per_token(res["searched_staged_20"][p]), per_token(res["searched_flat_20"][p])
        diffs = fl - st
        b = bootstrap(diffs)
        paired[p] = {**b, "marginal_se_staged": float(st.std(ddof=1) / math.sqrt(st.size)),
                     "n_windows": int(st.size)}
        lines.append(f"| {p} | {st.mean():.5f} | "
                     f"{paired[p]['marginal_se_staged']:.5f} | {fl.mean():.5f} | "
                     f"{b['mean']:+.5f} | [{b['ci95'][0]:+.5f}, {b['ci95'][1]:+.5f}] | "
                     f"{b['p_staged_better']:.3f} |")

    out = {"source": a.src, "protocols": {p: d["protocols"][p] for p in PROTOCOLS},
           "results": res, "configurations": d["configurations"],
           "coverage_delta": cov, "context_delta": ctx, "paired_searched": paired,
           "bootstrap_resamples": BOOT}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    Path(a.out).with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
