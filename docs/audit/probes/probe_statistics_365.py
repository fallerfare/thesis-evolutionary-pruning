"""Statistics audit for Chapter 3 section 3.6.5 (paired evaluation and decision rule).

Reads only artefacts already on disk -- no model, no GPU, no database -- and prints every
number quoted in ``docs/audit/statistics/statistics_365_audit.md``.

Inputs
------
``docs/audit/probes/out/probe_25_test_protocol.json``
    Four configurations evaluated on the adopted test protocol (146 windows x 2,048) *and*
    the retired one (40 x 512), with per-window KL and per-window NLL vectors.  Produced on
    build_hash 5f62dc21... (pre-F6 ladder), so the variance structure -- which is what this
    audit is about -- is what transfers; the absolute KLs do not.
``docs/audit/probes/out/probe_18_near_tied.json``
    The source of the quoted 4e-4 paired SE (one-rung population, 128 x 512 windows).

Run from the repository root:

    ./.venv/Scripts/python.exe docs/audit/probes/probe_statistics_365.py

Writes ``docs/audit/probes/out/probe_statistics_365.txt`` and prints the same text.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
P25 = ROOT / "docs/audit/probes/out/probe_25_test_protocol.json"
P18 = ROOT / "docs/audit/probes/out/probe_18_near_tied.json"
OUT = ROOT / "docs/audit/probes/out/probe_statistics_365.txt"

ARMS = ["dense", "fixed_rule_20", "searched_staged_20", "searched_flat_20"]
COMPRESSED = ARMS[1:]
BOOT = 10_000


def se(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / math.sqrt(x.size))


def boot(diffs, n=BOOT, seed=0, block=None):
    """Paired bootstrap over windows. block=None is i.i.d.; block=L is a circular
    moving-block bootstrap (the dependence-robust variant under test)."""
    d = np.asarray(diffs, float)
    rng = np.random.default_rng(seed)
    N = d.size
    out = np.empty(n)
    if block is None:
        for i in range(n):
            out[i] = rng.choice(d, size=N, replace=True).mean()
    else:
        nb = int(math.ceil(N / block))
        for i in range(n):
            starts = rng.integers(0, N, size=nb)
            idx = np.concatenate([(np.arange(s, s + block)) % N for s in starts])[:N]
            out[i] = d[idx].mean()
    return out


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of chi-square (scipy is not installed in this environment)."""
    a, z = df / 2.0, x / 2.0
    if z < a + 1:
        s = t = 1.0 / a
        for it in range(1, 10_000):
            s += z / (a + it)
            t *= z / (a + it)
            if abs(t) < 1e-14:
                break
        return 1.0 - s * math.exp(-z + a * math.log(z) - math.lgamma(a))
    b, c, d_, h = z + 1 - a, 1e300, 1.0 / (z + 1 - a), 1.0 / (z + 1 - a)
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2
        d_ = an * d_ + b
        d_ = 1e-300 if abs(d_) < 1e-300 else d_
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d_ = 1 / d_
        de = d_ * c
        h *= de
        if abs(de - 1) < 1e-14:
            break
    return math.exp(-z + a * math.log(z) - math.lgamma(a)) * h


def power(z: float) -> float:
    """Two-sided 95% test power for a normal mean at d/SE = z."""
    from statistics import NormalDist

    N = NormalDist()
    return N.cdf(z - 1.96) + N.cdf(-z - 1.96)


def main() -> int:
    d25 = json.loads(P25.read_text(encoding="utf-8"))
    d18 = json.loads(P18.read_text(encoding="utf-8"))
    L: list[str] = []
    say = L.append

    say(f"build_hash {d25['build_hash']}   db {d25['db']}")
    prot = d25["protocols"]
    say(f"protocols: " + ", ".join(f"{k}={v['windows']}x{v['context_len']}={v['tokens']:,}t"
                                  for k, v in prot.items()))

    V = {}
    for a in ARMS:
        r = d25["results"][a]["stream_2048"]
        V[a] = {k: np.asarray(r[k], float) for k in r if k.startswith("per_window")}
        V[a].update(kl=r["kl"], ppl=r["ppl"], n=r["n_windows"])

    say("\n== A. per-window integrity, stream_2048 (146 x 2048, 2047 scored/window) ==")
    for a in ARMS:
        kl = V[a]["per_window_kl"]
        say(f"{a:20s} n={kl.size} mean/2047={kl.mean()/2047:.6f} stored_kl={V[a]['kl']:.6f} "
            f"ppl={V[a]['ppl']:.4f} exp(mean nll)={math.exp(V[a]['per_window_nll_compressed'].mean()/2047):.4f} "
            f"match={abs(kl.mean()/2047 - V[a]['kl']) < 1e-12}")

    say("\n== B. marginal SE of mean per-window KL (nats/token) ==")
    for a in COMPRESSED:
        kl = V[a]["per_window_kl"] / 2047
        say(f"{a:20s} mean={kl.mean():.6f} sd={kl.std(ddof=1):.6f} SE(146 windows)={se(kl):.6f} "
            f"SE(40 windows)={se(kl[:40]):.6f}")
    say("-- retired 40x512 protocol, reproduced from probe_25 'current_40x512' --")
    for a in COMPRESSED:
        kl = np.asarray(d25["results"][a]["current_40x512"]["per_window_kl"], float) / 511
        say(f"{a:20s} mean={kl.mean():.6f} sd={kl.std(ddof=1):.6f} SE(40)={se(kl):.6f}")

    say("\n== B'. paired SE and interval, 146 x 2,048 ==")
    D = {}
    for x, y in (("fixed_rule_20", "searched_flat_20"),
                 ("fixed_rule_20", "searched_staged_20"),
                 ("searched_flat_20", "searched_staged_20")):
        diff = V[x]["per_window_kl"] / 2047 - V[y]["per_window_kl"] / 2047
        D[(x, y)] = diff
        b = boot(diff)
        lo, hi = np.percentile(b, [2.5, 97.5])
        say(f"{x:18s}-{y:18s} mean={diff.mean():+.6f} analyticSE={se(diff):.6f} "
            f"bootSE={b.std(ddof=1):.6f} 95%CI=[{lo:+.6f},{hi:+.6f}] width={hi-lo:.6f} "
            f"t={diff.mean()/se(diff):.1f} skew={((diff-diff.mean())**3).mean()/diff.std()**3:+.3f}")

    say("\n== C. serial dependence and the block bootstrap ==")
    for a in COMPRESSED:
        z = V[a]["per_window_kl"] / 2047
        z = z - z.mean()
        ac = [float((z[:-k] * z[k:]).sum() / (z * z).sum()) for k in (1, 2, 3, 5, 10)]
        say(f"{a:20s} acf lags1,2,3,5,10 = " + " ".join(f"{v:+.3f}" for v in ac))
    for (x, y), diff in D.items():
        z = diff - diff.mean()
        ac = [float((z[:-k] * z[k:]).sum() / (z * z).sum()) for k in (1, 2, 3, 5, 10)]

        def infl(b):
            return 1 + 2 * sum((1 - k / b) * ac[k - 1] for k in range(1, min(b, 6)))

        say(f"diff {x[:14]}-{y[:14]} acf1..5 = " + " ".join(f"{v:+.3f}" for v in ac)
            + "  inflation b=1,3,5,10: " + " ".join(f"{infl(b):.2f}" for b in (1, 3, 5, 10))
            + "  SEratio: " + " ".join(f"{math.sqrt(infl(b)):.2f}" for b in (1, 3, 5, 10)))
    for L_ in (1, 3, 5, 10, 20):
        b = boot(D[("searched_flat_20", "searched_staged_20")], 5_000,
                 block=None if L_ == 1 else L_)
        say(f"block L={L_:2d}: SE={b.std(ddof=1):.6f} "
            f"95%CI width={np.percentile(b,97.5)-np.percentile(b,2.5):.6f}")

    say("\n== D. segmentation: same pair at 584x512 vs 146x2048 ==")
    for proto, div in (("stream_512", 511), ("stream_2048", 2047)):
        a = np.asarray(d25["results"]["searched_flat_20"][proto]["per_window_kl"], float) / div
        b = np.asarray(d25["results"]["searched_staged_20"][proto]["per_window_kl"], float) / div
        diff = a - b
        z = diff - diff.mean()
        r1 = float((z[:-1] * z[1:]).sum() / (z * z).sum())
        s = se(diff)
        say(f"{proto:12s} n={diff.size:4d} mean={diff.mean():+.6f} pairedSE={s:.6f} "
            f"acf1={r1:+.3f} SE*sqrt(1+2acf1)={s*math.sqrt(1+2*r1):.6f} t={diff.mean()/s:.1f}")

    say("\n== E. resample-count stability (i.i.d., near-tied pair) ==")
    for n in (1_000, 10_000, 100_000):
        b = boot(D[("searched_flat_20", "searched_staged_20")], n)
        say(f"n={n:6d} CI=[{np.percentile(b,2.5):+.6f},{np.percentile(b,97.5):+.6f}] "
            f"width={np.percentile(b,97.5)-np.percentile(b,2.5):.6f}")

    say("\n== F. power of the 'all three seeds' conjunction ==")
    for z in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
        p = power(z)
        say(f"d/SE={z:>4}: per-seed={p:.3f} all-3 (independent)={p**3:.3f} "
            f"range=[{p:.3f},{p**3:.3f}] given shared windows")

    say("\n== G. Friedman across the three compressed arms, 146 windows as blocks ==")
    X = np.stack([V[a]["per_window_kl"] / 2047 for a in COMPRESSED], axis=1)
    ranks = np.apply_along_axis(lambda r: np.argsort(np.argsort(r)) + 1.0, 1, X)
    n, k = X.shape
    Q = 12 / (n * k * (k + 1)) * (ranks.sum(axis=0) ** 2).sum() - 3 * n * (k + 1)
    say(f"n={n} k={k} rank sums={ranks.sum(axis=0)} Q={Q:.2f} df={k-1} p={chi2_sf(Q, k-1):.2e}")
    say("  (descriptive only: independent-block null, serially dependent blocks)")

    say("\n== H. matched-MAC residuals against the frozen anchor (B08) ==")
    for a in COMPRESSED:
        w = d25["configurations"][a]["whole_realized"]
        say(f"{a:20s} whole={w*100:.4f}%  residual vs 20.0000% = {abs(w-0.20)*100:.4f} pp "
            f"= {abs(w-0.20)/0.0005:.1f}x the 0.05 pp margin")

    say("\n== I. the quoted 4e-4: what probe 18 actually measured ==")
    b = d18["budgets"]["65536"]
    say(f"n_windows={d18['n_windows']} context={d18['context_len']} tokens={d18['tokens']} "
        f"se_paired={b['se_of_paired_delta']:.7f} se_marginal={b['se_of_delta']:.5f} "
        f"mean|delta|={b['mean_abs_delta_true']:.6f} populations=parent+1-rung children")

    text = "\n".join(L) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
