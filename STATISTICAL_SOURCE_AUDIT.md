# Statistical source audit for Chapter 3

**16 December 2026 · Review copy.** This ledger supports the [methodology audit](STATISTICAL_METHODOLOGY_AUDIT.md) and [analysis recommendation](STATISTICAL_ANALYSIS_RECOMMENDATION.md). The study's rules come from the project. The papers establish specific methods or precedents. None certifies this grid's power, its MAC thresholds or the validity of treating a single corpus as stationary.

## Which document governs this review?

I used the [working DOCX](docs/HaganasSerateVillanueva_Thesis.docx) as the most recent Chapter 3 and compared the [submitted PDF](docs/submissions/Chapter3.pdf). Their SHA-256 prefixes are `8B71AE68131BE773` and `3060EF70DEE81715`. Code locations refer to `8b17b64`. DOCX numbers below are zero-based positions in document order among all WordprocessingML `w:p` elements of `word/document.xml`, including table cells and empty paragraphs. Section numbers and equation numbers are human-readable locators. The PDF is a distinct version. Neither has been edited.

## Local evidence and conflicting statements

| ID | Claim and exact evidence | Location and consequence |
|---|---|---|
| L1 | “lower test KL divergence than OBS-only search and the fixed hybrid rule” (hyphen normalized) | [Chapter 1](docs/submissions/HaganasSerateVillanueva_Chapter1.pdf) §1.3.1, p. 1–2, and objective 4 on p. 1–3. DOCX §§3.1, 3.6.2 and 3.6.5, ¶4, 396, 442. This narrower decision sits inside the full comparator table. |
| L2 | “the four searching conditions run with three seeds at each budget (36 runs)” | ¶397, Tables 3.6–3.7. Compare [AGENTS.md](AGENTS.md), Model and budget, “out of the thesis matrix”, and [R02–R05](docs/vault/decisions/decision_matrix/01_RESEARCH_FORMULATION.md). R05 is proposed. R03 mentions a fixed-operator arm absent from Table 3.7. [B10](docs/vault/decisions/decision_matrix/11_BASELINES_AND_STATISTICS.md) records withdrawal of Friedman and outstanding ratification. |
| L3 | “from one recorded permutation” and “read only during the final evaluation” | ¶21, 97 versus ¶98, 126–128, 449. [Split builder](src/evohybrid/adapters/qwen.py#L102) permutes train and takes ordered test indices. [Stages](src/evohybrid/stages.py#L34) verify the 64-window prefix, disjoint extension and unchanged test. Pilot evidence D1 and D3 below shows prior test use. |
| L4 | “for every measured matrix and input space” versus “11 of the 12” | ¶130–131 and Table 3.1 ¶23. Compare ¶138–151 and ¶182 on the damped objective and separate diagnostic. A stability check and an executed block error serve different purposes. |
| L5 | “this is cost-neutral” and “the same allocation” | ¶254, 393. Compare ¶156, 180, 250, 259 and [search code](src/evohybrid/algorithm.py#L643), especially `random_search_staged` lines 790–854 and `run` lines 1068–1105. Initialization depends on the allowed operators. Random mutates the fixed base and records best screening fitness. |
| L6 | “KL is monotone in compression” and “no sequence of at most K moves” | ¶400–405, Eqs. 3.3 and 3.10. [Matching](src/evohybrid/matching.py#L57) lines 57–72, 92–163 and 165–208 implement rounding, greedy choice and stopping. Failure of a path does not prove infeasibility. See E17 and D2. |
| L7 | “Primary; lower is better” versus “secondary quality metric” | Table 3.8 ¶415–417 versus ¶453–455, Eq. 3.13. ¶413 also suggests a second division. [Evaluator](src/evohybrid/evaluate.py#L71) lines 71–109 and [test](tests/test_housekeeping.py#L97) show that production `window_kl` and `window_nll` already contain means. |
| L8 | “about 0.0048 nats”, “about 0.009 nats”, “about 14% of the time” | ¶398, 449–452. Eqs. 3.11–3.12 specify the paired mean. D1 and D4 separate independent sampling, dependence and joint decisions. |
| L9 | “five and ten windows” versus “five and twenty windows” | ¶449 versus PDF §3.6.5, Interval estimation, and [V14–V15](docs/vault/decisions/decision_matrix/10_EVALUATION.md). Ten is already primary. PDF Decision rule uses “smallest effect of interest” and “calibration data”, while ¶451 calls this a materiality floor measured on fitness. D2 supports the latter provenance. |
| L10 | “Holm adjustment across the three budgets” and “answered negatively” | ¶452. ¶490 and 500 limit conclusions about seeds and equivalence. No algorithm there constructs a null distribution or says which three hypotheses enter Holm. E9–E11 supply ingredients. The proposed composition is D5. |
| L11 | “the same precision, so rounding noise is shared” | ¶488, Table 3.9. Also check ¶466, 470, 480, 482 and ¶458, 503 for the scope of limitations. Shared precision does not force identical numerical errors. D3 gives an implementation check only. |
| L12 | `if args.test_finalists:` and `for h in hybrids:` | [Runner](src/evohybrid/experiments.py#L128) lines 128–211, [matching CLI](src/evohybrid/matching.py#L282) lines 282–375. Test metrics are optional. The matching loop spans all hybrid seeds, sets up a hybrid problem and writes adjusted tests separately. Check each arm's legal moves. |
| L13 | `adjustment` versus `adjustments`, `per_type` and `attention_share_shift` | [Plan](src/evohybrid/matching.py#L189) lines 189–240 stores only the first move in the singular field. [Serialization](src/evohybrid/algorithm.py#L877) lines 877–955 and `per_type` lines 183–205 define the original map and retained-cost denominator. Reconstruct the adjusted map from the complete plan. |
| L14 | `n_test` = 146 and `budget_band_delta` = 0.005 | [0.5B probe configuration](configs/qwen05_probe.json), [1.5B configuration](configs/qwen15_probe.json), §§3.2–3.5, Tables 3.2–3.6. Geometry, head, context, ladder and seed set are study choices. |

## External evidence by claim

Each quotation is a short passage, with PDF line wrapping and typographic ligatures normalized. The final column distinguishes direct support from a proposed adaptation. A reference to an abstract supports only the quoted proposition. Theoretical arguments below also state their conditions.

| ID and source | Location and exact supporting passage | Relevance and limit |
|---|---|---|
| E1 · [Koehn, EMNLP 2004](https://aclanthology.org/W04-3250/) | §6, Paired Bootstrap Resampling. “For each set, we compute the evaluation metric score for both systems.” | Shared evaluation indices preserve pairing. His sentence sampling supplies no justification for independent consecutive windows. |
| E2 · [Künsch, Annals of Statistics 1989](https://doi.org/10.1214/aos/1176347265) | Abstract, also [indexed here](https://openalex.org/works/W2047694274). “the observations form a general stationary sequence” | Foundational extension to dependent data. The abstract's growing-block, vanishing-fraction consistency discussion concerns the jackknife. It does not establish finite-sample percentile coverage or prescribe circular wrapping. |
| E3 · [Romano & Wolf, Econometrica 2005](https://www.ssc.wisc.edu/~bhansen/718/RomanoWolf2005.pdf#page=40) | Appendix B, Bootstraps B.2–B.3. “the sequence is truncated at length T” | B.3 explicitly gives uniform starts on the extended series, fixed block size, concatenation and truncation. B.2 gives the noncircular comparison. The paper attributes the circular construction to Politis and Romano (1992). |
| E4 · [Politis, Statistical Science 2003](https://math.ucsd.edu/~politis/impactBOOT.pdf#page=7) | Review paragraph on early block resampling, p. 7 of linked manuscript. “having a geometric distribution with mean b” | The stationary bootstrap randomizes length. It retains a stationarity assumption. |
| E5 · [Hall, Horowitz & Jing, Biometrika 1995](https://doi.org/10.1093/biomet/82.3.561) | Summary, p. 561. “optimal block size depends significantly on context” | Variance and distribution estimation have different targets and asymptotic rates. A variance-optimal plug-in length need not calibrate a tail. |
| E6 · [Patton, Politis & White, Econometric Reviews 2009](https://public.econ.duke.edu/~ap172/Patton_Politis_White_2009.pdf) | Abstract and §1, items 3–5. “A correction on the optimal block size algorithms of Politis and White (2004) is given” | Use the corrected selector, particularly its stationary-bootstrap constant, for sensitivity. No numerical choice for this stream follows from the correction. |
| E7 · [Diebold & Mariano, JBES 1995](https://users.ssc.wisc.edu/~behansen/718/DieboldMariano1995.pdf#page=2) | p. 254, paragraph introducing the asymptotic distribution. “If the loss-differential series is covariance stationary and short memory” | Analyze the mean of the ordered loss differences under appropriate limit conditions. No forecasting horizon fixes a lag here. |
| E8 · [Newey & West, Econometrica 1987](https://users.ssc.wisc.edu/~behansen/718/NeweyWest1987.pdf) | Paragraph following the weighted estimator, search for “modified Bartlett weights are used to smooth the sample autocovariance function” | Supports the long-run variance calculation. The bandwidth of nine lags is a local choice for comparison with ten-window blocks. |
| E9 · [Graham, Mathur & Baldwin, WMT 2014](https://aclanthology.org/W14-3333.pdf#page=3) | Discussion of the shift method beside Figs. 3–4. “the same shape but a different mean” | Explicit distinction between a null shift and a bootstrap confidence interval. The recommendation centers a circular sample mean and uses a lower tail. The paper does not validate that extension for WikiText. |
| E10 · [Berger & Hsu, Statistical Science 1996](https://www.public.asu.edu/~rlberge1/papers/statsci96.pdf#page=6) | §3, Theorem 1 discussion, p. 288. “Theorem 1 asserts that the IUT is level-α.” | The general intersection–union result needs valid component tests. D5 supplies the argument for the six-component application. |
| E11 · [Holm, Scandinavian Journal of Statistics 1979](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf) | Abstract, p. 65, and Scheme 1. “protection against error of the first kind for any combination of true hypotheses” | Use ordered significance levels and stop at the first failure. Dependence between budgets is allowed. Invalid input p-values remain a problem. |
| E12 · [Shao & Politis, JRSS B 2013](https://publish.illinois.edu/xshao/files/2012/11/ShaoPolitisJRSS.pdf) | Summary, p. 1 of linked manuscript. “the calibrated confidence sets tend to have smaller coverage errors than the uncalibrated counterparts” | Motivates checking the effect of a non-negligible block fraction. Their moving-block calibration is not a ready-made critical value for this circular percentile procedure. |
| E13 · [Sellam et al., The MultiBERTs, ICLR 2022](https://openreview.net/pdf?id=K0E_F0gFDgA) | Multi-Bootstrap introduction, paired and unpaired designs, Appendix B pp. 17 ff. “the combined randomness from the seeds and test set” | A direct ML precedent for crossed sampling and shared examples. Here the example axis is ordered and the seed axis has only three levels. |
| E14 · [Owen & Eckles, Annals of Applied Statistics 2012](https://doi.org/10.1214/12-AOAS547) | Abstract, opening sentence. “large multifactor crossed random effects data sets” | Supports the distinction between crossed and nested observations. The sample-size and serial structure preclude importing large-array guarantees. |
| E15 · [Campelo & Wanner, Journal of Heuristics 2020](https://link.springer.com/article/10.1007/s10732-020-09454-w) | Abstract, last sentence. “the total required number of runs subject to a desired accuracy in the estimation of paired differences” | Stochastic optimization distinguishes problem instances from runs. Three chosen budgets on one model do not sample three independent tasks. |
| E16 · [Card et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.745/) | Abstract. “underpowered experiments are common in the NLP literature” | Motivation for design-specific sensitivity calculations. The numerical power here comes from D4. |
| E17 · [Sieberling et al., EvoPress, ICML 2025](https://proceedings.mlr.press/v267/sieberling25a.html) | Abstract. “pruning a model further may even significantly recover performance” | Counterexample to universal monotonicity. It motivates caution about additive layer importance and slope-based attribution. |
| E18 · [Frantar & Alistarh, SparseGPT, ICML 2023](https://proceedings.mlr.press/v202/frantar23a/frantar23a.pdf#page=12) | Sensitivity to Random Seeds, PDF p. 12. “different random seeds for data sampling” | Varying calibration data is a distinct experiment. Search seeds here leave the database fixed. |
| E19 · [Wang et al., SVD-LLM, ICLR 2025](https://openreview.net/notes/edits/attachment?id=wNkKVyFr5s&name=pdf) | Abstract, p. 1. “a truncation-aware data whitening strategy” | Establishes the method context. It supplies no cutoff for meaningful held-out KL and no guarantee for the project's whitening-only variant. |
| E20 · [Silva et al., PROPOR 2026](https://aclanthology.org/2026.propor-1.108.pdf#page=3) | §3.2.1. “The final perplexity is reported as the exponential of the mean loss across all segments.” | A compression evaluation precedent. The identity for equal-length windows follows directly from L7. |
| E21 · [Demšar, JMLR 2006](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf) | Discussion of sources of variance, paragraph beginning “In our task”. “differences in performance over (independent) data sets” | The multiple-dataset rank comparison has different units. Adjacent pieces of this stream cannot be substituted for independent datasets. |
| E22 · [Lakens, Social Psychological and Personality Science 2017](https://doi.org/10.1177/1948550617697177) | [Abstract](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/). “an upper and lower equivalence bound is specified based on the smallest effect size of interest” | Equivalence requires a substantively justified margin. The residual-cost floor has a different purpose. |
| E23 · [Feng et al., UAI 2022](https://proceedings.mlr.press/v180/feng22a.html) | Abstract. “repeatedly test modifications on the same dataset and protect against overfitting” | The paper studies specific safeguards. Earlier pilots justify disclosure, not a claim that the final optimizer read test or a retroactive correction. |
| E24 · [Agarwal et al., NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) | Abstract. “a small number of runs per task, exacerbating the statistical uncertainty in point estimates” | Useful warning for few-run evaluation. Its multi-task aggregation cannot produce independent tasks here. |

## Recalculations and derivations

### D1 · Archived dependence and resolution

[Probe 25 JSON](docs/audit/probes/out/probe_25_test_protocol.json), `test_stream_tokens`, `protocols.stream_2048` and `results.*.stream_2048.per_window_kl`. This is build `5f62dc21…`, before the current ladder. These arrays are sums. [Probe 365](docs/audit/probes/probe_statistics_365.py#L134) divides by 2,047, runs the independent comparison in B′ and calculates inflation in C. Its `acf1..5` actually uses lags (1,2,3,5,10) as if consecutive, truncating the weighted sum at five terms. The empirical block loop there covers only flat versus staged. See also the [prior verification](docs/audit/chapter3_final_verification_2026-12-14.md#L115). The following independent reconstruction measures all three contrasts directly, with the same draws across columns. It does not estimate final-grid effects.

```python
import json, math
from pathlib import Path
import numpy as np

a = json.loads(Path("docs/audit/probes/out/probe_25_test_protocol.json").read_text())
names = ("fixed_rule_20", "searched_flat_20", "searched_staged_20")
x = np.array([a["results"][k]["stream_2048"]["per_window_kl"]
              for k in names], dtype=float).T / 2047
n = len(x)
assert n == 146
d = x[:, [0, 0, 1]] - x[:, [1, 2, 2]]
z = d - d.mean(0)
g = np.array([(z[k:] * z[:n-k]).sum(0) / n for k in range(11)])
print("iid, acf, HAC", d.std(0, ddof=1) / np.sqrt(n), g / g[0],
      np.sqrt((g[0] + 2 * (1 - np.arange(1, 10)/10) @ g[1:10]) / n))
for b in (1, 5, 10, 20):
    starts = np.random.default_rng(0).integers(n, size=(10000, math.ceil(n/b), 1))
    ix = ((starts + np.arange(b)) % n).reshape(10000, -1)[:, :n]
    y = d[ix].mean(axis=1)
    print(b, y.std(0, ddof=1), np.diff(np.quantile(y, [.025, .975], axis=0), axis=0))
    if b == 10:
        print(np.corrcoef(y.T))
```

### D2 · Fitness slopes

[Probe code](docs/audit/probes/probe_mac_tolerance_slope.py#L67), lines 67–75 and 87–170, and v4 files for [10%](docs/audit/chapter3_remediation_2026-12-14/probe_slope_t010_v4.json), [20%](docs/audit/chapter3_remediation_2026-12-14/probe_slope_t020_v4.json) and [30%](docs/audit/chapter3_remediation_2026-12-14/probe_slope_t030_v4.json). The 16 local perturbations per budget use a fixed-rule base, one or two pruning changes in MLP blocks and the screening sample. Both signs are used. The data include points outside the band. The fit excludes dense, base and all-MLP rows. Recomputed values agree with the stored fields.

```python
import json
from pathlib import Path
import numpy as np

for path in sorted(Path("docs/audit/chapter3_remediation_2026-12-14").glob("probe_slope_t*_v4.json")):
    a = json.loads(path.read_text())
    x, y = np.array([(100*r["reduction"], r["kl"]) for r in a["rows"]
                     if r["tag"].startswith("k")]).T
    slope = np.polyfit(x, y, 1)[0]
    assert len(x) == 16 and np.isclose(.05*slope, a["kl_at_band_width_0.05pp"])
    print(a["target"], slope, np.corrcoef(x, y)[0, 1]**2, .05*slope)
```

### D3 · Compute and protocol

[Staged retiming](docs/audit/chapter3_remediation_2026-12-14/staged_retime_summary.json), `timings.search_s`, reports 11,248.56 s at one target and seed. [Evaluation memory check](docs/audit/chapter3_remediation_2026-12-14/test_peak_vram_before_after.json), `after` and `metrics_unchanged`, gives 5.825 GB allocated, 6.311 GB reserved and dense PPL 13.0762555 on that protocol. These are observations on one setup. They neither certify every run under 8 GB nor establish a universal PPL. In D1, 299,078 stream tokens minus 146 × 2,048 gives a tail of 70. A further 146 next-token transitions are unavailable under the window convention, giving 298,862 scored positions.

### D4 · Power and minimum differences

These are direct calculations. For an approximately normal estimate with mean $-\delta$ and known error $s$, $P(\hat\Delta<-zs)=\Phi(\delta/s-z)$. Invert at 0.80 for one component or at $0.80^{1/m}$ for $m$ identical independent components. This computes favorable directional power. [Probe 365](docs/audit/probes/probe_statistics_365.py#L92) includes the unfavorable tail in its two-sided calculation. At two SE the numerical difference is small. Without independence, the lower bound follows by applying the union bound to the complements. The upper bound follows by containment. With three signs under independent fair flips the favorable extreme has probability $1/2^3$. For three independent successes, the illustrative exact one-sided 95% binomial lower bound solves $p^3=0.05$.

### D5 · Testing logic and thresholds

E9–E11 support separate parts of the rule. The following composition is proposed here. Under a budget null, at least one elementary null $j$ holds. Then $\Pr(\max_k p_k\le u)\le\Pr(p_j\le u)\le u$ if component p-values are valid. Holm across the three maxima follows. Requiring additional percentile, sign and point-estimate gates can only remove wins from a fixed rejection set. None of this repairs miscalibration or proves a true difference beyond the floor. The family, one-sided 0.025 level, treatment of missing comparisons and extra reporting checks are analysis choices for review.

### D6 · Synthetic coverage stress test

A separate calculation used NumPy 2.5.4. For each length, the 5,000 simulated series share a bank of 10,000 resampling index vectors. Each series has independent innovations, a stationary normal start, unit marginal variance and true mean zero. The two autocorrelation settings share innovations. Coverage and false favorable calls refer to one unadjusted percentile interval. Monte Carlo SE near 89% coverage is about 0.0044 conditional on the index bank. The experiment neither estimates WikiText coverage nor tests the whole decision procedure.

```python
import numpy as np

n = 146
rng = np.random.default_rng(483)
e = rng.standard_normal((5000, n))
for b in (5, 10, 20):
    starts = rng.integers(n, size=(10000, (n+b-1)//b, 1))
    ix = ((starts + np.arange(b)) % n).reshape(10000, -1)[:, :n]
    weights = np.array([np.bincount(row, minlength=n) for row in ix]) / n
    for rho in (0., .5):
        x = e.copy()
        for t in range(1, n):
            x[:, t] = rho*x[:, t-1] + np.sqrt(1-rho**2)*e[:, t]
        q = np.vstack([np.quantile(part @ weights.T, [.025, .975], axis=1).T
                       for part in np.split(x, 20)])
        print(b, rho, ((q[:, 0] <= 0) & (q[:, 1] >= 0)).mean(), (q[:, 1] < 0).mean())
```

### D7 · Full decision under synthetic shared errors

This additional test replays the proposed centered p-values, Holm ordering, sign and percentile gates and both mean floors. It assumes all slots are eligible. Each of 2,000 trials per setting contains 18 ordered Gaussian contrast series. Their common true SE is .00792288 (D1 magnitude only). The innovation correlation $q$ applies across all 18 columns. Lag-one autocorrelation is $\rho$. Reusing the innovations and the same 10,000 index draws across scenarios reduces Monte Carlo differences. Offsets are measured in true SEs.

The all-null scenario sets every effect to zero. The boundary scenario sets fixed-rule seed 0 to zero in **each** budget and shifts the other five effects per budget to −6 SE. All three budget nulls therefore hold. The alternative scenarios shift every effect by the same amount. This stylized correlation structure deliberately spans different degrees of common text variation. It is neither an estimated covariance matrix nor a generative model of the optimizer.

| Lag $\rho$ | Common $q$ | Any win under all-null | Any win under boundary null | Any win at −2 SE | Any win at −3 SE | Any win at −4 SE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .5 | 0/2000 | 83/2000 | 300/2000 | 1126/2000 | 1846/2000 |
| .5 | 0 | 0/2000 | 146/2000 | 61/2000 | 1215/2000 | 1987/2000 |
| .5 | .5 | 1/2000 | 123/2000 | 419/2000 | 1286/2000 | 1902/2000 |
| .5 | .9 | 27/2000 | 89/2000 | 717/2000 | 1437/2000 | 1905/2000 |

The largest observed false-win frequency is 7.30%, with conditional Monte Carlo SE about 0.58 percentage points. Zero occurrences do not imply zero probability. These results demonstrate a counterexample to assuming nominal calibration, not a prediction of study power. The code prints any-budget and 20%-budget counts. To avoid recomputing resamples under each shift, it partitions centered errors at the necessary order statistics. For $B=10{,}000$, the plus-one p-value passes the three step cutoffs with at most 82, 124 and 249 lower-tail draws. The first 50 trials at $\rho=q=.5$ were checked against direct p-value counting and the recommendation's decision function across all five scenarios.

```python
import numpy as np
n, B, N = 146, 10000, 2000
starts = np.random.default_rng(365).integers(n, size=(B, 15, 1))
ix = ((starts + np.arange(10)) % n).reshape(B, -1)[:, :n]
w = np.array([np.bincount(row, minlength=n) for row in ix]) / n
f = np.array([.0010962150722038416, .0020419332662928494, .0015762345112694644])
s = .00792288
k = np.array([82, 124, 249, 9749, 9750])
for rho, q in [(0., .5), (.5, 0.), (.5, .5), (.5, .9)]:
    rng = np.random.default_rng(1603)
    m, u, thresholds = [], [], []
    lags = np.arange(1, n)
    scale = n / np.sqrt(n + 2*((n-lags)*rho**lags).sum())
    for j in range(N//50):
        e = rng.standard_normal((50, 19, n))
        x = np.sqrt(q)*e[:, :1] + np.sqrt(1-q)*e[:, 1:]
        for t in range(1, n):
            x[:, :, t] = rho*x[:, :, t-1] + np.sqrt(1-rho**2)*x[:, :, t]
        x = x.reshape(-1, n)*scale
        avg = x.mean(1)
        y = (x-avg[:, None]) @ w.T
        y.partition(k, axis=1)
        m.append(avg)
        u.append(.975*y[:, 9749] + .025*y[:, 9750])
        thresholds.append(y[:, k[:3]])
    mean = np.concatenate(m).reshape(N, 3, 2, 3)
    upper = np.concatenate(u).reshape(mean.shape)
    cuts = np.concatenate(thresholds).reshape(*mean.shape, 3)
    for a in (0, 2, 3, 4, "boundary"):
        effect = np.full_like(mean, 6 if a == "boundary" else a)
        if a == "boundary":
            effect[:, :, 0, 0] = 0
        d = mean - effect
        passes = (d[..., None] < cuts).all(axis=(2, 3))
        # For each cutoff, count budgets that meet it. Step down until failure.
        steps = np.logical_and.accumulate(passes.sum(1) >= [1, 2, 3], axis=1)
        holm = (passes & steps[:, None, :]).any(2)
        gate = ((d < 0) & (d + upper < 0)).all(axis=(2, 3))
        floor = (d.mean(3)*s < -f[:, None]).all(2)
        win = holm & gate & floor
        print(rho, q, a, win.any(1).sum(), win[:, 1].sum(), flush=True)
```

All calculations above run on CPU. They require no checkpoint loading. No final comparison or search-population estimate has been inferred from these sources.
