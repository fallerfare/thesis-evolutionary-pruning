# Statistical methodology audit of Chapter 3

**16 December 2026 · For review before manuscript edits**

The study can answer a precise question. On the same held-out text, at matched counted cost, do the three realized hybrid allocations consistently preserve the dense model's predictions better than both specified comparators? The current design can also describe which allocations the searches found. **It cannot establish the expected advantage of a fresh search over new corpora from three seeds on one stream.** Keep those two scopes separate throughout.

This audit covers §§3.1–3.7, both algorithms, Tables 3.1–3.9 and the statistical references in the [working Chapter 3](docs/HaganasSerateVillanueva_Thesis.docx). The [submitted PDF](docs/submissions/Chapter3.pdf) differs in consequential places. The [source audit](STATISTICAL_SOURCE_AUDIT.md) identifies versions, exact evidence, limitations and reproducible calculations. L denotes local evidence, E external literature and D a derivation or computation. The [recommendation](STATISTICAL_ANALYSIS_RECOMMENDATION.md) specifies the proposed procedure. Nothing here changes the design contract.

## Findings that affect the conclusion

| Priority | Finding | Consequence |
|---|---|---|
| Before analysis | §3.6.2 uses independent-window precision while §3.6.5 specifies blocks. The archived lag diagnostic also misindexes lags. | The quoted 0.009 is neither a block-based detection threshold nor an 80% minimum detectable difference. |
| Before analysis | A 95% percentile interval alone supplies no specified Holm input. The chapter alternates between beating both and beating a comparator somewhere. | Define the elementary null, direction, budget conjunction and family before opening final outcomes. |
| Before analysis | Model matching can change the allocation. The planner generates cross-seed pairs and the CLI builds a hybrid problem for all arms. | Validate arm restrictions, use the adjusted evaluation when applicable and join comparisons by declared seed. |
| Claim scope | The old probe and pilots used the held-out stream. Ten-window intervals can undercover even under simple stationary dependence. | Disclose pilot reuse. Distinguish the exact benchmark score from approximate inference to comparable text. |
| Claim scope | Three wins, a mean beyond a fitted floor and practical importance are distinct propositions. | Report each separately. The chapter's 14% calculation needs an independence qualification. |
| Reporting | Table 3.8 names two primary endpoints. §3.6.5 and Chapter 1 give KL priority. | Preserve both outcomes, with KL governing the declared decision and PPL reported even when unfavorable. |

## 1. How the rest of the chapter constrains §3.6

### Research design and cost (§§3.1–3.2)

The [Chapter 1 general objective](docs/submissions/HaganasSerateVillanueva_Chapter1.pdf) specifies KL against OBS-only search and the fixed rule. The project question also requires SVD-only, uniform and random comparisons and PPL. The broad evidence table and the narrow confirmatory claim can coexist. Do not infer superiority over every baseline from the two-comparator decision. The fixed rule differs in both operator assignment and level allocation. Hybrid versus OBS-only measures the effect of allowing a larger search space under a fixed procedure, including consequent changes in initialization, reachable allocations and mutations. Neither comparison estimates the causal effect of swapping a single block. [L1–L2, E17]

The primary matrix contains 36 searches and nine deterministic constructions, plus the dense reference. The working chapter adds four 1.5B configurations at 20%. The binding instructions keep 1.5B outside the thesis matrix. Separate any authorized one-budget, one-seed direction check from the 45, including in the compute total. At 20% the implied searched-block cuts differ, 27.61% on 0.5B versus 23.56% on 1.5B. Neither constitutes replication of the other. The 3.12-hour timing is one staged search. Multiplying it by 36 is a planning approximation given early stopping and cheaper random escalation. [L2, L14, D3]

Eqs. 3.1–3.3 correctly distinguish fixed head cost and searchable projections. Equal projection MACs do not equalize attention arithmetic. Pruning a query head can remove work that a factorization leaves in place. The claim in §3.2.2 that the operator contrast is unaffected holds only in the accounting metric. Keep weight-count identities restricted to the counted matrices and report measured resource use separately.

### Data and database (§§3.3–3.4)

- Table 3.1 implies a common permutation for all three splits. Only training windows are permuted. Screening reuses part of the mid-stage sample. The finalist block is disjoint from those samples but reused for selection across generations. All belong to fitness. The first 16 covariance windows are in-sample diagnostics. Never use their errors for ranking, inferential replication or post-hoc explanations of an operator win. [L3–L4, E18]
- The archived stream has 299,078 tokens. Its 146 complete contexts consume 299,008 inputs and score 298,862 positions. A 70-token remainder is omitted. Verify this again from the pinned tokenizer and manifest. “All complete windows” is the accurate wording. No cross-window context removes direct model-state carryover. Topic, title and article continuity can still correlate scores. [D1, D3]
- §3.3.1's test-only-at-final-evaluation statement conflicts with the prefix comparison, PPL check, dependence studies and archived test records. Pilot-informed design is different from optimizing chromosomes on test. Record which decisions used the stream and freeze remaining choices before the matrix. Do not claim a pristine independent confirmation. There is no justification for creating a fourth split within this review. [L3, E23]
- §3.3.3 requires every check below 3%, then reports 11/12 and a 7.03% exception. The universal criterion failed as written. Preserve the exception and identify any acceptance waiver. Twelve sampled pairs do not certify all matrices or both operators. A relative change in an SVD residual is neither an uncertainty estimate for KL nor a practical margin. The text also conflates a probe residual with the separately stored executed block diagnostic. [L4, E19]
- Write $E=W-\widehat W$. With $H=XX^\top/n+\lambda I$, $\|ES\|_F^2=\|EX\|_F^2/n+\lambda\|E\|_F^2$ for $SS^\top=H$. Thus discarded squared singular values describe the damped normalized objective before storage rounding. The raw Eq. 3.4 differs by scaling and damping. OBS compensation has the analogous regularized qualification. Greedy masks and local optimality cannot prove an ordering of whole-model KL. [L4, E17, E19]
- Integer SVD ranks make some same-type level exchanges only approximately neutral. Check actual costs after every operation. A probe's observed attention-share range is evidence of movement, not a mathematical envelope unless reachability was separately established. A total of two retained heads alone does not prove one retained in each KV group. Verify the retained identities before using that description. [L5, L14]

### Search and controls (§§3.5–3.6.1)

The pilot ranking rates used 512-token contexts. Equal token counts do not make 32 × 256 equivalent to 16 × 512. Label the 80/93/100% figures with the tested comparison, denominator and context. A perfect pilot count cannot guarantee correct ranking on the production schedule. Identify screening as the initialization criterion in Algorithm 2 and record the finalist score separately. A stagnation stop or a falling best-so-far curve cannot establish convergence.

Table 3.7's random control selects the best screen result. It draws mutations from the fixed starting allocation and escalates once. Evolution updates parents, uses repeated higher-fidelity decisions and can stop early. Equal nominal offspring counts need not yield equal unique evaluations or runtime. Show actual counts, fidelities and costs. This isolates a package of search choices. It cannot isolate parent selection alone. Do not compare random's screening history numerically against a finalist history as if identically scored. [L5, L12]

## 2. What the samples can estimate (§§3.6.2–3.6.5)

For a fixed budget, search outcome $s$ and comparator $c$, let $d_{sci}$ be hybrid minus comparator KL on window $i$. The finite benchmark difference $\hat\Delta_{sc}=\sum_i d_{sci}/146$ is observed completely. Equal window weights work because every window scores 2,047 positions. A bootstrap interval addresses sensitivity to drawing comparable stretches under a stochastic text model, conditional on the evaluated allocations. It cannot quantify variation in checkpoint, calibration, search or domain. If the sole population is the fixed test file, there is no missing-window sampling uncertainty.

Pairing keeps the same contexts, targets and dense teacher. At zero lag, $\mathrm{Var}(H-C)=\mathrm{Var}(H)+\mathrm{Var}(C)-2\mathrm{Cov}(H,C)$. The gain depends on covariance. For dependent windows the relevant variance is

$$
\mathrm{Var}(\bar d)=\frac1n\left[\gamma_0+2\sum_{k=1}^{n-1}(1-k/n)\gamma_k\right],
\qquad \gamma_k=\mathrm{Cov}(d_i,d_{i+k}).
$$

This assumes covariance stationarity. The paired series can be much less persistent than either arm. Report its ACF and long-run SE alongside the arm correlation. Neither 298,862 tokens nor 438 seed-window values count as independent replicates. The three allocations cross the same text. The fixed rule contributes a single vector, even when reused three times. [E1–E3, E7, E13–E15]

### Direct check of the pilot precision

The following are **design diagnostics from obsolete build 5f62dc21**, all at nominal 20%. These are neither matched final models nor estimates for the hybrid versus OBS-only comparison. D1 reproduces the calculation with 10,000 shared draws per length. Units are nats per scored position.

| Archived difference | Lag 1 | IID analytic SE | Circular SE, 5 | Circular SE, 10 | Circular SE, 20 | HAC SE, 9 lags |
|---|---:|---:|---:|---:|---:|---:|
| Fixed − flat | .473 | .004736 | .006934 | .007686 | .008406 | .007803 |
| Fixed − staged | .490 | .004797 | .007066 | .007923 | .008499 | .008032 |
| Flat − staged | .134 | .000920 | .001084 | .001078 | .000909 | .001050 |

The earlier script labels lags 1, 2, 3, 5, 10 as 1 through 5. For fixed minus staged the actual fourth lag is .154 and fifth .114. For flat minus staged the sixth is −.218. A hard cutoff at three is unsupported. Ten-window SEs range from 1.17 to 1.65 times the independent estimates. The descriptive equivalent $n_{\rm eff}=146(SE_{\rm iid}/SE_{\rm block})^2$ ranges from about 54 to 106 at length ten. These are variance ratios, never degrees of freedom. The two archived fixed-rule contrasts had bootstrap correlation .991. That illustrates shared data and models. It does not estimate correlation between final seeds.

Ten is a defensible predeclared compromise, with about 14.6 block lengths per stream. There are 146 possible circular starts at **every** length. At 20, draw eight blocks and trim the last to six observations. The small number of draws per series makes this a useful stress check with unstable variance. The near-tie plateau from five to ten does not extend uniformly to the other pairs. Keep five and twenty as sensitivities and label ten primary. No choice by significance. [L8–L9, E3–E6]

### Coverage can matter more than the number of resamples

D6 simulates 5,000 null series per setting. It uses a Gaussian AR(1) process with unit variance, which is a tractable stress case and makes no claim about the actual text distribution.

| Length | Coverage, independent | Coverage, lag 1 = .5 | Upper endpoint below zero, lag 1 = .5 |
|---|---:|---:|---:|
| 5 | 93.46% | 88.40% | 5.32% |
| 10 | 92.18% | 89.40% | 4.80% |
| 20 | 89.94% | 88.24% | 5.64% |

The nominal favorable tail is 2.5%. These departures occur even without a trend. More bootstrap draws reduce Monte Carlo noise while leaving finite-series bias. They do not show the actual grid's error rate. For the conjunction a least-favorable null can have one borderline component and five very strong effects, so unanimity alone cannot guarantee control. Treat all nominal inferential levels as approximate. A strict error-control claim would require separate calibration and review. [E10–E12]

## 3. Power, matching and interpretation

### Precision versus power

For an approximately normal paired estimate with true advantage $\delta>0$ and SE $s$, the favorable side of a two-sided 95% interval clears zero with probability $\Phi(\delta/s-1.96)$. The gap $1.96s$ gives roughly **50%** favorable power. At 80%, the single-component minimum detectable difference is $(1.96+0.842)s$. For the first Holm cutoff at one-sided .025/3 it becomes $(2.394+0.842)s$. These are planning approximations, ignoring selection, skew and cost gates. [D1, D4, E15–E16]

| D1 scale | Approximate 95% half-width | 80% single minimum | 80% single minimum at first Holm cutoff |
|---|---:|---:|---:|
| Fixed − staged, ten windows | .01553 | .02220 | .02564 |
| Flat − staged, ten windows | .00211 | .00302 | .00349 |

At constant long-run variance, the single-test planning count is $n_{\rm req}\approx146(2.802s/\delta)^2$. At $s=.007923$ a .010 effect would require about 720 comparable windows. That many are unavailable under this protocol. Shortening contexts would change the estimand. A slope-derived floor below these values does not imply it can be reliably detected. The 10% budget may be difficult, but a single historical 20% pair cannot rank budget-specific power.

At two SE, $p=.516$ for one favorable interval. For independent, equally strong components $p^3=.137$ and $p^6=.0189$ before Holm or materiality. At the first Holm cutoff $p=.347$, giving .0417 and .00174 under the same simplifying assumptions. For general dependence,

$$
\max(0,\textstyle\sum_j p_j-m+1)\le P(\text{all }m)\le\min_j p_j.
$$

The independent product is neither a general bound nor the actual power. For three .516 events the admissible range is 0 to .516. Perfectly shared errors can bring it near the upper end. With equal independent components the nominal 80% minimum grows to 3.42 SE for three and 3.75 SE for six before Holm. Only a joint simulation can address heterogeneous effects, shared tests and gating together. Three seeds document consistency across the realized allocations. Increasing the number while demanding unanimity can reduce this rule's power.

### Does the entire proposed rule control false wins?

D7 tests the [recommended decision](STATISTICAL_ANALYSIS_RECOMMENDATION.md) end to end on synthetic data. With all 18 true effects zero, the highest simulated frequency of any budget win was 1.35%. That easy null can conceal a problem. With **one zero effect and five strong advantages per budget**, all three joint nulls still hold. The false-win frequency was **4.15–7.30%** across four scenarios, above the proposed nominal 2.5%. At lag .5 and common innovation correlation .5 it was 123/2,000, or 6.15%. Under the same dependence, when all effects were favorable by two true SEs, at least one budget passed in 419/2,000 trials (20.95%). This is a family-level scenario, distinct from the three-seed independent calculation.

These experiments challenge the calibration of the component procedure. They do not invalidate the intersection–union argument or Holm given valid inputs. **Use the original consistency rule as an operational benchmark decision. Withhold a controlled-error superiority claim.** A future inferential upgrade would require, for example, validating a studentized or fixed-fraction calibration with matching boundaries, independent simulation validation and predeclared acceptance criteria. Do not tune a cutoff to these four cases and apply it to the thesis.

### Matching, materiality and practical importance

The 0.50 percentage-point feasibility band and 0.05-point comparison margin serve separate purposes. In **cost** space an eligible arm sits at or below the ceiling. In **reduction** space it sits at or above the target. This makes the maximum pair gap 0.05 points, up to integer conventions. The ratio .05/.50 gives a 10% probability only under uniform residuals. A discrete, selected and repaired population need not be uniform. [L6]

| 0.5B budget | Fitted KL per reduction point | Local $R^2$ | 0.05-point fitted scale |
|---|---:|---:|---:|
| 10% | .0219243 | .8011 | .0010962 |
| 20% | .0408387 | .9419 | .0020419 |
| 30% | .0315247 | .6685 | .0015762 |

D2 verifies these slopes over a 1.045-point span. The smallest designed perturbation is about .2612 points, over five times the matching margin. Projection to .05 assumes local linearity, transfer from 256-token screening to 2,048-token test, and similar responses across allocations and block types. Four draws per direction and magnitude reuse the same sample and base. $R^2$ cannot certify a worst-case bound. Final matching may change attention where the probe perturbed only MLP. No result warrants subtracting that fitted bias as if known. [E17]

A mean beyond the floor establishes a point-estimate criterion only. A different question is whether uncertainty excludes every effect inside that floor. A third asks whether a user would care about the change. The current study specifies no utility threshold. Show the raw size, ratio for PPL, residual sign and slope sensitivity. Avoid inventing a practical cutoff, asserting the operator caused the difference, or declaring equivalence after a failed gate. [E22]

## 4. Candidate methods and their fit

Each entry gives the mathematical target, conditions, implementation on available outputs and reason for adoption or rejection. These are alternatives for review, not additional opportunities to declare a win.

### Evaluation uncertainty

**Paired IID bootstrap or paired t interval [E1, E7].** Resample individual rows of $d$ or use $\bar d\pm t_{n-1,.975}s_d/\sqrt n$. Independent, identically distributed normal differences justify the exact t pivot, and weaker IID conditions can justify approximations. Pairing is inexpensive and efficient when errors covary. Serial covariance is absent from both variance estimates. D1 shows the resulting optimism. Keep the independent SE solely to quantify the effect of dependence. An unpaired analysis also discards the cross-arm covariance.

**Circular fixed-length blocks [E2–E3].** Sample starts uniformly with replacement and retain contiguous runs modulo $n$. Under a stable mean, short-range dependence, suitable moments and weak-dependence limit conditions, growing blocks with $b/n\to0$ can approximate a mean's sampling law. Equal marginal inclusion preserves centering. Wraparound joins unrelated endpoints, boundaries break correlations and a few influential stretches can dominate. The rule fits existing ordered vectors and needs no GPU. Retain with D6's qualification and compare to nonwrapping starts $0,\ldots,n-b$. Nonwrapping removes the artificial join but underweights edges. For a centered check subtract the noncircular resampling expectation, since it need not equal the sample mean.

**Stationary bootstrap or automatic length selection [E4–E6].** Start uniformly, then restart with probability $1/b$ at each step, otherwise increment modulo $n$. Random lengths avoid fixed break spacing but can produce many short runs. Repeat jointly at mean ten as a sensitivity if needed. For a variance-targeted plug-in, balance approximate squared bias $A/b^2$ and variance $Bb/n$, giving $(2An/B)^{1/3}$. Estimating $A,B$ requires noisy long-lag quantities. A corrected selector on each paired vector can diagnose implausible lengths, but optimizing variance differs from optimizing percentile coverage. A frozen common length simplifies joint draws and limits outcome-dependent choices.

**Long-run variance and a loss-difference test [E7–E8].** With $\hat\gamma_k=n^{-1}\sum_{i=k+1}^n(d_i-\bar d)(d_{i-k}-\bar d)$, calculate $\hat s^2=(\hat\gamma_0+2\sum_{k=1}^9(1-k/10)\hat\gamma_k)/n$. Compare the resulting normal interval with the circular one. The Bartlett weights make this cheap and interpretable. The same reliance on stationarity, truncated dependence and asymptotic tails limits it. Agreement is a computational check, not independent replication. No forecast-horizon correction is justified for these windows.

**Percentile, basic, studentized and calibrated inference [E9, E12].** Percentiles use the quantiles $q$ of $\bar d^*$. The basic interval reflects them as $[2\bar d-q_{.975},2\bar d-q_{.025}]$. Skew makes the two disagree. A bootstrap-t uses $(\bar d^*-\bar d)/\hat s^*$ and inverts its quantiles using the original $\hat s$. Studentization can reduce scale sensitivity but estimating a long-run SE inside each short resample can be unstable. Fixed-block-fraction calibration treats $b/n$ as nonvanishing and adjusts reference quantiles using a matching limiting experiment. It addresses finite-block distortion but requires the correct statistic and boundary convention. Retain the chapter's percentile display. Use a separately stated centered test for Holm. If strict coverage is essential, first validate any calibrated replacement against prespecified synthetic dependence and tails under review. None repairs a structural change of text distribution.

**Article clusters, block permutations and ranks [E7, E21].** A document bootstrap would draw independent documents and recompute a ratio of total paired loss to scored tokens, preserving within-document dependence. Existing windows can cross boundaries and the run arrays lack within-window article contributions. Re-segmenting would affect context. Independent block sign flips would require joint sign invariance or an appropriate randomized assignment, much stronger than zero mean. Friedman ranks one score per condition within independent blocks. Aggregating seeds could produce a rectangular table but would leave serial dependence and a different omnibus question. None supplies the requested conditional mean comparison. Use contiguous deletion checks for influence instead.

### Search variation and both sources together

**Fixed observed seeds with shared window resampling [E13–E15].** Form the entire window-by-contrast matrix and apply one index vector to every column per draw. Report each conditional interval, plus mean, SD and range of the three observed effects. If a summary precision is desired, resample the row means $m_i=\sum_s d_{si}/3$. Its variance is $\mathbf1^\top\Sigma_{\rm text}\mathbf1/9$ where $\Sigma_{\rm text}$ is the covariance of the three bootstrap means. This retains shared baselines and correlations. It describes exactly those allocations. It adds no information about unobserved seeds. Leave the extra interval outside the primary table under the chapter's single-interval convention.

**Seed-only sign or t tests [D4, E15, E24].** On fixed text, independent draws from a defined search distribution could motivate a sign test of median improvement or a t interval for the mean. Three independent untied signs give minimum one-sided $p=.125$ and two-sided $p=.25$. A normal paired t interval has two degrees of freedom and half-width $4.303s_{\rm seed}/\sqrt3$. It assumes independent approximately normal seed differences with meaningful pairing. Identical seed labels can govern a reproducible pairing without making random paths comparable. Three draws reveal little about skew or rare failures. A deterministic comparator has no search variance. Use raw effects and observed spread. Do not manufacture three baseline runs.

**Crossed multi-bootstrap [E13–E14].** Draw seed columns and contiguous text blocks independently, retaining shared text across all selected columns and any genuinely shared seed pairing. For independent search designs resample the arms' seed sets separately, keeping a constructed arm fixed. This could combine both sources if many representative seeds and sufficient text were available. With three seeds there are only ten multinomial count vectors for three draws. Repeated resampling cannot learn unseen allocations. Interaction variance can be counted incorrectly by naive product resampling. Do not report a combined population CI. A nested bootstrap drawing separate text for each seed also breaks the actual crossing.

**Crossed variance model [E13–E14].** A possible model is $d_{si}=\mu+a_s+w_i+e_{si}$ with independent seed intercepts, a common stationary text process and seed-specific stationary interactions. Under independence of these components and across interaction series, the mean variance is approximately $\sigma_a^2/3+\Omega_w/n+\Omega_e/(3n)$, where each $\Omega$ is a long-run variance. With many seeds, fit a random intercept and correlated residuals, checking the covariance assumptions. Three intercepts give two degrees of freedom for between-seed dispersion. Variance fits can hit zero and Bayesian estimates can follow prior scale. This decomposition explains why more windows cannot fix the seed term. Use it for sensitivity scenarios only. No posterior probability of general superiority follows here.

### Decision alternatives

**Mean-first, unanimity or equivalence [E10–E11, E22].** Testing the row-mean series generally gains precision when one allocation is noisy, but permits a reversal on another seed. The median or a two-out-of-three vote also changes the question. Unanimity matches the current robustness commitment, with the power cost above. Formal equivalence would require both one-sided tests of $\mu\le-\epsilon$ and $\mu\ge\epsilon$ to reject at a justified $\epsilon$. No such practical margin exists here. Preserve the conjunction and report mean effects for interpretation.

**Multiplicity [E3, E10–E11].** Use the largest component p-value for the single claim that all required effects favor hybrid at one budget, then Holm across budgets. Separate discoveries for either comparator would instead require a family covering six budget-by-comparator claims, each itself combining seeds. A joint bootstrap maximum statistic could use cross-contrast dependence for simultaneous bounds by resampling centered, standardized columns together. It requires a credible joint null approximation and stable scales. Holm is transparent for three budgets and avoids fitting that structure. A false-discovery-rate criterion would answer a different question about the expected fraction of false findings. Keep supporting contrasts descriptive.

## 5. Interpretation and reporting limits (§§3.6.4–3.7)

KL compares the whole teacher distribution with the compressed model. Token NLL uses observed continuations. They can disagree if the teacher favors different continuations from the text. Report log-PPL differences, ratios and levels on the same tokens. Do not exponentiate KL as a measured PPL ratio. Report every map with dense blocks visible. Selection frequency measures where the search landed under the budget and mutations. Correlated layers, shared repair and competing MAC requirements preclude treating 48 blocks as independent observations or their selections as evidence of intrinsic operator superiority. [L7, L13, E17, E20]

Table 3.9 should distinguish a shared dtype from cancellation of rounding errors, and acknowledge that repaired shared-fraction rows can differ in level as well as operator. The asserted ordering below loss-aware methods and the claim that training-free quality bounds recovery require comparisons absent here. Restrict conclusions to this checkpoint, corpus, reset context, precision, pipeline and counted cost. Keep deferred benchmarks and latency separate. Document licenses and data provenance under §3.7. The statistical review does not certify legal compliance.

The bibliography lists Friedman after withdrawal and omits an entry for Künsch despite citing him. Add specific support for the circular algorithm, the conjunction and Holm if approved. The [source ledger](STATISTICAL_SOURCE_AUDIT.md) supplies published versions where available. Prioritize resolving the endpoint, family, matching and pilot-disclosure issues over adding tests.
