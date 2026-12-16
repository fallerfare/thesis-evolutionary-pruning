# §3.6.5 direction audit — what statistical methodology to adopt, and how to defend it

**Date:** 2026-12-14 · **Follows:** `statistics_365_audit_2026-12-14.md` (defect list, not repeated here)
**Question:** given the design and the audit's findings, what should §3.6.5 say, and why is that defensible?
**Binding:** `AGENTS.md`, `docs/vault/CONTRACT.md`, register rows named inline.
**Scope:** statistical reasoning only. No code, no implementation, no new experiment, no result claim.

> **Evidence status.** Every empirical number quoted below is a **design-risk measurement**, not a
> thesis result: it comes from `build_hash 5f62dc21…` (pre-F6, stale) and from allocations produced
> before the E11 mutation change. No hybrid run exists at any budget. They are used only to size
> the statistical machinery — never as evidence for or against the hybrid.

---

## I. Executive recommendation

**Retain**: paired evaluation on the same 146 held-out windows; the paired interval as the primary
inferential object; test KL as the primary metric; three seeds reported as a spread; the
requirement that a win holds for every seed.

**Revise**: the interval estimator becomes a **circular moving-block bootstrap, block length 10**,
10,000 draws, seed recorded, with a one-off sensitivity table at b ∈ {5, 10, 20}; the estimand and
its sign are stated explicitly; "superiority" becomes a **three-part ladder** (interval excludes
zero, effect exceeds the smallest effect of interest, holds for all three seeds) rather than a bare
interval test.

**Remove**: the Friedman test from the decision rule. It is unbalanced (3 seeds vs 1), its χ²
reference distribution assumes independent blocks that the data contradict, and it cannot
adjudicate the hybrid.

**Decide** (needs sign-off, §VI): the confirmatory family is exactly **hybrid vs fixed rule** and
**hybrid vs OBS-only search**, reported **per budget**; the smallest effect of interest is
**0.002 nats/token** (the upper end of the measured KL price of the ±0.05 pp MAC-matching margin);
a cross-budget summary sentence ("beats at ≥1 budget") is permitted only with Holm across the
three budgets, and all three budgets are always tabulated.

**Net effect on the research question:** unchanged. The statistics become stricter, not differently
aimed: the hybrid now has to win by an amount larger than the budget-matching artefact, on every
seed, on the metric the search optimises, at a budget that was not chosen after seeing the answer.

---

## II. Statistical methodology decisions

| Topic | Current direction (§3.6.5 as written) | Recommended direction | Rationale | Classification |
|---|---|---|---|---|
| **Paired estimand** | "per-window differences in test KL and in log-perplexity are resampled" | Primary estimand: **Δ = mean over the 146 windows of [KL_i(hybrid) − KL_i(comparator)]**, nats/token; **negative favours the hybrid**; it estimates the corpus-level KL difference *conditional on this test stream and this allocation pair*. Aggregation is the mean of per-window KL, which at equal window lengths equals the token-weighted mean exactly. PPL is secondary and never a second primary. | A paired difference cancels the shared window difficulty; absolute KL comparison does not. Making the estimand explicit forces the sign, the unit and the conditioning set to be stated — the three things a panel checks first. | **1 — clarification** |
| **Bootstrap** | "resampled 10,000 times … percentile interval" (i.i.d. over windows) | **Paired circular moving-block bootstrap** (Künsch 1989; Politis & Romano 1992): resample **contiguous blocks of windows** with wraparound, apply the same resampled indices to both arms, 10,000 draws, percentile 95%, seed recorded. Report the i.i.d. interval once as a design-effect diagnostic. | Measured lag-1 autocorrelation of per-window KL is +0.47…+0.50, and of the paired difference +0.47 for method-level pairs; the i.i.d. bootstrap is anti-conservative by 19% (near-tied pairs) to 61% (method-level) on the comparisons that decide the thesis. | **2 — direction to finalise** (already authorised in principle by V14; the block wording is the new specificity) |
| **Block length** | none | **b = 10**, fixed in advance; one sensitivity table at b ∈ {5, 10, 20}; do not select b from the data at the last minute. | The dependence is exhausted by lag 3 (acf 0.09…0.17) and is ≤0.10 by lag 5; b = 10 gives Bartlett weights ≥0.5 out to lag 5 and 14.6 blocks at n = 146. The measured SE is **flat across b ∈ [5,10]** (0.001091 vs 0.001079) and unstable at b = 20 (7 blocks; SE falls below the i.i.d. value — estimator artefact). Choosing inside a plateau is the defensible move; b = 10 is the upper edge of it. | **2 — direction to finalise** (own design choice; justified by the plateau, not by convention) |
| **Random seeds** | "three seeds estimate spread and are not used for a significance test over seeds"; win requires all three | Keep both sentences, add the reason: **a seed is a draw of the search, not a replication of the evaluation**. The three seeds share the same test windows, so their intervals are not independent evidence; they are three allocations. The all-three requirement is an **allocation-robustness gate** with type-I error ≤ 2.5% by the union bound, and power between p and p³ of a single seed's. Report per-seed Δ and interval, the seed mean, and the seed range; never a bootstrap over three seeds. | Separating the two variance components is what stops the chapter from either over-claiming (treating 3 seeds as 3 replications) or under-claiming (throwing them into one interval that cannot be estimated). | **1 — clarification** (the rule itself is R05, still *Proposed* — see §VI) |
| **Confirmatory comparisons** | implicit: "both the fixed rule and the OBS-only search" | Confirmatory family = **{hybrid vs fixed rule, hybrid vs OBS-only search} × {10, 20, 30 %}**, decided now and never revised after seeing results. SVD-only, uniform (all-OBS, all-SVD) and random remain in the design and in the tables as **supporting** comparisons with no confirmatory claim. | The RQ names the fixed rule and single-operator search; those two are the only comparisons whose failure would falsify the thesis. Every other arm calibrates the map, and promoting one of them post hoc is the cherry-pick the panel will look for. | **3 — requires approval** (R05 falsification wording, already *Proposed*; C70 comparator set unchanged) |
| **Multiplicity** | none | **Within a budget: no correction.** The claim "better than both" is an intersection (requires both to win) and each win already requires three concordant seeds, so its size is ≤ 2.5% by the union bound. **Across budgets: Holm** over 3, applied only to a summary sentence of the form "beats at ≥1 budget"; the per-budget table is reported in full regardless. Never select the best budget after the fact. | Correction is needed exactly where the claim is a union (some budget), and it is unnecessary — and would only destroy power — where the claim is an intersection (both comparators at a stated budget). This distinction is the whole multiplicity argument, and it is two sentences long. | **2 — direction to finalise** (V14/B10 wording; the Holm-only-for-the-union-claim rule is new) |
| **Friedman test** | "a Friedman (1937) test at each budget, using the test windows as blocks" | **Remove from the decision rule.** If the chapter wants an omnibus statement, report the five Holm-adjusted paired contrasts instead — an omnibus in the effect-size metric the reader actually uses. If Friedman is kept for continuity, it is descriptive only, on one stated allocation per arm (seed 0), with a block-bootstrap null and no p-value quoted. | Unbalanced by construction (3 hybrid allocations vs 1 per static arm), so "one observation per condition per block" fails; the blocks are serially dependent, which invalidates the χ² reference; and the null it tests ("all arms equal") is not a question the thesis asks. It cannot say anything about the hybrid. | **3 — requires approval** (amends B10) |
| **Superiority criteria** | "paired 95% interval excludes zero in the hybrid's favour for each of the three seeds" | Three-part ladder, all three required for a claim: **(i)** the paired 95% interval (CBB, b=10) excludes zero for **every seed**; **(ii)** the seed-mean Δ is **more negative than −SEI**, SEI = 0.002 nats/token; **(iii)** the direction is the same in all three seeds and in the seed mean. Otherwise the cell is reported as *not detected* (if the interval includes zero) or *detected, immaterial* (if it excludes zero but |Δ| < SEI). | Excluding zero answers "is there a difference"; it cannot answer "is the difference larger than what the budget-matching margin can manufacture". Adding SEI converts a significance rule into a decision rule, which is what a thesis needs. | **2 — direction to finalise** (SEI value needs §VI sign-off) |
| **PPL role** | "differences in … log-perplexity" | PPL reported as a **level** on the same windows at the same context, for comparability with the literature; the paired PPL statement is **Δ log PPL = Δ nats/token = log(PPL_h/PPL_c)**. KL governs when the two orderings disagree, pre-declared. | PPL is a monotone transform of a *different* functional (NLL of the text, not divergence to the dense model), so it can reorder two models. Two primaries without a stated tie-break is a multiplicity problem in disguise. | **1 — clarification** |
| **Inconclusive reporting** | not covered | Three outcomes per cell — *detected and material*, *detected but immaterial*, *not detected* — plus the explicit label **allocation-dependent** when some seeds win and others do not. The last is a finding about search variance, not a null. | Prevents the two failure modes a panel hunts for: reading a non-significant cell as proof of no effect, and reading a seed-dependent win as a win. | **1 — clarification** |

---

## III. Detailed statistical justification

### A. What the comparison estimates

**Concept.** Two models evaluated on the *same* windows give, for each window *i*, a pair
(KL_i^A, KL_i^B). The difference d_i = KL_i^A − KL_i^B removes the window's own difficulty — the
part of the variance shared by any two models on that text — and the mean of d_i estimates the
corpus-level difference in divergence for the pair of allocations being compared.

**Why it matters here.** The measured per-window spread is 0.04–0.08 nats/token and the marginal
SE at the adopted protocol is 6.7×10⁻³, which is the same order as the whole operator effect the
thesis is trying to detect. Unpaired comparison would therefore declare everything indistinguishable.
The paired spread is 4–20× smaller because it is a comparison of two numbers computed from the same
tokens.

**Alternatives.** (i) *Absolute KL per arm with marginal intervals* — loses the pairing and is
wrong for this design. (ii) *Aggregate model-level metrics only* (PPL, zero-shot) — the search never
optimises them and they are not decomposable into a per-window pairing. (iii) *Paired difference* —
recommended.

**Recommended.** Δ_c = (1/N) Σ_i d_i, N = 146, in nats/token, **negative favours the hybrid**,
computed from the same tensor of token ids and the same scored positions (all 2,047 non-final
positions of each window; the two metrics must see the same count). Because every window carries
exactly 2,047 scored tokens, the mean of per-window KL equals the token-weighted KL exactly — state
this rather than assume it, and assert equal counts in the analysis.

**Assumptions and limits.** The estimand is **conditional on this test stream**: the 146 windows are
the whole WikiText-2 test split, not a sample from a population of corpora. The interval describes
how stable the corpus-level difference is across window resampling; it does **not** license
"generalises to other text". Second, the comparison is meaningful only for allocations that are
genuinely matched in realised MACs (B08, ±0.05 pp around the target midpoint); an unmatched pair is
reported unmatched, never compared. Third, the difference is a difference between *these two
allocations*, not between *methods* — the method claim comes from seeds (§C) and from the design of
the comparator set (§D).

**Defence sentence.** "Every condition is scored on the identical 146 × 2,048-token tensor, so the
unit of inference is the window-level paired difference; this removes the window difficulty shared
by both models and is the only comparison with the resolution to see the effects this thesis is
about."

### B. Bootstrap: why blocks, and why b = 10

**Concept.** The bootstrap estimates the sampling distribution of Δ by resampling the units that
carry the randomness. If the units are independent, resampling windows individually is valid. If
they are dependent, the resampling must preserve the dependence locally — resample **blocks** of
consecutive windows.

**Why it matters here — measured, not assumed.** The 146 windows are consecutive tiles of one
continuous stream. Per-window KL has lag-1 autocorrelation +0.465 to +0.499 (lag 2 +0.26, lag 3
+0.09…+0.17, ≤0.10 beyond lag 5). Positive dependence means the effective sample size is smaller
than 146 and an i.i.d. bootstrap understates the variance of the mean. Measured inflation of the
paired SE when blocks are used: **×1.19** for a near-tied allocation pair, **×1.48–1.61** for a
method-level pair (fixed rule vs searched). Those are on *design-risk* measurements, but the
mechanism is a property of the stream and will not disappear after the rebuild.

**Pairing must be preserved inside the bootstrap.** Resample window indices (or blocks), then
compute both arms' means on the *same* resample. For the difference of means this is identical to
resampling the difference vector d_i — which is the simplest correct implementation. Resampling each
arm independently and subtracting is the classic error: it estimates the variance of a difference
between independent samples, which is not the design.

**Alternatives.**
- *i.i.d. paired bootstrap* — correct if windows were independent; here it is anti-conservative.
- *Moving-block bootstrap (MBB)* — fixed block length, discards the tail; simple.
- *Circular moving-block bootstrap (CBB)* — wraparound removes the discarded tail; recommended.
- *Stationary bootstrap (Politis & Romano 1994)* — geometric random block lengths; smoother and
  asymptotically valid for a stationary series, but harder to explain and its randomness is a second
  seed to record. Defensible substitute, not an improvement worth the extra machinery here.
- *Block-permutation / subsampling* — no advantage at n = 146.
- *Model-based (AR) prewhitening* — assumes a parametric form the data do not justify.

**Block length.** Three independent arguments, then the empirical plateau:
1. *Dependence range*: the acf is ≤0.10 beyond lag 5, so b must exceed ~5 for the Bartlett weights
   (1 − k/b) to cover the correlated lags.
2. *Standard rate*: b ∝ n^{1/3} → 146^{1/3} ≈ 5.3.
3. *Block count*: b = 10 leaves 14.6 blocks — the minimum at which the resampling distribution is
   usable; b = 20 leaves 7 and is demonstrably unstable (SE falls *below* the i.i.d. value).
4. *Plateau*: measured SE is flat between b = 5 and b = 10 (0.001091 vs 0.001079) and moves only in
   the anti-conservative direction at b = 20. Choosing inside a plateau is what makes the value
   defensible; b = 10 sits at its conservative edge.

**Assumptions and limits.** Approximate stationarity of the difference series over the stream; the
weak dependence decays fast enough for block resampling to be consistent. A single realisation of one
stream means the asymptotics are in block count, not in number of corpora. Report a sensitivity
table b ∈ {5, 10, 20} once, in an appendix, so the reader can see the conclusion does not turn on the
choice.

**Defence sentence.** "Consecutive windows of one document stream are not independent — the measured
lag-1 autocorrelation of per-window KL is about 0.5 — so the resampling unit is a block of ten
consecutive windows, which preserves the local dependence. The interval is reported with a
sensitivity check at block lengths five and twenty, and the conclusion does not change across that
range."

### C. What the three seeds are

**Concept.** Two variance components are present and they answer different questions:
- *Evaluation noise* (windows): how much the paired difference moves if the corpus were resampled.
  Estimated by the block bootstrap. Shared by every seed, because every seed is scored on the same
  146 windows.
- *Search noise* (seeds): how much the result moves because the evolutionary search lands on a
  different allocation. Estimated by the spread over three seeds — a **range**, not an interval.

**Why it matters here.** §3.6.5 as written already says seeds are a spread and not a significance
test, which is right. What it does not say is that the all-three-seeds rule is therefore a
**robustness gate over allocations**, not three replications of evidence. Because the windows are
shared, the three per-seed decisions are positively correlated; the rule's type-I error is at most
2.5% (union bound: P(all three exclude) ≤ P(any one excludes)), and its power lies between the
per-seed power and that power cubed — for a true effect at d/SE = 2 that is 0.14–0.52, at d/SE = 3
it is 0.62–0.85. The rule is conservative by design and should be described as such.

**Alternatives.** (i) *Pool seeds into one interval* — not estimable from three units; a bootstrap
over three values is not a confidence interval and would overstate confidence. (ii) *Test the seed
mean with the seed spread as its SE* — a t-test on n = 3 with a variance estimated from 3 draws;
not defensible as a confirmatory test. (iii) *All-three conjunction* — recommended, because it is
pre-registerable, it cannot be satisfied by one lucky allocation, and its error rate is provably
conservative. (iv) *Median-of-seeds* — weaker, and invites the question "why median".

**Recommended.** Report, per comparator and budget, a 3 × 3 block: Δ and its 95% CBB interval for
each seed, plus the seed mean and the seed range. The confirmatory claim requires all three seeds.
Never report a combined seed-and-window interval. State in one sentence what the seed requirement
establishes (the direction survives search variance) and what it does not (replication on
independent data).

**Assumptions and limits.** Three seeds estimate spread coarsely (the range of three values is a
noisy spread estimate); it is enough to catch a sign flip, not enough to estimate the seed variance
precisely. Do not compute a seed-level p-value.

**Defence sentence.** "Seeds and windows are different sources of variation. The window bootstrap
says how precisely we know the difference for a given allocation; the three seeds say whether the
conclusion survives the search landing somewhere else. We report both, we do not pool them, and the
decision rule requires the direction to hold for every seed."

### D. Comparison hierarchy and multiplicity

**Concept.** A confirmatory claim is one whose failure would falsify the thesis. Everything else is
supporting. Multiplicity control is required only for the family in which a confirmatory claim is
made, and only where the claim has the form of a union ("at least one").

**Why it matters here.** The design has 6 arms × 3 budgets × 3 seeds. If every cell were a
confirmatory test, a nominal 5% would guarantee a spurious "win" somewhere. But note the structure:
the RQ's positive answer requires the hybrid to beat **both** the fixed rule **and** OBS-only —
an intersection, which is conservative by construction — and each cell already requires three
concordant seeds, so its size is ≤ 2.5%. The dangerous claim is not "hybrid beats X at 20%", it is
"hybrid beats X **at some budget**", which is a union over three.

**Recommended hierarchy.**
1. **Confirmatory (2 comparators × 3 budgets):** hybrid vs fixed rule; hybrid vs OBS-only search.
   Reported per budget with the three-part ladder. No correction *within* a budget (intersection +
   seed conjunction).
2. **Cross-budget summary**, if used at all: Holm over the three budgets within a comparator, with
   all three budgets printed. Otherwise no summary sentence.
3. **Supporting/exploratory:** SVD-only, uniform all-OBS, uniform all-SVD, random. Descriptive;
   no confirmatory wording; if a claim is made at all, Benjamini–Hochberg at q = 0.05 across that
   family, labelled exploratory.
4. **Never:** selecting the budget after inspection, or reporting only the budget where the hybrid
   won. The three budgets are one table.

**Alternatives.** Bonferroni over everything (simple, destroys power on the claims that matter and
mis-allocates error control to comparisons nobody claims); BH over everything (controls FDR, not
FWER, and turns supporting arms into quasi-confirmatory ones); a hierarchical gatekeeping procedure
(sound but more machinery than 6 tests warrant).

**Assumptions and limits.** This depends on the family being fixed **before** the grid runs. If the
confirmatory set is decided after looking at the results, no correction can restore validity.

**Defence sentence.** "The confirmatory family is two comparators at three budgets, fixed in
advance. Within a budget the claim is an intersection — the hybrid must beat both — and each cell
already requires three seeds to agree, so it is conservative rather than inflated. The only union
claim is 'at some budget', and that one carries a Holm adjustment."

### E. Friedman: remove it

**Concept.** Friedman's test is a randomised-block rank test: *k* treatments, *n* blocks, one
observation per treatment per block, null = all treatments identical.

**Why it fails here.** (i) *Design*: the hybrid has three allocations and the static arms one, so
"one observation per condition per block" is false; choosing one seed to satisfy the test is an
unregistered choice that changes the answer. (ii) *Reference distribution*: the χ² approximation
assumes independent blocks; measured lag-1 dependence in the blocks inflates the statistic and
invalidates the p-value. (iii) *Question*: it tests "some arm differs from some other", which no
sentence of the thesis asks, and it cannot isolate the hybrid against a named comparator. (iv)
*Redundancy*: with five paired contrasts and their intervals reported, the omnibus adds no
information a reader uses.

**Recommended.** Remove it. If the chapter wants an omnibus statement for completeness, report the
five paired contrasts with Holm-adjusted intervals — an omnibus in the effect-size metric. If
Friedman is retained for continuity with earlier drafts, it is descriptive only (one stated
allocation per arm, block-bootstrap null, no p-value quoted) and explicitly not part of the decision.

**Defence sentence.** "We do not report a Friedman test. It requires one observation per condition
per block — our searching arms have three and the static arms one — and its null distribution assumes
independent blocks, which consecutive windows of one stream are not. The omnibus question it would
answer is not one this thesis asks; the paired contrasts with a block bootstrap answer the questions
we do ask."

### F. What "better" means

Four distinct things, deliberately kept apart:

| Level | Question | Instrument | Failure mode if conflated |
|---|---|---|---|
| 1. Detectable | Is the difference distinguishable from window noise? | paired 95% CBB interval excludes 0 | reporting noise as an effect |
| 2. Material | Is it larger than what budget matching can manufacture? | seed-mean Δ < −SEI, SEI = 0.002 nats/token | reporting a 0.0005 "win" |
| 3. Robust | Does it survive the search landing elsewhere? | all three seeds, same sign | reporting a lucky allocation |
| 4. Consistent | Does it hold beyond one budget? | per-budget table; Holm for the union sentence | budget cherry-picking |

**Why SEI = 0.002.** The ±0.05 pp matching margin is not free: its measured KL price is
0.0012–0.0022 nats/token (B08 / `mac_tolerance_defense_2026-12-13` §3). A difference smaller than
that cannot be attributed to the operator rather than to the matching residual, so 0.002 — the top of
that range — is the smallest effect the design can honestly call a win. It is derived from this
design rather than imported from a generic "small effect" convention, which is what makes it
defensible; and it is reported *beside* the interval, never instead of it.

**PPL.** Secondary and monotone in NLL: it cannot provide independent evidence about ordering, so it
is reported as a level (same windows, same context) and as Δ log PPL for the paired statement. If
KL and PPL disagree, KL governs — declared before the results.

**Inconclusive and mixed.** *Not detected* = interval includes zero; *detected, immaterial* =
interval excludes zero but |Δ| < SEI; *allocation-dependent* = some seeds win, some do not — a
finding about search variance, reported as such, not as a null. A budget where the hybrid loses is
reported with the same three-part ladder as one where it wins.

**Defence sentence.** "Superiority is a claim about three things at once: a paired interval excluding
zero, an effect larger than the artefact our own budget-matching tolerance can introduce, and the
same sign on every seed. We require all three and we print the cells where we fail."

---

## IV. Recommended decision procedure (the sequence to apply to the final results)

1. **Evaluate** every arm's final allocation on `splits["test"]` — the identical 146 × 2,048 tensor,
   context 2,048, one pass, per-window KL and per-window NLL persisted for both models.
2. **Match budgets first** (B08): every pair compared must be inside ±0.05 pp of the target midpoint;
   a pair that cannot be matched is reported unmatched and not tested.
3. **Form** the paired difference series d_i = KL_i(hybrid, seed s) − KL_i(comparator), i = 1…146,
   nats/token; check that both arms scored the same token count.
4. **Aggregate** Δ = mean(d_i); assert it equals the token-weighted difference (equal window lengths).
5. **Estimate uncertainty**: circular moving-block bootstrap, b = 10, 10,000 draws, one seed
   recorded; percentile 95% interval; analytic block SE reported alongside as a cross-check; a
   one-off sensitivity table at b ∈ {5, 20}.
6. **Repeat per seed** (s = 0,1,2) and per comparator; store Δ, interval, and the per-seed sign.
7. **Apply the ladder**: detected ⇔ interval excludes 0; material ⇔ seed-mean Δ < −SEI; robust ⇔
   all three seeds same sign with excluding intervals.
8. **Handle multiplicity**: no correction within a budget (intersection + seed conjunction); Holm
   across budgets for any "at ≥1 budget" sentence; supporting arms descriptive only.
9. **Report**: one table per budget with all arms and all seeds; the seed mean and range; the
   per-budget conclusion; the labelled failures. No budget-level summary that omits a budget.
10. **State the conclusion at the level it was earned**: allocation-level ("this allocation beats
    the fixed rule on this corpus at 20%"), method-level only if the ladder passes for all seeds at
    a budget fixed in advance.

---

## V. Proposed §3.6.5 — structure and contents

Six paragraphs. Only P2–P5 change substantively.

**P1 — Design of the comparison. [KEEP, tighten]** Keep the opening ("every condition on the same
146 windows, comparisons are paired"), add the scored-token fact and the estimand sentence.

> Because every condition is evaluated on the same 146 test windows — 146 × 2,048 tokens, 298,862
> scored positions — comparisons are paired, and the unit of inference is the window-level paired
> difference in test KL, reported in nats per token with the sign fixed so that a negative value
> favours the hybrid. The paired difference removes the difficulty common to any two models on the
> same text; a comparison of absolute KLs would not, and with a per-window spread of 0.04–0.08
> nats/token it would have no resolution at this sample size.

**P2 — Estimator and interval. [REVISE]** Replace the i.i.d. resampling sentence.

> The interval is a percentile interval from 10,000 circular moving-block bootstrap draws over
> windows, with a block length of ten. Consecutive windows are not independent observations: the
> measured lag-1 autocorrelation of per-window KL is about 0.5 and the dependence is exhausted by
> lag three, so the resampling unit is a block of ten consecutive windows, resampled jointly for both
> models. An appendix reports the same intervals at block lengths five and twenty; the conclusions do
> not change across that range. An independent-window bootstrap is reported once, as a design-effect
> diagnostic only, because it understates the standard error by 19–61 % on exactly the comparisons
> this chapter draws conclusions from.

**P3 — Seeds. [REVISE]** Keep the spread sentence; add the role distinction.

> Seeds and windows carry different sources of variation, and they are reported separately. The
> bootstrap interval describes how precisely the difference is known for a given allocation; the
> three seeds describe whether the conclusion survives the evolutionary search landing on a different
> allocation. Every seed is scored on the same windows, so the three are not independent replications
> of evidence, and no interval is computed across them: results are reported as the mean and range
> over seeds together with each seed's allocation and its own paired interval.

**P4 — Decision rule. [REVISE]** Replace the "interval excludes zero for each seed" sentence with the
three-part ladder and the comparison hierarchy.

> The hybrid is said to outperform a comparator at a budget when three conditions hold together: the
> paired 95 % interval excludes zero in the hybrid's favour for each of the three seeds; the mean
> difference over seeds is larger in magnitude than the smallest effect this design can attribute to
> the operator rather than to budget matching, taken as 0.002 nats per token, the measured KL price of
> the ±0.05 pp matching margin; and the sign agrees across all three seeds. A cell that satisfies the
> first condition but not the second is reported as a detected but immaterial difference; a cell where
> the seeds disagree in sign is reported as allocation-dependent. The confirmatory comparisons are the
> fixed attention-SVD/MLP-OBS rule and the OBS-only search, at each of the three budgets, fixed before
> the grid. Because the research question is answered affirmatively only if the hybrid beats both, a
> per-budget claim is an intersection and needs no further correction; a sentence claiming a win at
> any budget carries a Holm adjustment across the three budgets and is accompanied by all three. The
> remaining arms — SVD-only, the two uniform allocations and random search — are reported as
> supporting comparisons and are not the basis of a confirmatory claim. The scale check uses one seed
> and is reported descriptively. Differences below about 0.002 nats per token are below the resolution
> this design can defend.

**P5 — What is not done. [ADD, one paragraph]** Friedman removal stated openly, plus the no-cherry-pick
rule and the conditional scope.

> No omnibus rank test is reported. A Friedman test would require one observation per condition per
> block, which the design does not have (three hybrid allocations against one per static arm), and its
> null distribution assumes independent blocks, which consecutive windows of a single stream are not;
> the paired contrasts answer the questions this chapter asks, and the omnibus it would provide is not
> one of them. The three budgets are reported as one table, and no budget is selected after inspection.
> All intervals are conditional on this test stream and on the pair of allocations compared; they
> characterise the corpus-level difference for those allocations and do not license a claim about
> other text.

**P6 — Computation. [KEEP, correct]** Keep "computed in Python … directly from the run records", drop
"SciPy" unless the dependency is added, and name the persisted quantities.

> All analysis is computed in Python (NumPy; SciPy where a distribution function is needed) directly
> from the run records, which store the per-window KL and negative log-likelihood of both models, the
> realised MACs of every arm, the matching residual, the allocation, and the bootstrap seed.

**Deleted from the current draft:** the sentence quoting a marginal SE "on roughly 20,000 tokens"
(the retired protocol), the sentence quoting a 4×10⁻⁴ paired SE for "near-identical allocations at
65,536 tokens" (a one-rung fitness population), and the Friedman clause.

---

## VI. Outstanding decisions

| # | Decision | Who | Why it cannot be settled here |
|---|---|---|---|
| 1 | Ratify the three-part superiority ladder as the confirmatory rule, replacing the bare interval test | **You**, then adviser (R05) | It is the falsification condition; changing it changes what the thesis claims |
| 2 | Fix SEI = 0.002 nats/token | **You** + adviser | It is derived from the B08 matching margin, but it must be declared before the results, and it sets how many cells can ever be "wins" |
| 3 | Confirm the confirmatory family as {fixed rule, OBS-only} × {10, 20, 30 %} | Adviser (R05/C70 wording) | Names which comparisons carry the thesis; cannot be revised after inspection |
| 4 | Remove Friedman from B10 (or demote it to descriptive) | Adviser | B10 is a *Decided* row; deleting a test from it is a methodology amendment |
| 5 | Adopt the circular moving-block bootstrap, b = 10, as the reported interval | **You** (V14 wording) | Same design, wider interval; V14 must say "block" |
| 6 | Settle the "at some budget" summary sentence | **You** | Either a Holm-adjusted union claim or no summary sentence; both are defensible, they cannot both be used |
| 7 | Ratify E09's seed count (3 searching / 1 static) | Adviser | Still *Proposed*; the ladder depends on it |
| 8 | Missing-run policy (seed absent ⇒ comparator not evaluable at that budget) | **You** | Operational, but it must be written before the grid, not after a crash |
| 9 | Re-measure SE, acf and inflation on the post-F6 database — **and the matching-margin price that sets SEI** (0.0012–0.0022 was measured pre-rebuild; B08's own note requires it re-measured after the rebuild) | Future evidence | The measured dependence and margin price will very likely hold, but every number quoted in the defence must come from the final build |
| 10 | Decide whether the b-sensitivity table lives in an appendix or a footnote | **You** | Presentation only |

---

## VII. Defence preparation

**1. Why paired evaluation?**
"All models are scored on the identical tokens, so the window's difficulty is common to both and
cancels in the difference. Unpaired KL has a standard error of about 7×10⁻³ nats/token at this
protocol — the same size as the effect we are trying to detect — while the paired error for two
similar allocations is about 9×10⁻⁴. Pairing is not a refinement here; without it the experiment
cannot see its own signal."

**2. Why a block bootstrap rather than the ordinary one?**
"Because consecutive 2,048-token windows of one stream are not independent: the measured lag-1
autocorrelation of per-window KL is about 0.5. Resampling individual windows assumes away that
dependence and produces intervals that are too narrow — by about 20 % for similar allocations and up
to 60 % for the comparisons that matter most. Resampling blocks of ten consecutive windows preserves
the local dependence. We show the intervals at block lengths five and twenty; the conclusion does not
move."

**3. Why ten, and not five or twenty?**
"Dependence is gone by lag three and negligible by lag five, so the block must cover roughly the
first five lags; five windows is the n^(1/3) rule; ten leaves fourteen blocks, which is the
minimum at which the resampling distribution is usable, and twenty leaves seven, where the variance
estimator becomes erratic. Ten is the conservative edge of the stable region, and we report the
sensitivity so the choice is checkable."

**4. Are three seeds enough?**
"For what we use them for, yes; for what we do not, no. Three seeds cannot estimate a between-run
variance precisely, and we do not ask them to: we report a range, not an interval. What they do is
prevent a claim resting on one lucky allocation — the rule requires the direction on all three. If a
reviewer wants a between-run variance, that is a different experiment with more seeds, and we say so."

**5. Why not pool the seeds into one confidence interval?**
"Because a bootstrap over three values is not a confidence interval. The uncertainty we can estimate
from these data is the window-level one, for a fixed allocation; the seed spread is a separate,
coarsely estimated quantity. Reporting them separately is the honest statement; pooling would
overstate confidence and hide which source of variation is which."

**6. Why intervals rather than p-values?**
"Because the decision is a threshold decision on a magnitude. We have to say not only *whether* the
hybrid is better but *by how much* relative to an artefact we ourselves introduce — the matching
margin. The interval carries both the sign and the size, and the second condition of our rule is
explicitly about size. A p-value would answer only the first question, and a small one would not tell
the reader whether the effect is larger than the matching tolerance."

**7. How do you avoid cherry-picking among budgets?**
"The confirmatory comparators and budgets are fixed before the grid; all three budgets are reported
in one table with all seeds; and any sentence that spans budgets — 'beats at least one budget' —
carries a Holm adjustment across the three. Choosing the budget after seeing the results would
invalidate all of it, and there is no correction that repairs a post-hoc selection."

**8. Why is there no multiplicity correction within a budget?**
"Because the claim there is not a union. The hybrid must beat both the fixed rule and the OBS-only
search — that is an intersection, which is conservative — and each cell additionally requires three
concordant seeds, which by the union bound caps the error at 2.5 % per cell rather than inflating it.
Adding a correction on top would only reduce power on the two comparisons the thesis is about."

**9. Why did you drop the Friedman test?**
"It needs one observation per condition per block and a balanced design; we have three allocations
for the searching arms and one for the static arms. It also assumes independent blocks, which we have
measured not to hold. And it answers an omnibus question — is any arm different from any other — that
the thesis never asks. The paired contrasts with their intervals answer the questions we do ask, and
they do it in the metric we report."

**10. What if the hybrid wins at only one budget?**
"Then we have a per-budget result, reported as such: an advantage at that budget, with the ladder
satisfied, and no advantage at the other two. Whether that supports the research question depends on
the budget — and the honest version of the claim is 'at 30 % the hybrid beats both comparators, at 10 %
we detect nothing', not 'the hybrid is better'. A cross-budget summary would be Holm-adjusted, and
would still print all three budgets."

**11. What if some seeds win and others do not?**
"That is reported as allocation-dependent, which is a finding about the search, not a null result.
It says the advantage is not robust to where the evolutionary search lands, which is exactly the kind
of statement a reader of this thesis should be able to rely on."

**12. How large is the effect you can defend, and why 0.002?**
"Two thousandths of a nat per token is the measured KL price of our own matching tolerance: arms
matched to within ±0.05 pp of the MAC target can differ by 0.0012–0.0022 nats/token as a consequence
of the matching itself. A difference smaller than that cannot be attributed to the operator. It is a
design-derived threshold, reported beside the interval, not a convention imported from elsewhere."

**13. Is the interval a claim about other texts?**
"No, and we say so. The 146 windows are the entire test split, so the interval describes the stability
of the corpus-level difference for this stream and this pair of allocations. Generalisation to other
corpora is not claimed."

---

## VIII. Classification summary (for the register)

| # | Recommendation | Class | Authorised? |
|---|---|---|---|
| 1 | Explicit estimand, sign, aggregation, scored-token count | 1 — clarification | Within V14; no approval |
| 2 | PPL as secondary with a declared tie-break; Δ log PPL definition | 1 — clarification | Within V01/V02 |
| 3 | Inconclusive / immaterial / allocation-dependent labels | 1 — clarification | Within V14/R05 |
| 4 | Seed-role distinction (windows vs allocations) | 1 — clarification | Within B10/E09 prose |
| 5 | Circular moving-block bootstrap, b = 10, 10,000 draws, seed recorded | 2 — direction to finalise | V14 wording amendment (you) |
| 6 | Block-length sensitivity table {5, 10, 20} | 2 — direction to finalise | Presentation; no approval |
| 7 | Confirmatory family = fixed rule + OBS-only, per budget | 3 — change requiring approval | R05 falsification wording (adviser) |
| 8 | Ladder with SEI = 0.002 nats/token | 3 — change requiring approval | R05 (adviser) |
| 9 | No within-budget correction; Holm only for the cross-budget union | 2 — direction to finalise | V14/B10 wording (you) |
| 10 | Friedman removed (or demoted to descriptive) | 3 — change requiring approval | B10 is a Decided row (adviser) |

**Not recommended, deliberately:** a t-test on three seeds; a mixed model with three seed-level
clusters; bootstrap over seeds; BCa with fewer than ~15 effective blocks; a dynamic-programming or
error-monotone comparator (B09 stays withdrawn); any new arm.
