# MAC tolerance: what can be defended, and with what evidence

**Date:** 2026-12-13 · **Scope:** `M11` (budget band, model construction), `C68` (pairing tolerance),
`M09`/`B08` (baseline matching). **Question:** can the 0.5 pp band and a baseline matching margin be
defended, and on what sources?

**Verdict.**
1. **As a construction rule (M11) the 0.5 pp band is defensible** — not as a quality claim but as an
   *admission* rule, i.e. the region of the discrete space a candidate may occupy. Three published
   precedents support the *form* (target as a constraint; both adjacent levels kept when the target is
   unattainable; cost-neutrality enforced inside a type), and the 0.5 pp figure matches the threshold
   EvoPress itself uses to flag a realised level as "off target".
2. **As a comparison tolerance it is not defensible, and our own measurement now says why.** At 0.5B the
   band permits a KL difference of **0.012 nats at 10 %** and **0.022 nats at 20–30 %** of whole-model
   compression — **1.2–3× the smallest effect the design can claim** (≈0.007–0.01 KL, the detection
   floor). `M09`'s "band ≠ matched" is therefore correct as stated, and it is now a measured statement,
   not an intuition.
3. **A ±0.05 pp matching margin is defensible**, on equivalence-testing logic (margin set from the smallest
   effect size of interest, pre-specified): 0.05 pp costs **0.0012–0.0022 nats**, i.e. 12–31 % of that
   smallest effect, and it is reachable on this ladder (2.2 query-head steps) without breaking the search.

Short form for Ch. 3: *"The budget is a ceiling on counted MACs; a result may exceed the required
reduction by at most δ = 0.5 pp of the model, and every cell reports its realised value. Comparisons
between arms are made at realised reductions equalised to ±0.05 pp, not merely 'inside the band'."*

---

## 1. Three different tolerances, three different claims

| ID | Quantity | What it actually claims | Can it be defended? |
|---|---|---|---|
| `C68` | 0.1 % of a **block** (operator-switch cost) | SVD at rung *r* costs the same as prune at rung *r*, so switching operator spends no budget | **Yes, already** — attention is exact (0), MLP ≤6,528 MACs (≤0.05 % of a block), and it is enforced by construction, not tolerance |
| `M11` | 0.5 pp of the **whole model** | "This candidate is a legitimate answer to the target" | **Yes, as admission only** (see §2, §4.1) |
| `M09`/`B08` | to be chosen, **between arms** | "These two results are compared at the same budget" | **Yes at ±0.05 pp** (§3, §4.2); **no at 0.5 pp** |

The three never substitute for one another. The band is a *region of the space*; the pairing tolerance is a
*property of one rung*; the matching margin is an *equivalence bound on an estimate*.

## 2. Sources that support the construction band

### 2.1 The target is a constraint, not an equality

- **DarwinLM** (arXiv:2502.07780, COLM 2026), §3 Eq. (1): the problem is stated as
  *"Given a compression target such as sparsity ratio or speedup, DarwinLM aims to find the model with the
  best sparsity allocation adhering to this constraint"*, formalised as `max f(M) s.t. s(M) ≤ T`.
  The target enters as an inequality. A searched model need not sit *on* it.
- **EvoPress** (arXiv:2410.14649, ICML 2025), §3: the same form, `min KL` *subject to* `g(M) ≤ C`.
  Both search papers treat the budget exactly as `M11` treats it (`B_lo ≤ cost ≤ B_hi`, target at the ceiling).

### 2.2 Exact targets are unattainable, and the published procedure is "take both sides, keep the fitter"

- **EvoPress** §3, initialization: *"If the target falls between two compression levels (e.g., for block
  dropping), we initialize by randomly sampling candidates with some units compressed to the next lower
  level, and others to the next higher level, selecting the fittest among them."*
  This is the published precedent for our band + repair: the target is bracketed, both neighbouring landings
  are admissible, and fitness chooses. It is also the cleanest defence of the *asymmetry* we have
  (`budget_band` permits landing at or above the required reduction, never below): the band defines the
  admissible bracket, not a symmetric error bar.

### 2.3 Cost-neutrality is enforced by construction inside a block type

- **EvoPress** §3, level-switch mutation: *"a second unit is sampled until one with a matching level step
  size is found, and its compression level is decreased. This approach ensures that 1) the compression
  constraint is preserved…"*
- **DarwinLM** §3.2 "Level Database Generation": *"the (absolute) difference in inference time between
  adjacent levels is consistent across all levels and modules"* (already in `15_SOURCE_REGISTER` #18).

Together these say: the field keeps the budget invariant by *construction* (equal rung steps, matched
operators) and treats residual drift as the exception. Our `C68` and equal step sizes are the same design;
`M11`'s δ is the small residual that construction cannot remove on an integer lattice.

### 2.4 Realised ≠ nominal is a *named defect* in the field, with a metric attached

- **SNIPER** (arXiv:2608.12953, "Unifying Depth and Width Pruning for LLMs via Binary Knapsack
  Optimization"), abstract: *"We introduce the Compression Ratio Adherence Factor (CRAFT) to quantify
  budget fidelity, showing that while existing pruners deviate from target compression ratios by up to
  33 %, SNIPER achieves near-exact adherence with a CRAFT score of 0.98."*
- Same paper, Fig. 1 caption: *"Existing structured pruners exhibit severe 'capacity slack', with the
  actual compression ratio deviating from the target by up to 33 %. SNIPER achieves near-exact budget
  adherence with a CRAFT of 0.98, compared to the baseline average of 0.78."*
- §5.3 / Table 8: baselines *"exhibit poor adherence to the target compression ratio with CRAFTs going as
  low as 0.58"*; their table reports `Target CR`, `Observed CR`, `δ = r_t − r_o` and `CRAFT = r_o / r_t`
  side by side, e.g. target 50 % observed 42.38 % (δ = 7.62 pp), target 25 % observed 33.51 % (δ = −8.51 pp).

This is the strongest single source for `M09`/`B08`: **the published literature itself measures realised
vs target and calls the gap a reliability defect.** Our obligation is the same reporting (realised value
per cell — `M15` already mandates it) plus an adherence number. Adopting CRAFT as a reported column costs
one line and lets a panel see the fidelity of every arm.

### 2.5 0.5 pp is the field's own "off-target" flag threshold

- **EvoPress**, Table 18 note: *"Sparsity values in red are more than 0.5 % below the target. They are a
  result of BESA only enforcing a soft constraint on the effective sparsity."*

Two things follow, and both matter for defence:

1. A departure of **0.5 pp is the scale at which a leading paper bothers to mark a level as not hitting its
   target**. Choosing δ = 0.5 pp means "departures we permit would not be flagged as departures by the
   nearest comparable paper" — defensible as a *conservative* admission rule.
2. The same table reports EvoPress at 49.72 % and BESA at 49.79 % against a nominal 50 % and compares them
   head-to-head. So published comparisons routinely tolerate **0.2–0.3 pp** of realised-vs-nominal gap. Our
   0.5 pp is at the loose end of that practice *for admission*, and *wider* than what those tables do
   *for comparison* — which is exactly why the comparison margin has to be smaller than δ.

### 2.6 Pre-declaring a tolerance is normal practice — the field just does it in quality space

- **LLM-Sieve** (arXiv:2505.18350): the objective is *"to minimize parameter count subject to an
  end-to-end performance tolerance"* ε ("maintaining accuracy within a user-specified tolerance").

So declaring a tolerance is not exotic; the field typically declares it on *quality* and leaves the cost
side implicit (which is what SNIPER then criticises). We are doing the stricter thing — declaring both — and
should say so in one sentence rather than treating it as a methodological novelty.

## 3. Sources for a comparison margin (`M09`/`B08`)

- **Equivalence testing.** Lakens (2017), *Equivalence Tests: A Practical Primer for t Tests, Correlations,
  and Meta-Analyses*, Social Psychological and Personality Science 8(4):355–362, doi:10.1177/1948550617697177:
  *"In equivalence tests, such as the two one-sided tests (TOST) procedure discussed in this article, an
  upper and lower equivalence bound is specified based on the smallest effect size of interest."* and the
  paper's recommendation to *"prespecify equivalence bounds"*.
  This is the formal licence for ±0.05 pp: a *matching* claim is an equivalence claim, its bound must be
  derived from the smallest effect we intend to claim, and it must be fixed before the grid runs. It also
  forbids the tempting alternative — widening δ after seeing a failure.
- **Reporting adherence as a number** (SNIPER CRAFT, §2.4): the margin is only half the report; the other
  half is the realised value and its ratio to target for every cell.

## 4. What our own artefacts add (measured 2026-12-13, 0.5B)

### 4.1 The band's quality exposure is now measured, not asserted

`docs/audit/probes/probe_mac_tolerance_slope.py` → `outputs/runtime/probe_mac_tolerance_slope_t{0.10,0.20,0.30}.json`.
Fixed-rule operators (attention SVD / MLP prune), level-only moves of 1–2 MLP blocks
(0.2612 pp each; one query head = 0.0232 pp), fitness split 32 × 256 tokens, dense KL 6.5e-6.

| Whole target | Base realised | Base KL | Local slope (R²) | 0.50 pp costs | 0.05 pp costs |
|---|---|---|---|---|---|
| 10 % | 10.030 % | 0.4706 | **0.0247 KL/pp** (0.85) | **0.0123** | 0.00123 |
| 20 % | 20.252 % | 0.5673 | **0.0428 KL/pp** (0.95) | **0.0214** | 0.00214 |
| 30 % | 30.021 % | 1.2018 | **0.0433 KL/pp** (0.83) | **0.0216** | 0.00216 |

Curvature check (all 24 MLP blocks moved one rung, i.e. ±6.3 pp): at 30 %, +6.17 pp → 2.005 KL
(0.130 KL/pp) and −6.27 pp → 0.790 KL (0.066 KL/pp). KL is convex in compression, so the local slopes in
the table are the *smallest* local values in their neighbourhood; the band's exposure does not shrink.

**Compare with the smallest effect the design can claim.** `11_BASELINES_AND_STATISTICS.md` states the
detection floor: test KL below ~0.01 is invisible to marginal CIs and the claimable effect at 10 % is
≈0.007. In budget units, with the slopes above, that smallest effect is worth **0.16–0.41 pp** at 10 %
and **0.16–0.23 pp** at 20–30 %.

Consequences, stated plainly:

- **0.5 pp ≥ the smallest claimable effect** (1.5–3× it). No arm comparison may be made at band
  resolution. This is `M09`'s claim, now numeric.
- **0.05 pp is 12–31 % of the smallest claimable effect.** A confound that small cannot overturn an
  effect of that size, and there is room left for the composition variance in §4.3.
- For scale: the measured hybrid-vs-fixed-rule gap on the same artefacts is 0.333 KL at 10 % and 0.420 KL
  at 30 % (fitness). Against those gaps the band is 3.7 % / 5.1 % — acceptable *only* because those are
  large gaps; the arms the thesis actually adjudicates (hybrid vs prune-only vs SVD-only search) are not.

### 4.2 The margin is reachable on this ladder

One query-head step = 0.0232 pp, so ±0.05 pp = 2.2 head steps (0.19 of one MLP rung). Equalising to that
precision does not require a new ladder or a new operator — only the equaliser that `F7` already plans.

### 4.3 Composition at fixed cost varies more than the margin does

Four different single-block choices at the *same* realised reduction move KL by more than the margin does:
at 20 %, 20.774 % gave KL 0.5912 ± 0.0071 (SD over 4 draws) and 19.730 % gave 0.5468 ± 0.0018, i.e. a KL
spread of 0.007–0.014 at a fixed budget; at 30 %, 30.543 % gave 1.2290 ± 0.0127 and 29.498 % gave
1.1827 ± 0.0038. So equalising totals removes the 0.001–0.022 confound but **not** the 0.004–0.013 spread
that comes from *which* blocks were compressed — larger than the ±0.05 pp margin. Ch. 3 must therefore rest paired comparisons on the same windows and report the allocation,
not present "matched MACs" as if it controlled composition. (This is also why the `E11` split reporting and
the per-block allocation map are load-bearing, not decoration.)

### 4.4 Shrinking δ does not break the search

`docs/audit/probes/probe_band_width_operational.py` → `outputs/runtime/probe_band_width_operational.json`
(2,000 mutations per cell, hash `dd101fe7…`):

| target | δ | band | unchanged mutations | repair moves (mean) | realised spread |
|---|---|---|---|---|---|
| 10 % | 0.50 pp | 21.5 heads / 1.91 rungs | 0.000 | 8.0 | 0.252 pp |
| 10 % | 0.05 pp | 2.2 heads / 0.19 rungs | 0.000 | 8.0 | 0.030 pp |
| 20 % | 0.50 pp | 21.5 heads / 1.91 rungs | 0.000 | **3.0** | 0.478 pp |
| 20 % | 0.05 pp | 2.2 heads / 0.19 rungs | 0.000 | **12.0** | 0.032 pp |
| 30 % | 0.50 pp | 21.5 heads / 1.91 rungs | 0.000 | 4.0 | 0.240 pp |
| 30 % | 0.05 pp | 2.2 heads / 0.19 rungs | 0.000 | 4.0 | 0.030 pp |

Narrowing the band costs **repair moves** (search efficiency: at 20 %, 4× more), not feasibility. So the
0.5 pp width is justified operationally — it is the width at which the repair is cheap — and the comparison
margin is justified statistically. The two numbers are allowed to differ; conflating them is the `M09` error.

## 5. Defensible sentences for Ch. 3

> The budget is a ceiling on counted MACs per processed token. A candidate is admissible if
> `M_fixed + Σ M_i ≤ (1 − R)·M_dense` and, to stop an arm from buying quality with unspent budget, if it
> does not exceed the required reduction by more than δ = 0.5 pp of the model. δ is a *construction*
> tolerance, not an equality claim: the ladder is discrete (one query head = 0.023 pp, one MLP block's
> rung = 0.261 pp, one rung on every attention block = 0.557 pp — just above δ, so a strictly uniform
> allocation is never representable and the repair must move blocks of one type only), so an exact target
> need not exist and the two neighbouring landings are both admissible brackets (EvoPress §3).
> Membership in the band is never reported as a budget match: 0.5 pp of whole-model compression is worth
> ≈0.012 nats of KL at the 10 % target and ≈0.022 nats at 20–30 % on this model
> (`probe_mac_tolerance_slope`), i.e. 1.2–3× the smallest effect the test protocol can resolve.

> Cross-arm comparisons are made at realised reductions equalised to ±0.05 pp of each other
> (≈0.0012–0.0022 nats, 12–31 % of the smallest claimable effect), by nearest in-band landing or by
> interpolation on the KL-vs-realised-reduction curve; every cell additionally reports its realised
> reduction and its adherence ratio (CRAFT, SNIPER §5.3) so a reader can check the match.

## 6. What cannot be defended, and the files that still say otherwise

1. **"0.5 pp is safe because it is small."** It is not small: it is larger than the effect at 10 %, where
   this thesis is marginal. The defence is that it is an *admission* rule and that comparisons use a
   narrower margin.
2. **0.5 pp as a *derived* number.** It is a round 0.5 % of the model that sits just below one whole-type
   attention rung move (0.557 pp) and exactly at EvoPress's flag threshold. Present it as a
   declared engineering convention with those two anchors, not as a quantity computed from a quality
   criterion.
3. **`contract.budget_band` docstring** (`src/evohybrid/contract.py:261–271`): *"The lower bound
   implements the matched-budget comparison"* — that sentence is the `M09` error written into code. The
   lower bound implements the *anti-undershoot* rule; matching is separate.
4. **`src/evohybrid/experiments.py:148`**: `"matched": np.ptp(whole) <= budget_band_delta` — the summary
   table currently declares "matched" using δ = 0.5 pp, i.e. exactly the criterion `M09` rejects. It should
   use the 0.05 pp margin (or emit the KL-vs-MAC fit) once `F7` lands.
5. **A stale figure in two documents.** `algorithm._repair`'s docstring and `08_SEARCH.md` (E15) say one
   rung on every MLP block moves the model by **0.42 pp**. Executed arithmetic on build `dd101fe7…` gives
   **6.27 pp** (24 blocks × 1,290,240 MACs = 30,965,760). The attention figure (0.56 pp) is correct; the MLP
   one is off by ~15×. Quote 6.27 pp, or drop the MLP half of the sentence.
6. **One-sidedness must be stated.** `budget_band` allows reduction ∈ [R, R + δ]; a result can be *more*
   compressed than asked but never less. Ch. 3 should say "by at most δ more than required", not
   "±δ around the target".

## 7. Limits of the evidence in this memo

- The slopes are measured on the **fitness** split (32 × 256 tokens), not the 2,048-token test stream, and
  with **fixed-rule operators only**; operator switches are cost-neutral (`C68`), so the level-only slope is
  the right quantity for a budget exposure, but an SVD-heavy allocation could have a different curvature.
- One model (0.5B), one seed for block choice (4 draws per cell), linear fit over a ±0.5 pp span. The fit
  R² of 0.83–0.95 is dominated by the block-choice spread of §4.3; the slope is a local linearisation, and
  the far points show the true curve is convex (steeper above the operating point), so exposures quoted here
  are lower bounds for compressions above it.
- `EvoPress`'s 0.5 % note is **one-sided** ("more than 0.5 % below the target") and about *unstructured
  sparsity*, not counted MACs. It is cited as the field's reporting granularity, not as a derivation.
- SNIPER and LLM-Sieve are recent preprints; they are cited for *practice* (a fidelity metric, a declared
  tolerance), not for a theorem.

## 8. Reproduction

```bash
./.venv/Scripts/python.exe docs/audit/probes/probe_mac_tolerance_slope.py --target 0.10 \
    --out outputs/runtime/probe_mac_tolerance_slope_t0.10.json
./.venv/Scripts/python.exe docs/audit/probes/probe_mac_tolerance_slope.py --target 0.20 \
    --out outputs/runtime/probe_mac_tolerance_slope_t0.20.json
./.venv/Scripts/python.exe docs/audit/probes/probe_mac_tolerance_slope.py --target 0.30 \
    --out outputs/runtime/probe_mac_tolerance_slope_t0.30.json
./.venv/Scripts/python.exe docs/audit/probes/probe_band_width_operational.py
```

Both need `outputs/databases/qwen05_probe_v3` (build hash `dd101fe7…`) and take ≈1 min each on the 4060.
