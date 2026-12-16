# Statistics audit — Ch. 3 §3.6.5 (paired evaluation and decision rule)

**Date:** 2026-12-14 · **Auditor:** agent session, read-only against `src/`
**Scope:** §3.6.5 of the Methodology v4 draft (paired bootstrap, standard errors, seeds,
Friedman, multiple comparisons, matched-MAC, reproducibility).
**Binding documents:** `AGENTS.md`, `docs/vault/CONTRACT.md`, register rows named in §7.
**Verdict:** **[requires substantial revision of §3.6.5 — not of the design]** (§6).

> **Staleness caveat, read first.** Every measured number in this audit comes from
> `build_hash 5f62dc2100d29b1f…` / database `outputs/databases/qwen05_probe_v2`, i.e. **pre-F6**
> (the seven-step ladder landed on 2026-12-13 and makes every earlier database stale). What
> transfers is the *variance structure* — window autocorrelation, paired-vs-marginal SE ratios,
> block-bootstrap inflation — because those are properties of the test split and the allocation
> geometry, not of the compressed weights. Absolutes (KL, PPL) must be re-measured after the
> rebuild. No hybrid run exists at any budget, so nothing here is a result about the thesis arm.

---

## 0. Sources inspected and how claims are tagged

| Source | Role |
|---|---|
| `src/evohybrid/evaluate.py:27-73` | the only evaluator; aggregate KL/PPL, no per-window output |
| `src/evohybrid/experiments.py:23,76,93` | `STATIC` arm set, 1-seed static arms, test call |
| `src/evohybrid/adapters/qwen.py:50-52,59-124` | window tiling, `idx_test = arange`, split checksums |
| `src/evohybrid/config.py:100,410-417` | `eval_hash` covers `raw["evaluation"]` only; test-context validator |
| `pyproject.toml:11-17` | declared dependencies (torch, transformers, safetensors, numpy, packaging) |
| `docs/audit/probes/out/probe_25_test_protocol.json` | 4 configurations × per-window KL/NLL at 40×512, 584×512, 146×2,048 |
| `docs/audit/probes/out/probe_18_near_tied.json` | source of the quoted 4e-4 paired SE |
| `docs/audit/methodology/sampling_and_evaluation_audit_2026-12-12.md` §3.2-3.3 | original derivations of 0.0127 / 0.00043 / the 0.01 floor |
| `docs/vault/decisions/decision_matrix/{10,11,08,01,02,14}.md`, `FREEZE_BOARD.md:21` | the decision rows §3.6.5 implements |
| `docs/audit/probes/probe_statistics_365.py` (new, this audit) | reproduces every number below; output in §8 |

Tags: **[code]** verified in source · **[measured]** a number this audit computed from an
artefact · **[deduced]** derivation shown · **[calc]** arithmetic on recorded values ·
**[unverified]** needs a run that does not exist.

---

## 1. Executive assessment

| Dimension | Score | Basis |
|---|---|---|
| Appropriateness of the design | **sound** | paired window comparison, percentile interval, seeds-as-spread are all correct for this experiment |
| Consistency with the implementation | **fails** | no per-window persistence, no bootstrap in `src/`, SciPy absent, card 6.4 still deferred |
| Support by recorded evidence | **partial** | three of five quoted statistics belong to other protocols/populations (§3) |
| Reproducibility from run records | **fails today** | the rule cannot be computed from any result JSON as written |
| Dependence assumptions | **violated, measured** | lag-1 acf 0.47-0.50 on per-window KL; block bootstrap widens method-level intervals ×1.5 |
| Matched-MAC condition | **fails on every recorded run** | residuals 0.227-0.252 pp against a ±0.05 pp margin |
| Defensibility | **after correction** | the design survives; the text and the analysis path do not |

Ranked weaknesses:

1. **S1 — the decision rule has no execution path.** `evaluate_test` returns `kl, ppl,
   dense_ppl, n_tokens, context_len, n_windows` and nothing per window **[code]**
   (`evaluate.py:66-73`). Nothing in `src/` computes a bootstrap **[code]**
   (`grep -rn bootstrap src/` → one comment at `qwen.py:631`). SciPy is neither installed nor
   declared **[code]** (`pyproject.toml:11-17`). `FREEZE_BOARD.md:21` still reads
   *"6.4 paired bootstrap — deferred, optional, no gate depends on it"* **[code]** — but §3.6.5
   now makes a gate depend on it. A rule that cannot be computed from the run records decides
   nothing.
2. **S2 — the window bootstrap assumes independence the data does not have.** Per-window KL has
   lag-1 autocorrelation +0.465 to +0.499, and the *paired-difference* series for
   method-level comparisons still has acf₁ +0.473 **[measured]**. A circular moving-block
   bootstrap inflates the paired SE by ×1.33 (b=3), ×1.48 (b=5), ×1.61 (b=10) on
   fixed-vs-searched, and ×1.10/×1.16/×1.19 on the near-tied pair **[measured]**. The plain
   i.i.d. window bootstrap is therefore anti-conservative by 10-60% depending on the pair — on
   exactly the comparisons that decide the thesis.
3. **S3 — "at matched realized MACs" is false for every recorded run.** The three arms sit at
   20.2519 / 20.2287 / 20.2274 % whole-model reduction against the frozen anchor of 20.0000 %
   with a ±0.05 pp margin: residuals 4.5-5.0× the margin **[measured]**, and B08's
   deterministic adjustment is unimplemented **[code]** (`11_BASELINES_AND_STATISTICS.md:16`).
4. **S4/S5 — three of five quoted statistics are misattributed.** 0.013 is the retired 40×512
   marginal SE (the adopted protocol gives 0.0067); 4×10⁻⁴ is a *one-rung* pair on *fitness*
   windows (the test protocol gives 9.2×10⁻⁴ for two searched allocations); and the sentence's
   implied mechanism — more tokens, more precision — is wrong (584×512 windows beat 146×2,048
   by 1.4× at equal tokens) **[measured]**.

---

## 2. Issue register

| id | Issue | Evidence | Severity | Why it matters | Required action | Contract impact |
|---|---|---|---|---|---|---|
| S1 | Rule has no implementation or data path | `evaluate.py:66-73`; `grep bootstrap src/`; `pyproject.toml:11-17`; `FREEZE_BOARD.md:21` | **Critical** | The rule cannot be computed from the run records; "all analysis is computed … directly from the run records" is false as built | Port the per-window return of `probe_25_test_protocol.py:47-98` into `evaluate_test` (sum over `[:, :-1]`); add `src/evohybrid/stats.py`; add `scipy` to an `analysis` extra; close card 6.4 explicitly. `eval_hash` covers `raw["evaluation"]` only (`config.py:100`) → **no rebuild** | Implementation correction |
| S2 | i.i.d. window bootstrap invalid under serial dependence | acf₁ 0.465-0.499 per arm; paired-diff acf₁ 0.134-0.490; block SE 0.000919→0.001091 (b=5)→0.001079 (b=10) **[measured]** | **Critical** | Nominal 95% is not 95%; intervals 10-60% too narrow, widest error on method-level comparisons | Report a circular moving-block bootstrap with b=10 (~15 blocks); keep the i.i.d. interval as a printed design-effect check | Clarification of V14 ("paired bootstrap **with moving blocks** over windows") |
| S3 | Matched-MAC condition unmet by every recorded run | `probe_25.configurations`: 0.202519/0.202287/0.202274 vs anchor 0.20, margin ±0.0005 **[measured]** | **Major** | Arms sit at the band ceiling; a matched-band comparison was explicitly rejected by B08 | Apply B08's single deterministic fitness-blind adjustment (one MLP rung = 0.2612 pp clears 20.25→19.99), re-evaluate, record `anchor/residual/margin_holds/adjustment` per pair; quote the margin's price (0.0012-0.0022 nats) beside the table | Implementation of a frozen row (B08) |
| S4 | Marginal SE quoted for the retired protocol | 40×512 → 0.01269 **[measured]**; 146×2,048 → 0.00666 **[measured]** | **Major** | A reader checking 298,862 tokens finds half the stated SE | Rewrite as "0.0127 at the retired 40×512 protocol; 0.0067 at the adopted 146×2,048". Keep the 0.01 floor — it is a half-width statement (0.013 at both protocols) and survives | Wording |
| S5 | Paired SE quoted from the wrong population | `probe_18`: 0.0004308 at 128×512 = 65,408 tokens, parent + one-rung children **[measured]**; test protocol near-tied: 0.000920 **[measured]** | **Major** | Overstates precision 2.2× and mislabels a one-rung pair as "near-identical" | Quote both measured values and the correct mechanism: precision is set by the number of independent windows and the size of the allocation gap, not by tokens | Wording + one re-measurement post-rebuild |
| S6 | `dense_roundoff` clause absent | `10_EVALUATION.md:27` (V19, audit row "MISSING"); result JSONs still carry `noise_floor` | Minor | Reader cannot tell the 6.5e-6 residual was examined | One clause: 6.5e-6 is float round-off; the sampling SE is ~700× larger | Wording (V19 already applied in code) |
| S7 | 10,000 resamples unpinned and inconsistent with precedent | Chapter 10,000; `probe_22:37` and `analyze_63.py:22` use 20,000; width 0.003504/0.003579/0.003601 at 1k/10k/100k **[measured]** | Minor | 10,000 is sufficient (±1.4%); the defect is silent divergence from the scripts that produced archived intervals | Keep 10,000, pin it in B10, record the bootstrap seed (probes use 0; §3.6.5 names none) | Wording (B10) |
| S8 | Percentile interval appropriate; seed and accuracy not stated | percentile [+0.013430,+0.017008] vs t [+0.013449,+0.017085]; skew −0.891 **[measured]** | Minor | Percentile is fine at n=146 (agrees with t to ~0.5%); reproducibility is not, with no seed in the rule | Keep percentile, record the seed, state the ±1% accuracy | Wording |
| S9 | No guard that per-window and token-weighted means coincide | `evaluate.py:67` divides by total tokens; `mean(per_window/2047) == stored kl` for all four arms **[measured]** | Minor | True only while every window carries exactly 2,047 scored tokens | State the identity and assert equal per-window counts in the analysis | Wording |
| S10 | PPL / log-PPL terminology undefined | `ppl = exp(Σnll/n_tok)`; `exp(mean per-window NLL)` reproduces `ppl` for all arms **[measured]** | Minor | "difference in log-perplexity" is correct but not defined, and averaging raw PPL would be a different (Jensen-biased) number | Write once: Δ log PPL = Δ nats/token = log(PPL_a/PPL_b); per-window values averaged in log space | Wording |
| S11 | All-three-seeds rule: power cost and interpretation unstated | power at d/SE = 2 / 3 / 4 = 0.137 / 0.616 / 0.939 if seeds were independent; shared windows place the truth between p and p³ **[deduced]** | **Major** | It is an allocation-robustness requirement, not three replications, and it deliberately trades power for specificity | Keep it; say what it buys and costs; report per-seed differences and signs beside the mean | Wording of R05 (already *Proposed*) |
| S12 | Multiplicity: the positive claim is a union over budgets | §3.6.5 "answered negatively if … not … at any budget" ⇒ positive = ∃ budget **[deduced]** | Moderate | Seed conjunction makes each win conservative, so pairwise multiplicity is not binding; the "at some budget" union (3 budgets × 5 comparators) is | Pre-specify the two RQ-defining comparators (fixed rule, OBS-only); report the rest descriptively; if "some budget" is claimed, BH-FDR q=0.05 across three budgets | **Requires approval** (R05 wording) |
| S13 | Friedman as described is not runnable and its null is invalid | needs one value per arm per block, hybrid has 3 seeds; B10 says "across arms/targets", chapter says "each budget, windows as blocks"; Q=263.60, df=2, p=5.8e-58 on 3 arms **[measured]** | Moderate | Unbalanced design; serially dependent blocks (effective n≈66) invalidate the χ² reference; the statistic is driven entirely by the fixed rule's 0.11-nat gap and cannot adjudicate the hybrid | Drop, or keep descriptive on one stated allocation per arm with a block-bootstrap null | **Requires approval** (B10 wording) |
| S14 | No stated policy for failed/missing runs | `experiments.py:76-104`: a failed run writes nothing **[code]** | Minor | With 45 runs the "all seeds" rule is undefined when a seed is missing | State: missing seed ⇒ comparator "not evaluable" at that budget; never impute | Wording |
| S15 | Archived per-window probes carry the pre-V12 divisor | `probe_25:74` sums over all T and divides by T−1 (+0.05% at 2,048); `probe_22:57-58` divides by 512 over 512 positions (+0.2% at 512) **[code]** | Minor | Multiplicative and common to both arms → differences shrink by the same 0.05%; must not be ported | Sum over `[:, :-1]`, divide by L−1, assert against the aggregate | Implementation correction |
| S16 | Test windows are a full tiling, not "evenly spaced"; no guard | `qwen.py:50-52` (`view`), `:115` (`arange`) **[code]** | Minor | At n_test=146 coverage is complete (299,008 of 299,078 tokens) so the prefix defect cannot fire — but lowering n_test silently restores it | Add V13's promised coverage assertion; correct "evenly spaced" to "complete tiling" | Wording + guard |

---

## 3. Numerical verification

Inputs: `probe_25_test_protocol.json` (per-window vectors, 4 configurations, three protocols),
`probe_18_near_tied.json`, `evaluate.py`. All arithmetic in `probe_statistics_365.py`; output in §8.

| Claim in §3.6.5 | Recomputed | Inputs | Status |
|---|---|---|---|
| "marginal SE ≈ 0.013 KL on roughly 20,000 tokens" | **0.012690** at 40×512 (20,440 tokens), fixed rule; per-window SD 0.080256 | `probe_25.current_40x512` | **Verified for the retired protocol.** At 146×2,048 / 298,862 tokens: **0.006661** |
| "paired SE ≈ 4×10⁻⁴ for near-identical allocations at 65,536 tokens" | **0.0004308** at 128×512 = 65,408 tokens, parent + one-rung children | `probe_18.budgets.65536.se_of_paired_delta` | **Misattributed**: one-rung population, fitness windows. At the test protocol: **0.000920** (flat−staged) |
| "paired interval far more sensitive than marginal" | fixed-vs-flat: 0.006661 → 0.004736 (**1.4×**); near-tied: 0.003657 → 0.000920 (**4.0×**); probe_18: 0.00868 → 0.00043 (**20×**) | §8 B/B′ | **Verified, but the factor is 1.4-20×** depending on the pair; the docs' "10-45×" shorthand does not hold for method-level comparisons at the test protocol |
| "differences below ≈0.01 nats/token are near the resolution limit" | marginal 95% half-width 0.0127-0.0130 at both protocols; paired half-width 0.0018 (near-tied), 0.0093 (method-level) | §8 B/B′ | **Correct as a statement about unpaired reading**; restate it that way, since the paired design resolves ~0.002 |
| "146 windows, 298,862 tokens" | 146×(2,048−1)=298,862; stream 299,078, tiling drops 70 remainder tokens | `probe_25.protocols.stream_2048`; `qwen.py:50-52` | Verified |
| "every condition on the same windows and token positions" | one `ids` tensor from `splits["test"]`; `idx_test = arange(n_test)` → seed-independent | `qwen.py:115`, `experiments.py:93` | Verified |
| PPL = exp(mean NLL); log-PPL = mean NLL | reproduces `ppl` exactly for all four arms (13.0764 / 20.8191 / 18.4812 / 18.7587) | §8 A | Verified |
| "10,000 resamples" | width 0.003504 / 0.003579 / 0.003601 at 1k / 10k / 100k | §8 E | Sufficient |
| "computed with NumPy and SciPy" | SciPy absent from `pyproject.toml` and from `.venv` | `pyproject.toml:11-17` | **Not true as built** |

Not verifiable with existing artefacts **[unverified]**: paired SE for a one-rung pair at the
2,048 test protocol (no such pair was ever evaluated there); realised-MAC residuals at 10 % and
30 % (no runs); any hybrid-vs-comparator interval (no hybrid run).

### 3.1 Quantities the section needs and does not have

| Quantity | Value | How |
|---|---|---|
| lag-1 acf of per-window KL (fixed / staged / flat) | +0.499 / +0.466 / +0.465 | §8 C |
| paired-diff acf₁ (fixed−flat / fixed−staged / flat−staged) | +0.473 / +0.490 / +0.134 | §8 C |
| variance inflation, moving-block b=10 (theoretical, lags 1-5) | 2.59 / 2.66 / 1.41 | §8 C |
| empirical block-bootstrap SE, near-tied pair, b=1/3/5/10/20 | 0.000919 / 0.001004 / 0.001091 / 0.001079 / 0.000904 | §8 C |
| same pair at 584×512 | SE 0.000644, mean +0.013251, t=20.6 | §8 D |
| power of the seed conjunction, d/SE=1/2/3/4 | 0.005 / 0.137 / 0.616 / 0.939 (independent seeds; between p and p³ with shared windows) | §8 F |
| Friedman Q (3 compressed arms, 146 blocks) | 263.60, df=2, p=5.8e-58 — descriptive only | §8 G |
| matched-MAC residuals vs 20.0000 % anchor | 0.2519 / 0.2287 / 0.2274 pp = 5.0 / 4.6 / 4.5 × the 0.05 pp margin | §8 H |

Note on b=20: with 146 windows that is ~7 blocks, and the empirical SE falls to 0.000904
*below* the i.i.d. value. That is estimator instability, not evidence of less dependence —
report b=10, not b=20.

---

## 4. Recommended statistical protocol

### 4.1 Clarifications (wording only — no new work, no artefact invalidated)

1. Fix the antecedents: 0.0127 → retired 40×512; 0.0067 → adopted 146×2,048; 4×10⁻⁴ →
   one-rung fitness pair.
2. State that precision is set by the number of independent windows and the allocation gap,
   not by the token count; cite the 584×512 vs 146×2,048 comparison.
3. Define once: Δ log PPL = Δ nats/token = log(PPL_a/PPL_b); per-window values averaged in log space.
4. Say what the all-three-seeds rule buys (allocation robustness) and costs (power p…p³).
5. State the aggregation identity (mean of per-window = token mean at equal window length).
6. Record the bootstrap seed; pin 10,000 resamples in B10.
7. Add the `dense_roundoff` clause (V19) and the missing-run policy.
8. Correct V13's "evenly spaced" to "complete tiling" and add the coverage assertion.

### 4.2 Implementation corrections (small; no rebuild)

1. Persist `per_window_kl`, `per_window_nll_compressed`, `per_window_nll_dense` from
   `evaluate_test`, summing over `[:, :-1]`, and assert the aggregate against the existing
   scalars. `eval_hash` covers only `raw["evaluation"]` **[code]** (`config.py:100`), so this
   changes no hash and invalidates no stored artefact.
2. Add `src/evohybrid/stats.py`: paired circular moving-block bootstrap (b=10, 10,000 draws,
   seed recorded), paired analytic SE as a cross-check, descriptive Friedman over one
   allocation per arm.
3. Implement B08's anchor matching (±0.05 pp against the target midpoint; one deterministic,
   fitness-blind single-block adjustment; "unmatched" reported as unmatched).
4. Regenerate the two archived probes' per-window vectors (`probe_22`, `probe_25`) only if they
   are quoted again — their values are 0.05-0.2% high (S15).

### 4.3 Methodological changes requiring approval

1. **V14** — the reported interval becomes a *paired moving-block* bootstrap (b=10). Same
   design, different interval width (10-60% wider depending on the pair).
2. **R05** — pre-specify the confirmatory comparators (fixed rule, OBS-only) and the
   multiplicity policy for any "beats at some budget" claim (BH-FDR q=0.05 across three budgets).
3. **B10** — decide the Friedman row: drop it, or keep it descriptive with the per-arm
   allocation choice stated.

---

## 5. Paper-ready statements

### 5.1 Can be claimed now

> Comparisons are paired on the same 146 held-out windows (146 × 2,048 tokens, 298,862 scored
> positions). The reported interval is a moving-block bootstrap over windows (block length 10),
> which accounts for the serial dependence of consecutive windows of one continuous stream; the
> i.i.d. window interval is reported alongside as a design-effect check.

> At the adopted protocol the marginal standard error is 6.7×10⁻³ nats/token and the paired
> standard error for two searched allocations is 9.2×10⁻⁴ — pairing recovers a factor of four on
> the comparisons that decide the thesis, and it is the number of independent windows, not the
> token count, that sets that precision.

> Three seeds are reported as a spread with their allocations. The superiority claim must hold
> for each of three allocations on the same windows: this is an allocation-robustness
> requirement, not accumulated evidence, and it is deliberately conservative.

### 5.2 Requires qualification

- The 0.01-nat floor: true for unpaired reading (half-width 0.013), roughly 5× coarser than the
  paired design's resolution (0.002). Quote both numbers.
- The all-three-seeds rule as a "decision rule": state its power cost.
- Any comparison at the currently recorded MACs: the arms are 0.23-0.25 pp from the anchor and
  B08 is unimplemented.

### 5.3 Should not be claimed yet

- "Matched realized MACs" for any existing result.
- Any Friedman *p*-value as evidence.
- Any hybrid-vs-comparator difference: no hybrid run exists, and both arms of the only recorded
  pair ran the pre-E11 mutation set with a constant attention/MLP split.

---

## 6. Final verdict

**Requires substantial revision — of §3.6.5, not of the design.**

The paired-bootstrap approach, percentile interval, seed-spread treatment and per-arm matching
protocol are appropriate and were chosen before the data. What fails is the execution and the
arithmetic bolted onto it: the rule has no implementation and no per-window data (S1), one
resampling assumption is measurably violated on the comparisons that decide the thesis (S2),
the matching condition is unmet by every recorded run (S3), and three of five quoted statistics
belong to protocols or populations the section no longer uses (S4/S5).

None of this requires a new experiment class, a new comparator, or a change of research
question. It requires one small code change (per-window persistence + a stats module), one
interval-definition amendment (V14), one approval item (R05's multiplicity policy), and a
rewrite of five sentences.

**Design unchanged. Execution blocked on S1. Text wrong on S4/S5. Intervals too narrow on S2.**

---

## 7. Decision-ID map (§3.6.5 ↔ register)

| Row | File | Relation | Status |
|---|---|---|---|
| V14 | `10_EVALUATION.md:22` | paired bootstrap is the only arm-comparison interval | Decided (needs the moving-block amendment) |
| V15 | `10_EVALUATION.md:23` | detection floor ≈0.01 nats | **Proposed** |
| V19 | `10_EVALUATION.md:27` | `dense_roundoff` vs a separate bootstrap SE | Applied 2026-12-14 in code; clause owed in §3.6.5 |
| V13 / D07 | `10_EVALUATION.md:21` | 146 × 2,048 whole-stream test protocol | Decided (adviser-accepted 2026-12-13) |
| R05 | `01_RESEARCH_FORMULATION.md:13` | falsification condition; §3.6.5 is its written form | **Proposed** |
| R04 | `01_RESEARCH_FORMULATION.md:12` | per-budget effect size; §3.6.5 states only the floor | **Proposed** |
| B10 | `11_BASELINES_AND_STATISTICS.md:18` | 3 seeds searching / 1 static (45 runs), paired bootstrap per pair, Friedman | Decided (count); Friedman wording open |
| B08 / M09 | `11:16`, `03:20` | matching at realised MACs, ±0.05 pp vs the target midpoint | Decided 2026-12-13; **implementation pending** |
| B03 | `11:11` | uniform comparator as shared-fraction + repair, one instance per operator rule | Decided; implementation pending |
| E09 | `08_SEARCH.md:19` | seed count (3 searching, 1 static) | **Proposed** |
| S02 | `02_MODEL_SCOPE_AND_GEOMETRY.md:10` | 1.5B out of the matrix, one seed → descriptive intervals | Decided |
| F7 | `14_FREEZE_GATE.md:32` | froze B03/B08 matching rules | Closed 2026-12-13 |
| 6.4 | `FREEZE_BOARD.md:21` | paired bootstrap "deferred, optional, no gate depends on it" | **Contradicted by §3.6.5** — must be closed or the rule defused |

---

## 8. Reproducing the numbers

```
$ ./.venv/Scripts/python.exe docs/audit/probes/probe_statistics_365.py
build_hash 5f62dc2100d29b1f7728a4661d44456f3b02753f84501964209d64b9d2ef19fc   db outputs/databases/qwen05_probe_v2
protocols: current_40x512=40x512=20,440t, stream_512=584x512=298,424t, stream_2048=146x2048=298,862t

== A. per-window integrity, stream_2048 (146 x 2048, 2047 scored/window) ==
dense                n=146 mean/2047=0.000000 stored_kl=0.000000 ppl=13.0764 exp(mean nll)=13.0764 match=True
fixed_rule_20        n=146 mean/2047=0.493933 stored_kl=0.493933 ppl=20.8191 exp(mean nll)=20.8191 match=True
searched_staged_20   n=146 mean/2047=0.371495 stored_kl=0.371495 ppl=18.4812 exp(mean nll)=18.4812 match=True
searched_flat_20     n=146 mean/2047=0.386763 stored_kl=0.386763 ppl=18.7587 exp(mean nll)=18.7587 match=True

== B. marginal SE of mean per-window KL (nats/token) ==
fixed_rule_20        mean=0.493933 sd=0.080484 SE(146 windows)=0.006661 SE(40 windows)=0.011168
searched_staged_20   mean=0.371495 sd=0.041390 SE(146 windows)=0.003425 SE(40 windows)=0.006158
searched_flat_20     mean=0.386763 sd=0.044186 SE(146 windows)=0.003657 SE(40 windows)=0.007023
-- retired 40x512 protocol, reproduced from probe_25 'current_40x512' --
fixed_rule_20        mean=0.479449 sd=0.080256 SE(40)=0.012690
searched_staged_20   mean=0.362841 sd=0.044390 SE(40)=0.007019
searched_flat_20     mean=0.374055 sd=0.043347 SE(40)=0.006854

== B'. paired SE and interval, 146 x 2,048 ==
fixed_rule_20     -searched_flat_20   mean=+0.107170 analyticSE=0.004736 bootSE=0.004739 95%CI=[+0.098136,+0.116759] width=0.018623 t=22.6 skew=+0.730
fixed_rule_20     -searched_staged_20 mean=+0.122438 analyticSE=0.004797 bootSE=0.004789 95%CI=[+0.113402,+0.132214] width=0.018812 t=25.5 skew=+0.617
searched_flat_20  -searched_staged_20 mean=+0.015267 analyticSE=0.000920 bootSE=0.000921 95%CI=[+0.013430,+0.017008] width=0.003579 t=16.6 skew=-0.891

== C. serial dependence and the block bootstrap ==
fixed_rule_20        acf lags1,2,3,5,10 = +0.499 +0.268 +0.090 +0.014 +0.038
searched_staged_20   acf lags1,2,3,5,10 = +0.466 +0.255 +0.169 -0.057 -0.085
searched_flat_20     acf lags1,2,3,5,10 = +0.465 +0.288 +0.140 -0.024 -0.101
diff fixed_rule_20-searched_flat_ acf1..5 = +0.473 +0.221 +0.156 +0.100 +0.047  inflation b=1,3,5,10: 1.00 1.78 2.19 2.59  SEratio: 1.00 1.33 1.48 1.61
diff fixed_rule_20-searched_stage acf1..5 = +0.490 +0.227 +0.157 +0.114 +0.058  inflation b=1,3,5,10: 1.00 1.80 2.23 2.66  SEratio: 1.00 1.34 1.49 1.63
diff searched_flat_-searched_stage acf1..5 = +0.134 +0.055 +0.049 +0.083 -0.084  inflation b=1,3,5,10: 1.00 1.22 1.35 1.41  SEratio: 1.00 1.10 1.16 1.19
block L= 1: SE=0.000919 95%CI width=0.003608
block L= 3: SE=0.001004 95%CI width=0.003972
block L= 5: SE=0.001091 95%CI width=0.004313
block L=10: SE=0.001079 95%CI width=0.004226
block L=20: SE=0.000904 95%CI width=0.003543

== D. segmentation: same pair at 584x512 vs 146x2048 ==
stream_512   n= 584 mean=+0.013251 pairedSE=0.000644 acf1=+0.272 SE*sqrt(1+2acf1)=0.000799 t=20.6
stream_2048  n= 146 mean=+0.015267 pairedSE=0.000920 acf1=+0.134 SE*sqrt(1+2acf1)=0.001036 t=16.6

== E. resample-count stability (i.i.d., near-tied pair) ==
n=  1000 CI=[+0.013458,+0.016962] width=0.003504
n= 10000 CI=[+0.013430,+0.017008] width=0.003579
n=100000 CI=[+0.013425,+0.017026] width=0.003601

== F. power of the 'all three seeds' conjunction ==
d/SE= 1.0: per-seed=0.170 all-3 (independent)=0.005 range=[0.170,0.005] given shared windows
d/SE= 1.5: per-seed=0.323 all-3 (independent)=0.034 range=[0.323,0.034] given shared windows
d/SE= 2.0: per-seed=0.516 all-3 (independent)=0.137 range=[0.516,0.137] given shared windows
d/SE= 2.5: per-seed=0.705 all-3 (independent)=0.351 range=[0.705,0.351] given shared windows
d/SE= 3.0: per-seed=0.851 all-3 (independent)=0.616 range=[0.851,0.616] given shared windows
d/SE= 4.0: per-seed=0.979 all-3 (independent)=0.939 range=[0.979,0.939] given shared windows

== G. Friedman across the three compressed arms, 146 windows as blocks ==
n=146 k=3 rank sums=[435. 158. 283.] Q=263.60 df=2 p=5.75e-58
  (descriptive only: independent-block null, serially dependent blocks)

== H. matched-MAC residuals against the frozen anchor (B08) ==
fixed_rule_20        whole=20.2519%  residual vs 20.0000% = 0.2519 pp = 5.0x the 0.05 pp margin
searched_staged_20   whole=20.2287%  residual vs 20.0000% = 0.2287 pp = 4.6x the 0.05 pp margin
searched_flat_20     whole=20.2274%  residual vs 20.0000% = 0.2274 pp = 4.5x the 0.05 pp margin

== I. the quoted 4e-4: what probe 18 actually measured ==
n_windows=128 context=512 tokens=65408 se_paired=0.0004308 se_marginal=0.00868 mean|delta|=0.001448 populations=parent+1-rung children
```

The probe reads only artefacts on disk (no model, no GPU, no database) and writes
`docs/audit/probes/out/probe_statistics_365.txt`.

---

## 9. Audit boundary

Audited: §3.6.5 as written, the evaluator and runner that feed it, the artefacts it quotes, and
the register rows it implements.

Not audited, and not claimed: the correctness of the compressed weights (that is
`paper-implementation-fidelity-audit`'s pass), zero-shot/PPL literature comparability, the
search's own power (covered by `sampling_and_evaluation_audit_2026-12-12.md` §3.2), and any
result of a hybrid run — none exists. Every number here predates the F6 ladder rebuild.
