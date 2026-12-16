# Final Verification Audit — Chapter 3 (CSC198_Chapter3_Working_Final_v2.docx)

Scope: verification only. No code, configuration or manuscript file was modified. All evidence below is
read from the repository at commit `b95e2e2` (branch `1.5b`) plus the untracked probe outputs already on
disk. Where evidence is missing it is named as missing rather than inferred.

Binding documents read: `AGENTS.md`, `docs/vault/CONTRACT.md` (S02 at 620–625, IV at 628+).
Manuscript read: `docs/misc/CSC198_Chapter3_Working_Final_v2.docx` (149 paragraphs, 11 tables).

---

## 1. Executive verdict

**Ready to freeze after minor corrections.** No critical defect was found: the methodology as written is
implementable, the operators are described as they are implemented, the budget and comparison machinery
exist and run, and the statistical rule is internally consistent in kind. Six items must be fixed before
freeze; four are one-sentence wording corrections, one is a false claim that must be replaced, and one is a
missing limitation row.

Mandatory before freeze (all manuscript-only; none requires a code or experiment change):

1. §3.6.1: delete or replace the sentence "the MLP ladder cannot be traversed by SVD at these ratios
   without a rank collapse". It is false — the built database has an SVD entry on every MLP rung of every
   MLP block, down to rank 234 (26.1% of the kept dimension). Evidence: `outputs/databases/qwen05_probe_v4/modules/L*.mlp.json`;
   `docs/audit/probes/out/probe_ch3_reaudit.json` → `B_ladder.svd_mlp_coverage = true`, `min_svd_rank_frac = 0.2612`.
2. §3.6.2: the "about 0.009 nats" resolution is computed from the i.i.d. paired standard error, but the
   decision rule (§3.6.5) uses the block-bootstrap interval, which is ~1.6× wider. State ~0.015 nats for
   the interval the rule actually uses, or state both.
3. §3.2.1 and §3.6.2: the 1.5B scale check is described as scheduled work and counted inside the matrix
   totals (49 configurations, ~140 h) without the approval condition CONTRACT S02 requires.
4. §3.6.1 / Table 3.6: the search budget is never stated in evaluations or tokens, so the random-search
   arm's 2.5× smaller token budget is only implicit.
5. §3.4.6: the local-error example is over-general ("on attention blocks") and its second clause
   ("model-level KL ranks SVD ahead") is not supported by any stored probe.
6. §3.3.3 / Table 3.9: the `L23.o_input` calibration exception is reported in text but carries no
   limitation row, and the criterion is not described as a *relative* change of an already-small quantity.

Optional (no freeze consequence): §3.2.2's "a removed channel costs and stores mn"; a defined test
statistic for the Holm step; λ = 16 versus CONTRACT's "To be determined experimentally"; "draws from the
same candidate space" for random search; regenerate the stale `outputs/results/smoke_v4/matching.json`;
`baselines.py`'s `search_budget` field is a constant; the 1.5B config still carries three targets and three
seeds.

---

## 2. SVD implementation verification

### Implementation (exact)

`src/evohybrid/database.py:153-159`:

```
L          = cholesky((H + Hᵀ)/2)          in float64          # H is the damped covariance
U, Σ, Vᵀ   = svd(W_float64 @ L, full_matrices=False)
B          = solve_triangular(L, Vᵀ, upper=False, left=False)  # B = Vᵀ L⁻¹
return U * Σ, B                                                 # A = U Σ_r
```

`src/evohybrid/adapters/qwen.py:299-313`: `SVDLinear.forward: y = F.linear(F.linear(x, b), a, bias)`,
i.e. `Ŵ = A B`. Storage: `A, B = A[:, :rmax].to(store_dtype), B[:rmax].to(store_dtype)` with
`store_dtype = bfloat16` (`database.py:252`, `configs/qwen05_probe.json → build.storage.dtype`); one
decomposition per matrix, sliced at load (`database.py:782-783`). Damping before factorisation:
`damped_hessian(..., damp=0.01)` at `database.py:224-225, 274-275`.

### Manuscript (exact)

Eq. 3.7 (§3.4.4): "A = U_r Σ_r, B = V_rᵀ S⁻¹, Ŵ = A B", with "the damped covariance is factorized as
H = S Sᵀ", "factorization is computed in float64", "Both factors are stored in bfloat16", "One
decomposition is stored per matrix and sliced to the rank each rung needs."

### Verdict: match, with the unbalanced split disclosed rather than hidden

The implementation is the **unbalanced** form A = U_r Σ_r, B = V_rᵀ S⁻¹ — the same convention the
manuscript writes. The manuscript does not present the balanced form as its own: §3.4.4 explicitly names
the source method's balanced split (U_r Σ_r^{1/2}, Σ_r^{1/2} V_rᵀ S⁻¹), states that this build stores the
unbalanced pair, and states that the two "reconstruct the same matrix at every rank" so the split "changes
conditioning, not the approximation". That is the correct relationship. No correction needed.

Three residual points, none a discrepancy:

- The manuscript writes S⁻¹; the code uses a triangular *solve*. Same matrix, better conditioned. Not a
  mismatch.
- "changes conditioning, not the approximation" is a first-order rounding argument, not a measured result.
  With a relative-precision format the per-element rounding is split-invariant to first order and bf16
  shares fp32's exponent range, so no overflow risk; but no test or probe isolates the bf16 storage error
  of the stored pair. `tests/test_obs_svd_math.py` verifies the residual equals the discarded singular
  values and full-rank exactness **in float64**; `tests/test_database_v2.py:81` verifies only that an
  applied SVD block yields finite logits. The stored-payload accuracy is exercised only indirectly, by the
  executed block-error diagnostic (`outputs/databases/qwen05_probe_v4/block_errors.json`). Low severity;
  no action required for freeze.
- Matrix dimensions and the de-whitening direction are consistent: `B = Vᵀ L⁻¹` is (r × d_in),
  `A = U Σ` is (d_out × r), and `A B = U Σ Vᵀ L⁻¹ = W L L⁻¹ = W` at full rank.

---

## 3. Statistical decision rule assessment

### Verified components

| Component | Manuscript | Evidence | Status |
|---|---|---|---|
| 146 test windows, 2,048 context | §3.6.5 | `configs/qwen05_probe.json` `evaluation.test.n_windows=146`; `n_tokens=298,862`; 146×2,047 = 298,862 exactly | ✔ |
| Paired window-level differences | §3.6.5 Eq. 3.11–3.12 | `src/evohybrid/evaluate.py` writes `window_kl`, `window_nll`, `window_dense_nll` per window | ✔ implementable |
| Paired SE ≈ 0.0048 | §3.6.2 | `docs/audit/probes/out/probe_statistics_365.txt` B′: analyticSE 0.004736 / 0.004797 | ✔ |
| lag-1 acf ≈ 0.5, dependence within 3 windows | §3.6.5 | same file C: +0.499 / +0.466; lags 2,3 = 0.27, 0.09 | ✔ |
| block = 10 inflates SE ≈ 1.6× | §3.6.5 | same file C: SEratio 1.61, 1.63 at b=10 | ✔ |
| block 20 uninformative (7 blocks) | §3.6.5 | 146/20 = 7.3 | ✔ |
| 10,000 resamples | §3.6.5 | same file E: CI width stable 1k → 100k | ✔ (choice, not a finding) |
| three seeds, per-seed intervals, no cross-seed interval | §3.6.5 | `configs` seeds [0,1,2]; `smoke_v4` record has no cross-seed field | ✔ |
| all-seeds conjunction power 14% at 2 SE | §3.6.5 | probe_statistics F: 0.1373 (independent); `probe_ch3_reaudit.json` J_power 0.1374 | ✔ |
| Kl noise floor by budget 0.0011 / 0.0020 / 0.0016 | §3.6.2, §3.6.5 | `outputs/runtime/probe_mac_tolerance_slope_t0.{10,20,30}.json` `kl_at_band_width_0.05pp` = 0.0010962 / 0.0020419 / 0.0015762 | ✔ exact |

### Defect 1 — the resolution quoted in §3.6.2 is not the resolution of the interval the rule uses

§3.6.2: "The paired standard error … is about 0.0048 nats, so a two-sided 95% interval excludes zero only
when the gap exceeds about 0.009 nats." 0.0048 × 1.96 = 0.0093 — but this is the *i.i.d.* interval.
§3.6.5 adopts the circular paired moving-block bootstrap at block length 10, which inflates the paired SE
by 1.61 on the same data (probe_statistics_365 C). The operative threshold is therefore
0.0048 × 1.61 × 1.96 = **0.0149 nats**, 1.6× the quoted figure. This matters because §3.6.2 uses the 0.009
figure to argue that "at 10% a real operator effect is expected to sit near the interval's resolution".
The direction is conservative (the cells are harder than stated, not easier), so no claim is overstated,
but the number is wrong for the rule as adopted. Minimum action: replace 0.009 with ~0.015, or state both.

### Defect 2 — the smallest-effect floor is formally part of the rule but can never bind

The floor is 0.0011–0.0020 nats; the interval criterion requires each seed's gap to exceed ~0.0093 (i.i.d.)
or ~0.0149 (as adopted). Every seed passing criterion (i) implies a seed-mean gap far above the floor, so
criterion (ii) is arithmetically implied by criterion (i) at this sample size — the floor is 4.5× to 13.6×
smaller than the interval threshold. It is therefore a harmless, conservative claim-bound, not an
operative test. It should stay (removing it would weaken nothing and gain nothing) but should not be
described as doing inferential work it cannot do at 146 windows.

### Answers to the six specific questions

1. **Is the KL-versus-MAC relationship supported enough to justify the threshold?** Locally, yes. Each
   floor is a *local* slope measured at that budget over a ±0.52 pp window (four perturbation cells × four
   draws), fitted r² = 0.80 / 0.94 / 0.67 at 10 / 20 / 30 %. It is not extrapolated across budgets.
2. **Is it approximately linear over the relevant range?** No — globally it is strongly convex: cell means
   are 0.484–0.505 nats at 10 %, 0.510–0.552 at 20 %, 1.129–1.159 at 30 % (same three files). Linear only
   locally, which is how it is used.
3. **Could the local slope mislead?** Only mildly. The 30 % fit (r² 0.67) gives 0.0315 KL/pp versus a
   pairwise cell slope of 0.0403, so the 30 % floor may understate by ~25 %. It cannot mislead the
   decision, because the floor never binds (above).
4. **Primary criterion or sensitivity analysis?** Formally primary (criterion ii of three); operationally
   a bound that is dominated by criterion (i).
5. **Would strict 0.05-pp matching plus reported residuals be a stronger safeguard?** Yes, and §3.6.3
   already has it: the margin removes the confound instead of bounding it, and requires a pair to be
   re-measured after adjustment. The stronger *attribution* test is the one already specified as a
   diagnostic in §3.6.3 — residual × local slope compared with the observed difference — because it is
   pair-specific rather than a flat worst case. Recommended framing: matching is the safeguard, the
   pair-specific residual bound is the attribution check, the flat floor is a pre-declared minimum effect.
6. **Are the conclusions limited appropriately?** Yes. §3.6.5 states the three seeds are not independent
   replications and that no interval across seeds is computed; §3.7 and Table 3.9 restrict the claim to
   WikiText-2 and to the Qwen2 family. No pass in the manuscript claims dataset- or model-level
   generalization from window-level intervals.

### Specification gap (Low)

§3.6.5 requires "a Holm adjustment across the three budgets" for any statement that spans budgets, but no
test statistic or p-value is defined; the decision rule is stated as an interval-exclusion rule. The
analysis must define the per-budget one-sided p-value that the Holm step multiplies (the bootstrap tail
probability is the natural choice) before the grid is analysed. One sentence in §3.6.5.

---

## 4. Calibration instability investigation

### What is measured

`docs/audit/probes/probe_19_cov_stability_256.py:228-245, 279-285`:

- `svd_rel_residual = sqrt(Σ_{i>r} σ_i²) / sqrt(Σ_i σ_i²)` where σ are singular values of `W L`, at the
  MAC-matched rank of a fixed probe rung (960 MLP channels removed; 3 query heads removed).
- The 3 % criterion is `|res(256) − res(128)| / res(256) × 100` — a **relative** change in the
  discarded-energy fraction, per matrix/input-space pair, at 128 → 256 windows.

### The 11/12 result is reproduced exactly

`docs/audit/probes/out/probe_19_cov_stability_256_gate.json` (12 pairs, layers 0/11/23 × 4 input
spaces), absolute discarded-energy fraction at 128 → 256 windows:

| space | res(128) | res(256) | Δ (absolute) | relative % |
|---|---|---|---|---|
| L23.o_input | 0.06439 | 0.06927 | **+0.00487** | **+7.57** |
| L23.mlp_input | 0.10334 | 0.10627 | +0.00293 | +2.84 |
| L23.intermediate | 0.08224 | 0.08420 | +0.00196 | +2.38 |
| L00.mlp_input | 0.13815 | 0.14051 | +0.00237 | +1.71 |
| L00.intermediate | 0.16512 | 0.16736 | +0.00224 | +1.36 |
| L11.o_input | 0.08403 | 0.08496 | +0.00094 | +1.12 |
| L23.layer_input | 0.07493 | 0.07575 | +0.00082 | +1.10 |
| L00.o_input | 0.02135 | 0.02153 | +0.00018 | +0.84 |
| L11.mlp_input | 0.11788 | 0.11886 | +0.00098 | +0.84 |
| L11.intermediate | 0.20269 | 0.20378 | +0.00109 | +0.54 |
| L00.layer_input | 0.00513 | 0.00514 | +0.00002 | +0.31 |
| L11.layer_input | 0.05164 | 0.05174 | +0.00010 | +0.19 |

The manuscript's "11 of 12, 0.19–2.76 %, exception `L23.o_input` 7.03 %" is correct on the
`pct_of_new` convention used in §3.3.3 (the signed convention gives 7.57 %; the manuscript quotes the
`|Δ|/res(256)` form consistently). The MLP-input claim (0.83–2.76 %) is correct.

### Why it exceeds the criterion

Not noise and not ill-conditioning of the factorisation. Across the whole doubling ladder the residual is
monotone and still moving at 256 windows:

`L23.o_input`, 8 → 256 windows: 0.0421, 0.0483, 0.0539, 0.0595, 0.0644, 0.0693 (increments +0.006, +0.006,
+0.006, +0.005, +0.005). `trace` is flat (513–520), `cond` is flat (~22.0–22.3 k), `eig_min` is flat
(~0.0058), Cholesky succeeds throughout. So the quantity is drifting toward an asymptote it has not
reached: as the 256-window covariance resolves more of the low-variance directions, the whitened matrix's
energy moves into the discarded tail and the fixed-rank relative residual rises.

The absolute change is also the largest of the twelve (+0.0049 versus ≤+0.0029), so the exception is not
only an artefact of a small denominator — but the relative criterion magnifies it because the baseline
residual is 6.4 %.

**What the evidence cannot say:** why this space and not another. The obvious candidate explanations
(conditioning, trace, minimum eigenvalue) are all flat and do not separate `L23.o_input` from
`L00.o_input`, which has the largest condition number and the smallest residual. That question is
unanswered and is not answerable from artefacts on disk.

### Practical significance

- **Not** isolated from the database: `L23.o_proj` is whitened with exactly this covariance for all seven
  SVD rungs of that block (`src/evohybrid/database.py:274-275`), and the production build uses 256 windows
  (`configs/qwen05_probe.json → build.calibration.n_cov = 256`), i.e. the less-converged estimate.
- **Cannot be bounded from existing evidence for model-level KL, for operator selection, or for the
  search.** No artefact evaluates the two whitening estimates (128 vs 256 windows) for the same block in
  the full model. The only related measurements are that a one-rung change moves fitness by ~0.0014 nats
  (`probe_18_near_tied.json`) and that an 8,192-token sample ranks such changes correctly 79.8 % of the
  time — so any driver smaller than that is below selection noise, but the size of this driver is unmeasured.
- It does not affect the *rank* of any SVD entry (the rank is fixed by the MAC-matching rule, not by the
  spectrum), so the ladder and the costs are unaffected.

### Verdict

**A limitation statement, not a methodological correction.** The minimum additional diagnostic, if it is
to be settled rather than disclosed, is two full-model KL evaluations of one `L23.o_proj` SVD rung built
from the 128- and 256-window covariances, on the fitness split — two forward passes, minutes, no new
calibration data, no scope change. If that is not run, Table 3.9 needs one row saying the last-layer
`o_proj` whitening is the least stable object in the database and that its effect on model-level KL is
unmeasured.

---

## 5. 1.5B scope compliance

Binding text: `CONTRACT.md:622-625` — "Qwen2.5-1.5B stays **out of the thesis matrix**: registered,
buildable and geometry-complete, but no matrix runs. Any scaling claim is limited to one budget and one
seed, and must state that the same whole-model percentage is a different block-level cut … Obtain adviser
approval before treating them as mandatory" (`CONTRACT.md:620`).

| Location | Statement | Compliant? | Minimum correction |
|---|---|---|---|
| §3.1 Phases (P6) | "The four phases are executed on Qwen2.5-0.5B; Qwen2.5-1.5B repeats them at one budget with one seed as a scale check" | Partly — "repeats them" reads as scheduled work | add "subject to approval, outside the primary matrix" |
| §3.2.1 (P11) | "at the 20 % budget it will run the hybrid, the two single-operator searches, and the fixed rule … reported as a direction check" | Partly — commits to four configurations with no approval condition | "will, subject to approval, run …" |
| §3.2.3 (P25) | every cross-geometry comparison states both numbers; no result called "the same budget" without qualification | ✔ compliant with S02's block-cut requirement | none |
| §3.4.5, Table 3.5 | 1.5B ladder, 10 head rungs, 59.56 % envelope | ✔ documentation of a registered geometry, required by AGENTS.md | none |
| §3.6.2 (P113) | "four configurations, 49 in total"; "three searching runs at roughly nine hours each"; "total searching compute about 140 hours" | **No** — the scale check is counted inside the matrix totals | report "45 primary, 49 if the scale check is approved" |
| §3.6.5 (P141) | "The 1.5B scale check uses one seed and is reported descriptively; it does not enter the decision rule" | ✔ | none |
| §3.7, Table 3.9 | "0.5B carries the matrix, and 1.5B is one budget at one seed, reported as a direction check with its block-level cut stated"; "not a statement about architectures beyond the family evaluated" | ✔ | none |

Answers to the four framing questions: (a) the 1.5B model is **not described as a required experiment**,
but it is **counted as planned work** (49 configurations, 140 h) — that is the gap; (b) it is **not** part
of the main confirmatory evaluation — §3.6.5 excludes it from the decision rule; (c) **no** statement
claims one budget/one seed establishes scalability — it is called a direction check in three places;
(d) **no** statement claims general scalability — §3.7 restricts claims to the Qwen2 family.

The primary experimental matrix remains centred on Qwen2.5-0.5B: 45 configurations = 4 searching
conditions × 3 seeds × 3 budgets (36) + 3 constructed conditions × 3 budgets (9), with the dense reference.

**Implementation note (Low):** `configs/qwen15_probe.json` still carries `search.targets = [0.1, 0.2, 0.3]`
and `search.seeds = [0, 1, 2]`, so nothing in the configuration prevents an unintended full 1.5B matrix.
The one-budget/one-seed restriction exists only in prose.

---

## 6. Evolutionary-search budget and baseline fairness

### Implemented settings (all verified against the code and the retimed run log)

| Item | Manuscript | Implementation | Evidence |
|---|---|---|---|
| λ (offspring) | 16 | `cfg.search.lambda = 16` | config; `smoke_v4` record `lambda: 16` |
| Generations / patience | 200 / 40 | `generations=200`, `patience=40`, break when `stale >= patience` | `algorithm.py:743`; config |
| Initial parents | best of 3 random feasible | `start_chromosome(..., init_restarts=3)` | `algorithm.py:544-563`; log "init: random x3" |
| Level switches | Poisson(2) clipped 1–3, within a block type | `np.clip(rng.poisson(2),1,3)`; `_level_swap` same type | `algorithm.py:480, 398-417` |
| Cross-type move | p = 0.3, kept only if the type MACs change | `_cross_type_swap`, MAC-change guard | `algorithm.py:418-457` |
| Operator switch | p = 0.3, same rung | `_op_swap`, switch-table guard | `algorithm.py:458-475` |
| Stages | 16 @ 8,192 → 4 @ 32,768 → 1 @ 65,536 | `survivors=[4,1]`, token schedule in the record | `stages.py`; record `stages.stage_tokens=[8192,32768,65536]` |
| Caching | one cache per fidelity, keyed by gene vector | `caches = [dict() for _ in stages]` | `algorithm.py:668` |
| Acceptance | strictly lower by >1e−12 | `accepted = fin_fit < prev_fit - 1e-12` | `algorithm.py:722` |
| Seeds | 0,1,2 | config | config |

Exact agreement. The manuscript's §3.5.3 reliability figures are backed:
`probe_18_near_tied.json` gives sign accuracy 0.7975 / 0.9308 / 1.0 at 8,192 / 32,768 / 65,536 tokens for
one-rung changes with mean |Δ| = 0.00145 nats.

### Actual evaluation budgets per 200-generation run

| Arm | Stage-1 evals | Stage-2 | Stage-3 | Total model passes | Scored tokens |
|---|---|---|---|---|---|
| EvoHybrid / OBS-only / SVD-only | 3,199 | 800 | 201 | 4,200 | 65.6 M |
| Random search | 3,200 | 1 | 1 | 3,202 | 26.3 M |
| Fixed rule / uniform ×2 / dense | 0 | – | – | 1 (test only) | 0 |

Per generation the searching arms spend 16×8,192 + 4×32,768 + 1×65,536 = 327,680 tokens.
Hybrid/random token ratio = **2.49×**; evaluation-count ratio = 1.31×. Source:
`outputs/logs/staged_retimed_t020_s0.log` ("gen 200 … 4200 evals [3199, 800, 201]") and the schedule in
`algorithm.py:790-853`.

### Assessment

- **Number of draws is matched**: both the hybrid and random search produce 3,200 children (200 × 16), and
  both start from the same best-of-3 allocation (`algorithm.py:1076, 1088-1091`). The manuscript's
  "screened on the same tokens per generation" is accurate for stage 1.
- **Total budget is not matched, and the manuscript says so qualitatively but not quantitatively.** Random
  search gets 40 % of the hybrid's scored tokens and 76 % of its model passes. The chapter's sentence — "Its
  selection therefore uses the screening fidelity only, and its selection cost is correspondingly smaller; it
  is a control for what the evaluation budget buys without selection, not a like-for-like search" — is
  honest and is the right framing, but a reader cannot see the size of the asymmetry. One sentence with
  the two numbers closes it.
- **A second asymmetry is not stated at all.** Random search's children are one-to-five mutations *of a
  single fixed base* (`base = initial`; `problem.mutate(base, rng)` every draw), so its support is a bounded
  neighbourhood of one allocation, whereas the hybrid walks. "Draws from the same candidate space" is
  literally true (same database) but will be read as uniform sampling over the space. It is a weaker
  baseline than uniform random sampling, which biases the comparison *toward* the hybrid. State the
  mechanism in one clause.
- **Single-operator arms get comparable opportunity**: same λ, generations, stages, seeds, and the same
  SVD candidates (`build_problem` filters `operator_filter=("svd",)` at `algorithm.py:1002`; no extra
  scope). One unstated consequence: the operator-switch mutation is inert in these arms
  (`_op_swap` returns None when no block has >1 allowed operator, `algorithm.py:461-462`), so a
  single-operator child is on average a smaller perturbation. Low severity, one clause.
- **Fixed-operator and constructed rows are clearly defined**: §3.6.1 and §3.6.8-equivalent text describe
  the shared-fraction-plus-repair construction, and the records carry `allocation_repairs`, `uniform_rho`,
  `uniform_initial`. ✔
- **Unit of the budget**: the chapter never states the budget in evaluations, model passes or tokens, so
  "the same search budget" (AGENTS.md) is only operationally checkable inside the code. This is the one
  substantive reporting gap of this section.
- **Implementation nit (Low)**: `baselines.py:36-38` writes `search_budget = 1 + λ·generations` for every
  searching arm regardless of `generations_run`, so a run stopped by the stagnation rule would still
  report 3,201. The true counts are in `n_evals_per_stage`.

---

## 7. Remaining unsupported claims

| Location | Current claim | Problem | Evidence available | Severity | Minimum action |
|---|---|---|---|---|---|
| §3.6.1 (P106) | "the SVD-only search is supporting rather than confirmatory because the MLP ladder cannot be traversed by SVD at these ratios without a rank collapse" | False. Every MLP block has an SVD entry at every rung; deepest rank 234 = 26.1 % of 896; SVD reaches 4.04 M MACs on that block, the same as prune | `outputs/databases/qwen05_probe_v4/modules/L00.mlp.json` (svd entries rungs 1–7); `probe_ch3_reaudit.json` `B_ladder.svd_mlp_coverage=true`, `min_svd_rank_frac=0.2612` | **High** | Delete the clause. The demotion stands on its own ground: the registered confirmatory pair (R05) and the fact that SVD loses every MLP rung (below) |
| §3.6.2 (P114) | "a two-sided 95 % interval excludes zero only when the gap exceeds about 0.009 nats" | Computed from the i.i.d. paired SE; the rule uses the block-10 bootstrap, whose SE is 1.61× larger, i.e. ~0.015 nats | `probe_statistics_365.txt` B′ (SE 0.0048) and C (SEratio 1.61) | **High** | Replace with ~0.015, or give both |
| §3.4.6 (P70) | "the executed number ranks pruning ahead of SVD on attention blocks while model-level KL ranks SVD ahead" | Over-general. Executed error favours prune only at attention rungs 1–2; from rung 3 it favours SVD in 19–24 of 24 blocks. The second clause has no stored support — `probe_22` was run with no model (`no_model_used: true`) | `probe_ch3_reaudit.json` `C_block_errors` (attention rungs 3–12 ratios 0.94–0.79, `svd_better` 19–24); `probe_22_operator_local_errors.json` | **Medium** | Restore the rung qualifier ("attention rungs 1–2") and drop or re-source the model-KL clause |
| §3.2.1 (P11), §3.6.2 (P113) | 1.5B runs are counted inside the matrix totals | CONTRACT S02 requires approval before treating them as mandatory | `CONTRACT.md:620-625` | **Medium** | One clause + separate the totals |
| §3.6.1, Table 3.6 | Search budget stated only as λ / generations / stages | Random search's 2.5× smaller token budget and the fixed-base mutation support are unstated | §6 above; `staged_retimed_t020_s0.log` | **Medium** | Two sentences with the numbers |
| §3.3.3, Table 3.9 | `L23.o_input` exception named in text; criterion described as reconstruction-residual stability | No limitation row; the criterion is a *relative* change of a residual that is itself 6.4 % of energy; production uses the less-converged 256-window estimate | `probe_19_cov_stability_256_gate.json`; config `n_cov=256` | **Medium** | One limitation row; state the relative form |
| §3.6.1 (P106) | Confirmatory family = fixed rule + OBS-only, of the five comparators the RQ names | Internally disclosed and register-backed (R05, recorded as *proposed*), but Chapter 1's RQ wording names five comparators | `AGENTS.md` research question; `docs/audit/chapter3/chapter3_defensibility_audit_2026-12-14.md` (R05 "Proposed") | **Medium** | One sentence in §3.6.5 stating that the other three are reported descriptively by design; confirm R05 |
| §3.2.2 (P18) | "a removed channel costs and stores mn" | Dimensionally wrong as written (a removed MLP channel costs 2n+m; mn is the full dense matrix) | `AGENTS.md` MAC preamble; `contract.mlp_prune_macs` | **Low** | Reword to "a matrix kept dense costs and stores mn" |
| §3.6.5 (P138) | "carries a Holm adjustment across the three budgets" | No per-budget test statistic or p-value defined; the rule is interval-based | §3.6.5 text | **Low** | Define the one-sided p-value once |
| Table 3.6 (P102) | "λ = 16 … fixed here, not tuned" | CONTRACT lists population/offspring as "To be determined experimentally" (`CONTRACT.md:931`) | config + contract | **Low** | Note that the register's open item is closed by declaration, not by a tuning experiment |
| §3.6.1 (P106) | "No baseline gets a wider or narrower operator scope than the hybrid" | True for entries; the operator-switch mutation is inert in restricted arms | `algorithm.py:461-462` | **Low** | "the hybrid additionally has the operator mutation" |

Claims examined and found supported (no action): MAC arithmetic and conversions (Table 3.2, 3.3, 3.5 all
recomputed and exact); the 30.4 % credit for a pruned head at 2,048 context (114,688 / 376,832 = 30.4 %);
the density equality of MAC and parameter reduction; the ladder rules and the 50.57 % / 59.56 % envelopes;
the probe-rung calibration numbers; prefix-bias −3.5 to −4.0 PPL and 0 to +0.014 nats
(`probe_25_test_protocol.json`); the 4.25–17.17 % reachable attention share and 12.31 % dense share
(`probe_20_cross_type_split.json`); 87.7 % MLP share, 0.2612 / 0.0232 pp step values
(`probe_mac_tolerance_slope_*`); 2.15 / 1.96 head-step margins; 3.12 h per 200-generation run (11,249 s in
`outputs/logs/staged_retimed_t020_s0.log`), 112 h and ~140 h totals; the 200-generation cap binding on every
recorded 200-generation run (last-20-generation deltas −0.0003 to −0.0021); dense PPL 13.08 (measured
13.076); 298,862 scored positions at 2,047 per window; the EvoPress Table 6 parenthetical (verified in
`docs/misc/sources/EvoPress-…2410_14649.pdf`: λ = 64 main, Table 6 ablates 64/32/16/8/4); the SVD-LLM 3 %
calibration-sensitivity figure (verified in `docs/misc/sources/SVD-LLM-…2403_07378.pdf`: "no more than 3 %
to the final performance"), including the manuscript's honest note that it is applied here to the residual
rather than to final quality.

---

## 8. Minimal remediation checklist (before freeze)

| # | Change | Affects | Why it is necessary |
|---|---|---|---|
| 1 | Delete or replace the "rank collapse" clause in §3.6.1 | manuscript | The statement is contradicted by the built database; it is the sole stated justification for demoting SVD-only |
| 2 | Correct §3.6.2's 0.009 → ~0.015 nats (or state both) | manuscript | The quoted resolution belongs to a different interval than the rule uses |
| 3 | Add the approval condition and separate the 49 / 140 h totals in §3.2.1 and §3.6.2 | manuscript | CONTRACT S02 requires it; the current text makes an optional check look mandatory |
| 4 | Quantify the search budget (§3.6.1 or Table 3.6): 4,200 vs 3,202 model passes, 65.6 vs 26.3 M tokens, 2.5× | manuscript | Makes the one acknowledged asymmetry checkable |
| 5 | Rung-qualify or drop the §3.4.6 local-error example | manuscript | Current form is false at attention rungs ≥3 and its second clause is unsupported |
| 6 | Add the `L23.o_input` limitation row to Table 3.9 (and state that the 3 % criterion is a relative change of a small residual) | manuscript | The only known instability of the whitening used in production is currently disclosed in one section and absent from the limitations table |
| 7 | State in §3.6.5 that the other three comparators are descriptive by design | manuscript | Reconciles Chapter 3's confirmatory family with the RQ wording in Chapter 1 |

Not required for freeze, but recorded: regenerate `outputs/results/smoke_v4/matching.json` (it predates the
multi-move equaliser; the current code reaches the margin in 8–9 moves from the same records — verified by
re-running the planner read-only), fix `baselines.py`'s constant `search_budget`, and reword "a removed
channel costs and stores mn".

Nothing in the checklist requires a code change, a new experiment, a new baseline, or a calibration rebuild.

---

## 9. Final freeze recommendation

**Ready to Freeze After Minor Corrections.**

Chapter 3 describes what the implementation does and what the study will measure. The operator equations
match the code (including the storage convention, which is disclosed rather than mis-stated), the MAC
accounting and ladder arithmetic reproduce exactly, the calibration criterion is reported per space with
its exception visible, the search settings match the code line by line, and the statistical rule is
conservative in the direction that matters. The remaining defects are seven wording-level items: one false
sentence, one mis-derived number, one missing approval condition, one unquantified budget, one
over-general example, one missing limitation row, and one cross-chapter reconciliation. None of them
requires re-running anything.
