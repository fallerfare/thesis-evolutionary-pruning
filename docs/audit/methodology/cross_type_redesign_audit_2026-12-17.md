# Audit: cost-matched cross-type mutation and its basis

**Date:** 2026-12-17
**Scope:** the proposed replacement of the one-rung cross-type move with a
cost-matched \(k\)-for-1 exchange, plus the audits that gate its adoption into
Chapter 3 and the confirmatory grid.
**Status:** CPU structural audits complete for **both** geometries and all
budgets/operator configurations; production integration and instrumentation are
in place on branch `crosstype`; the fairness fixes are implemented except for the
separate `baselines.py` flat table. The 50-generation pilot and the 200-generation
A/B have both been run; the A/B **rejects** the matched mutation
(`p_cross_ab200_results_2026-12-18.md`) and multi-seed power is still unrun.
**Commit:** `crosstype` (clean tree; commits `3d08f41`, `d19a92c`, `e0b6a1f`,
`576da74`, `ca782a1`, `b0dab58`, `82e495c`); `git rev-parse HEAD` is the
authoritative revision, and every result records `provenance.git_state()`
(commit, dirty flag, worktree hash).
**Probe:** `docs/audit/probes/probe_cross_type_redesign.py` (reference) and
`docs/audit/probes/probe_cross_type_models.py` (production, both geometries) →
`docs/audit/probes/out/`.
**Database:** `qwen05_probe_v4` (`1c7c0d02…`, 48 blocks) and
`qwen15_probe_v4` (`a7e8ad76…`, 56 blocks) — both `hash_match: true`.
**Implementation:** production `SearchProblem(cross_type='one_rung'|'matched')`;
the probe remains the reference, and production reproduces it exactly on 400
sampled draws (same child key, \(k\), residual). The original mutation remains
the selectable control.

---

## 0. Verdict

| # | Audit | Result | Status |
|---|---|---|---|
| 0 | Band rationale and matching re-check | 0.5 pp is no longer *derived* by the lower bound; it remains inside the new bracket and is retained for the experiment | **Conditional pass** — rewrite the rationale |
| 1 | Mutation fidelity | 0.5 B reference + **1.5 B production**, all targets/operator modes: every returned child feasible and sign-preserving; residual measured, not nominal | **Pass** |
| 2 | Budget/band fuzz | 10,000/target (0.5 B) + 5,000/cell × 24 cells (1.5 B): 0 out-of-band, 0 sign failures, both directions | **Pass** |
| 3 | Directional reachability | 1,000/1,000 (0.5 B) and 200/200 per cell (1.5 B) both directions; the \(\pm\) control reaches 97.8–99.95 % of the global max | **Pass** — S1 fixed |
| 4 | Locality and \(p_{\text{cross}}\) | 12 rung steps / 12 genes at 0.5 B; 11–12 at 1.5 B; `k` adjustment selected; surrogate suggests 0.05–0.15, not evidence; 64K model A/B prepared, not run | **Conditional** — model gate |
| 5 | Fairness / comparability | S2/S3/S4/S9 fixed in the grid runner; `baselines.py` flat table remains a diagnostic; E10 wording corrected | **Pass with one residual** |
| 6 | Reproducibility / hash | Same seed identical; `search_code_version`, `mutation_version`, `db_hash`, `effective_search`, commit/dirty recorded | **Pass** |
| 7 | Literature / priority | EvoPress matches steps **within** a type; DarwinLM's ladder is per type; the cross-type \(k\)-for-1 is an adaptation | **Pass** — no priority claim |
| 8 | Documentation impact | 12 documents/sentences change if adopted; the band-uniqueness sentence becomes false under the new residual | **Inventory** — do not edit yet |
| 9 | Statistics / power | No multi-seed data for the new mutation; \(p_{\text{cross}}\) selection is a one-seed design choice; defer | **Deferred** |
| 10 | Optional ablations | Concentrated vs distributed allocation, \(k\pm1\), adjust vs reject | **Priced, not run** |
| 11 | Production integration | `cross_type` selectable; matched path bypasses `_repair`; production = reference on 400/400 draws | **Pass** |
| 12 | Instrumentation | Per-generation split/cost/band/fitness; cross-type attempts/directions/rejections/residuals/rung steps/genes/acceptance | **Pass** |
| 13 | GPU experiment | 50-generation pilot run; `matched_0.30` best matched (0.400413 vs control 0.400558); 200-gen A/B not run | **Pilot pass; review** |

**Bottom line:** the production matched mutation passes the structural gates on
both geometries, all budgets and all four operator configurations. It removes
the one-way first move and makes both split directions reachable from every
tested start. It is larger (12 rung steps, 12 genes at 0.5 B; 11–12 at 1.5 B).
The 50-generation pilot puts `matched_0.30` at 0.400413 against the control's
0.400558 (−0.000145), with 0.05/0.15 worse by 0.019–0.021 nats; the 200-generation
comparison has not run. The band's *derivation* changes even if its width is
retained. Do not adopt on the pilot alone.

---

## 1. Audit 0 — band rationale and matching re-check

**Current derivation** (`feasibility_band_0p5_defense_2026-12-16.md`,
re-read 2026-12-17): the band must exceed the repair inset plus the cross-type
residual; at 20 % the inset is 0.2519 pp and the old residual 0.2380 pp, giving
0.4992 pp. The staircase upper bracket is 0.5572 pp (0.5 B) / 0.7133 pp (1.5 B).
The defence's sentence “0.5 pp is the only value on the 0.05 grid inside
(0.499, 0.557)” follows from that lower bound.

**Measured residual of the cost-matched move** (probe, 2,000 draws per target and
direction):

| Geometry | Target | Max \|residual\| | In pp | Old residual | New lower bound (inset + max residual) |
|---|---:|---:|---:|---:|---:|
| 0.5 B | 10 % | 34,432 | 0.00697 | 0.2380 | 0.0302 + 0.0070 = **0.0372** |
| 0.5 B | 20 % | 34,432 | 0.00697 | 0.2380 | 0.2519 + 0.0070 = **0.2589** |
| 0.5 B | 30 % | 34,432 | 0.00697 | 0.2380 | 0.0209 + 0.0070 = **0.0279** |
| 1.5 B | 20 % | 200,448 | 0.01298 | 0.2380 | 0.2675 + 0.0130 = **0.2805** |

The residual is **not** the nominal 28,672 / 196,608: the SVD/prune pair deltas
move it (max 34,432 at 0.5 B, 200,448 at 1.5 B). This vindicates the “measure it
from actual entries” rule.

**Consequence.** The lower edge collapses to ≈0.26 pp at 0.5 B and ≈0.28 pp at
1.5 B. The 0.05-grid values inside (0.26, 0.557) are 0.30–0.55, so **0.5 pp is no
longer uniquely selected**. It is still inside the bracket and still below the
staircase. The 1.5 B worst case of 0.5095 pp (which exceeded 0.5 before) also
disappears: 0.2805 < 0.5.

**Recommendation.** Retain 0.5 pp for this experiment (isolation; the band is a
frozen envelope), but rewrite the rationale:

> The lower bound is the repair inset plus the measured cost-matched residual
> (0.259 pp at 0.5 B, 0.281 pp at 1.5 B). The 0.5 pp width is a conservative
> retained choice inside the derived bracket (0.259–0.557 / 0.281–0.713), not the
> unique feasible grid point.

The band's measured KL cost (0.011/0.020/0.016 nats at 10/20/30 %) is unchanged
by keeping the width. A narrower band would reduce that cost but is a separate
change; do not couple it to the mutation.

**Matching.** The 0.05 pp matching margin is 246,981 MACs. The new residual is
34,432 MACs, 13.9 % of the margin, so it no longer threatens the match. The anchor
adjustment's reachable set is unchanged (single-block rung moves). No new matching
issue; B08 needs no edit for this change.

---

## 2. Audit 1 — mutation fidelity

**Rule audited.** Direction A (“toward attention”): compress one MLP block one
rung, decompress \(k\) attention rungs; direction B is the mirror. \(k\) from the
actual stored rung costs; a same-direction one-rung adjustment is allowed if the
child leaves the band; no general `_repair` on this path.

**Correction found while auditing.** The first reference required \(k\) *distinct
attention blocks* and also rejected a signed compression step in `_choose_k`; the
entire MLP direction returned `insufficient_rungs` as a result. The correct
specification is \(k\) **rungs**, distributed across blocks with capacity, repeats
allowed (the tested implementation spreads one rung per block where possible).
Distinct-block feasibility is allocation-dependent; the rule must not make it a
precondition. In this DB the capacity was ample, so the fix restored both
directions to 100 %.

**Fidelity table** (2,000 draws per cell, from one production random start):

| Geometry | Target | Direction | Returned | \(k\) | Residual min…max | Max \|residual\| | Rung steps | Genes changed |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0.5 B | 10 % | attention | 2000/2000 | 11 | −34,432…−27,904 | 34,432 | 12 | 12 |
| 0.5 B | 10 % | mlp | 2000/2000 | 11 | +17,152…+28,672 | 28,672 | 12 | 12 |
| 0.5 B | 20 % | attention | 2000/2000 | 11 | −34,432…−17,152 | 34,432 | 12 | 12 |
| 0.5 B | 20 % | mlp | 2000/2000 | 11 | +17,152…+34,432 | 34,432 | 12 | 12 |
| 0.5 B | 30 % | attention | 2000/2000 | 11 | −28,672…−17,152 | 28,672 | 12 | 12 |
| 0.5 B | 30 % | mlp | 2000/2000 | 11 | +28,672…+34,432 | 34,432 | 12 | 12 |
| 1.5 B | 20 % | attention | 200/200 | 10–11 | +168,960…+200,448 | 200,448 | 12 | 11.69 |
| 1.5 B | 20 % | mlp | 200/200 | 10 | +192,768…+196,608 | 196,608 | 11 | 11.00 |

All returned children were in band and preserved the intended type-total signs;
the cross-type path does not call `_repair`, and every returned child passed
`feasible()` and the sign check. The 0.5 B rows are the full 2,000; the 1.5 B
rows in this table are the earlier reference spot check — the full production
1.5 B audit (all targets and operator modes) is §13.

**Pass condition for production.** Reproduce these signs and residuals with the
production allocator, and add the two unit tests: (i) a constructed child's
attention/MLP totals move in the intended directions; (ii) the only cost change
is the measured residual plus at most one adjustment rung.

---

## 3. Audit 2 — budget/band fuzz

200 random starts per target × 50 draws = 10,000 draws/target, 50/50 direction
draw:

| Target | Returned | Out of band | Sign failures | Adjusted | Directions |
|---|---:|---:|---:|---:|---|
| 10 % | 10,000/10,000 | 0 | 0 | 58 | 5,010 / 4,990 |
| 20 % | 10,000/10,000 | 0 | 0 | 79 | 5,057 / 4,943 |
| 30 % | 10,000/10,000 | 0 | 0 | 637 | 5,029 / 4,971 |

The 30 % adjustment count is 6.4 % of draws: the parent is near the ceiling and
the residual (up to ±34,432) needs the one same-direction rung. No returned child
left the band. This is the criterion that matters: **every candidate reaching
fitness is feasible and preserves the intended redistribution.**

Proposals that cannot be constructed (all attention at max and \(k\) rungs short)
are legitimate rejections. In this DB and at these targets the reference had no
such rejection because the allocator used capacity, not distinct blocks.

---

## 4. Audit 3 — directional reachability (S1)

1,000 random starts per target, one draw per direction:

| Target | Attention-up return | Attention-down return | Share shift up | Share shift down |
|---|---:|---:|---:|---:|
| 10 % | 1000/1000 | 1000/1000 | +0.411…+0.448 pp | −0.413…−0.411 pp |
| 20 % | 1000/1000 | 1000/1000 | +0.488…+0.533 pp | −0.528…−0.488 pp |
| 30 % | 1000/1000 | 1000/1000 | +0.603…+0.611 pp | −0.652…−0.603 pp |

The current mutation's first move was one-way at 10/20 % (S1 in
`evolutionary_search_audit_2026-12-17.md`); the cost-matched move has both
directions from every tested start. This is the design requirement (opportunity),
not a KL-acceptance requirement.

**\(\pm\)share control** (new mutation, \(p_{\text{cross}}=1\), 80 generations,
same start):

| Target | Start | Max reachable (global) | Maximiser final | Min reachable (global) | Minimiser final |
|---|---:|---:|---:|---:|---:|
| 10 % | 9.12 % | 14.39 % | 14.07 % (97.8 %) | 3.57 % | 3.77 % |
| 20 % | 10.90 % | 17.13 % | 16.94 % (98.9 %) | 4.25 % | 4.51 % |
| 30 % | 13.08 % | 21.17 % | 21.16 % (99.95 %) | 5.27 % | 5.69 % |

The old mutation's \(\pm\)share control reached 12.00/14.43/17.46 % on the
maximiser (82.5–84.2 % of the global max) and the global min on the minimiser. The
new move reaches both extremes; the remaining gap is the band/one-rung granularity,
not a one-way mutation.

---

## 5. Audit 4 — locality and \(p_{\text{cross}}\)

**Locality.** 12 rung steps and 12 distinct genes at 0.5 B (1 MLP + 11 attention,
one rung each); 11–12 genes at 1.5 B. This is six times the current move's two
genes. The tested allocator spreads one rung per block; concentrating the 11
attention rungs on fewer blocks is an optional variant (Audit 10), not the
default.

**Surrogate dynamics** (50 generations, 20 %, one seed, same start; block-error
sum is an **in-sample diagnostic**, not KL — the table is a search-dynamics check
only):

| Variant | \(p_{\text{cross}}\) | Final surrogate | Split shift | Cross-type moves |
|---|---:|---:|---:|---:|
| current mutation | 0.30 | 8.052 | −0.23 pp | 226 |
| matched | 0.05 | 5.467 | +6.03 pp | 48 |
| matched | 0.15 | 5.262 | +6.03 pp | 127 |
| matched | 0.30 | 5.631 | +6.03 pp | 235 |

The matched move improves the surrogate at every \(p\) and moves the split to the
attention-heavy side; the surrogate prefers 0.15 by 0.21 over 0.05 and 0.37 over
0.30. These differences are one seed and a diagnostic objective. **They do not
select \(p_{\text{cross}}\).**

**Deferred model gate.** Four variants (control 0.30, matched 0.05/0.15/0.30),
same start, same staged schedule, 20 %, seed 0. A 50-generation pilot is ≈3.1 h
(4 × 0.78 h); the selected variant and the control then run 200 generations
(≈3.1 h each, 6.2 h). Select on preliminary fitness, freeze, never on test KL or
PPL. The 200-generation A/B is the decision; the 50-generation pilot only narrows
the grid.

**Decision rule (pre-registered).** Adopt only if the matched variant is not worse
than the control by more than the 0.05 pp matching price (0.0012–0.0022 nats) at
20 %, same start/seed, and preferably better. If it is within that margin, retain
the current mutation unless the directional fix is required for the claim. A
mutation that passes structure but loses KL beyond the margin is a negative
result, not a reason to keep tuning.

---

## 6. Audit 5 — fairness / comparability (fixed in the grid runner)

The grid runner now fixes S2/S3/S4/S9; the separate `baselines.py` flat table is
still a diagnostic. History and the exact fixes:

| ID | Original issue | Fix | Status |
|---|---|---|---|
| S2 | Static arms scored on flat 8 K; searching arms on finalist 64 K | `run` static branch uses `stage_fns[-1]`; grid passes the schedule to every arm | Fixed |
| S3 | Random arm sampled `mutate(start)`, not `random_allocation` | true random allocations, infeasible draws skipped; staged finalist at final stage from the top screening pool | Fixed |
| S4 | Arms did not start from the same allocation; `fixed_operator` was special-cased | one rung vector per (target, seed), projected with `adopt_allocation`; `fixed_operator` uses the shared start | Fixed |
| S9 | E10's 2.865/0.567 and 0.626 were different builds/targets | `CONTRACT.md:770-777` and `ADVISER_PACK.md:120-126` now separate the 20 % same-build pair from the 10 % different-build number | Fixed in docs |

**Residual:** `baselines.py` is a flat-8K diagnostic (all rows recomputed with the
same object; output labelled `flat_8k_diagnostic`), not a searching arm in the
grid. No mixed-fidelity comparison should use it.

---

## 7. Audit 6 — reproducibility / hash

- Same seed, same config, same reference code: identical history and best cost
  (verified twice, 8 generations); different seed differs. The reference is
  deterministic.
- `search_hash` is the config hash (`config.py:99`); it does **not** cover
  `algorithm.py`. A code change from the current mutation to the matched one
  therefore leaves `search_hash` unchanged. `search_code_version = 3` and
  `mutation_version = cross_type:cross_adjust` now carry that distinction, and
  `provenance.git_state()` records the commit and dirty flag.
- **Resolved:** every result carries the code version and mutation version; the
  only remaining condition is to commit the branch before the GPU pilot so the
  `dirty` flag is false.

---

## 8. Audit 7 — literature and priority

- **EvoPress** (local `EvoPress-Accurate-Dynamic-Model-Compression-via-Evolutionary-Algorithm.pdf`,
  §3 “Matching step size” / Algorithm 1): the level-switch mutation selects a
  second unit with a **matching step size**; the units are of one type
  (layers/blocks), and one +1/−1 level pair is exchanged.
- **DarwinLM** (local `DarwinLM-Evolutionary-Structured-Pruning-of-Large-Language-Models.pdf`,
  §3.2): “the (absolute) difference in inference time between adjacent levels is
  consistent across all levels and modules … all attention / MLPs employ the same
  step size, but the step size for attention differs from that of MLPs”; the
  mutation increases and decreases an equal number of levels **per type**.

Neither source constructs a cross-type \(k\)-for-1 rung exchange. The matched
mutation is an **adaptation of the step-matching idea to two step-size classes**,
not a new operator and not a published mutation. The claim boundary is:
“we adapt EvoPress's matching-step construction to the case where attention and
MLP rungs have different costs, using a \(k\)-for-1 exchange.” Do not write “first”.

---

## 9. Audit 8 — documentation impact (contingent, not applied)

If the mutation is adopted, these sentences are wrong or incomplete:

| Document | Current | Required |
|---|---|---|
| `CONTRACT.md:763-764` | “raises one block type one rung and lowers the other” | “raises one block type one rung and lowers the other by the number of rungs whose actual MACs match it; a same-direction rung adjusts a residual, or the draw is rejected” |
| `CONTRACT.md:775-777` | split is searched; `attention_share_shift` | add “per-generation `per_type` trace” and “the cross-type move is cost-matched” |
| `PIPELINE.md:768` | “cross-type move (+1, −1)” | cost-matched \(k\)-for-1; no general repair |
| `08_SEARCH.md` E11 row | “one rung up … one rung down” | \(k\)-for-1; rejection reasons; the general repair is initialization/uniform only |
| `08_SEARCH.md` E12 row | `p_cross_type` declared | selected on preliminary fitness; protocol reported |
| `08_SEARCH.md` E15 row | general repair after mutation | cross-type path bypasses it |
| `08_SEARCH.md` E03 row | “budget-neutral” | “in-band; residual measured from actual MACs” |
| `feasibility_band_0p5_defense_2026-12-16.md` | 0.5 = 0.2612 + 0.2380; unique grid value | 0.5 retained; lower bound 0.259/0.281; not unique; the band cost is a choice |
| Chapter 3, §3.2.3 (line 81) | “0.5 pp … budget-neutral … 0.499 < δ < 0.557” | retained 0.5; new bracket; cost-matched exchange; per-generation trace |
| Chapter 3, Algorithm 3.5 | one-rung cross-type move | \(k\)-for-1; adjust/reject |
| `14_FREEZE_GATE` F1/F3/G7 | KL-backed split confirmation on the current mutation | re-run on the adopted mutation; the trace is the evidence |
| `docs/audit/README.md` | no row for this audit | add the row after the decision (ask first) |

The band-uniqueness sentence becomes **false if the mutation is adopted**: the
new residual is 0.007 pp, not 0.238 pp, so the lower bracket falls to 0.259 pp and
0.5 is no longer the unique 0.05-grid value. If the mutation is rejected, the
sentence remains true for the current move; the defect is contingent, not
pre-existing.

---

## 10. Audit 9 — statistics and power (deferred)

- The new mutation has no multi-seed KL data. The surrogate is one seed; the
  \(p_{\text{cross}}\) table is one seed; neither estimates a between-seed spread.
- The confirmatory grid has three seeds per arm. The new mutation's effect is a
  design change, not an arm; the A/B at one budget/seed is a wiring/design check,
  not a powered result. The grid's multi-seed result is the evidence.
- Pre-register the 0.05 pp matching-price margin before the A/B; do not read the
  A/B as a treatment effect.
- Cost: the 4 × 50-generation pilot ≈3.1 h; the 2 × 200-generation A/B ≈6.2 h;
  the full 36-run searching grid at 3.1 h ≈112 h, plus statics. The grid cost is
  unchanged by the mutation; the A/B is the new line item.

---

## 11. Audit 10 — optional ablations (priced)

| Ablation | Question | Cost |
|---|---|---|
| Concentrated vs distributed \(k\) | Does 11 rungs on one block beat 1 rung on 11 blocks? | 1 budget × 1 seed × 200 gen ≈3.1 h |
| \(k\pm1\) | Is the nearest \(k\) better than the next? | 2 × 3.1 h |
| Adjust vs reject | Does the one-rung adjustment help feasibility/KL? | 2 × 3.1 h |
| Old vs new mutation | Is the larger move worth its locality cost? | the A/B above |

None are required for the methodology; the first is the only one that changes the
“genes changed” claim.

---

## 12. Production integration and instrumentation

**Implementation.** `SearchProblem` now takes `cross_type='one_rung'|'matched'`
and `cross_adjust='rung'|'k'|'reject'` (`algorithm.py`);
`_cross_type_swap` dispatches to `_cross_type_one_rung` (the control) or
`_cross_type_matched` (the experimental exchange). The matched path uses
`_compress_one`, `_decompress_one`, `_allocate_cross_rungs` and
`_choose_cross_k`, never calls the general `_repair`, and returns only children
that pass `feasible()` and the type-total sign check. `build_problem` reads
`search.cross_type` and `search.cross_adjust`; configs default to
`one_rung`/`rung`, so existing configs keep the old behaviour. The selected
experimental design is `matched` + `cross_adjust='k'` (§16b).

**Production equals the reference.** 400 sampled draws (200 per direction) on
`qwen05_probe_v4` at 20 %, same parent and RNG seed: identical child key, \(k\)
and residual in **400/400**.

**Instrumentation.** Every run now carries:

- `generation_records`: per generation `fitness`, `accepted`, `cost` /
  `remaining_macs`, `budget_headroom`, `band_lo`, `band_hi`, `band_position`,
  `per_type` (attention/MLP MACs and shares), `cross_type` event,
  `cross_type_attempted`, `cross_type_batch` (attempted/returned/by-direction/
  rejected for that generation), cumulative `mutation_counts`.
- `cross_type_stats`: `attempts`, `returned`, `accepted`, `rejected` by reason,
  `by_direction`, `adjusted`, `residual_abs_max`, `residual_abs_mean`,
  `rung_steps_mean`, `genes_mean`.
- each cross-type event: `direction`, `k`, `residual` (constructed exchange),
  `residual_total` (after an adjustment), `adjustment_step`, `adjusted`,
  `rung_steps`, `genes_changed`, `feasible`, `reason`, `repaired`.
- `mutation_version`, `search_code_version`, `effective_search`, `db_hash`,
  `provenance` (commit, branch, dirty, worktree hash).

The staged runner records the same event for the finalist of each generation;
the random arm records its screening best and its final-stage finalist pool.

**Tests.** `pytest` → **133 passed, 17 skipped**; new tests cover the matched
fidelity/signs, the no-`_repair` path, determinism, the one-rung control, the
`k`-adjust policy, shared starts, static final fidelity, and true random sampling.

---

## 13. Full 1.5 B structural audit

`docs/audit/probes/probe_cross_type_models.py` runs the **production** problem on
`qwen05_probe_v4` and `qwen15_probe_v4`, all three targets, and `hybrid`, `prune`,
`svd`, `fixed_operator`.

| Geometry | Cells | Fidelity draws | Fuzz draws | Reachability draws |
|---|---:|---:|---:|---:|
| 0.5 B | 3 targets × 4 modes × 2 directions | 12,000 | 60,000 | 4,800 |
| 1.5 B | 3 targets × 4 modes × 2 directions | 12,000 | 60,000 | 4,800 |

**Fuzz:** every cell returned **5,000/5,000**, with **0** out-of-band and **0**
sign failures; both directions appear. Adjustments are 0–572/5,000 at 0.5 B and
24–509/5,000 at 1.5 B (the 30 % cells have the most, because the parent is near
the ceiling).

**Reachability:** **200/200** starts return each direction in every cell; the
share shift is 0.4–0.65 pp at 0.5 B and ±0.51 pp at 1.5 B.

**Residual and locality** (constructed exchange, not the adjusted total):

| Geometry | Operator | \(k\) | Constructed residual | Max \|residual\| | Rung steps | Genes |
|---|---|---:|---:|---:|---:|---:|
| 0.5 B | prune / fixed | 11 | ±28,672 | 28,672 (0.0058 pp) | 12 | 12 |
| 0.5 B | svd / hybrid | 11 | −34,432…+34,432 | 34,432 (0.0070 pp) | 12 | 12 |
| 1.5 B | prune / fixed | 10 | ±196,608 | 196,608 (0.0127 pp) | 11 | 11 |
| 1.5 B | svd / hybrid | 10–11 | −200,448…+200,448 | 200,448 (0.0130 pp) | 11–12 | 11–12 |

At 1.5 B the 30 % hybrid/attention cell adjusted in 40/500 fidelity draws; the
single adjustment is an **MLP rung** (up to 4,124,928 MACs, 0.267 pp), so the
child's `residual_total` can be 3,931,392 MACs even though the constructed
exchange was near-neutral. It is still in band, but the audit must quote the
constructed residual and the adjusted total separately. This is the one place
where “near-neutral” does not describe the final child; the production result
record stores both.

The 1.5 B table is the full structural audit, not the earlier 200-draw spot
check.

---

## 14. Fairness / comparability fixes

| ID | Fix | Evidence |
|---|---|---|
| S2 | Static arms are scored at `stage_fns[-1]` when a staged schedule exists, not at the 8 K `fitness` | `algorithm.run` static branch; `test_run_fairness.py::test_static_arm_is_scored_at_the_final_fidelity` |
| S3 | `random_search` and `random_search_staged` draw independent `random_allocation`s, not `mutate(start)`; infeasible draws are skipped and counted by absence | `algorithm.py` random loops; `test_run_fairness.py::test_random_search_samples_random_allocations_not_a_mutation_shell` |
| S3 | Random staged finalist is chosen at the **final stage** from the top `survivors[0]` screening draws | `random_search_staged`; `test_alignment_remediation.py` updated |
| S4 | One rung vector per (target, seed), projected into each arm's allowed operators via `adopt_allocation`; `fixed_operator` no longer starts uniform | `experiments.main` shared starts; `test_run_fairness.py::test_searching_arms_can_share_one_starting_allocation` |
| S5 | E10's sentence now distinguishes the 20 % same-build pair (2.865 vs 0.567) from the 10 % different-build 0.626 | `CONTRACT.md:770-777`; `ADVISER_PACK.md:120-126` |

**Residual issue.** `baselines.py` is a **flat-8K diagnostic** table: every row,
including saved allocations, is recomputed with the same flat 8K object and the
output now says so (`fitness_fidelity: flat_8k_diagnostic`). It is not the
finalist-fidelity arm comparison; the grid is. No mixed-fidelity number should be
read from this table.

---

## 15. Reproducibility

- `SEARCH_CODE_VERSION = 3` and `mutation_version = cross_type:cross_adjust` are in
  every result; `effective_search` records `cross_type`, `p_cross_type`,
  `p_op_switch`, `lambda`, `generations`, `patience`, `band_delta`, `repair`.
- `db_hash` is recorded next to `build_hash`; `provenance.git_state()` records
  the commit, branch, dirty flag and worktree diff hash.
- `search_hash` remains the **configuration** hash; it does not cover
  `algorithm.py`. The code version is the separate field.
- Same-seed determinism is tested for the direct matched draws and for the search
  path; different seeds differ. **Commit the branch before the GPU pilot** so the
  result's `dirty` flag is false and the commit identifies the exact code.

---

## 16. GPU experiment: prepared, not run

`docs/audit/methodology/p_cross_preregistration_2026-12-17.md` and
`src/evohybrid/p_cross_selection.py` define:

| Variant | Mutation | Adjustment | \(p_{\text{cross}}\) |
|---|---|---|---:|
| control | one-rung | general band repair | 0.30 |
| matched | cost-matched | `k` | 0.05 |
| matched | cost-matched | `k` | 0.15 |
| matched | cost-matched | `k` | 0.30 |

**Pilot result.** The 50-generation pilot ran at `bebcfb8` (clean, code version 3);
the full table is in `p_cross_pilot_results_2026-12-17.md`. Best matched candidate:
`matched_0.30`, 64K KL **0.400413** vs control **0.400558** (−0.000145), realized
MAC reduction 20.477 % vs 20.130 %. `matched_0.05` and `0.15` are worse by
0.0207 and 0.0189 nats. All four still improve at generation 50, so this is not a
converged ranking; the 200-generation A/B is **not launched**.

Fixed: 0.5 B, 20 %, shared start, seed 0, staged 8K/32K/64K, survivors 4/1,
\(\lambda=16\). **Selection metric:** the common **64K finalist** fitness after 50
generations (the 8K screen is recorded but not used); ties choose the lower
\(p_{\text{cross}}\). **Adoption:** the selected matched variant's 200-generation
**64K finalist** fitness must be no worse than the control by more than 0.0012
nats (the lower end of the measured 0.05 pp matching price), with both directions
returned; every row reports its realized whole-model MACs alongside the KL. Test
KL/PPL are never read. **Cost:** 4 × 50-gen ≈3.1 h + 2 × 200-gen ≈6.2 h = **9.3 h**.
No grid is launched from this plan.

---

## 16b. Adjustment-policy investigation (selected design: `cross_adjust='k'`)

`docs/audit/probes/probe_cross_adjust.py` compares three policies on both
geometries, all three targets, all four operator configurations, forced
attention/MLP directions and 50 random starts/cell (1,000 fuzz draws/cell).

| Policy | What it does | 1.5 B/30 % hybrid final residual | Rejection | Direction feasibility |
|---|---|---:|---:|---|
| `rung` (current) | nearest \(k\), then one same-direction MLP/attention rung | **3,987,456** MACs post-adjustment | 0/1,000 | 1.00 / 1.00 |
| `k` (selected) | try \(k-2…k+2\), keep the in-band candidate with the smallest constructed residual | **224,256** MACs | 0/1,000 | 1.00 / 1.00 |
| `reject` | nearest \(k\); reject if out of band | 196,608 MACs | 79/1,000 | 0.96 / 0.92 |

The large `rung` number is the 4.12M MLP rung that the current fallback can add
when the parent is at the band edge; it is not the constructed exchange. `k`
removes it by selecting ten or eleven attention rungs instead, with no rejection
and no loss of directional feasibility.

**Both geometries, worst cell by policy:**

| Geometry | Policy | Max final \|residual\| | Adjustment count | Rejection range | Direction feasibility (min) | Rung steps / genes |
|---|---|---:|---:|---:|---:|---|
| 0.5 B | `rung` | 97,536 | 0–116/1,000 | 0 | 1.00 | 11–12 / 11–12 |
| 0.5 B | `k` | 97,536 | **0** | **0** | 1.00 | 11–12 / 11–12 |
| 0.5 B | `reject` | 34,432 | 0 | 0.6–11.6 % | 0.84 (MLP) | 11–12 / 11–12 |
| 1.5 B | `rung` | 3,987,456 | 5–108/1,000 | 0 | 1.00 | 11–12 / 11–12 |
| 1.5 B | `k` | **224,256** | **0** | **0** | 1.00 | 11–12 / 11–12 |
| 1.5 B | `reject` | 196,608 | 0 | 0.5–10.8 % | 0.86 (MLP) | 11–12 / 11–12 |

`reject` has the smallest residual but loses 8–16 % of the MLP direction at
30 % and rejects up to 11.6 % of draws. `k` keeps both directions at 1.00 and
removes the large adjustment, at 11–12 genes and 11–12 rung steps; it never
calls `_repair`. **Selected experimental design: `cross_type='matched'`,
`cross_adjust='k'`.** The original `one_rung` mutation remains the default
control, and `cross_adjust='rung'` remains the default for the matched mode.

**Sign verification.** `test_k_adjust_preserves_signs_without_general_repair`
monkeypatches `_repair` to raise, draws 100 per direction, and asserts every
returned child is in band, `adjusted == 0`, `residual_total == residual`, and
attention/MLP totals move in the intended directions. The two-geometry probe
also records zero `sign` rejections for `k`; every returned child passed the same
check.

---

## 17. Go / no-go and estimated costs

**Passed (CPU):** production/reference equality, both-geometry fidelity, 5,000/cell
fuzz, 200-start reachability, adjustment-policy comparison (both geometries,
three policies), band arithmetic, instrumentation, determinism, fairness runner
fixes, literature, docs inventory.

**Not run / open:**
1. ~~200-generation A/B~~ — **run 2026-12-18; the matched mutation is rejected**
   (+0.017475 nats raw, +0.008048 at F7-matched cost; `p_cross_ab200_results_2026-12-18.md`).
2. Multi-seed power — the grid's 3 seeds; the A/B is a one-seed design check.
3. `baselines.py` flat table — label or rebuild; not a grid arm.
4. Band rationale rewrite + 12-entry docs inventory — **not required**, because the
   mutation is not adopted; the band-uniqueness sentence stays true for the current move.

**Recommendation.** Commit `crosstype`; run the 4 × 50-generation pilot on the
common 64K finalist fitness with `cross_adjust='k'`; freeze \(p_{\text{cross}}\);
run the 2 × 200-generation A/B. Adopt only if the matched variant is within
0.0012 nats of the control (or better), the realized MACs are reported, and the
structural gates still hold. If it is worse, keep the original and restrict the
claim to “the split moves, but the first move is one-way at 10/20 %”; that
negative result is defensible. Do not launch the grid from this audit.

---

## 18. Reproducing

```bash
# full CPU test suite
PYTHONPATH=src ./.venv/Scripts/python.exe -m pytest -q

# production structural audit, both geometries, all targets/operators
PYTHONPATH=src ./.venv/Scripts/python.exe docs/audit/probes/probe_cross_type_models.py

# reference-vs-production equality is a probe-only check; the old reference:
PYTHONPATH=src ./.venv/Scripts/python.exe docs/audit/probes/probe_cross_type_redesign.py

# p_cross plan (no model/GPU)
PYTHONPATH=src ./.venv/Scripts/python.exe -m evohybrid.p_cross_selection \
  --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v4 --dry-run
```

The production audit writes `docs/audit/probes/out/probe_cross_type_models.json`.
The p_cross pilot writes `outputs/results/p_cross_pilot.json` and is the only
model-dependent step in this audit; it is not run here.
