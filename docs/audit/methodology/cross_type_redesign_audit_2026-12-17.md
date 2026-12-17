# Audit: cost-matched cross-type mutation and its basis

**Date:** 2026-12-17
**Scope:** the proposed replacement of the one-rung cross-type move with a
cost-matched \(k\)-for-1 exchange, plus the audits that gate its adoption into
Chapter 3 and the confirmatory grid.
**Status:** CPU-only subset complete. Two model-dependent gates are specified but
not run (KL \(p_{\text{cross}}\) selection, multi-seed power). The fairness gates
from the 2026-12-17 search audit are **not** fixed by this change.
**Commit:** `faadcda` (the audit is written against this tree; no code in `src/`
was modified).
**Probe:** `docs/audit/probes/probe_cross_type_redesign.py` →
`docs/audit/probes/out/probe_cross_type_redesign.json`.
**Database:** `qwen05_probe_v4` (`1c7c0d02…`, 48 blocks) and
`qwen15_probe_v4` (`a7e8ad76…`, 56 blocks) — both `hash_match: true`.
**Reference implementation:** a probe subclass of `SearchProblem`; the production
`_cross_type_swap` is unchanged. The probe is the specification audited here, not
a production patch.

---

## 0. Verdict

| # | Audit | Result | Status |
|---|---|---|---|
| 0 | Band rationale and matching re-check | 0.5 pp is no longer *derived* by the lower bound; it remains inside the new bracket and is retained for the experiment | **Conditional pass** — rewrite the rationale |
| 1 | Mutation fidelity | Reference does the stated exchange; 100 % of draws feasible and sign-preserving; residual measured, not nominal | **Pass** (probe) |
| 2 | Budget/band fuzz | 10,000 draws/target, 0 out-of-band, 0 sign failures, both directions | **Pass** |
| 3 | Directional reachability | 1,000/1,000 starts return both directions at 10/20/30 %; the \(\pm\) control reaches 97.8–99.95 % of the global max | **Pass** — S1 fixed |
| 4 | Locality and \(p_{\text{cross}}\) | 12 rung steps / 12 genes at 0.5 B; surrogate suggests 0.05–0.15, not evidence; model KL A/B not run | **Conditional** — model gate |
| 5 | Fairness / comparability | S2, S3, S4, S9 unchanged; this change fixes none of them | **Fail (pre-existing)** |
| 6 | Reproducibility / hash | Same seed identical; `search_hash` is config-only; code version still absent | **Pass with condition** |
| 7 | Literature / priority | EvoPress matches steps **within** a type; DarwinLM's ladder is per type; the cross-type \(k\)-for-1 is an adaptation | **Pass** — no priority claim |
| 8 | Documentation impact | 12 documents/sentences change if adopted; the band-uniqueness sentence becomes false under the new residual | **Inventory** — do not edit yet |
| 9 | Statistics / power | No multi-seed data for the new mutation; \(p_{\text{cross}}\) selection is a one-seed design choice; defer | **Deferred** |
| 10 | Optional ablations | Concentrated vs distributed allocation, \(k\pm1\), adjust vs reject | **Priced, not run** |

**Bottom line:** the reference mutation passes the structural gates. It removes the
one-way first move and makes both split directions reachable from every tested
start. It is larger (12 rung steps, 12 genes) and its KL effect is unmeasured.
The band's *derivation* changes even if its width is retained. Do not adopt until
the model A/B and the fairness repairs land.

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
`feasible()` and the sign check. The 1.5 B rows are a 200-draw spot check, not a
full run; the 0.5 B rows are the full 2,000.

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

## 6. Audit 5 — fairness / comparability (unchanged, blocking)

This change fixes none of the pre-existing S2/S3/S4/S9 issues:

| ID | Issue | Evidence | Status |
|---|---|---|---|
| S2 | Static arms scored on flat 8 K; searching arms on finalist 64 K | `experiments.py:152`, `algorithm.py:1063-1073`; same allocation moves 0.0034 nats | Open |
| S3 | Random arm samples `mutate(start)`, not `random_allocation` | `algorithm.py:890-1000`; L1 4.5 vs 152.4 | Open |
| S4 | Arms do not start from the same allocation; `fixed_operator` is special-cased | `experiments.py:229`; starts differ by 137–141 L1 rungs | Open |
| S9 | E10's 2.865/0.567 and 0.626 are different builds/targets | `CONTRACT.md:763-764`; `5f62dc21` vs `9a4d0c9e` | Open |

The grid must not launch as a treatment comparison until these are repaired; the
new mutation does not repair them, and it makes the search-space asymmetry
(S2/S3/S4) more visible because the matched move is a larger step.

---

## 7. Audit 6 — reproducibility / hash

- Same seed, same config, same reference code: identical history and best cost
  (verified twice, 8 generations); different seed differs. The reference is
  deterministic.
- `search_hash` is the config hash (`config.py:99`); it does **not** cover
  `algorithm.py`. A code change from the current mutation to the matched one
  therefore leaves `search_hash` unchanged unless a code/version field is added.
  This is the same S6 issue as before; the new mutation makes it explicit because
  the algorithm genuinely changes.
- **Condition:** add a search-code version (commit or explicit version string) to
  result JSON before the A/B, or the two algorithms are compared as one.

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

## 12. Go / no-go

**Passed now (CPU):** fidelity signs/residuals, 10k fuzz, 1,000-start
reachability both directions, band arithmetic, determinism, literature, docs
inventory.

**Not passed / not run:**
1. Model \(p_{\text{cross}}\) pilot and 200-gen A/B (Audit 4) — required before
   adoption; the surrogate does not decide.
2. Multi-seed power (Audit 9) — required before a confirmatory claim.
3. Fairness S2/S3/S4/S9 (Audit 5) — required before the grid regardless of this
   mutation.
4. The band rationale rewrite (Audit 0) and the docs inventory (Audit 8) — required
   if adopted; the band-uniqueness sentence becomes wrong only under the new
   residual.

**Recommendation.** Do not adopt yet. Fix S2/S3/S4/S9 first; then run the
4 × 50-generation \(p_{\text{cross}}\) pilot, freeze, and the 2 × 200-generation
A/B. If the matched variant is not worse than the control by more than the 0.05 pp
matching price, adopt it and apply the Audit 8 edits. If it is worse, keep the
current mutation and restrict the claim to “the split moves, but the first move is
one-way at 10/20 %” — the negative result is defensible.

---

## 13. Reproducing

```bash
PYTHONPATH=src ./.venv/Scripts/python.exe docs/audit/probes/probe_cross_type_redesign.py
```

Writes `docs/audit/probes/out/probe_cross_type_redesign.json`. The 1.5 B spot
check was a separate 200-draw run against `qwen15_probe_v4`; the probe's main
sections are 0.5 B only. The model A/B has no script yet; it would reuse
`f61_staged` with the matched problem class and the four `p_cross_type` values.
