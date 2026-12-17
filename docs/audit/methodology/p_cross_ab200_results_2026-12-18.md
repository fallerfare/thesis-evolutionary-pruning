# Cross-type mutation 200-generation A/B — result and adoption decision

**Date:** 2026-12-18
**Run:** `outputs/results/p_cross_ab200_2026-12-18.json` (log alongside)
**Code:** `crosstype` at `7d4685e` (`search_code_version 3`); the tree was dirty by one
unrelated thesis document, recorded in `provenance.worktree_sha256`
**Data:** Qwen2.5-0.5B, `qwen05_probe_v4` (`1c7c0d02…`), 20 % budget, seed 0, shared start,
200 generations
**Fitness:** 8K screen → 32K mid → 64K finalist (survivors 16/4/1); comparison at **64K**
**Test data:** not read
**Decision:** **RETAIN the original `one_rung` mutation. The cost-matched mutation is rejected.**

The rejection holds under the frozen F7/B08 cost-matching procedure as well as on the raw
result: after equalising the matched arm to within 0.0488 pp of the common anchor
(394,928,128 vs 395,128,832 MACs), the matched arm **improves to 0.356045 KL** — the
matching adjustment recovers 0.009426 nats — but is still **0.008048 nats worse** than the
control, 6.7× the 0.0012-nat margin. See §4.

## 1. Question

Does the cost-matched cross-type mutation (`cross_type='matched'`, `cross_adjust='k'`,
no general repair) maintain or improve 64K finalist KL against the original one-rung
exchange over the full 200-generation search duration, from the same start and seed?

**No.** Over 200 generations the original mutation finishes **0.017475 nats lower**
(0.347997 vs 0.365472) while using 2,293,760 *more* MACs. The raw arms were therefore not
cost-matched, so the pair was equalised with the frozen F7/B08 procedure: at comparable cost
(394,928,128 vs 395,128,832 MACs) the matched arm improves to 0.356045 but remains
**0.008048 nats worse**. Against the pre-registered 0.0012-nat threshold that is **14.6×
(raw) / 6.7× (matched cost) in the rejection direction**. The matched arm being cheaper in
the raw comparison cannot explain the loss — that handicap runs in its own favour.

## 2. Result

| | matched_0.30 | original_0.30 | difference |
|---|---:|---:|---:|
| 64K finalist KL | 0.365472 | **0.347997** | matched worse by **+0.017475** |
| 8K screening | 0.369452 | 0.346892 | (reported, not the metric) |
| Realized whole MACs | 392,835,072 | 395,128,832 | matched 2,293,760 fewer |
| Whole-model reduction | 20.4725 % | 20.0081 % | **0.4644 pp** |
| Attention share (MACs) | 11.43751 % | 10.22916 % | matched 1.21 pp higher |
| Band | [392,699,165, 395,168,972] | same | both in band |
| Wall time | 2.98 h | 2.95 h | 5.92 h total |

Both arms never left the band at any generation.

## 3. Convergence trajectories (64K finalist KL)

| gen | matched | control | control − matched |
|---:|---:|---:|---:|
| 0 | 1.45356 | 1.45356 | 0 |
| 10 | 0.65509 | 0.65679 | +0.00169 |
| 20 | 0.53944 | 0.53135 | −0.00808 |
| 30 | 0.46748 | 0.45636 | −0.01112 |
| 40 | 0.41761 | 0.42548 | +0.00787 |
| 50 | 0.40041 | 0.40056 | +0.00014 |
| 60 | 0.38926 | 0.38722 | −0.00203 |
| 80 | 0.37230 | 0.36822 | −0.00408 |
| 100 | 0.37150 | 0.36283 | −0.00867 |
| 120 | 0.36969 | 0.36121 | −0.00848 |
| 140 | 0.36787 | 0.35863 | −0.00924 |
| 160 | 0.36654 | 0.35150 | −0.01503 |
| 180 | 0.36638 | 0.34845 | −0.01793 |
| 200 | 0.36547 | 0.34800 | −0.01747 |

The 50-generation pilot ranking did not hold. At generation 50 the two arms were within
1.45e-4; from generation 60 the control is ahead at every checkpoint and the gap widens
monotonically to ~0.018. Last-20-generation gain: matched 0.00091, control 0.00046 — the
matched arm is closing but from a much higher level.

## 4. Cost matching (Task C) — F7/B08 procedure

The realized reduction gap is **0.4644 pp**, ~9.3× the 0.05 pp comparison margin, so the
raw pair is **not** a matched-cost comparison. The frozen F7/B08 procedure
(`src/evohybrid/matching.py`, `MARGIN_FRACTION = 0.0005`, `MAX_ADJUSTMENT_MOVES = 24`) was
applied to both saved allocations. It is **fitness-blind**: `matching.plan` receives no KL.

**Anchor:** the target's MAC ceiling, ⌊(1−0.20)·493,961,216⌋ = **395,168,972 MACs**.
**Margin:** 246,981 MACs (0.05 pp of the whole-model count).

| Arm | Raw MACs | Raw residual | Raw holds? | Equaliser | Adjusted MACs | Adjusted residual | Adjusted holds? |
|---|---:|---:|---|---:|---:|---:|---|
| matched_0.30 | 392,835,072 | −2,333,900 (−0.4725 pp) | **No** | **8 moves** | 394,928,128 | −240,844 (−0.0488 pp) | **Yes** |
| original_0.30 | 395,128,832 | −40,140 (−0.0081 pp) | **Yes** | 0 moves | 395,128,832 | −40,140 (−0.0081 pp) | Yes |

The equaliser moved only the matched arm: each move is the nearest-cost legal single-block
rung move that stays inside the band, ties broken by lowest block index, deterministic and
fitness-blind. The sequence was `L01.mlp prune 1→0`, then `L00.attention svd 3→2, 2→1,
1→0`, `L01.attention svd 7→6, 6→5`, and two further moves — total **200,704 MACs** of
adjustment. Both arms now sit **200,704 MACs apart, inside the 246,981-MAC margin**, so
`pair_record` reports `matched: true, claim_allowed: true`.

**Measurement.** An adjusted configuration is a *new model*, so its KL was **measured**, not
inferred, using the same **64K finalist** the A/B compared at (block B, 65,536 tokens,
`n_fitness = 192`). Test data was **not** read — the `--reevaluate` path in
`matching.py` uses the test protocol and was therefore deliberately **not** used.

### Results: raw and adjusted reported separately

| | Raw KL | Raw MACs | Matched-cost KL | Matched-cost MACs |
|---|---:|---:|---:|---:|
| matched_0.30 | 0.365472 | 392,835,072 | **0.356045** | 394,928,128 |
| original_0.30 | 0.347997 | 395,128,832 | 0.347997 (unchanged) | 395,128,832 |
| **gap (matched − control)** | **+0.017475** | −2,293,760 | **+0.008048** | −200,704 |

The equaliser recovers **0.009426 nats** for the matched arm, which is the size of the
handicap the raw comparison gave it. It does **not** close the gap: at comparable cost the
matched arm remains **0.008048 nats worse**, 6.7× the pre-registered 0.0012-nat margin.
The rejection therefore does not depend on the raw arm having been cheaper.

**Why the raw gap was not the whole story, and what it means.** The raw comparison
overstated the loss by roughly a factor of two, because the matched arm had bought a
0.4644 pp cheaper model. That correction is now on the record. It changes the magnitude,
not the sign or the decision.

**Remaining cost difference:** 200,704 MACs (0.0406 pp), inside the margin and therefore
accepted by the procedure. **No pre-registered criterion was altered**, and neither the raw
result nor the 0.0012-nat adoption threshold was revised after seeing these numbers.

**Artefacts.** `outputs/results/p_cross_ab200_matching_2026-12-18.json` (plans, moves,
residuals) and `outputs/results/p_cross_ab200_matching_kl_2026-12-18.json` (the two
matched-cost measurements). The original `p_cross_ab200_2026-12-18.json` is untouched.

## 5. Allocation trajectories (per generation)

| gen | matched attention % | control attention % | matched MACs | control MACs |
|---:|---:|---:|---:|---:|
| 50 | 11.9300 | 10.5193 | 392,812,928 | 394,527,488 |
| 100 | 11.4375 | 10.5193 | 392,835,072 | 394,526,720 |
| 150 | 11.4375 | 10.2292 | 392,835,072 | 395,128,832 |
| 200 | 11.4375 | 10.2292 | 392,835,072 | 395,128,832 |

The matched arm **froze its split at generation 100** (11.4375 %) and did not move for the
remaining 100 generations. The control kept reallocating, lowering its attention share from
10.5193 % to 10.2292 % between generations 100 and 150, which is where its final gains
come from.

**Mechanism.** The cost-matched move changes 12 rung steps / 12 genes per application
against the control's 3.76 / 2.46. A single accepted move therefore jumps most of the
rungs in the allocation at once. Once the search lands on a locally good split, that
coarseness reduces the chance of the small, split-preserving refinements the control uses
late in the run. The loss is **allocation lock-in**, not a defect in the fitness signal —
the matched arm's per-move cost residual is far better controlled (max 34,432 vs
1,181,312 MACs).

## 6. Directional attempts, returns, rejections, acceptances

| | matched | control |
|---|---:|---:|
| attempts (attention / MLP) | 912 (472 / 440) | 950 (499 / 451) |
| returned (attention / MLP) | 912 (472 / 440) | 941 (490 / 451) |
| rejected | **0** | **9, all `no_split_move`, all attention** |
| accepted (attention / MLP) | 8 (5 / 3) | 10 (6 / 4) |

Both directions are reachable and returned in both arms; both arms accept MLP moves
(matched 3, control 4). The control's 9 rejections — unattributed in the 50-generation
pilot — are now attributed by the Task A instrument: **every one is attention-direction
`no_split_move`**; the MLP direction never failed. `attempts = returned + rejected` holds
for both arms.

## 7. Mutation locality

| | matched | control |
|---|---:|---:|
| mean rung steps | 12.00 | 3.76 |
| mean genes changed | 12.00 | 2.46 |
| adjustments (±) | 0 | 0 |
| max abs residual (MACs) | 34,432 | 1,181,312 |
| mean residual (MACs) | −1,081 | −357,586 |

The matched move is ~3.2× the control's rung steps and ~4.9× its genes, with a 34× smaller
maximum residual and a near-neutral mean. The intended design behaviour holds over the
full run; the large residual of the control is the unrepaired one-rung exchange.

## 8. Computational cost and reproducibility

- Wall time **5.92 h** (estimate 6.16 h): matched 2.98 h, control 2.95 h.
- 4,186 / 4,202 unique fitness evaluations; the 16/4/1 stage structure was unchanged at
  every generation in both arms.
- `search_code_version 3`; `mutation_version` `matched:k` / `one_rung:rung`; `db_hash`
  `1c7c0d0286c34520545547424a8e2021530c3653b712e37e8a6cfa499b0676b3`, identical to the pilot.
- `provenance`: commit `7d4685e`, `dirty: true` by one unrelated thesis document; the
  worktree hash identifies the exact search code.
- Continuation from generation 50 was not possible: `evolve_staged` seeds a fresh
  `default_rng` per call, the per-stage caches and stale counter are in memory only, and
  the pilot record stored no parent chromosome. Both arms were therefore rerun from the
  original shared start, as the pre-registration's fallback requires.
- A five-generation smoke (`p_cross_smoke5_2026-12-18.json`) reproduced the pilot
  **bit-identically** at generations 0–5 on both arms (Δ = 0 to 6 decimals), confirming the
  shared start, RNG stream and mutation path were not perturbed by the Task A changes.

## 9. Adoption decision

Pre-registered rule: adopt the matched variant only if its 200-generation 64K finalist KL is
no worse than the control by more than **0.0012 nats**, with both directions returned and
realized MACs reported.

| Condition | Result |
|---|---|
| KL no worse than the control by > 0.0012 nats | **FAILED** — worse by 0.017475 raw; **0.008048 at matched cost** (6.7×) |
| Both directions returned | Pass (472/440 matched) |
| Every returned child feasible | Pass (912/912, all in band) |
| Intended redistribution preserved | Pass (both arms accept MLP; signs verified) |
| Locality acceptable | Satisfied by design (12 genes), but see §5 |
| Fully reproducible | Pass (smoke bit-identical) |

**Decision: retain `one_rung` / `cross_adjust='rung'` as the production mutation.** The
`matched` path stays in the code as a selectable, non-default experimental option. The
default is unchanged.

Per the pre-registration, a mutation that passes structure but loses KL beyond the margin
is a negative result, not a reason to keep tuning: the claim is restricted to *"the split
moves, but the first move is one-way at 10/20 %"*, which the audit already established.

## 10. Scope of the claim

This is a **single-seed, single-budget, 0.5B-only methodological design check**. It does
not establish that the cost-matched mutation is inferior across seeds, budgets, or model
geometries, nor that the original is superior. n = 1 cannot separate a treatment effect
from seed noise. Two observations make the loss more than a bare point estimate — the gap
is monotone from generation 60 onward, and it survives the F7 cost-matching correction with
0.008 nats to spare — but neither substitutes for a multi-seed test. The grid's three seeds
remain the evidence for the mutation the thesis ships.

## 11. Residual issue

`_generation_record` builds `cross_type_batch.rejected` from the **finalist's** mutation
info only, so per-generation rejection counts record zero while the aggregate
`cross_type_stats.rejected` is correct (950 = 941 + 9, from the counter that sees every
offspring). Rejections occur in non-finalist offspring. This is a reporting granularity
gap, not a search defect. It was **not** fixed during this analysis to avoid a post-hoc
code change; fix it in `_generation_record` if per-generation rejection timing is needed.
