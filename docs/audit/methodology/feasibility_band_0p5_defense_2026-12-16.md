# The 0.5 pp feasibility band (Eq. 3.3): is the reasoning sound, and what proves it?

**Date:** 2026-12-16 · **Scope:** Ch. 3 §3.2.3 (Eq. 3.3), register `M11`; the relation to §3.6.3
(`M09`/`B08`); code `contract.budget_band`, `algorithm.SearchProblem`, `algorithm._repair`,
`algorithm._cross_type_swap`. **Supersedes** the "0.5 pp is a declared convention, not a derived
number" reading of `mac_tolerance_defense_2026-12-13` §6.2, which was written before the cross-type
mutation existed in the measurement set.

## Verdict

1. **The rule as written is correct and matches the code.** One-sided, the upper bound is the ceiling,
   the floor is `ceil − 0.005·M`, both bounds and the count use *actual* stored MACs, and `lm_head` is
   inside the count. Verified by reading `contract.budget_band` and by re-deriving every number in
   §3.2.3 from `contract.QWEN25_05B`.
2. **The width is now derived, not merely declared.** The band has to hold (a) the inset at which a
   repair can leave an allocation and (b) the residual of the one mutation that reallocates MACs
   between attention and MLP: `0.2612 + 0.2380 = 0.4992 pp` at 0.5B. Measured, the cross-type draw
   survives **100 %** at `δ = 0.49` and **46 %** at `δ = 0.48` at the 20 % budget — the threshold lands
   on the derived value to within 0.001 pp. On the other side the band must stay below the spacing of
   the uniform staircase, **0.5572 pp**, or two shared-fraction levels would both be admissible.
   `δ = 0.5` is the only value on the 0.05 grid inside `(0.499, 0.557)`.
3. **What the width costs is measured, not assumed:** 0.011 / 0.020 / 0.016 nats of KL at the
   10 / 20 / 30 % budgets (`probe_mac_tolerance_slope`, v4). At the 10 % budget that exceeds the
   0.009-nat resolution of the paired test, which is exactly why band membership is never a budget
   match and §3.6.3 equalises arms at 0.05 pp, one tenth of the band.
4. **Two defects were live in the repo and are fixed in this pass:** the band-width probe pointed at a
   database that no longer exists (`qwen05_probe_v3`), and `contract.budget_band`'s docstring still
   claimed the lower bound "implements the matched-budget comparison" — the `M09` error §3.6.3
   explicitly corrects. See §6.
5. **One limitation, stated not hidden:** the derivation is geometry-specific. At 1.5B the two
   quantities are 0.2675 and 0.2420 pp (worst case 0.5095 > 0.5), but the realised inset there is
   0.0229 pp, so the draw survives 100 % at `δ = 0.5` on the measured start. The bound, not the
   realised case, is what a panel should be shown.

---

## 1. What §3.2.3 claims, and what the code does

| Claim in the text | Code | Check |
|---|---|---|
| Feasible iff `Mmax − δM ≤ L + Σ M_i(g_i) ≤ Mmax` | `budget_band` returns `(floor(hi − δ·M), hi)`, `SearchProblem.feasible` tests `lo ≤ cost ≤ hi` | **agrees** |
| Ceiling is `floor((1−R)·M)`, never rounded up | `budget_whole`: `math.floor((1.0 − reduction) * dims.whole_model)` | **agrees** |
| δ is a fraction of the **dense** whole model | `lo = floor(hi − delta * dims.whole_model)` | **agrees** |
| Feasibility uses recorded actual MACs, not nominal levels | `cost()` = `dims.lm_head + Σ entry.actual_macs` over the *stored* entry | **agrees** |
| `δ = 0.5` percentage points | `search.budget_band_delta = 0.005` in both probe configs; `config.py` validates `(0, 0.02)` | **agrees** |
| One-sided: never *less* compressed than the target | only a lower bound on the ceiling; nothing below `Mmax − δM` | **agrees** |

Reproduced constants (0.5B, `contract.QWEN25_05B`): `M = 493,961,216`; `δM = 2,469,807` MACs
(= 21.54 query-head steps = 1.91 MLP rungs); at the 20 % target `hi = 395,168,972`,
`lo = 392,699,165`.

## 2. Why 0.5 pp — the bracket, with its two edges

The chromosome's reachable moves are quantised in three places, and each gives one number:

| Quantity | 0.5B | 1.5B | Source |
|---|---|---|---|
| one query head (min single-block step) | 114,688 = **0.0232 pp** | 393,216 = 0.0255 pp | `contract.attention_prune_macs` |
| one MLP rung (max single-block step) | 1,290,240 = **0.2612 pp** | 4,128,768 = 0.2675 pp | `contract.mlp_prune_macs`, Δ = 480 / 896 |
| cross-type residual (MLP rung − head) | 1,175,552 = **0.2380 pp** | 3,735,552 = 0.2420 pp | `_cross_type_swap` |
| uniform staircase spacing (one head on every attention block) | **0.5572 pp** | 0.7133 pp | 24 × 114,688 / M |
| one rung on every MLP block | 6.2689 pp | 7.4895 pp | 24 × 1,290,240 / M |
| band at δ = 0.5 | 0.5000 pp | 0.5000 pp | `budget_band` |

**(a) Lower edge — the repair's inset plus the cross-type residual.** `_repair` stops at the first
legal single-block move, so the largest inset it can leave below the ceiling is one MLP rung,
0.2612 pp; the realised insets of the repaired uniform start are 0.0302 / 0.2519 / 0.0209 pp at the
10 / 20 / 30 % budgets. `_cross_type_swap` moves one block a rung up in one type and one block a rung
down in the other, so the child's count moves by 0.2380 pp — and the draw is **rejected when the repair
cancels the pair** (`type_macs(child)[raise_type] == type_macs(parent)[raise_type]`). That is the only
mutation that moves counted MACs between attention and MLP, i.e. the basis of `per_type`,
`init_per_type` and `attention_share_shift` (E11, RQ2). For the draw to survive, the band must hold
`inset + residual`:

| target | inset | + residual | required δ | measured survival at δ = 0.49 / 0.48 / 0.45 / 0.25 |
|---|---|---|---|---|
| 10 % | 0.0302 | 0.2380 | **0.2682** | 1.000 / 1.000 / 1.000 / **0.438** |
| 20 % | 0.2519 | 0.2380 | **0.4899** | 1.000 / **0.465** / 0.465 / 0.465 |
| 30 % | 0.0209 | 0.2380 | 0.2589 | 1.000 / 1.000 / 1.000 / 1.000 |

`probe_band_width_cross_type.py` → `outputs/runtime/probe_band_width_cross_type_v4.json`
(hash `1c7c0d02…`, 400 draws per cell). The 20 % threshold falls between 0.48 and 0.49 exactly at the
derived 0.4899; the 10 % threshold falls between 0.25 and 0.30 around its 0.2682. The 30 % budget
survives even below its bound because the repair there can adjust a *different* block and keep the
type change (the bound is necessary for surviving without repair, not for surviving at all).

**(b) Upper edge — the uniform staircase.** A shared fraction moves every block of a type together, so
distinct uniform allocations are spaced 0.5572 pp apart (measured: 20 distinct uniform costs from 27
rho candidates, adjacent spacing min = median = 0.5572 pp, max 6.2689 pp). If `δ ≥ 0.5572` two
different uniform levels can both satisfy Eq. 3.3 and the band no longer identifies the level a
candidate claims. At these three ceilings the nearest staircase point is already 1.02–2.06 pp away, so
this edge does not bind here — it is the structural guard that keeps the rule meaningful on a ceiling
that happens to land near a staircase point.

**So `δ ∈ (0.499, 0.557)` pp at 0.5B**, and 0.5 is the only value on the 0.05 grid inside it. The
convention anchor agrees: 0.5 % is the granularity at which Sieberling et al. (2024) mark a realised
level as off target (one-sided, unstructured sparsity — cited as reporting granularity, not as
derivation).

## 3. What the width costs, and why that is not a contradiction

`probe_mac_tolerance_slope` (v4, fitness split, fixed-rule operators):

| target | local slope (KL/pp) | R² | 0.50 pp costs | 0.05 pp costs |
|---|---|---|---|---|
| 10 % | 0.0219 | 0.80 | **0.0110** | 0.0011 |
| 20 % | 0.0408 | 0.94 | **0.0204** | 0.0020 |
| 30 % | 0.0315 | 0.67 | **0.0158** | 0.0016 |

The paired detection threshold on the test stream is ≈ 0.009 nats (§3.6.5). So at 10 % the band alone
can manufacture a difference the test can see. That is the reason §3.6.3 exists, and it is why the two
numbers are allowed to differ:

* the **band** admits an allocation as a legitimate answer to the target (0.5 pp);
* the **margin** decides whether two arms are compared at the same cost (0.05 pp = 2.15 head steps,
  one tenth of the band, 0.0011–0.0020 nats = 12–22 % of the smallest claimable effect).

The band is also used, not decorative: over 2,000 mutations per budget the realised spread of an
accepted child is 0.240 / 0.478 / 0.240 pp, i.e. arms do sit up to half a point apart inside it, so
every comparison must go through §3.6.3.

## 4. The probes, and what each one can and cannot support

| Probe / artefact | Build | Supports | Limit |
|---|---|---|---|
| `probe_mac_tolerance_slope.py` → `probe_mac_tolerance_slope_t{0.10,0.20,0.30}.json` | `1c7c0d02` | the KL price of δ and of the matching margin; the materiality floors | fitness split, fixed-rule operators, one seed, local linearisation (R² 0.67–0.94) |
| `probe_band_width_operational.py` → `…_v4.json` | `1c7c0d02` | repair cost of a mutation vs δ; unchanged-mutation fraction; realised spread | starts from the repaired uniform allocation only; 2,000 draws; one seed |
| `probe_band_width_cross_type.py` → `…_v4.json` | `1c7c0d02` | **the feasibility threshold**: where the cross-type draw stops surviving | 400 draws per cell; one seed; single direction of parent inset |
| `probe_band_width_init.py` → `…_v4.json` | `1c7c0d02` | init repair cost: mean 60 / 19 / 21 moves at 10 / 20 / 30 %, 0 unrepairable at every δ from 0.05 to 0.5 | shows δ is *not* forced by init feasibility — repair succeeds at 0.05 too, it just costs more |
| `test_budget_band_fuzz_10k_mutations` (pytest) | — | the band invariant under 10,000 random mutations | unit-level, not a quality statement |

The three band-width artefacts together close the question: init does not fail at any δ (§4 row 4), so
a narrow band is not a *correctness* problem; the cross-type draw is what fails, so it is a
*expressiveness* problem, and that is the quantity 0.5 is chosen against.

## 5. What cannot be defended (say these plainly if asked)

1. **"0.5 pp is small."** It is 5 % of the target reduction at 10 %, and worth 0.011 nats, more than
   the test resolves. The defence is the bracket and §3.6.3, not smallness.
2. **"The band makes the budgets comparable."** It does not, and §3.2.3 says so; the margin does.
3. **"0.5572 is the binding upper edge at these targets."** It is not — the nearest staircase point is
   1.02–2.06 pp away, so any width up to 1.02 is staircase-unique here. It is a structural guard.
4. **"The width is set from data."** It is set from the chromosome's own arithmetic (two exact step
   sizes) and confirmed by a probe; the probe exists so the claim is falsifiable, not so the number is
   fitted. `δ = 0.48` fails the same probe.
5. **The derivation is 0.5B-specific.** At 1.5B the same arithmetic gives 0.5095 pp as the worst case,
   and the realised inset (0.0229 pp) is what saves 0.5. If the 1.5B scale check ever produces a parent
   at the worst inset, the cross-type draw is repaired (and about half the time rejected) rather than
   admitted. With one seed and one budget this is a note, not a threat — but it belongs in the
   limitations, not in silence.

## 6. Defects found and fixed in this pass

| # | Defect | File | Action |
|---|---|---|---|
| 1 | Band-width probe pointed at `outputs/databases/qwen05_probe_v3`, which no longer exists (only v4 is on disk), so its evidence could not be reproduced | `docs/audit/probes/probe_band_width_operational.py` | repointed to v4, re-run; every number unchanged; output renamed `…_v4.json` |
| 2 | Probe docstring asserted the causal claim in the wrong direction ("the ladder cannot place a uniform allocation inside a band narrower than 0.42 pp MLP / 0.56 pp attention") — the staircase is 1.0–2.1 pp outside the band at **any** δ, so δ is not what forces the repair; also carried the retracted 0.42 pp figure | same file | docstring rewritten to the measured statement |
| 3 | `contract.budget_band` docstring: "The lower bound implements the matched-budget comparison" — the `M09` error, contradicted by §3.6.3 and by `matching.py` | `src/evohybrid/contract.py` | rewritten: the lower bound is the anti-undershoot rule; matching is separate (0.05 pp) |
| 4 | `_repair` docstring gave the same inverted causality | `src/evohybrid/algorithm.py` | rewritten in the same terms (see the file) |
| 5 | §3.2.3 gave no reason for 0.5 at all | `docs/thesis/CSC198_Chapter3_draft.md` + `.docx` | justification paragraph added (the bracket in §2 above, the measured price, and the pointer to §3.6.3) |

Already correct before this pass and checked here: `experiments.py` emits `band_spread_ok` (renamed
from `matched` on 2026-12-14) and states it is not the F7 rule; `matching.py` carries the 0.05 pp
margin and the "never leaves the feasibility band" constraint; register `08_SEARCH` E15 already holds
the 0.5572 / 6.2689 pp staircase and the "1.0–2.6 pp outside the band" measurement, which this pass
reproduced as 1.02–2.06 pp.

## 7. Defensible sentences (§3.2.3, as applied)

> The width is fixed by what the chromosome has to be able to express, not by a quality criterion. A
> repair stops at the first legal single-block move, so it leaves an allocation at most one MLP rung
> below the ceiling, 0.2612 percentage points at 0.5B, and a cross-type mutation — the one mutation
> that moves counted MACs between attention and MLP — shifts the whole-model count by 0.2380
> percentage points, the difference between one MLP rung and one query head. A band narrower than
> 0.2612 + 0.2380 = 0.4992 percentage points therefore cannot hold the pair: on the 0.5B model at the
> 20% budget the cross-type draw survives every attempt at δ = 0.49 percentage points and about 46% of
> them at 0.48. In the other direction the band must stay below the spacing of the uniform staircase,
> 0.5572 percentage points, because one shared fraction moves every attention block together and two
> different uniform levels would both be admissible in a wider band. The widths that keep the mutation
> alive and still identify a single uniform level are 0.499 < δ < 0.557 percentage points, and
> δ = 0.5 percentage points is used throughout.

## 8. Reproduction

```bash
./.venv/Scripts/python.exe docs/audit/probes/probe_band_width_cross_type.py   # threshold (2 min)
./.venv/Scripts/python.exe docs/audit/probes/probe_band_width_operational.py  # repair cost (3 min)
./.venv/Scripts/python.exe docs/audit/probes/probe_band_width_init.py         # init repair (3 min)
./.venv/Scripts/python.exe docs/audit/probes/probe_mac_tolerance_slope.py --target 0.20 \
    --out outputs/runtime/probe_mac_tolerance_slope_t0.20.json                # KL price (minutes)
```

All except the slope probe need only the database manifest (no tensor load, no GPU). All expect
build hash `1c7c0d02…` (`configs/qwen05_probe.json`, `outputs/databases/qwen05_probe_v4`).
