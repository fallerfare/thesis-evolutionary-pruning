# F7 — uniform comparator and realised-MAC matching: **decision record**

**Status:** decided 2026-12-13. Frozen: `B03`, `B08`, `M09`, `E13`, `F7`. Implementation pending; the
numerical checks in §8 must be repeated on the post-`F6` database before any table is printed.
**Model:** Qwen2.5-0.5B, `M = 493,961,216` counted linear-projection MACs per token.

This supersedes the earlier draft of this note. Two of that draft's proposals are withdrawn and recorded in
§10 so they are not reopened: a uniform-within-type primary baseline, and a rule declaring the 10 % table
descriptive and the 30 % table claimable.

---

## 1. B03 — the uniform comparator

**Primary comparator: shared compression fraction with deterministic budget repair.**

Procedure, in order:

1. Take **one shared nominal compression fraction** across the transformer blocks.
2. Snap each block to its **largest available candidate level not exceeding** that fraction (floor).
3. Compute the resulting whole-model realised MAC reduction.
4. If the allocation falls outside the target band (`B_lo ≤ lm_cost ≤ B_hi`, `delta = 0.005`), apply the
   **deterministic repair** of `E15`: single-block rung moves toward the band, chosen by cost only.
5. The repair **preserves the baseline's declared operator rule**. An all-OBS baseline stays all-OBS; an
   all-SVD baseline stays all-SVD. A block raised out of the dense state takes the arm's own rule.
6. Stop when the allocation satisfies the feasibility requirement, or when no legal repair remains (then
   report `InfeasibleTarget`; this has not occurred at 10/20/30 %).

**Name.** The result is not strictly uniform after repair. It is called, everywhere:
**"shared-level uniform initialization with budget repair."** Never "uniform allocation" alone, and never a
claim that every block retains the same compression level.

**Recorded per arm, per target, per seed.** Initial shared fraction · initial allocation (rungs by block) ·
final allocation · number of repaired blocks · final rung histogram · operator rule · realised whole-model
MAC reduction · realised target-block reduction.

**Why repair is unavoidable (arithmetic, not preference).** A shared fraction has **no** in-band point at
any target: the reachable staircase lands at 7.3833 % (10 % target), 21.0355 % (20 %), 28.4189 % (30 %),
i.e. 2.62 / 1.04 / 1.58 pp outside the band. The cause is the coarse MLP move: one rung on all 24 MLP blocks
is 6.2689 pp of the model against a 0.50 pp band, while one head on all 24 attention blocks is 0.5572 pp —
slightly wider than the band itself. The contract's finest legal alternative does not rescue it either: a
32-channel MLP ladder moves 0.4179 pp when all blocks move (which would fit), but needs ~114 rungs per block
and is not the adopted ladder.

**Accepted limitation (stated, not eliminated).** Repair introduces block-level variation and therefore
weakens strict uniformity. It is accepted because it lets a simple, non-evolutionary allocation strategy be
evaluated inside the required computational budget under the same operator scope as the search arms. On the
pre-`F6` arithmetic the repair moves roughly 10 of 24 MLP blocks at 10 %, 4 at 20 %, 6 at 30 % — reported,
not hidden.

**No second uniform baseline.** The uniform-within-type allocation (one level per block type, levels chosen
to land in band) is **not** run. Reason: it is not a uniform rule but a remainder rule — its attention level
is whatever closes the gap, giving 7 → 2 → 9 heads as the budget goes 10 → 20 → 30 %, and at 10 % it forces
attention to 50 % compression, which no naive rule produces and which would make the all-OBS arm a strawman.

## 2. Static trio and E13 — scope preserved

The static comparison is exactly three configurations at the **same nominal allocation**:

| Arm | Operator rule | Level choice |
|---|---|---|
| Uniform × all-OBS | OBS in every block | shared fraction + repair |
| Uniform × all-SVD | SVD in every block | shared fraction + repair |
| Fixed rule | SVD attention / OBS MLP | shared fraction + repair |

**Their realised costs are not necessarily identical, and this is not claimed.** Measured on
`qwen05_probe_v3` (`build_hash dd101fe7…`): attention pairing is exact at all 12 rungs (residual 0 MACs);
MLP residual is 768 / 4,992 / 6,528 / 768 / 4,992 / 6,528 / 768 / 2,688 MACs per block at rungs 1–8, worst
case 156,672 MACs = **0.0317 pp** if all 24 blocks sit on a high-residual rung. Every configuration therefore
reports its own realised reduction; "0.00 pp by construction" is not asserted unless the rebuilt database
verifies it.

**E13 — every static arm declares its operator rule in its label.** No arm inherits an unnamed or mixed
default.

**Claim scope.** The trio isolates **operator assignment conditional on the chosen allocation**. It does not
establish that one operator is universally better, and it inherits two declared restrictions: SVD ranks are
derived from prune rungs (`C67`), and OBS carries its closed-form update while SVD does not.

## 3. B08 / M09 — realised-MAC matching

Comparisons use **realised whole-model MAC reduction**, never nominal targets. Two different tolerances:

| Concept | Value | Role |
|---|---|---|
| Feasibility band | ±0.25 pp around the target (`delta = 0.005`) | admission of a candidate |
| Matching margin | **±0.05 pp around a common anchor** | comparability of two arms |
| Anchor | the **target midpoint**: 10.00 / 20.00 / 30.00 % | one number, common to every arm |

Anchoring at the target midpoint rather than "matching each other" makes the rule arm-independent and
order-independent, and gives a transitive bound: a pair is compared only if **both** sides are inside the
margin of the same anchor — checked and reported, not assumed.

Matching hierarchy, in order, applied per arm:

1. Prefer a configuration that already satisfies the margin (no adjustment).
2. Otherwise allow **deterministic, legal, fitness-blind** candidate adjustment inside the same arm and the
   same operator restriction — a single-block rung move, lowest block index first, chosen by cost distance
   to the anchor.
3. Never select an adjustment by KL, and never choose between two candidate adjustments by evaluating both.
4. No second search, no re-optimisation of the allocation.
5. Re-evaluate any adjusted configuration under the full evaluation protocol before it enters a table.
6. If no legal configuration lands inside the margin, **report the comparison as unmatched**. Do not force
   it, and do not let interpolation manufacture a claim.

**Reported for every compared pair:** target · anchor · each arm's realised reduction · absolute residual
from the anchor · whether the margin is satisfied · any adjustment made and its block index.

**The GCD is a resolution statement, not an existence statement.** The cost lattice quantum is 28,672 MACs
(0.0058 pp), so any *difference* is a multiple of it; that says nothing about which configurations the
database contains. Operational reachability was measured on `dd101fe7…`: the band midpoint is reachable
within 0.0012–0.0023 pp at all three targets. Those figures are pre-`F6` and must be re-measured (§8).

## 4. Interpolation — supplementary only

Permitted only when **all** of the following hold: ≥2 measured configurations **from the same arm**; KL
measured under the final test protocol; same context length; observations that **bracket** the comparison
cost; the measured points and the fitted curve displayed. Interpolated values are labelled **estimates** and
never reported as compressed-model results.

Search-history KL may locate candidate configurations but cannot serve as test observations — it is
fitness-split data under staged budgets and is sequentially biased. Every selected configuration is
re-evaluated before use.

If there are insufficient points or no bracketing observations, the comparison is reported unmatched.
**Primary claims rest on measured models only.**

## 5. Operator claims — one diagnostic for every target

**No budget is pre-declared descriptive or claimable.** Operator differences depend on the allocation and
compression level an arm actually reaches, not on the whole-model percentage. The earlier heuristic
("10 % descriptive, 30 % claimable") is withdrawn: it rested on the attention rung-1 gap (0.0002 KL), which
is not the allocation a 10 % budget produces — at 10 % the measured fitness-split KL of the arms is ≈0.46,
because the budget forces attention to roughly half its heads.

For every pair, at every target, apply the same test: estimate the KL attributable to the residual MAC
mismatch as `slope × residual`, using the local KL-versus-realised-MAC slope **measured at that target**
(0.0247 / 0.0428 / 0.0433 KL per pp at 10/20/30 %, R² 0.85 / 0.95 / 0.83 over a ±0.52 pp window). If that
estimate is comparable to or larger than the observed KL difference, make no strong comparative claim from
the pair and report the limitation. Otherwise the pair stands on its measured gap.

## 6. Units — keep these apart

| Quantity | MACs | pp of whole model |
|---|---|---|
| one query head, **one** attention block | 114,688 | 0.0232 |
| one MLP rung (480 ch × gate/up/down), **one** block | 1,290,240 | 0.2612 |
| arbitrary-allocation cost GCD | 28,672 | 0.0058 |
| one head on **all 24** attention blocks | 2,752,512 | 0.5572 |
| one rung on **all 24** MLP blocks | 30,965,760 | 6.2689 |
| 32-channel MLP increment on all 24 blocks | 2,064,384 | 0.4179 |
| band, `delta = 0.005` | 2,469,806 | 0.50 |

0.1393 pp is the **5 % granularity variant's** per-block MLP step (688,128 MACs), not this ladder's quantum.
0.42 pp is the 32-channel increment across all 24 blocks, not the 480-channel search rung. Per-block and
whole-type granularity are never mixed. **All of these are recomputed whenever the candidate ladder changes**
(`C61`–`C66`, `F6`).

## 7. Accepted limitations, recorded

- Repair breaks strict uniformity; the arm measures *shared-level initialisation plus budget repair*.
- The three static arms are not necessarily cost-identical (≤0.0317 pp on `dd101fe7…`).
- Their comparison is conditional on the chosen allocation; it does not rank operators universally.
- Some comparisons may be unmatched and stay unmatched.
- Interpolated points are estimates, not models.
- Reachability and the residuals above were measured on the pre-`F6` database.

## 8. Checks to repeat on the rebuilt database

1. Repair counts per target for the shared-fraction arm (expect ≈10 / 4 / 6 blocks of 24 at 10/20/30 %;
   depends on the ladder).
2. MLP pairing residuals per rung and the worst-case total — the ladder change moves them.
3. Operational reachability: minimum |residual| from the target midpoint achievable per arm, per target.
4. The three static arms' realised reductions at each target, and their pairwise residuals.
5. Confirmation that the grid is still 45 runs (36 searching + 9 static) and that no arm count changed.

## 9. Frozen now, and what remains

**Frozen:** the B03 definition, procedure, name and recorded fields; the trio and its declared rules; the
anchor-based matching margin and hierarchy; interpolation's supplementary status and conditions; the
per-pair diagnostic; the units in §6.

**Remaining (implementation, not decision):** wire the recorded fields into the result JSON; implement the
anchor adjustment as a deterministic cost-only move; add the two tests (identical nominal allocation across
the trio; the adjustment never consults fitness); re-run §8 on the rebuilt database; then print the table.

## 10. Withdrawn proposals — do not reopen

| Proposal | Withdrawn because |
|---|---|
| Uniform-within-type as the primary baseline | Not a uniform rule: it is "uniform MLP level + attention remainder", with a non-monotone split (7 → 2 → 9 heads) and a strawman all-OBS arm at 10 % |
| 10 % descriptive / 30 % claimable | The operator prize is a property of the allocation, not the budget; at 10 % the arm KL is ≈0.46, not 0.007 |
| "One cost quantum = 0.139 pp" | Uses the all-24-block step as the lattice generator; the quantum is 0.0058 pp (0.139 pp belongs to the 5 % variant) |
| `E15`'s "0.42 pp (MLP)" | That is the 32-channel step across all 24 blocks; the search rung moves 6.2689 pp |
| Repair to the reference cost as a second duty of `E15` | Matching adjustments are a separate, declared, fitness-blind step; `E15` stays a feasibility device |
| Widening the band, or a one-sided budget | `M11`'s two-sided band is what makes the arms comparable; a floor-only budget lets an arm compress harder and win for free |
| A finer MLP ladder to make uniformity legal | 256-channel rungs still move 3.34 pp across all blocks; only a 32-channel ladder (≈114 rungs) would fit, at a database cost the contract does not accept |
