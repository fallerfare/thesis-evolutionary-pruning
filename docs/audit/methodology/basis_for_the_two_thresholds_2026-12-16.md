# Literature basis for the 0.5 pp band and the 0.05 pp margin

**Date:** 2026-12-16 · **Scope:** Ch. 3 §3.2.3 (Eq. 3.3, register `M11`) and §3.6.3 (`M09`/`B08`).
**Updates:** `mac_tolerance_defense_2026-12-13.md` §2.5–2.6 and §3; `obs_svd_cost_matching_audit_2026-12-16.md` §8.
All quotes below were read off the source page on this date, not from a search snippet.

## Verdict in one paragraph

No paper prescribes either number, and none can: both are properties of *this* chromosome's
granularity. What the literature does supply is (a) the one-sided inequality form of a compression
budget, (b) a published range of realised-vs-nominal tolerances, **0.2–1.3 percentage points**, in
which 0.5 sits at the strict end, and (c) the statistical form for a comparison margin (equivalence
testing / minimum detectable effect), with no value. So the correct citation strategy is: derive the
band from the ladder, cite published practice as a *bracket*, and cite the margin as a *pre-specified
margin whose price is measured* — never as literature-derived, never as "derived from the smallest
effect of interest".

The literature looks silent on MAC-level margins for a reason worth stating: the methods that publish
tight comparisons can hit their nominal budget almost exactly (a top-k unstructured mask lands on
50.000 %; a mixed-precision assignment is solved to an exact average bit-width by integer programming).
A head-count ladder cannot. The tolerance is forced by the discreteness of structured pruning, so its
absence from that literature is a consequence of the setting, not evidence that a margin is
unnecessary.

## Verified anchors

| # | Source | Quote (verbatim) | Licenses | Does not license |
|---|---|---|---|---|
| 1 | Sieberling et al., *EvoPress*, ICML 2025 (arXiv:2410.14649), appendix table note | "Sparsity values in red are more than 0.5% below the target. They are a result of BESA only enforcing a soft constraint on the effective sparsity." | 0.5 points is the granularity at which a leading search paper flags a realised level as off target; the flag is **one-sided (below)** and the cause is a soft constraint | A MAC-based band, a two-sided rule, or the choice of 0.5 as an admission tolerance |
| 2 | OptiShear (arXiv:2502.10735), §3.2 | "We determine each layer's sparsity ratio from three options: target sparsity − sparsity step, target sparsity, or target sparsity + sparsity step." | An admissible set of **± one step around the nominal target** is a published search construction for LLM pruning | The size of the step, or that the admissible set is derived from anything |
| 3 | *One Model, Every Size* / T-ReX (arXiv:2612.10995), Table 1 caption | "All methods are compared at the same total storage, including the index of T-ReX and TileWeaver (realized ratios within 1.3 points of the target); per-task results and exact sizes are in Table 13." | A published **comparison** tolerates **1.3 points** of realised-vs-nominal deviation and says so in the caption | That 1.3 is acceptable for a claim about a ~0.3-nat effect; it is a storage-ratio comparison on accuracy |
| 4 | Flopp (arXiv:2612.18138) §1, and GAMMA (arXiv:2605.18475) §1 | Flopp: "a cost-aware oracle that allocates one global budget across layers and **meets it exactly**"; budget = "the analytic count of matrix MACs". GAMMA: "search-based methods are expensive **without guaranteeing exact budget compliance**"; it "projects the learned preferences into **exact budget-feasible discrete assignments via integer programming**". | Exact compliance is treated in the field as **achievable and desirable**; a tolerance is therefore a *choice* that must be argued | That this thesis could reach exactness with its mutation set (it is budget-neutral by construction) |
| 5 | Lakens 2017, *Equivalence Tests*, SPP 8(4):355–362; Kotawala 2026, *Resolution Diagnostics for Paired LLM Evaluation* (arXiv:2605.30315) | Lakens: equivalence bounds are "specified based on the smallest effect size of interest" and must be prespecified (TOST). Kotawala: reports a per-pair "resolution" `q = N/N*` from inverting level-α, power-(1−β) tests — comparisons below that resolution are not claims. | The **form** of the margin: a prespecified bound, justified against the smallest claimable effect, finer than the design's own resolution | Any **value**. Neither source says 0.05, and neither is about cost matching |

## What the anchors actually bracket

| Quantity | This thesis | Published range | Reading |
|---|---|---|---|
| Tolerance for a realised level vs its target | 0.5 pp (admission) | 0.21–0.30 pp of drift inside EvoPress's own table; 1.3 points in T-ReX's comparison caption; ±1 step in OptiShear | 0.5 is **inside** published practice and at the strict end of the comparison range |
| Tolerance for saying two arms are at the same cost | 0.05 pp | no direct precedent found | 26× stricter than T-ReX's 1.3 points; no paper states a cost-matching margin because in those settings the budget is hit exactly |
| Basis for the number | ladder arithmetic: 0.2612 + 0.2380 = 0.4992 lower edge, 0.5572 upper edge | — | derived, then *confirmed* by the δ-sweep probe (`probe_band_width_cross_type_v4.json`) |

The margin's own support is not literature but resolution: 0.05 pp costs 0.0011–0.0020 nats of KL,
which is 12–29 % of the smallest effect this design can claim (0.007–0.010 nats). That is the
sentence to write, with Lakens for the form and Kotawala for why a sub-resolution difference is not a
claim.

## Recommended wording

**§3.2.3, replacing the single Sieberling clause** ("the same figure is the granularity at which a
realized level is reported as off target in this literature…"):

> Published search-based compressors treat the budget as an inequality and tolerate a small departure
> from the nominal level: EvoPress marks a realised sparsity as off target only when it is more than
> 0.5 percentage points below the target (Sieberling et al., 2024), OptiShear searches over the target
> and one step either side of it, and a recent training-free comparison matches arms whose realised
> ratios sit within 1.3 points of the target. The 0.5 points used here is derived above from the
> ladder and lies at the strict end of that practice.

**§3.6.3, on the margin:**

> The margin is prespecified, in the sense equivalence testing requires of a bound (Lakens, 2017): a
> claim that two arms are compared at the same cost is a claim of equivalence, so the bound must be
> fixed before the grid runs and must be justified against the smallest effect the design can claim.
> It is not derived from that effect — it is a round value whose measured price, 0.0011–0.0020 nats,
> is 12–29 % of the smallest claimable effect, and therefore below the resolution at which a
> difference would be reported at all (Kotawala, 2026). Widening it after a failed match would void
> the claim, which is why the equaliser is bounded at K = 24 moves instead.

**Limitations, one sentence:**

> Exact budget compliance is attainable in principle — integer-programming projection achieves it for
> mixed-precision assignment (GAMMA, 2026) — and a projection operator is the obvious extension here;
> the band exists because this search's mutation set is budget-neutral and its ladder is discrete, not
> because the budget cannot be met.

## What not to claim

1. "The literature sets this threshold at 0.5%." No source does; the range is 0.2–1.3 points.
2. "0.5% is a standard tolerance." It is *inside* published practice, not a standard, and the
   published tolerances are mostly one-sided (`≤` budget) and in sparsity, not counted MACs.
3. "0.05 pp is an equivalence bound derived from our smallest effect of interest." The form is
   borrowed; the value is a round number with a measured price. `B08` overstates this today.
4. "No one else compares at matched cost." They do — at exact nominal ratios. The gap in the
   literature is *stated margins*, not matched comparison.

## Searches that produced nothing (recorded so this is not re-run)

Queried 2026-12-16: "within 1%"/"within 0.5%" FLOPs budget constraint pruning; mixed-precision
average-bit-width budget tolerance; pruning soft-constraint deviation from budget; NAS resource
constraint satisfaction tolerance/slack; realised compression ratio within % of target;
nearest/closest achievable sparsity for structured pruning. Nothing returned a paper that *defines* a
tolerance in percentage points of a compute budget and justifies its value. The only quantification of
a cost-side tolerance found anywhere is T-ReX's 1.3-point caption.
