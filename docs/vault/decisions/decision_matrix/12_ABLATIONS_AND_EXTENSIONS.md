# 12 · Ablations and deferred extensions

An ablation earns its place only if it could overturn a conclusion. This file records which ones do, which
ones are decoration, and which are explicitly **not** promised in the thesis.

| ID | Ablation | Purpose | Class | Evidence so far | Status |
|---|---|---|---|---|---|
| A01 | OBS compensation vs uncompensated removal vs random channels | Show the second-order machinery earns its place | **OWN-E** | Measured at 9.87 % MLP reduction: 0.15766 (compensated) / 0.32707 (selected, uncompensated) / 0.64121 (random) KL. Jointly 4.1×, each factor ≈2× (`methodology_audit` §S7) | **High priority** — the strongest measured result in the project |
| A02 | Independent operator mutation (operator bit on/off) | Show operator-switch flexibility contributes | **OWN** | Requires B05 (fixed-operator search) to be defined as the control; without it, "the operator bit matters" has no comparator | High priority |
| A03 | Fixed vs searchable operator assignment | Answer R12: does the search rediscover attention-SVD/MLP-prune? | **LIT-A** | The hand rule is published practice (SPQ, LoRAP); no paper tests it under a matched budget. This is the most likely positive result | **High priority** |
| A04 | Global KL vs local reconstruction error | Diagnose whether the local proxy ranks allocations the way the model does | **OWN-E** | Now measurable: `proxy_error_block` exists for all 960 candidates, and the analytic proxy was shown to invert the prune/SVD ranking at attention rung 1 (`methodology_audit` §H1, §K.3) | Optional diagnostic (now cheap) |
| A05 | Search hyperparameter sensitivity (λ, generations, patience, mutation intensity) | Establish that the result is not a hyperparameter accident | **OWN** | E06/E07 **closed 2026-12-14 without a sweep**: 200 generations is a cap that binds (five 200-generation runs still improving at the cap) and λ = 16 is inherited and declared untuned, so the sensitivity claim is "not tested", stated as such rather than hedged; E08/E12 remain unvalidated | Optional sensitivity — one panel question (H-bank Q19) demands the per-run curve, which the grid records |
| A06 | Ladder granularity: 5 % vs 10 % MLP step | The only evidence that could overturn the recommended rung rule | **OWN-E** | `ladder_granularity_audit` §7 E3: ≈2 × (build + 200 gens) ≈ 2 h. Note the audit reclassified the old "shared 5 % vs architecture-aware" framing as a false dichotomy: the choice is now *step size*, not *ladder philosophy* | Proposed (was "not required"; now the named ablation) |
| A06b | Independent SVD ranks (paired vs free) | Measure what pairing costs SVD, instead of arguing it | **OWN-E** | One SVD-only arm, one budget, one seed. Pairing restricts SVD's resolution by 75×/94× — that figure is **withdrawn** (C67): at matched budgets both operators' steps are the same size (attention identical at 114,688 MACs, MLP within 0.45 %, `probe_23`). A one-rank step is ≈9e-5 nats/token vs a fitness SE of 4.3e-3, so the *hypothesis* is that pairing changes nothing | **Optional (not run)** — archived 2026-12-13 (freeze-board card G4); the pairing cost stays this estimate, not a measurement |
| A07 | Additional ablations | Include only when justified by findings | **OWN** | — | Open |
| A08 | Sequential prune-then-SVD | The contract's secondary extension; requires the one-day spectrum-decay test to pass a pre-set threshold | **LIT-A (existence)** | LPAF does prune→factorise sequentially; the decision rule is `AGENTS.md`'s and has not been applied | **Deferred** (explicitly out of scope for the freeze) |
| A09 | `G = I` vs two-sided (output) whitening | Answer "why not loss-aware curvature" with data rather than a citation | **LIT-A** | OBD-LLM reports 20–40 % better low-rank results; applying it to **both** operators is the only fair form | Deferred (optional) |
| A10 | LoRA recovery before/after | Bound how much of any gap is recoverable | **OWN** | Explicitly excluded from the loop (C54); a separate after-the-fact experiment | Deferred (optional, adviser-gated) |

## Deferred, and must not be promised in Chapter 3

Zero-shot benchmarks (V05), latency/throughput (V09), LoRA recovery (A10), sequential prune-then-SVD (A08),
independent SVD ranks (A06b, archived 2026-12-13), cross-architecture (S03), 1.5B in the matrix (S02).

**Chapter 3 scope note (2026-12-13).** The ablations in this file are **outside Chapter 3 by the author's
instruction** (`docs/misc/methodology_v2_working_report.md` §1, §7): the draft was written to "skip
ablations and extensions", so the chapter carries none — not A01, not A02, not A06/A06b. That is a scope
decision, not an omission: A01 is still measured (the 4.1× number stands) and available for Chapter 4–5 or
a supplementary table, and A02/A03 are still answered in part by the OBS-only/SVD-only arms of the main
comparison. Read "compensation ablation is *not* deferred" below as "not deferred from the research
programme", not as "owed to Chapter 3".

The rule for Chapter 3: **if a chapter promises it, the freeze gate must list it as an experiment with a cost.**
`CHAPTER3_OPEN_ITEMS.md` §4 and `deviation_map.md` #17–19 are the current lists of what is deferred; they agree
with this table.

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-12 | A06 reclassified (granularity, not philosophy); A06b added; A01 promoted with measured numbers | `ladder_granularity_audit` §4, §7; `methodology_audit` §S7 |
| 2026-12-13 | A06b archived as *optional, not run* (freeze-board card G4); C67's paired-rank decision unchanged | `FREEZE_BOARD.md`; C67; `probe_23_svd_resolution.json` |
