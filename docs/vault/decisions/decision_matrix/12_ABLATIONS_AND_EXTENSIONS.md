# 12 · Ablations and deferred extensions

An ablation earns its place only if it could overturn a conclusion. This file records which ones do, which
ones are decoration, and which are explicitly **not** promised in the thesis.

**Status vocabulary used here (2026-12-14).** *Measured* — the number already exists; the row says where it
is reported, not when it runs. *Optional, costed* — it could be run, and its price is named. *No cost* — the
answer falls out of a grid run that is already scheduled. **"High priority" is retired from this file**:
priority is a promise, and a promise needs a cost entry in the freeze gate (`14_FREEZE_GATE.md`).

| ID | Ablation | Purpose | Class | Evidence so far | Status |
|---|---|---|---|---|---|
| A01 | OBS compensation vs uncompensated removal vs random channels | Show the second-order machinery earns its place | **OWN-E** | Measured at 9.87 % MLP reduction: 0.15766 (compensated) / 0.32707 (selected, uncompensated) / 0.64121 (random) KL. Jointly 4.1×, each factor ≈2× (`methodology_audit` §S7) | **Measured** — the strongest measured result in the project; **reported in Ch. 4–5, not scheduled**. Caveats to state with it: the numbers come from a pre-F6 database (build `5f62dc21…`, refused by the current `1c7c0d02…` hash) and are re-derived by re-running `probe_7_obs_ablation.py` after the rebuild (minutes, no search); they are an all-MLP **rung-1** operator-level probe, not a budgeted allocation; and the ≈2×/≈2×/4.1× split is a multiplicative decomposition, not an interaction-free one |
| A02 | Independent operator mutation (operator bit on/off) | Show operator-switch flexibility contributes | **OWN** | B04 now makes `fixed_operator` the fixed-rule baseline (levels searched, operators pinned to attention-SVD / MLP-prune), so the confirmatory hybrid-vs-fixed-rule comparison is the operator-bit ablation: it exists in the grid and needs no separate runs | **No cost — baseline arm (B04, 2026-12-20)**; the former optional 9-run ablation is superseded |
| A03 | Fixed vs searchable operator assignment | Answer R12: does the search rediscover attention-SVD/MLP-prune? | **LIT-A** | The hand rule is published practice (SPQ, LoRAP); no paper tests it under a matched budget. This is the most likely positive result, and it is already foreshadowed on disk: `operator_ladder_sweep` on `5f62dc21` has prune winning every MLP rung by 2.5–4× and SVD winning attention rungs 2 and 4 (`14_FREEZE_GATE.md` withdrawn-claims rows) | **No cost — not an experiment**: the fixed rule is now the searched `fixed_operator` arm of the grid (51-run grid at 0.5B; B04, 2026-12-20); comparing the hybrid's final operator map with the fixed pattern is analysis of output the grid buys anyway. Withdrawing it would save zero hours and drop the answer to R12, which `01_RESEARCH_FORMULATION.md` promoted to a stated contribution |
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
| 2026-12-14 | Priorities replaced by costed statuses: A01 **measured / reported** (pre-F6 `5f62dc21…` numbers; `probe_7` re-run after the rebuild, minutes), A02 **optional, costed** (9 runs ≈ 5–14 h), A03 **no cost** (`fixed_rule` static arm of the 45-run grid). Both A01 and A03 are therefore *not* eligible for "optional"; "High priority" retired from this file, no freeze-gate row added because Chapter 3 promises no ablation | `12_ABLATIONS…` status note; `experiments.py:54-55`; `algorithm.py:902-904`; database manifests (`qwen05_probe_v2` `5f62dc21…` vs config `1c7c0d02…`) |
| 2026-12-20 | **B04 folded the fixed-operator arm into the baseline**: A02's control is no longer an optional separate run — the confirmatory hybrid-vs-fixed-rule comparison is the operator-bit ablation (no extra cost). A03's static fixed-rule arm is retired; rediscovery compares the hybrid's final operator map with the fixed attention-SVD / MLP-prune pattern. Counts updated to the 51-run grid | `11_BASELINES_AND_STATISTICS` B04/B05; `src/evohybrid/experiments.py`; `tests/test_run_fairness.py` |
