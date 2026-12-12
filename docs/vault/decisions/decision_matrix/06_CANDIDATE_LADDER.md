# 06 · Candidate compression ladder

The ladder is the interface between the operators and the search: it decides which `(operator, level)`
pairs exist, at what cost, and whether an operator switch is free. `ladder_granularity_audit_2026-12-11`
is the evidence base; this file is the decision register.

**One-line verdict from the audit:** sound in construction, unspecified in granularity. Of the six absolute
numbers the two configs used (480, 640, 1216, 2048, 3648, 6400), two were consequences of a disk budget,
one a round fraction, one contradicted the ladder beside it, and only 480 agreed with the rule the design
document states.

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| C11 | Ladder direction | Architecture-aware ladder: block-specific rungs, both operators placed on the same ladder | Keep — and **reclassify the `CONTRACT` §VII row** ("shared 5 % vs architecture-aware") as resolved: a shared *percentage rule* realised on each geometry's 32-divisible width is both, and it is the only formulation under which "rung 5" means the same thing in two models | **LIT-B** | The discipline of an equal-cost level grid is published: DarwinLM §3.2 "Level Database Generation" — "the (absolute) difference in inference time between adjacent levels is consistent across all levels and modules … all attention / MLPs employ the same step size, but the step size for attention differs from that of MLPs"; EvoPress §3 samples "until one with a matching level step size is found". Applying it *across two operators* is our composition | Decided | The row is currently an unresolved choice in the contract; leaving it there invites a "your ladder is ad hoc" attack |
| C12 | Per-candidate MAC metadata | Every entry stores its realised MACs from executable shapes; the search sums them | Keep | **OWN-E** | `tests/test_payload_macs_match_stored`; the alternative (nominal levels) was the failure mode in `multimodel_hardlock_audit` §2.1 | Decided | — |
| C61 | MLP rung step | 0.5B: 480 (9.868 % of 4864) with a **288 remainder rung**; 1.5B: 640 (7.143 %) | **`Δ = round₃₂(0.10 · I)` = 480 / 896 (9.868 / 10.000 %)**, applied identically at both geometries | **OWN-E** | `AGENTS.md` binds "MLP rungs of roughly 10 %"; 640/8960 = 7.14 % is the config that violates it. Level count becomes architecture-independent: 8 levels (7 non-dense rungs) at *both* models. Realised whole-model move is 0.261 / 0.267 pp — a coincidence of these two geometries, not an invariant, and must not be presented as one. `ladder_granularity_audit` §1.2–1.4 | Proposed | Config + **rebuild both databases**; 1.5B payload falls 17.76 → 13.36 GB |
| C62 | MLP cap | 0.5B: deepest 3648, keeps 1216 (75 % removed); 1.5B: deepest 6400, keeps 2560, but `min_kept_channels: 2048` contradicts it | **Deepest rung = largest multiple of Δ that keeps ≥ 30 % of `I`** (7 steps) → 3360 / 6272, keeps 1504 / 2688. **If 40 % stays a primary budget, use 8 steps (cap 80 %)** → 3840 / 7168 | **OWN** (cap) + **ENG** (40 % coupling) | `ladder_granularity_audit` §1.2–1.3: a ladder used to 91 % of its depth is not an allocation space. 7 steps: 40 % target consumes 79.9 % of ladder depth at 0.5B; 8 steps: 69.9 %. 8 steps costs +0.14 / +0.46 GB and lowers the 30 % depth fraction from 60 % to 52.5 % | **Needs experiment** (E2, 30/40 % KL-vs-rung) | Envelope 54.33 → 50.57 % (7 steps) or 56.84 % (8); the 40 % target's feasibility; the allocation map's resolution |
| C63 | The 3648 remainder rung | Present in `configs/qwen05_probe.json` (last step 288, not 480) | **Delete it.** No non-uniform step in any ladder | **OWN-E** | It is the only non-uniform step in either ladder, and it makes one class of level swap cost 516,096 MACs (0.105 pp) instead of 0 — i.e. the mutation is no longer budget-neutral for those moves (`algorithm.py` level swap relies on equal step sizes; DarwinLM's construction exists precisely to keep "increasing and decreasing an equal number of levels" cost-neutral) | Proposed (report to adviser) | `max_whole_reduction` 54.33 → 50.57 %; the 40 % target becomes tighter unless C62's 8-step variant is adopted |
| C64 | Cap expression | `min_kept_channels` is an absolute channel count, inconsistent with the ladder in the 1.5B config | Express the cap as a **kept fraction** and derive `min_kept_channels = I − rungs[-1]`, so the declared floor and the ladder cannot disagree | **ENG** | The 2048-vs-2560 contradiction is a pure bookkeeping defect; a kept-fraction rule removes the class | Proposed | Config only |
| C65 | Attention rung unit | One whole query head per rung, every integer in between (`head_step: 1`) | **Keep.** Reject percentage-based attention rungs | **LIT-A + OWN-E** | A head is the operator's unit: `head_dim` columns of `o` + matching `q` rows (C42/DarwinLM per-head). A percentage rule is *degenerate* here: p = 5 % and 10 % of 14 heads round to exactly one head in both models, and p = 15 % rounds to 2 heads = a different realised fraction in each model — more rounding error, no principle (`ladder_granularity_audit` §2) | Decided | — |
| C66 | Attention cap | 0.5B keeps 2 of 14 heads (legal floor, 1 per KV group); 1.5B keeps 4 of 12 although 10 removals are legal | **`min_kept_heads = kv_heads`** (≥1 query head per KV group) in both models → 12 removable at 0.5B, 10 at 1.5B | **OWN-E** | The 2-vs-4 pair is not forced by geometry: 1.5B reaches 66.7 % of heads against 0.5B's 85.7 %, so "rung 8 of 8" means different depths. Either floor is defensible; the *asymmetry* is not. Envelope cost of relaxing 1.5B is 58.13 → 59.56 % — consistency is the reason, not envelope | Proposed (mention to adviser) | 1.5B gains two rungs; rebuild; "rung 10" changes meaning |
| C67 | SVD rung construction | Ranks solved from the prune rung's actual MACs; one rank per rung; pairing is what makes `op_swap` budget-neutral | **Keep paired as primary.** Add independent SVD ranks only as a secondary ablation (SVD-only arm, one budget, one seed) | **OWN-E** | Cost-matching is what makes the operator bit meaningful; without it, "same rung, other operator" would silently spend or free budget. Pairing restricts SVD's within-block resolution by 75× (0.5B) / 94× (1.5B) — quantified, and *not resolvable by the fitness*: one rank step is ≈9e-5 nats/token against a measured fitness SE of 4.3e-3. Independent ranks would also break the 1:1 rung index that defines an operator switch, and would give SVD 75–94× more choices per block, biasing sampling toward SVD and confounding "operator choice" with "level choice" (`ladder_granularity_audit` §3.3) | Decided (+ ablation A06b) | If independent ranks became primary, `AGENTS.md` binds ranks to prune rungs → amendment |
| C68 | Pairing tolerance | 0.1 % of a block, recorded per rung; `pairing_ok` gates the operator switch | Keep, **and assert the attention exactness condition** `q_heads·head_dim == hidden` instead of relying on it | **OWN-E + ENG** | Attention is exact (delta 0) at all rungs *only because* `q_heads·head_dim == hidden` in both registered models, which makes `r = (q − h)·head_dim / 2` an integer. MLP cannot be exact (integer rank vs `3hΔ` MAC steps): residuals 768–6,528 MACs at 0.5B (≤0.05 % of a block). A future geometry with `q_heads·head_dim ≠ hidden` would silently degrade to approximate pairing and skip operator switches above 0.1 % (`ladder_granularity_audit` §3.2) | Proposed | A new model could lose the operator switch at some rungs without any error |
| C69 | Envelope and the 40 % decision | `max_whole_reduction` computed from the built ladder: 54.33 % (0.5B), 59.20 % (1.5B) | Recompute after C61–C63 land; keep 40 % only if (a) the envelope clears it with the 8-step cap and (b) the band repair works at 55.22 % block reduction | **OWN-E** | `ladder_granularity_audit` §1.2, §1.3; `methodology_audit` §F.2 (40 % needs attention ≥6 heads *and* MLP ≥1920 channels on average) | **Needs experiment** (E2, E7) | One whole budget row of every table |

## The three numbers a panel will ask about, answered

| Question | Answer |
|---|---|
| Why 480 and 896 channels? | Because that is 10 % of each model's intermediate width, rounded to the legal 32-group: 9.868 % and 10.000 %. The rule is the justification; the numbers are its realisation. |
| Why does the ladder stop where it stops? | Because it is the largest multiple of the step that leaves ≥30 % of the width — a rule, not a judgement about quality. That cap is the one place where the still-open 40 % decision legitimately changes the answer. |
| Why one head and not 2 %? | Because a head is the operator's unit, and because a 2 % rule is not representable: at both registered geometries, any percentage in the plausible range collapses to exactly one head. |

## Provenance of the ladder as a design

| Element | Class | Where it comes from |
|---|---|---|
| Equal-cost adjacent levels, one step per type | LIT-A | DarwinLM §3.2 "Level Database Generation" (quote above) |
| Mutation needs a matching step size | LIT-A | EvoPress §3, Alg. 1 |
| Step may be a fixed *absolute* count (EvoPress uses 1 M weights) | LIT-A | EvoPress §4 — shows a percentage step is *our* variant, not the published norm |
| 32-channel MLP group | LIT-A | DarwinLM §3.2 "Granularity" |
| One head per attention rung, K/V untouched | LIT-A | DarwinLM §3.2 |
| **Cost-matched pair across two operators** | **no direct source** | Our composition. Describe it as such; it is a small, auditable engineering contribution, not a method |

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-11 | Ladder audit: C61–C66, C69 opened; C67 confirmed | `ladder_granularity_audit_2026-12-11` |
| 2026-12-12 | Registered in revision 3; cap coupling to the 40 % decision made explicit | same, §6 |
