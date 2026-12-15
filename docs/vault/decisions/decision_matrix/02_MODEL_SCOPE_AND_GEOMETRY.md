# 02 · Model scope and geometry

The geometry is an **input**, not a constant. This section records why, what is registered, and what a
new model would require. Budget arithmetic is in [03](03_MAC_ACCOUNTING.md); the ladder per geometry is in
[06](06_CANDIDATE_LADDER.md).

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| S01 | Primary model | `Qwen/Qwen2.5-0.5B`, revision `060db649…`, bf16 | Keep, and pin the revision in every result JSON (it already is) | OWN + ENG | 0.5B fits the 8 GB card for build *and* search; the whole thesis' compute budget was sized on it (`outputs/runtime/profile_10gen.json`: 5.73 GB peak) | Locked | Everything downstream (database, all results) is invalid |
| S02 | Scale-check model | `Qwen/Qwen2.5-1.5B` registered and buildable, not in the thesis matrix | **Out of the thesis matrix** (accepted 2026-12-13): registered, buildable and geometry-complete; a scaling claim only at one budget and one seed, and it must state that "same 20 %" is a *different* block-level cut (27.61 % at 0.5B, 23.56 % at 1.5B) | Adviser-gated | Budget conversion differs because `lm_head` is 27.56 % of 0.5B and 15.12 % of 1.5B MACs (`multimodel_hardlock_audit` §4, `contract.budget_blocks`) | **Decided (adviser-accepted 2026-12-13)** — out of the thesis matrix | A cross-model claim without this sentence is arithmetically wrong |
| S03 | Cross-architecture model | SmolLM-1.7B, Llama-style block layout, **not implemented** | Keep out of scope; if included, it needs its own adapter *and* an accounting audit (different attention layout, possibly no GQA) | ENG | `multimodel_hardlock_audit` §6.4: "a different architecture family … needs its own adapter; the geometry work here is a prerequisite, not a substitute" | Adviser-gated | Each adapter is a day plus an audit; the methodology does not change, the risk does |
| S04 | Geometry representation | `model.dims` in the config; `contract.KNOWN_DIMS` registers 0.5B and 1.5B; `dims` is part of `build_hash` | Keep. No default geometry anywhere; a missing geometry raises instead of guessing | OWN-E | `tests/test_contract_accounting.py::test_budget_requires_a_geometry`; `multimodel_hardlock_audit` §2 documented the failure mode when defaults existed (entry MACs 3× too small, `pairing_ok` silently false, budget accepted against a fictional denominator) | Decided | Re-introducing a default re-creates seven silent-failure classes |
| S05 | Unknown geometry | `model.allow_unknown_dims` opt-in; otherwise `validate_for_model` refuses | Keep: warn-and-proceed only behind an explicit flag | OWN | Same audit: a typo'd model must not silently half-work | Decided | — |
| S06 | Layer-subset builds | `build.layers` must be `null`/`"all"`; a subset is refused | Keep the refusal | OWN-E | A subset build left unbuilt layers dense but uncredited in the budget — silently wrong, not merely incomplete (`multimodel_hardlock_audit` §2.8, §6.2) | Decided | A "cheap 6-layer smoke" would produce numbers that cannot be compared to anything |
| S07 | Numeric policy | bf16 checkpoint for forwards; float32 factors; float64 for covariance/Cholesky; damping scalar reduced in float64 on CPU | Keep. Document that the search *evaluates* in bf16, so the objective includes bf16 noise | OWN-E | The D1 investigation measured the bf16 cascade amplification: a 1-ulp layer-0 block change becomes 0.24–1.09 in final logits (`d1_tolerance_investigation_2026-12-12` §4); the float64 reduction was introduced because a 3.8e-19 difference rotated SVD bases (`multimodel_hardlock_audit` §6.3) | Decided | An fp32 evaluation would change every KL by an unmeasured amount |
| S08 | Adapter interface | `adapters/base.py` protocol (discover, collect covariances, build blocks, apply, measure block errors); `adapters/qwen.py` is the only implementation | Keep | OWN | `deviation_map.md` #2; the geometry work is what makes "architecture-aware" true rather than rhetorical | Decided | — |
| S09 | Definition of a searchable unit | 48 units: one attention block (q+o) and one MLP block (gate+up+down) per layer | Keep | LIT-B | Matches DarwinLM's granularity ("we only consider identifying the pruned columns of the final output matrix", with matching rows in the coupled matrices — verified in the local PDF §3.2); finer than LoRAP/SPQ (sub-layer), coarser than per-matrix | Decided | Per-matrix granularity would import LS-PRISMs and SVD-LLM V2's problem and lose the MAC-level operator switch |
| S10 | Parameter and size reporting | Parameter count and checkpoint size are secondary metrics | Keep, and state that **ΔMACs = Δparams exactly** for this operator set (a matrix at rank r costs and stores `r(m+n)`; a removed channel costs and stores `mn`) | OWN-E | `methodology_audit` §E.1 final paragraph. It is why our percentages are commensurable with ASVD/SVD-LLM *parameter* ratios, and it holds only because biases and embeddings are excluded | Proposed | Without it, the comparison to published compression ratios is apples-to-oranges |
| S11 | Model-scope wording in Ch. 1–3 | Ch. 1/3 name 0.5B; `CONTRACT` §E.5 keeps 1.5B/SmolLM adviser-gated | Keep 0.5B as the only binding model; never imply 1.5B in a chapter that does not run it | OWN | `CONTRACT` §VII row "Qwen2.5-1.5B inclusion: Adviser approval"; `HANDOFF` §Open 7 | Decided | A promise of a scaling result that is not delivered is the cheapest way to lose a defence |

## The geometry table (both registered models)

| Quantity | 0.5B | 1.5B | Source |
|---|---|---|---|
| hidden / intermediate / layers | 896 / 4864 / 24 | 1536 / 8960 / 28 | HF config, `multimodel_hardlock_audit` §0 |
| q heads / kv heads / head_dim | 14 / 2 / 64 | 12 / 2 / 128 | same (`head_dim = hidden/heads` when absent) |
| one query head, share of attention block | 6.25 % | 7.14 % | `ladder_granularity_audit` §2 |
| attention block MACs | 1,835,008 | 5,505,024 | `contract.py`, recomputed in `methodology_audit` §E.1 |
| MLP block MACs | 13,074,432 | 41,287,680 | same |
| target blocks / `lm_head` / whole | 357,826,560 · 136,134,656 · 493,961,216 | 1,310,195,712 · 233,373,696 · 1,543,569,408 | same |
| `lm_head` share | 27.5598 % | 15.12 % | same |
| `q_heads·head_dim == hidden` | 896 ✓ | 1536 ✓ | this is why attention rank↔rung pairing is *exact* (see 06) |
| `intermediate % 32 == 0` | ✓ | ✓ (8960 = 280×32) | `MLP_GROUP = 32` stays legal |

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-12 | Revision 3: S04/S06/S07 promoted from audit findings to binding rows; S10 added | `multimodel_hardlock_audit` §6; `methodology_audit` §E.1 |
| 2026-12-13 | **S02 accepted by the adviser: 1.5B out of the thesis matrix** — registered and buildable, no matrix runs | `ADVISER_PACK` §7 |
