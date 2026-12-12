# 03 · MAC accounting and the computational budget

This is the strongest part of the project and the least negotiable. Every constant below was
independently recomputed from the architecture in `methodology_audit_2026-12-10` §E.1 and matches the
code to the digit. Sources: `src/evohybrid/contract.py`, `docs/vault/CONTRACT.md` §IV.D,
`docs/vault/decisions/MAC_ACCOUNTING_AND_ARCHITECTURE_AWARE_LADDER.md` §11 (locked 2026-12-07).

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| M01 | Accounting scope | Whole-model **counted linear-projection MACs per processed token**; the primary budget | Keep | OWN | No paper counts MACs this way. It is defensible because it is stated, exact, length-invariant and applied identically to every arm. `CONTRACT` §VII locked 2026-12-07 | **Locked** | Every number in the thesis, both models' target conversions, and the database manifest |
| M02 | `lm_head` in the count | Included: 136,134,656 of 493,961,216 per token (27.5598 % at 0.5B; 15.12 % at 1.5B) | Keep | OWN | `lm_head` is a linear projection that is *not* compressed; excluding it would let a 30 % whole-model target be met by cutting 30 % of the blocks, which is what a reader would not expect. Including it produces the 13.80/27.61/41.41 % block conversions | **Locked** | Targets and every realised-reduction column |
| M03 | Embedding lookup | Excluded (indexed read, not a matrix multiplication) | Keep | OWN | Definitional; also keeps ΔMACs = Δparams exact (S10) | **Locked** | — |
| M04 | Attention score/value products | `QK^T` and the attention-weighted value product excluded | Keep, and say why in one sentence: they do not scale with the *parameter* budget we are compressing, and every operator here edits projections | OWN | `MAC_ACCOUNTING…` §4; this is the accounting that makes OBS/SVD commensurable | **Locked** | Including them would make the metric depend on sequence length and on the head layout, breaking length-invariance |
| M05 | Unit | One processed token position (T = 1); a reduction percentage is T-invariant | Keep | OWN | Every included op scales linearly in token positions, so the ratio is invariant | **Locked** | — |
| M06 | Naming | Never "the model's computational cost"; always "counted linear-projection MACs per processed token" | Keep. Also ban "speed-up" from any sentence describing the metric | OWN | `MAC_ACCOUNTING…` §11 item 6. The narrow name is what makes the number honest | **Locked** | Wording only, but a panel will notice a mislabel |
| M07 | Reduction targets | 10 %, 20 %, 30 % of whole-model counted MACs (40 % conditional) | Keep 10/20/30 as primary. Decide 40 % only after the 03/06 envelope check (M13) and only if it is affordable to run | OWN | `CONTRACT` §VII still lists "20/30/40" in one place and `AGENTS.md`/Ch. 3 use 10/20/30 — **one string must be chosen everywhere** (`CHAPTER3_OPEN_ITEMS` D1) | Proposed (adviser) | The grid's size, the ladder cap (06), and every table |
| M08 | Target feasibility | Required target-block reduction at each whole-model target, per geometry | Keep the table; state it whenever a target is named | OWN-E | `contract.budget_blocks`; `methodology_audit` §E.1 | Decided | — |
| M09 | Budget matching between arms | Compare on **realised** reductions, never nominal ones | Keep, and add the equalisation protocol (B08): finalists within ±0.05 pp *of each other* | OWN | At present the band is 0.5 pp wide, so two arms can differ by 2.5 % relative compression — larger than the operator effect. The existing runs landed within 2×10⁻⁵ by luck (they sit at the ceiling) [audit §H5] | **Open** | Arm ranking. Without equalisation no arm claim is safe even after C1–C3 |
| M10 | Target→block conversion | Whole-model target `R` ⇒ target-block reduction `1 − (⌊(1−R)·M⌋ − L)/T` | Keep; report both numbers side by side in every table | OWN-E | Recomputed: 13.8045 / 27.6090 / 41.4135 / 55.2179 % at 0.5B; 11.78 / 23.56 / 35.34 / 47.12 % at 1.5B | Decided | Quoting a whole-model target without the block conversion hides how aggressive it is |
| M11 | Budget band | Two-sided, `B_lo ≤ lm_head + Σ actual ≤ B_hi`, `delta = 0.005` (0.5 pp of the model) | Keep the band as the *feasibility* envelope, but do not treat "in band" as "matched" (see M09/B08) | OWN-E | `algorithm.feasible`; 10k-mutation fuzz test keeps every accepted allocation in band. A one-sided floor-only budget would let an arm compress more and win on quality for free | Decided | — |
| M12 | Actual (not nominal) enforcement | Every candidate stores its realised MACs from executable shapes; the sum is integer and checked; a target above the built envelope is refused (`InfeasibleTarget`) | Keep | OWN-E | `tests/test_contract_accounting.py`, `test_payload_macs_match_stored`; the alternative (nominal levels) is exactly the failure mode `multimodel_hardlock_audit` §2.1 documented | Decided | — |
| M13 | Maximum achievable reduction | Computed from the finished ladder (`max_whole_reduction`); currently **54.33 %** (0.5B, with the 3648 remainder rung) and **59.20 %** (1.5B, ladder to 6400) | Recompute after the ladder rule lands: **50.57 %** (0.5B, 7 steps) or **56.84 %** (8 steps); 58.13 % / 65.62 % at 1.5B | OWN-E | `ladder_granularity_audit` §1.2–1.3 (`predict_storage`, `Config.max_whole_reduction`); the envelope is what makes the 40 % target a decision rather than an assertion | **Needs experiment** | The 40 % budget, and the ladder cap (06) |
| M14 | ΔMACs = Δparams | Holds exactly for this operator set | State it once in Ch. 3 as the reason our percentages are comparable to published *parameter* ratios, and state its limit (no biases, no embeddings) | OWN-E | `methodology_audit` §E.1: rank-r costs `r(m+n)` and stores `r(m+n)`; a removed channel costs and stores `mn` | Proposed | Without the caveat, the comparison to ASVD/SVD-LLM ratios is unjustified |
| M15 | Reporting obligation | Report target-block reduction and whole-model reduction, each next to its target, plus realised MACs and `allocation_repairs` | Keep | OWN | `MAC_ACCOUNTING…` §11 item 8; `baselines.py`/`experiments.py` already emit them | **Locked** | — |

## The arithmetic (recomputed, not copied)

| Quantity | Formula | 0.5B | 1.5B |
|---|---|---|---|
| q | `hidden·q_heads·head_dim` | 896·14·64 = 802,816 | 1536·12·128 = 2,359,296 |
| k = v | `hidden·kv_heads·head_dim` | 114,688 | 393,216 |
| o | `hidden·q_heads·head_dim` | 802,816 | 2,359,296 |
| attention block | q+k+v+o | **1,835,008** | **5,505,024** |
| gate = up = down | `hidden·intermediate` | 4,358,144 | 13,762,560 |
| MLP block | 3·hidden·intermediate | **13,074,432** | **41,287,680** |
| layer | attn + mlp | 14,909,440 | 46,792,704 |
| target blocks | layers·layer | **357,826,560** (72.4402 %) | **1,310,195,712** (84.88 %) |
| `lm_head` | `vocab·hidden` | **136,134,656** (27.5598 %) | **233,373,696** (15.12 %) |
| whole model | blocks + `lm_head` | **493,961,216** | **1,543,569,408** |

| Whole-model target | Required target-block reduction, 0.5B | 1.5B |
|---|---|---|
| 10 % | 13.8045 % | 11.78 % |
| 20 % | 27.6090 % | 23.56 % |
| 30 % | 41.4135 % | 35.34 % |
| 40 % | 55.2179 % | 47.12 % |

**Two consequences that must be stated in Ch. 3.** (i) A "same 20 %" comparison across models is *not* the
same block-level compression; the budget is strictly easier on 1.5B. (ii) `lm_head` being fixed means the
searchable blocks must be cut *harder* than the headline number, and the headline number is the one a panel
will remember.

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-07 | M01–M06, M15 locked by the adviser | `MAC_ACCOUNTING…` §11 |
| 2026-12-12 | M09 re-opened as Open (band ≠ matched); M13 split from M08; M14 added | `methodology_audit` §H5, §E.1 |
