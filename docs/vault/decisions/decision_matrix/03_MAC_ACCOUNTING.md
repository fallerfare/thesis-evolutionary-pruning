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
| M07 | Reduction targets | 10 %, 20 %, 30 % of whole-model counted MACs; 40 % dropped (C69, 2026-12-13) | Keep 10/20/30. The string is now identical in `CONTRACT` §III.A, `AGENTS.md`, Ch. 3 and both configs, and `config.validate_config` **refuses any target outside {0.10, 0.20, 0.30}** (2026-12-14) | OWN | The previous 20/30/40 string in `CONTRACT` was the last contradiction; it is amended. Why 40 % went: it consumes ~86 % of the 0.5B ladder depth (C69), not because it is unreachable | **Decided (2026-12-13); adviser-accepted 2026-12-13** | — |
| M08 | Target feasibility | Required target-block reduction at each whole-model target, per geometry | Keep the table; state it whenever a target is named | OWN-E | `contract.budget_blocks`; `methodology_audit` §E.1 | Decided | — |
| M09 | Budget matching between arms | Compare on **realised** reductions, never nominal ones | Keep the **±0.05 pp** margin, stated in the ladder's own units (2.15 single-block head steps = 8.6 quanta of the 28,672-MAC lattice), and anchor it at the **target midpoint** (10.00 / 20.00 / 30.00 %). The mechanism — deterministic, fitness-blind single-block adjustment; unmatched pairs reported unmatched; interpolation supplementary only — is B08's | OWN | The band is 2.47 M MACs = 0.50 pp at every target, i.e. ±2.5 % relative compression at 10 % and 21.5 head steps — `in band` is a feasibility statement, not a match, and the existing arms landed within 2×10⁻⁵ only because they sit at the ceiling (`methodology_audit` §H5). The margin's price is 0.0012–0.0022 nats, 12–31 % of the smallest claimable effect, measured at each target (`mac_tolerance_defense_2026-12-13` §3; `probe_mac_tolerance_slope_t*.json`); the units and reachability are `audit/f7_uniform_and_matching_2026-12-13` §3, §6, §8 | **Decided (2026-12-13); implementation pending** | Arm ranking. Without matching no arm claim is safe even after C1–C3 |
| M10 | Target→block conversion | Whole-model target `R` ⇒ target-block reduction `1 − (⌊(1−R)·M⌋ − L)/T` | Keep; report both numbers side by side in every table | OWN-E | Recomputed: 13.8045 / 27.6090 / 41.4135 / 55.2179 % at 0.5B; 11.78 / 23.56 / 35.34 / 47.12 % at 1.5B | Decided | Quoting a whole-model target without the block conversion hides how aggressive it is |
| M11 | Budget band | Two-sided, `B_lo ≤ lm_head + Σ actual ≤ B_hi`, `delta = 0.005` (0.5 pp of the model) | Keep the band as the *feasibility* envelope, but do not treat "in band" as "matched" (see M09/B08) | OWN-E | `algorithm.feasible`; 10k-mutation fuzz test keeps every accepted allocation in band. A one-sided floor-only budget would let an arm compress more and win on quality for free | Decided | — |
| M12 | Actual (not nominal) enforcement | Every candidate stores its realised MACs from executable shapes; the sum is integer and checked; a target above the built envelope is refused (`InfeasibleTarget`) | Keep | OWN-E | `tests/test_contract_accounting.py`, `test_payload_macs_match_stored`; the alternative (nominal levels) is exactly the failure mode `multimodel_hardlock_audit` §2.1 documented | Decided | — |
| M13 | Maximum achievable reduction | Computed from the **built** ladder (`max_whole_reduction`, a whole-model fraction): **50.57 %** (0.5B, seven steps) and **59.56 %** (1.5B, seven steps + C66's ten removable heads). Superseded: 54.33 % / 59.20 % (old ladders), 56.84 % (8-step variant, rejected by C62) | Closed; no experiment needed. Do not compare it with `target_block_reduction` — a 40 % whole-model target needs 55.22 % *block* reduction at 0.5B | OWN-E | `Config.max_whole_reduction`, `predict_storage`; 0.5B maxed MLP alone = 43.88 % whole-model, so 40 % is reachable but depth-hungry | **Closed (2026-12-13)** | Nothing — the 40 % row is gone |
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
| 2026-12-13 | M11's δ and M09's margin **quantified**: 0.5 pp costs 0.0123 / 0.0214 / 0.0216 KL at the 10/20/30 % targets (1.2–3× the claimable effect); 0.05 pp costs 0.0012–0.0022 (12–31 % of it); narrowing δ to 0.05 pp does not break the search (4× repair moves at 20 %, no rejected mutation) | `docs/audit/methodology/mac_tolerance_defense_2026-12-13.md`; `outputs/runtime/probe_mac_tolerance_slope_t{0.10,0.20,0.30}.json`; `probe_band_width_operational.json` |
| 2026-12-13 | **M09 decided (not Open)**: the margin stays ±0.05 pp — 2.15 single-block head steps, 8.6 quanta of the 28,672-MAC (0.0058 pp) cost lattice — and the band stays a feasibility envelope only. The three step sizes (per block, lattice quantum, all-blocks uniform move) are separated so they cannot be conflated again; the mechanism is B08's | `docs/audit/methodology/f7_uniform_and_matching_2026-12-13.md` §1, §3, §5 |
| 2026-12-14 | **M07 enforced in configuration**: `validate_config` refuses any `search.targets` value outside {0.10, 0.20, 0.30}, so the withdrawn 40 % target (and any other re-introduced budget) fails before a model is loaded | `src/evohybrid/config.py`; `tests/test_alignment_remediation.py` |
