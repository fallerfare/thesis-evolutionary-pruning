# 14 · Freeze gate: what must be true before the methodology is frozen

A methodology freeze means: **the rows marked below stop moving**, and any later change is a documented
methodological change with a re-proposal. This file is the checklist that decides whether that is true today.

Freeze scope = everything in files 01–13 with status *Locked*, *Decided*, *Supported* or *Proposed*. Rows marked
*Open*, *Needs experiment*, *Adviser-gated* are **outside** the freeze until they close.

**Board view:** [`../FREEZE_BOARD.md`](../FREEZE_BOARD.md) carries the items below as an Obsidian Kanban file
(cards named by decision ID). It is a view; this file is the source.

---

## 1. Blocking items (nothing else starts until these land)

F1 closed on 2026-12-12 — evidence and qualifiers in §2 — and F2 closed on the same day (§1 row; C53).
**F3, F4 and F5 closed on 2026-12-13** by validation experiments 6.1–6.3 (§1.1), and G6 with them.
**F6 closed on 2026-12-13** (§1.1): the ladder values, the derived floors, the C66 attention floor and
the withdrawal of the 40 % target are applied in `configs/*.json` and enforced by configuration
validation, so only the database rebuild remains — it is a rebuild, not a decision. That leaves
**one blocker: F7**. F4 and F5 still need the adviser's signature on drafted wording; that is a
decision, not a measurement.

| #   | Blocker                           | Why it blocks                                                                                                                                                                              | Decision IDs  | Work                                                                                                                     | Cost                                     | Owner             | Done when                                                                                             |
| --- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------- | ------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------- | ----------------- | ----------------------------------------------------------------------------------------------------- |
| F1  | **Cross-type budget mutation**  | ~~The chromosome claims to allocate across 48 blocks but cannot move a MAC between attention and MLP. Until it can, RQ2 is half-unanswerable and the contribution wording is false~~ **Closed 2026-12-12**           | E11, R10      | One mutation operator + band repair absorbing the remainder; a test that the per-type split is not constant              | ~1 session                               | student           | A run where attention's MAC share differs from its initialisation share, on the current database      |
| F2  | **SVD operator completeness**  | ~~OBS is at full strength, SVD is SVD-LLM's ablation; "prune beats SVD" was a statement about operator strength~~ **Closed 2026-12-12.** Both named branches are dead: SVD-Surgeon's repair is identically zero under `G = I` (`H̃ = I`, `δσ_S = 0` at 6.7e-16 with a 4.1e-3 control), and the (W)+LoRA bound is excluded by `CONTRACT` §V | C53, C54      | None. Archival only: cite the identity, cite the KL sweep, declare C67's shared-rank rule, keep A06b listed as its non-blocking quantification (archived 2026-12-13 as *optional, not run*) | done                                     | student           | MLP rung-1 gap measured on the current hash (0.157 vs 0.621, ≈200 SE); the identity documented with its probe; C67's restriction stated as a contract rule; no prose calls SVD "full-strength" outside the training-free class |
| F3  | **Staged vs flat fitness result** | The whole fitness recommendation rests on whether staging changes the *result*, not the rank order of a fixed population                                                                   | D05, E14      | ~~Experiment 6.1 (running)~~ **Closed 2026-12-13:** one 200-generation pair, same seed and initial chromosome (seeds 1–2 are the pre-grid confirmation) | done                                     | student           | Allocation, realised MACs, test KL/PPL and history compared; the decision rule applied (it was written after the measurement — recorded as such) |
| F4  | **Calibration criterion wording** | The rule written into Chapter 3 (1 % Frobenius) cannot fire at any affordable size, and the replacement fails for one space                                                                | D11, D12      | Adviser decision: replace the quantity; decide whether < 3 % is per-space-reported or re-expressed with an absolute term | meeting                                  | adviser           | One sentence in Ch. 3 that the measured tables actually satisfy                                       |
| F5  | **Test protocol**                 | "Whole test split" is a 6.8 % prefix biased low by 0.67 PPL; the context (512) is not comparable to published 2,048-token numbers, and the config welds the two together                   | V13, D07, D15 | Decouple the contexts; whole-stream 2,048 evaluation; adviser sign-off                                                   | ~1 h code + 45 min for the grid          | student + adviser | A table whose PPL a reader can compare to Qwen2.5-0.5B literature                                     |
| F6  | **Ladder values land**            | ~~The recommended rule (10 % step, 30 % kept cap, no remainder rung, `min_kept_heads = kv_heads`) is decided in principle and *not applied*; the current 1.5B config contradicts `AGENTS.md`~~ **Closed 2026-12-13** — applied and validated; databases stale pending rebuild | C61–C66, C69  | ~~Apply, rebuild both databases, re-certify `build_hash`, re-run the 40 % band-repair check~~ Done: configs + validation; 40 % dropped so no band-repair check | ~~build 0.5B ≈16 min + 1.5B ≈27 min~~ rebuild still required before any quoted run | student           | Envelopes 50.57 % / 59.56 % and predicted payloads 3.79 / 13.47 GB confirmed from the configs; new `build_hash` arrives with the rebuild |
| F7  | **Uniform comparator and realised-MAC matching** | The comparator was an all-SVD allocation produced by a retired proxy rule, repaired 8 of 24 MLP blocks a rung and reported without saying so; and matching rested only on the 0.50 pp band, which is 1.2–3× the claimable effect | B03, B08, M09, E13 | **Decided 2026-12-13** (`audit/f7_uniform_and_matching_2026-12-13`): implement the recorded fields and the anchor adjustment; re-run the five numerical checks in §8 on the rebuilt database; print one table whose uniform rows are named "shared-level uniform initialization with budget repair" | minutes of code; one pass of the two static uniform arms | student | §8's five checks reported on the post-`F6` hash, and every compared pair reporting its realised reduction, its residual from the anchor, and whether the margin holds |

**F7 equaliser amended 2026-12-14 (G1.1).** One single-block move could not close the residuals the stored plans had (0.46 and 0.25 pp need 8 and 9 moves; both returned `unmatched`). `matching.plan` now applies a bounded deterministic sequence of at most **K = 24** legal, fitness-blind single-block rung moves, records every move, never revisits a state and never leaves the band; re-planning the stored 0.20 pair returns `matched: true`. Adviser sign-off on the amendment (B08/F7) still owed.

### 1.1 Closed by the validation experiments (2026-12-13)

Full evidence, decision rules and drafted wording: `docs/audit/experiments/validation_experiments_audit.md` §6.1–6.5
and §VIII. Each closure names what it does *not* establish.

| # | Closed by | Evidence | What it still does not establish |
|---|---|---|---|
| F3 | 6.1, one 200-generation pair (seed 0, identical init `0500000002…`, v2 database) | allocation differs in 24/48 blocks; held-out 65,536-token KL +0.01371 (95 % CI +0.01081…+0.01646); test KL 0.37405 → 0.36284; cost 0.82 → 3.08 h (3.77×) | one seed; both arms ran the pre-E11 mutation set, so the pair describes the search before the cross-type move; the decision rule was **written after** the measurement (no pre-registered rule existed anywhere) and is recorded as such |
| F4 | 6.2, 256 and 512 windows, twelve module/space pairs, 96/96 Cholesky successes | the 1 % Frobenius rule is unmet at 256 (1.4–7.7 %) and 512 (0.8–5.9 %); the < 3 % error-drift rule holds for 11/12 spaces (0.19–2.33 %) and fails for `L23.o_input` (7.03 %, 4.36 % at 512) | the adviser's signature; the alternative "3 % **or** 5e-3 absolute" rule was **not** adopted (invented after seeing the failure) |
| F5 | 6.3, four configurations × three protocols, plus a production-path check | prefix is 6.8 % of the stream; PPL understated 4–8 %; KL bias flips sign with the allocation; arm gap understated 17–27 %; paired interval 3.7× wider. Code decoupled (`test_seq_len`), database v3 stores the 146 × 2,048 split, production `evaluate_test` verified (dense 13.076, staged 0.37150 / 18.481) | the adviser's signature on the protocol sentence |
| G6 | 6.5, 128 × 512 vs 32 × 2,048 at matched 65,536 tokens | residuals 2.8–15.5 % apart (always lower at 2,048), MLP group sets 18–29 % apart; doubling drift mixed (0.29–9.45 % vs 1.20–7.52 %), worse for the one failing space | whether the difference is length or text — the arms sample different windows, and holding both fixed would need fake 2,048-token sequences |
| F6 | applied 2026-12-13 — configs, validation and docs; no model run | seven-step ladder (480 / 896, deepest 3360 / 6272, kept 1504 / 2688), derived `min_kept_channels`, `min_kept_heads = kv_heads = 2`, 40 % dropped; envelopes 50.57 % / 59.56 %; predicted payloads 3.79 / 13.47 GB; 82 tests passed at F6, 16 skipped | **no rebuild was run**, so no database yet carries the new `build_hash` and every pre-2026-12-13 measurement stays ladder-stale; nothing here measures quality at any rung; C68's `q_heads·head_dim == hidden` assertion landed separately at build start (2026-12-13, `require_exact_attention_pairing`; no rebuild needed) |

## 2. Not blocking the freeze, but required before the grid

| # | Item | Decision IDs | Cost |
|---|---|---|---|
| G1 | ~~DP-over-local-errors baseline~~ **withdrawn 2026-12-13** — outside the research question and it would need its own local-error ranking validation; the comparator set stays at six (B09, C80) | B09 | done (no work) |
| G2 | Convergence curves (λ, generations, patience) | E06–E08, E12 | **E06/E07 closed 2026-12-14 — no study**: 200 generations is a cap that binds (five 200-generation runs still improving at the cap; stagnation rule never fires) and λ = 16 is inherited and untuned, both declared as such in Ch. 3. The per-run curve is an output of each grid run. E08 (`patience` as a cost guard) and E12 (mutation intensity declared) stay open | reporting only, free with the grid |
| G3 | ~~40 % go/no-go on the recomputed envelope~~ **closed 2026-12-13** — 40 % not adopted (C69/M13); no experiment needed | C69, M13 | done |
| G4 | ~~Independent-rank SVD ablation~~ **archived 2026-12-13** — A06b is *optional, not run*; C67 already keeps paired ranks as the primary rule, so this was never a decision to make | A06b, C67 | none (card moved to `FREEZE_BOARD.md` Archive) |
| G5 | Granularity ablation (5 % vs 10 % step) | A06, C61 | ≈2 h |
| G6 | ~~2,048 × 32 calibration arm~~ **closed 2026-12-13** — measured at matched tokens; keep 512, report the arm as the sensitivity check (`probe_26`) | D13 | done |
| G7 | KL-backed confirmation of the cross-type split (F1's own criterion, measured with the real fitness rather than the database surrogate) | E11, R10 | 20 generations, λ = 16 on `qwen05_probe_v2` ≈ 5–10 min, but it must run alone on the GPU |

### F1 closure (2026-12-12)

`_cross_type_swap` + the existing band repair landed in `algorithm.py`; `search.p_cross_type` was added
(hash-visible) and every result JSON now carries `per_type`, `init_per_type`, `attention_share_shift`,
`per_type_changed` and `mutation_counts`. Five tests in `tests/test_search_budget.py` cover it, including a
run whose attention total can only fall if the mutation exists. On the current database
(`build_hash 5f62dc21…`, 20 % target) `probe_20_cross_type_split` reports the reachable attention share of
target-block MACs as **4.25 %–17.17 %** (dense 12.31 %), a 24-generation run moving attention by
**−344,064 MACs**, and the `p_cross_type: 0` control leaving the attention total **exactly** constant.

Two honest qualifiers on that closure:

- the demonstrating run uses the database's executed-block-error surrogate as fitness, so it proves the
  chromosome moves the split, not that KL rewards it. G7 is the KL-backed repeat.
- experiment 6.1 (F3) was already running when E11 landed, so both of its arms use the pre-E11 mutation set;
  its `search_hash` predates `p_cross_type` and the pair must be described that way (or re-run).


## 3. Adviser approval list (each item names the document that changes)

**All rows below were accepted by the adviser on 2026-12-13.** The item-by-item resolution record is
`../ADVISER_PACK.md` §7; this table remains as the account of what each signature authorised. The pack
asked three decisions, five signatures and one commit; D10 was withdrawn before the meeting.

| Item | Decision IDs | What the adviser is approving | Document to amend |
|---|---|---|---|
| Budget string: 10/20/30 — **one string everywhere**; 40 % dropped (C69, 2026-12-13) | M07 | The final target set | `CONTRACT` §VII, Ch. 1, Ch. 3 |
| Ladder values: 10 % step, seven steps, 30 % retention floor, `min_kept_heads = kv_heads` | C61–C66 | The ladder Chapter 3 describes, now the one the code builds and validates | `AGENTS.md`, `CONTRACT` §III.A/§VII, Ch. 3 §3.4.5 |
| Random initial parent, 3 restarts | E10 | Removal of the proxy-steered start (already in code) | Ch. 3 §search; `CONTRACT` §IV.E |
| Attention forward path (explicit query→KV map, not stock `forward`) | C44 | Whether the "real HF forward" rule is satisfied by the adapted path | `AGENTS.md` working rule 2 |
| Calibration criterion + 256 windows | D02, D11, D12 | Methodology wording — **drafted** in audit §VIII (F4) | Ch. 3 §3.3 |
| Test coverage and context (whole stream, 2,048) | V13, D07 | The primary PPL protocol — **drafted** in audit §VIII (F5) | `CONTRACT` §VII; Ch. 3 §3.5 |
| Gap wording (LS-PRISM distinction) | R07, R08 | The novelty claim | Ch. 2 |
| 1.5B in or out of the matrix | S02 | Scope | `CONTRACT` §E.5 |
| Zero-shot subset | V05, V06 | Scope | `CONTRACT` §III.D.2 |
| ~~Fitness staging (changes the cost model of "population/offspring")~~ **Closed 2026-12-13** — 6.1 resolved it (adopt staged provisionally; audit §VIII F3), so it is a Ch. 3 statement, not an approval | E14, D05 | — | Ch. 3 Table 3.6 |

## 4. Housekeeping that costs minutes and buys credibility

All seven items are applied: V12, V19, E16, C57 and B10 on 2026-12-14 (source and
`tests/test_housekeeping.py`), C68 at build start on 2026-12-13, M07 with the C69 budget string.

| Item | Decision IDs | Status |
|---|---|---|
| Divide KL by the count it sums over; assert `n_kl_tokens == n_ppl_tokens` | V12 | Applied 2026-12-14: KL sums over `logits[:, :-1]`, the same T−1 predictions PPL uses, and the per-batch token counts are asserted equal. Test KL moves by −T/(T−1) relative to any figure written before this commit (0.2 % at 512, 0.05 % at 2,048) |
| Rename `noise_floor` → `dense_roundoff` (it is 6.5e-6 of float round-off, not sampling error) | V19, `methodology_audit` §M4 | Applied 2026-12-14 in `KLFitness`, `algorithm`, `baselines`, `experiments`, `staged_run`, the probe and the study guide. Result JSONs written before this commit carry `noise_floor` / `test.dense_noise_floor`; the field is the same number under the new name |
| Strict `<` in the elitism comparison | E16 | Applied 2026-12-14: `evolve` and `evolve_staged` accept a child only if `f_child < f_parent − 1e-12`, matching Algorithm 3.5; the `improved` and `screen_would_accept` record fields use the same rule |
| Wire or delete `ladder.svd.min_rank` | C57 | Wired 2026-12-14: `Config.svd_ranks` floors every solved rank at `min_rank`, `contract.svd_max_rank` bounds it, and a floor above capacity is a validation error. The floor never binds at the registered ladders (rung 1 solves to 416 / 682), so no stored tensor and no `build_hash` changes |
| One budget string in Ch. 1 / Ch. 3 / `CONTRACT` | M07 | Applied 2026-12-13 with C69 |
| State 45 runs, not 42 or 55 (three static arms, not two) | B10 | Applied 2026-12-14: Ch. 3 §3.6.2 now says 36 search runs + 9 constructed allocations = 45 (it read 12 and 48), and Table 3.11 already carried 45 |
| Assert `q_heads·head_dim == hidden` for exact attention pairing | C68 | Applied 2026-12-13 at build start |

## 5. Withdrawn claims and numbers (never quote these)

| Claim / number | Where it appears | Why it is dead | Replacement |
|---|---|---|---|
| All-SVD PPL **327.0** (10 %) / **298,139** (30 %) | `outputs/results/baselines_t010.json`, `baselines_t030.json`; quoted in `HANDOFF` | The SVD arm was built against the wrong covariance for `gate`/`up` (C1). Rebuilt: MLP-SVD rung 1 KL **0.621**, all-SVD rung 2 **0.919** | `methodology_audit` §K.2 table |
| "the local proxy ranking is a poor global prior" | `HANDOFF` §Observations | Artefact of C1 **and** of the proxy summing non-functional errors (H1) | **Struck as a comparator, not re-stated.** Local error no longer places operators anywhere in the search (declared rules only; see `algorithm._operator_for`). Probe 22 on `5f62dc21`: the analytic proxy ranks SVD 24/24 at every rung of both block types, by 3.4–12× “better”, while model KL has prune winning every MLP rung by 2.5–4× — the two quantities are not commensurable (`probe_22_operator_local_errors.json`) |
| 20-generation probe: proxy start 2.865 → 1.327; fixed-rule start 0.567 → 0.493 | `HANDOFF` §Open 3 | Measured on database `build_hash 9a4d0c9e…` (pre-C1) | Re-measure on `5f62dc21…`; the direction (init dominates) survives, the numbers do not |
| "SVD is SVD-LLM's (W) ablation, so prune's win measures operator strength" | C53 rationale in `05_OPERATOR_SVD.md`, draft prose | Under `G = I` whitened truncation is the metric-optimal member of its class: `H̃ = I`, so SVD-Surgeon's repair is a no-op and there is **no missing training-free step**. The remaining difference from OBS is a property of the constraint class, not of implementation completeness. The (W)+LoRA bound cannot substitute: `CONTRACT` §V excludes fine-tuning after compression | "At matched counted MACs, prune wins every MLP rung and SVD wins every attention rung; both operators are implemented in their strongest training-free form" (`probe_22`; `operator_ladder_sweep.csv`; `SVD_SURGEON_G_EQUALS_I_DERIVATION.md`) |
| "prune dominates SVD" | `HANDOFF`, draft prose | Calibrated on a broken SVD arm | **Re-stated on model KL, not on a local proxy.** `operator_ladder_sweep.csv` on `5f62dc21` (2,048 test tokens, one seed, SE ≈2.3e-3): prune wins every MLP rung — 0.157 vs 0.621 (rung 1), 0.345 vs 0.931 (rung 2), 0.752 vs 1.854 (rung 4) — and **SVD wins every attention rung**: rung 1 is a wash (0.0108 vs 0.0106, 0.06 SE), rung 2 0.0143 vs 0.0210 (2.9 SE), rung 4 0.0251 vs 0.4093. The attention rung-4 prune figure needs a partial-prune check before it is quoted (`probe_24_attention_rung4.json`: no artifact of stored data, mechanism unverified) |
| "≈30 % is the practical SVD limit" | Ch. 2 | Misreading of ASVD's demonstrated 10–30 % range | R15 |
| "relative Frobenius change < 1 % on doubling" | Ch. 3 §3.3 | Unmet at 256 (1.39–7.66 %) and at 512 (0.79–5.91 %) | D11 |
| "Spearman ≥ 0.90 against all 32 windows" | Ch. 3 §3.3 | Passed trivially by a heterogeneous population (ρ = 0.986 at 8 K) | D05: sign accuracy of one-rung moves |
| "the whole WikiText-2 test split" | Ch. 3, `CONTRACT` | It is the first 40 windows = 6.8 % | V13 |
| "144–240 h grid" | earlier documents | Includes rebuilds/retries; the executable grid is 21.1–56.7 h for its 36 searching runs (26.4–70.8 h if the static arms are charged a full search) | I-cost table |
| "55 configurations" | Ch. 3 Table 3.6 | The runner executes **51** at 0.5B (4 evolutionary arms × 3 targets × 3 seeds = 36 + random control × 3 × 3 = 9 + 2 static uniform arms × 3 targets × 1 seed = 6); 55 including the four 1.5B scale-check configurations (B04, 2026-12-20) | B10, `seeds_and_reproducibility_audit_2026-12-13`; `src/evohybrid/experiments.py` |
| "jointly selects operator identity and compression level across transformer blocks" | `CONTRACT` §VIII.B | It was dead while the mutation could not move budget between types (E11) | **Reinstated 2026-12-12** with E11's `_cross_type_swap`; quote it only together with the reported split (`per_type`, `attention_share_shift`), and scope it to "across attention and MLP blocks", not "across 48 blocks budget-neutrally" |
| "the ladder envelope is 0.5433, so 40 % is reachable" — quoted as if the envelope were block-level | `methodology_audit` §F.2 | `max_whole_reduction` returns a **whole-model** fraction, so the sentence is arithmetically right; the trap is the reverse conversion (55.22 % block reduction is not comparable to it). The 40 % withdrawal rests on ladder-depth consumption, not on infeasibility | Quote the unit with every envelope figure; state that 40 % needs ~86 % of the 0.5B MLP ladder depth and attention at its floor |

## 6. What may be frozen **today**, without waiting

These rows are supported by recomputation or by tests, and no open item changes them:

- MAC accounting M01–M06, M10–M12, M14, M15 (all locked or recomputed).
- OBS operator C01, C02, C06, C07, C13, C41–C43, C45–C47, C49 (math verified to 1e-17; the forward path is
  accepted 2026-12-13 in wording, and never in behaviour).
- Search skeleton E01–E05 **and the mutation set E03/E04/E11**, with the split reporting that follows from it:
  the cross-type move is tested, and its reachable range is measured on the current database. What is *not*
  frozen is the mutation intensity (E12) and the fitness staging (E14).
- Data separation D01, D03, D04, D06, D08, D16.
- Reproducibility I01–I12.
- Evaluation roles V01–V04, V07, V08, V10, V11, V17.
- **The ladder and its floors (C61–C66, 2026-12-13):** step `round32(0.10·I)`, seven steps,
  30 % MLP retention, derived `min_kept_channels`, `min_kept_heads = kv_heads`, one head per rung,
  no remainder rung — all enforced by `config.py` validation, not by convention.
- **The budget string (M07/C69, 2026-12-13):** 10/20/30 % of whole-model counted MACs, no 40 % row.

Frozen on the same terms, signed 2026-12-13: the staged fitness schedule (F3 / E14 / D05), the
error-drift calibration criterion with its named `L23.o_input` exception (F4 / D11 / D12), and the
whole-stream 2,048-token test protocol (F5 / V13 / D07). F3's provisional status is the multi-seed caveat:
the pre-grid re-run at seeds 0–2 is what removes it.

Everything else moves with F7. The local-error diagnostic is now in-sample on `cov` and the fourth split is
retired (C80); that is a code and wording change already applied, not a measurement.

---

## 7. The freeze statement (draft, to be signed)

> The methodology is frozen at decision-matrix revision 3, excluding row F7 and the adviser items in §3,
> **all of which were accepted on 2026-12-13** (`../ADVISER_PACK.md` §7). F3–F6 closed 2026-12-13: F6's
> configs are applied and validated and its database rebuild is pending.
> The frozen elements are: the counted-MAC convention and its arithmetic; the two operators and their
> training-free form (both in their strongest training-free form; F2 closed 2026-12-12, no amendment needed); the block-level chromosome and the (1+λ) elitist search with
> budget-neutral within-type level switches, a cross-type move whose remainder the band repair absorbs, and
> same-rung operator flips (F1 closed 2026-12-12); the attention/MLP split as a reported searched quantity;
> the offline MAC-matched candidate database; the three-way data separation (calibration, fitness, test —
> the fourth split retired 2026-12-13, C80); KL as the search objective and
> KL + WikiText-2 perplexity as the primary metrics, evaluated on held-out windows with paired bootstrap
> intervals. Any later change to these elements is a methodological change and will be proposed with the
> evidence that motivates it.
