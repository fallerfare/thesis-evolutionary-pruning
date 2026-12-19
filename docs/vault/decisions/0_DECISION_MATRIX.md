# **Thesis Decision Matrix**

**EvoHybrid-SLM — Methodological Decision Register**
**Revision 3 · 2026-12-12, amended 2026-12-13 · supersedes revision 2 (2026-12-09)**

> **The register now lives in [`decision_matrix/`](decision_matrix/00_INDEX.md).** This file is the front door:
> the status/class vocabulary, the freeze snapshot, every row that is not yet closed, and the ID map into the
> folder. The detailed row-by-row register — current position, freeze candidate, classification, basis,
> evidence, and what changes if the decision changes — is in the sixteen files under that folder. Nothing is
> duplicated here; if the two disagree, the folder wins and this file is the bug.

**Why revision 3 exists.** Three audits (`methodology_audit_2026-12-10`, `ladder_granularity_audit_2026-12-11`,
`sampling_and_evaluation_audit_2026-12-12` + `validation_experiments_audit`) found that several rows revision 2
marked *Decided* were decided but **unjustified**, and a few were decided and **wrong**. Revision 3 adds, for
every decision, the class of justification and the basis — a citation, a measurement in this repository, or
plain reasoning, named as such. That is what a methodology freeze requires: no "arbitrary" value survives.

---

## Status definitions

| Status | Meaning |
|---|---|
| **Locked** | Adviser-approved or contract-locked. Changing it is a methodological change. |
| **Decided** | Committed, implemented, no open question behind it. |
| **Supported** | The freeze candidate survives an audit with measured evidence; approval is procedural. |
| **Selected direction** | Approach chosen; values still configurable. |
| **Proposed** | Concrete value recommended, awaiting sign-off. |
| **Needs experiment** | A named experiment decides it; not yet run. |
| **Open** | No defensible answer yet. Must be resolved before freeze. |
| **Adviser-gated** | Requires explicit approval (frozen item, contract wording, or scope). |
| **Withdraw** | Currently claimed in the documents and refuted by the evidence. Never quote. |

## Classification (how each decision is justified)

| Class | Meaning | What a panel may demand |
|---|---|---|
| **LIT-A** | Literature-supported: explicit in a source at a checkable location | nothing beyond the citation |
| **LIT-B** | Literature-inspired adaptation: published elements, our composition | that it be described as ours |
| **OWN** | Own design choice, no direct source | a stated reason or invariant |
| **OWN-E** | Own design choice justified by a measurement made here | the probe and its re-run command |
| **ENG** | Engineering/feasibility constraint (disk, VRAM, RAM, runtime) | that it is labelled a constraint, not a principle |
| **UNSUPPORTED** | Claimed without support, or contradicted by the cited source | removal or re-grounding |

---

## Freeze snapshot (one screen)

| Section | File | Freeze-ready? | What is still moving |
|---|---|---|---|
| Research formulation | [01](decision_matrix/01_RESEARCH_FORMULATION.md) | wording only | gap wording (R07), "jointly allocates" (R10), effect-size commitment (R04/R05) |
| Model scope and geometry | [02](decision_matrix/02_MODEL_SCOPE_AND_GEOMETRY.md) | **yes** | 1.5B/SmolLM stay adviser-gated |
| MAC accounting | [03](decision_matrix/03_MAC_ACCOUNTING.md) | **yes** | M07 decided; M09 decided 2026-12-13 (±0.05 pp = 2.15 head steps, 8.6 quanta); adviser signature only |
| OBS operator | [04](decision_matrix/04_OPERATOR_OBS.md) | **yes** | forward-path reading (C44, wording only) |
| SVD operator | [05](decision_matrix/05_OPERATOR_SVD.md) | **yes** | C53 closed 2026-12-12: under `G = I` no training-free repair exists to add |
| Candidate ladder | [06](decision_matrix/06_CANDIDATE_LADDER.md) | **yes** | values applied and validated 2026-12-13 (F6); databases stale pending rebuild |
| Database and proxy | [07](decision_matrix/07_DATABASE_AND_PROXY.md) | **yes** | — (`min_rank` wired, C57, 2026-12-14) |
| Evolutionary search | [08](decision_matrix/08_SEARCH.md) | yes, modulo intensity | λ/generations **decided 2026-12-14** as inherited caps (200 binds, it is not convergence; λ = 16 untuned); mutation intensity (E12) declared but untuned; staged fitness (E14) Supported via F3, multi-seed confirmation pending |
| Data splits and sampling | [09](decision_matrix/09_DATA_SPLITS_AND_SAMPLING.md) | partly | calibration-criterion wording and test protocol (signatures); `diag` retired by C80 |
| Evaluation | [10](decision_matrix/10_EVALUATION.md) | **no** | test coverage/context (V13/D07) |
| Baselines and statistics | [11](decision_matrix/11_BASELINES_AND_STATISTICS.md) | **yes** | B03/B08 decided 2026-12-13 (`audit/f7_uniform_and_matching_2026-12-13`); B04 decided 2026-12-20: fixed rule is searched (`fixed_operator`), static row retired, B06 random clarified as searching, counts 51/63/55 |
| Ablations | [12](decision_matrix/12_ABLATIONS_AND_EXTENSIONS.md) | **yes** | — statuses costed 2026-12-14: A01 *measured/reported*, A03 *no cost* (grid arm), A02 *optional, costed*; A02 folded into the B04 baseline 2026-12-20; "High priority" retired |
| Engineering and reproducibility | [13](decision_matrix/13_ENGINEERING_AND_REPRO.md) | **yes** | — |
| Freeze gate | [14](decision_matrix/14_FREEZE_GATE.md) | — | F7 is the only blocking item (F1–F6 closed); its two halves are decided, implementation pending |
| Source register | [15](decision_matrix/15_SOURCE_REGISTER.md) | — | — |

---

## Every row that is not yet closed

The rows below are the *entire* actionable set. If a decision is not here, it is Locked, Decided or Supported
in its section file.

| ID | Decision | Status | Class | Blocking? |
|---|---|---|---|---|
| R07 | Gap statement wording must exclude LS-PRISM explicitly | Decided (adviser 2026-12-13) | LIT-A + OWN | proposal |
| R10 | "Jointly allocates across attention and MLP" now licensed by E11 (closed 2026-12-12); report the split per run | Decided | OWN | no |
| R15 | "≈30 % practical SVD limit" | **Withdraw** | UNSUPPORTED | proposal |
| M07 | One budget string: 10/20/30 (40 % dropped 2026-12-13, C69) | Decided (adviser-accepted 2026-12-13) | OWN | signature |
| M09 | Matched budgets: realised-MAC matching to the target midpoint at ±0.05 pp (2.15 head steps, 8.6 quanta), not the 0.5 pp band | **Decided (2026-12-13)** | OWN | no (implementation) |
| C44 | Attention forward path is adapted, not stock HF | Decided (adviser 2026-12-13) | LIT-B + OWN | wording |
| C52 | Documented √Σ factor split vs code's `UΣ` | Proposed | OWN-E | no |
| C53 | SVD is SVD-LLM's (W) ablation while OBS is full strength | **Decided** (2026-12-12) | no training-free step is missing: `H̃ = I` ⇒ `δσ_S = 0` | no |
| C57 | `ladder.svd.min_rank` is a dead field | **Applied 2026-12-14** — wired as a rank floor in `Config.svd_ranks`; no rebuild | ENG | no |
| C68 | Assert `q_heads·head_dim == hidden` for exact pairing | **Applied 2026-12-13** — build start (`require_exact_attention_pairing`) | OWN-E + ENG | no |
| E08 | `patience=40` is a cost guard, not a convergence criterion | **Open** | OWN | claims |
| E10 | Random initial parent ×3 restarts (in code; changes `search_hash`) | Decided (adviser 2026-12-13) | OWN-E | wording |
| E11 | Cross-type budget mutation | **Decided** (implemented 2026-12-12; KL-backed confirmation G7) | OWN | no |
| E16 | Strict `<` in elitism | **Applied 2026-12-14** — `< f_parent − 1e-12` in `evolve` and `evolve_staged` | OWN | no |
| E13 | Unsearched arms name their operator rule in the label; `alternate` not a reportable arm | **Decided (2026-12-13, hash-visible)** | OWN-E | no |
| D02 | Calibration 128 → 256 windows | Decided (2026-12-13), lands with the rebuild | OWN-E | rebuild |
| D07 | Test context 512 → 2,048 | Decided (adviser 2026-12-13) | OWN-E | **yes** |
| D11 | 1 % Frobenius rule → error-drift rule | Decided (adviser 2026-12-13) | OWN-E | **yes** |
| D12 | "< 3 %" per space, with the `L23.o_input` exception visible | Decided (2026-12-13) | OWN-E | **yes** |
| D13 | Calibration context 512 vs 2,048 arm | **Closed** (6.5, 2026-12-13): keep 512; the 2,048 × 32 arm is the reported sensitivity check | ENG | no |
| D14 | Fitness context 256 → 512 at the finalist stage | Proposed | OWN-E | no |
| D15 | Decouple calibration/fitness/test contexts in the config | Proposed | ENG | **yes** (enables D07) |
| V05/V06 | Zero-shot subset and its approval | Decided (adviser 2026-12-13) | LIT-B | scope |
| V09 | Latency/throughput as supporting metrics | **Adviser-gated** | ENG | scope |
| V12 | KL divided by the count it sums over | **Applied 2026-12-14** — summed over the T−1 scored positions, asserted equal to PPL's count | OWN-E | no |
| V13 | Test coverage: 6.8 % prefix → whole stream | Decided (adviser 2026-12-13) | OWN-E | **yes** |
| V15 | State the detection floor (~0.01 KL invisible to marginal CIs) | Proposed | OWN-E | claims |
| V16 | PPL protocol statement (context, window placement) | Proposed | OWN-E | claims |
| B03 | Uniform arm: shared-level initialization with budget repair — one shared fraction, floor snap, deterministic repair preserving the declared rule, recorded fields printed; two static instances (all-OBS, all-SVD), fixed rule is searched (B04) | **Decided (2026-12-13); fixed-rule instance retired 2026-12-20** | OWN-E | no (implementation) |
| B08 | Realised-MAC matching: anchor at the target midpoint, ±0.05 pp, deterministic fitness-blind single-block adjustment, unmatched pairs reported, per-pair residual diagnostic | **Decided (2026-12-13)** | OWN-E | no (implementation) |
| B09 | DP-over-local-errors baseline | **Withdrawn — not run** (2026-12-13) | LIT-B | no |
| B10 | 51 runs at 0.5B, not 42, 45 or 55 (4 evolutionary arms × 3 targets × 3 seeds = 36 + 1 random control × 3 targets × 3 seeds = 9 + 2 static uniform arms × 3 targets × 1 seed = 6); static arms 1 seed; 63 under static equalisation; 55 configurations including the 1.5B scale check | **Decided** (count; updated 2026-12-20 after B04); 63-run equalisation Proposed | OWN-E | no |
| A06 | Granularity ablation (5 % vs 10 % step) | Proposed | OWN-E | no |
| I08 | Slow suite mandatory before the grid | Decided | OWN-E | no |

**Closed 2026-12-14, no experiment commissioned:** E06 and E07. The decision in both cases is about
what the thesis *claims*, not about what is optimal, so it is made from evidence already on disk:
five 200-generation runs (`hybrid_t010_s0`, `hybrid_t030_s0`, `f61_flat8k_t020_s0`,
`f61_staged_t020_s0`, `hybrid15_t020_s0`) are all still improving at the cap — 0.085–1.51 % relative
gain over the last 50 generations against 11–43 % over generations 25–50 — and no run triggers the
40-generation stagnation rule, so **200 generations is a cap that binds, not a converged value**, and
the write-up says exactly that. λ = 16 is **inherited** (EvoPress Alg. 1, DarwinLM) and declared
untuned: no run varies λ at a fixed budget, and none is commissioned. G2's per-arm curves remain a
reporting artifact of the grid, not a study. Both curves predate E11's cross-type mutation and E16's
strict elitism, so they are cited for the schedule, never as results.

**Closed 2026-12-13 by F6 (ladder values applied and validated):** C61 (step 480 / 896),
C62 (seven steps, 30 % retention), C63 (no remainder rung), C64 (derived `min_kept_channels`),
C66 (`min_kept_heads = kv_heads`), C69 (40 % dropped). The rebuild that gives them a `build_hash`
is still outstanding, which is why no pre-2026-12-13 number can be quoted against them.

**Closed by the validation experiments (rows removed from the table above):** E14 and D05 — F3 closed
2026-12-13 by experiment 6.1, so the staged schedule is *Supported*, not *Needs experiment*; the
qualifier is one seed and the pre-E11 mutation set, and seeds 1–2 are the pre-grid confirmation.
D13 — G6 closed 2026-12-13: keep 512-token calibration, report the 2,048 × 32 arm as the sensitivity
check. M07 was accepted by the adviser on 2026-12-13, so only its Ch. 1/Ch. 3 prose edit remains.

**Retired 2026-12-13:** D10 (the `diag` split) — superseded by C80, which removed the fourth split and
reduced the local error to an in-sample diagnostic on `cov[:16]`. D10 is no longer an adviser item, no
longer a rebuild item, and `n_diag` is no longer a config key.

**Archived 2026-12-13:** A06b (independent SVD ranks) is *optional, not run* — freeze-board card G4 moved
to the Archive column and the row left this table. C67 keeps paired ranks as the primary rule and is
unaffected; pairing's cost therefore stays an estimate (`probe_23` step-size equality, one rank step
≈9e-5 nats/token against a fitness SE of 4.3e-3), not a measurement.

---

## Master ID map

| Prefix | Range | Meaning | File |
|---|---|---|---|
| R | 01–15 | research formulation, gap, contributions, falsifiability | 01 |
| S | 01–11 | model scope, geometry, adapters | 02 |
| M | 01–15 | MAC accounting, targets, band, reporting | 03 |
| C | 01–03, 06–08, 13, 41–49 | OBS: objective, compensation, groups, GQA, numerics, forward path | 04 |
| C | 04–05, 51–59 | SVD: whitening, rank, scope, completeness, factors | 05 |
| C | 11–12, 61–69 | ladder: step rule, caps, rank↔rung pairing | 06 |
| C | 09–10, 71–80 | database: schema, spaces, local diagnostic, splits, hashes | 07 |
| E | 01–18 | search: strategy, mutations, band, init, stopping | 08 |
| D | 01–16 | data splits, sample sizes, criteria, contexts | 09 |
| V | 01–18 | evaluation metrics, coverage, intervals, supporting metrics | 10 |
| B | 01–10 | baselines, matched budgets, statistics | 11 |
| A | 01–10, 06b | ablations and deferred extensions | 12 |
| I | 01–14 | engineering, resources, reproducibility | 13 |

IDs are permanent. A retired row keeps its ID with status *Withdraw*; a replacement gets a new ID.

---

## The three things a reader should take away

1. **What is solid.** The counted-MAC accounting (recomputed to the digit), the OBS operator (verified to 1e-17
   against least squares), the data separation (three disjoint splits, tested; the fourth was retired on
   2026-12-13), the rule-derived ladder (applied and validated, F6), and the reproducibility scaffolding
   (three hashes, per-run JSON, deterministic builds).
2. **What is not.** The SVD operator is the weak side of the comparison; the "uniform" baseline is still
   neither uniform nor neutral (F7 open, with the realised-MAC equaliser unimplemented); the databases are
   all ladder-stale pending the v4 rebuild; and C52 is decided-but-unimplemented in the code (E16, V12, V19
   and C57 landed on 2026-12-14).
   (The search *can* move budget between attention and MLP — E11 closed 2026-12-12 — and its staged fitness
   is adopted; what remains unvalidated is the mutation intensity and the multi-seed confirmation of 6.1.)
3. **What must happen before the proposal.** One blocking item in
   [14_FREEZE_GATE.md](decision_matrix/14_FREEZE_GATE.md) §1 — F7 — plus the v4 rebuild; the adviser's
   signatures were given on 2026-12-13 ([`ADVISER_PACK.md`](ADVISER_PACK.md) §7), leaving the chapter prose
   edits listed there.

## Change log

| Date | Revision | Change |
|---|---|---|
| 2026-12-07 | 1 | MAC convention locked (`MAC_ACCOUNTING_AND_ARCHITECTURE_AWARE_LADDER.md` §11) |
| 2026-12-09 | 2 | First full decision matrix; alignment-v2 status appended |
| 2026-12-12 | **3** | Split into `decision_matrix/` (16 files); every row classified and sourced; audit findings C1–C3/H1–H6, ladder and sampling recommendations folded in; freeze gate and withdrawn-claims register added |
| 2026-12-13 | 3 (amended) | **Adviser pack accepted**: R07/R08, S02, V05/V06, M07+C61–C66, E10, C44, D11/D12, V13/D07, D02. D10 withdrawn (the `diag` split was retired by C80). Item-by-item record: `ADVISER_PACK.md` §7 |
| 2026-12-12 | 3 (amended) | E11 implemented and closed, R10 closed, F1 closed: cross-type budget mutation + attention/MLP split reporting; `search.p_cross_type` added, so `search_hash` changed. G7 (KL-backed confirmation) added to the freeze gate |
| 2026-12-13 | 3 (amended 2) | F6 applied (ladder values + validation), M07/C69 decided, C68 applied; 42 → 45 runs; B09 withdrawn; A06b archived; **C80 retired the `diag` split** (D10 retired). Open-row table reconciled: E14/D05/D13 moved to *closed*, M07 to *decided — signature only*, D08/D10 rewritten for three splits |
| 2026-12-14 | 3 (amended 3) | **Housekeeping bundle applied**: V12 (KL divided by the count it sums over), V19 (`noise_floor` → `dense_roundoff`), E16 (strict elitism at 1e-12), C57 (`min_rank` wired as a rank floor); B10's last prose defect closed in Ch. 3 §3.6.2 (12 → 9 allocations, 48 → 45 configurations). Tests in `tests/test_housekeeping.py`; no database rebuild |
| 2026-12-20 | 3 (amended 4) | **B04 decided**: fixed-rule baseline is the searched fixed-operator arm (attention-SVD / MLP-prune operators pinned, rungs searched); static shared-fraction + repair fixed-rule row retired; B05 folded into B04; B06 random clarified as a non-evolutionary random-search control (independent uniform draws, same screening budget, 3 seeds; 9 runs separate from the 36 evolutionary runs). B03 two static instances; B10 counts 51 runs = 36 evolutionary + 9 random control + 6 static / 63 equalised / 55 configurations. Code and tests updated (`algorithm.py`, `experiments.py`, `baselines.py`, `tests/test_run_fairness.py`); Ch. 3 propagation pending |
