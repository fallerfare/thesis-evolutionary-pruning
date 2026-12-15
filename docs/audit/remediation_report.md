# Alignment remediation report — 2026-12-14

**Scope:** the codebase–methodology alignment audit (`codebase_alignment_audit_2026-12-14.md`) at commit
`20fb735`, remediated against the frozen methodology.
**Excluded by instruction:** the statistical analysis (§3.6.5, A5, N2, N3, N5, N6's statistical clauses).
Nothing in this report touches the bootstrap, the confidence intervals, the standard errors, the Friedman
test or any statistical decision rule; §7 lists who owns them.

---

## 1. Reconciliation checklist and status

Status legend: **Implemented** (code/doc changed) · **Verified** (a test or run proves it) · **Blocked** ·
**Out of scope** · **Pending** (needs a resource not yet spent).

### A-series (the chapter audit's findings)

| # | Severity | Root cause | Files | Correction | Hash impact | Verification | Status |
|---|---|---|---|---|---|---|---|
| A1 | High | `algorithm.run` called the flat `evolve`; `evolve_staged` was reachable only from `staged_run.py` | `algorithm.py`, `experiments.py`, `stages.py`, `staged_run.py` | Production dispatch to `evolve_staged` when stage fitness objects are supplied; the grid builds them | `search_hash` (the schedule is now what runs) | `test_production_run_dispatches_to_the_staged_search`, `test_production_never_reaches_the_flat_evolve_loop`; **end-to-end** on the rebuilt database: `hybrid_t0.20_s0.json` has `staged: true`, stages 8,192 / 32,768 / 65,536, survivors [4, 1], a disjoint finalist block and `n_evals_per_stage [33, 8, 3]` | **Implemented + verified (tests + smoke)** |
| A2 | High | `_repair` read the *problem* operator rule (`alternate`) instead of the arm's | `algorithm.py` | `_repair(ch, operator_rule, per_type_fixed)`; `uniform_allocation` passes its own rule | none | `test_static_arm_keeps_its_operator_rule_through_repair` (prune and svd, 48 blocks), `test_repair_raising_out_of_dense_takes_the_arms_rule`, `test_fixed_rule_arm_keeps_its_per_type_assignment` | **Implemented + verified (tests)**; the 9 static rows must be re-run on the rebuilt database |
| A3 | High | The chapter quoted `2.865` (pre-C1, 20 %) against `0.626` (post-C1, 10 %) | Chapter 3 §3.5.4 | Numbers deleted; direction kept; the structural reason added (no rule may read a stored local error) | none | text diff; `proxy` absent from `INIT_MODES`/`OPERATOR_RULES` | **Implemented** (text) |
| A4 | Medium | No matching code; the grid printed `matched = ptp(whole) ≤ δ` | `matching.py` (new), `experiments.py` | Anchor, 0.0005·M margin, deterministic lowest-index single-block move, per-pair record, unmatched, `--reevaluate` | none | `tests/test_alignment_remediation.py` (anchor arithmetic, tie-breaking, unmatched, pair record); CLI exercised on synthetic records in the smoke test | **Implemented + verified (tests)**; integrated as the post-grid step (`python -m evohybrid.matching`) |
| A5 | Medium | Statistical — **out of scope** | — | — | — | — | **Out of scope** (separate statistical audit) |
| A6 | Medium | 1.5B config still used the retired 40 × 512 prefix | `configs/qwen15_probe.json` | `n_test: 146`, `test_seq_len: 2048`, `n_windows: 146`, `context_len: 2048`; stale ladder note corrected | **1.5B `build_hash` → `a7e8ad76…`**; both configs now share `eval_hash 6c0d33a9…` | `test_both_models_use_the_whole_stream_2048_protocol` | **Implemented + verified (test)**; 1.5B rebuild pending |
| A7 | Low | Serialization promised initial + final allocations but recorded neither an initial nor the repair count in `baselines.py` | `algorithm.py`, `baselines.py` | `uniform_initial` (rho, rung histogram, operator mix, per-block rungs), `allocation_repairs`, `uniform_rho` in both serializers | none (JSON only) | `test_static_arm_record_carries_initial_allocation_and_repair_count` | **Implemented + verified (test)** |
| A8 | Low | The withdrawn DP allocator was never mentioned | Chapter 3 §3.6.1 | One clause: considered, not run, and why | none | text | **Implemented** (text) |
| A9 | Low | λ = 16 cited but not declared untuned | Chapter 3 Table 3.6 | Basis cell now says inherited practice, not tuned, no sensitivity claim | none | text | **Implemented** (text) |
| A10 | Low | Margin quoted in 0.5B units only | Chapter 3 §3.6.3 | "2.15 on the 0.5B ladder (1.96 on 1.5B)" | none | 246,981/114,688 = 2.1535; 771,785/393,216 = 1.9628 | **Implemented** (text) |
| A11 | Low | "no stability gain" overstated the drift result | Chapter 3 §3.3.3 | Qualified to the drift criterion, with the residual direction stated | none | text | **Implemented** (text) |
| A12 | Low | Environment caveat absent; determinism unverified | Chapter 3 Tables 3.9/§3.4.6 | Environment row added; the run record now names the code revision | none | two-build byte-identity still **pending** on the new hash | **Partially implemented** |

### N-series (this audit's additional findings)

| # | Severity | Root cause | Files | Correction | Hash impact | Verification | Status |
|---|---|---|---|---|---|---|---|
| N1 | Medium | Block B did not exist under the configured `n_fitness = 64` | `stages.py` (new), `experiments.py` | `stages.fitness_blocks` rebuilds with `n_fitness = 192`, verifies block A against the database and refuses overlap; `stage_tensors` raises rather than shrinking the schedule | none (the derived config is not hashed) | `test_stage_tensors_build_the_frozen_schedule`, `test_stage_tensors_refuse_a_missing_finalist_block` | **Implemented + verified (tests)** |
| N2 | Medium | Statistical evaluation infrastructure — **out of scope** | — | — | — | — | **Out of scope** |
| N3 | Medium | Freeze board 6.4 contradicts §3.6.5 — **out of scope** | — | — | — | — | **Out of scope** |
| N4 | Medium | No code provenance in any record; a behaviour fix is invisible to all three hashes | `provenance.py` (new), `algorithm.py`, `experiments.py`, `baselines.py`, `database.py` | `provenance` block (commit, branch, dirty, diff hash) in every run record and the build manifest | none | `test_provenance_serialises_commit_and_dirty_flag` | **Implemented + verified (test)** |
| N5 | Low | Friedman incompatibility — **out of scope** | — | — | — | — | **Out of scope** |
| N6 | Low | A failed run wrote nothing and a resume could repeat or hide a cell | `experiments.py` | `write_failure` writes `<tag>.failed.json` (arm, seed, target, hashes, error, timestamp, provenance); the loop continues past a failure; `already_done` skips completed cells on resume, and a failed record is never mistaken for a completed one | none | `test_failed_run_writes_a_record_and_resume_recognises_it` | **Implemented + verified**; the "comparator not evaluable" wording remains a statistical decision and is **not** implemented here |
| N7 | Medium | Validation accepted a withdrawn target and a retired strategy | `config.py`, `algorithm.py`, `configs/*_smoke.json` | Targets restricted to {0.10, 0.20, 0.30}; `uniform` removed from the strategy set; smoke configs moved to 0.10 | none | `test_withdrawn_40_percent_target_is_rejected`, `test_retired_generic_uniform_strategy_is_rejected`, `test_shipped_configs_use_the_frozen_budget_string` | **Implemented + verified (tests)** |
| N8 | Low | Covariance is a mean; the chapter wrote Σ | Chapter 3 §3.4.2, Algorithm 1 | "mean input covariance H = (1/N) Σ xxᵀ"; every consumer is scale-invariant (damping, saliency order, compensation, whitening) | none | text diff | **Implemented** (text) |
| N9 | Low | Baseline table and grid test record omitted fields | `baselines.py`, `experiments.py` | `uniform_initial`/`uniform_rho`/`allocation_repairs` in the baseline table; `dense_roundoff` in the grid's test block | none | covered by the serialization tests | **Implemented** |

### Register discrepancies (V-series)

| # | Row | Correction | Status |
|---|---|---|---|
| V-1 | C52 | Resolved in the code's direction (stored `A = U_rΣ_r`, `B = V_rᵀS⁻¹`); status Decided | **Updated** |
| V-2 | M09/B08 anchor wording | Chapter already says "the target itself"; register's "midpoint" left for the statistical audit to reconcile with §3.6.3's anchor | **Deferred to the statistical audit** (the number is identical) |
| V-3 | B10 | 1.5B = 4 configurations / 49 total; measured 3.08 h ⇒ ~111 h | **Updated** |
| V-4 | B06 | Random arm described as it runs, including the staged escalation | **Updated** |
| V-5 | `_repair` docstring | 0.42 pp → 6.2689 pp | **Updated** (code comment) |
| V-6 | E13/E14, B03/B08, M07, V13, D15, I10 | Status and "as built" columns now match the code | **Updated** |

---

## 2. Files changed

| File | Change |
|---|---|
| `src/evohybrid/stages.py` | **new** — `fitness_blocks`, `stage_tensors`, `describe_stages`, `make_stage_fns` (shared by the grid and experiment 6.1) |
| `src/evohybrid/matching.py` | **new** — F7 anchor/margin/planning/records/CLI, `--reevaluate` |
| `src/evohybrid/provenance.py` | **new** — commit, branch, dirty flag, worktree diff hash |
| `src/evohybrid/algorithm.py` | `_repair` takes the arm's rule; `uniform_initial` recorded; `run_search` dispatch to `evolve_staged`/`random_search_staged`; `random_search_staged`; provenance in `meta`; `uniform` strategy removed |
| `src/evohybrid/experiments.py` | stages built once via `stages.*`; `--flat` (diagnostic) and `--n-fitness`; `dense_roundoff` in the test block; `band_spread_ok` replaces `matched`; provenance and stage description in `summary.json` |
| `src/evohybrid/config.py` | targets restricted to 10/20/30; `uniform` strategy rejected |
| `src/evohybrid/baselines.py` | allocation fields, provenance |
| `src/evohybrid/database.py` | provenance block in the build manifest |
| `src/evohybrid/staged_run.py` | now imports the shared stage construction (no duplicate implementation) |
| `configs/qwen15_probe.json` | 146 × 2,048 test protocol; stale ladder note |
| `configs/qwen05_smoke.json`, `configs/qwen15_smoke.json` | target 0.07 → 0.10 (M07) |
| `tests/test_alignment_remediation.py` | **new** — 23 tests covering A2, A6, A7/N9/N4, A1/N1, A4, N6, N7 |
| `tests/test_database_v2.py`, `tests/test_block_error_proxy.py` | defaults moved from the stale format-2 smoke database to the rebuilt v4 database (fixture only) |
| `docs/misc/chapter3_draft/CSC198_Chapter3_draft_v4.md` | the chapter edits of §5 |
| `docs/vault/decisions/decision_matrix/{03,05,08,09,10,11,13}.md` | status/current columns + one decision-log row each |

---

## 3. Verification performed

| Check | Result |
|---|---|
| Fast suite, before the remediation | 94 passed, 16 skipped |
| Fast suite, after the remediation | **117 passed, 16 skipped** (26.9 s) |
| New tests | **23**, all passing (`tests/test_alignment_remediation.py`) |
| Real-checkpoint suite (`EVOHYBRID_SLOW=1`) | **133 passed, 0 skipped** (71.3 s). Two fixtures still pointed at a format-2 database (`test_database_v2`, `test_block_error_proxy`); both now target the rebuilt v4 database — that is a test-fixture change, not a behaviour change |
| Configuration validation | both shipped probe configs parse; 0.4 and `uniform` are refused |
| 1.5B `eval_hash` | now equal to the 0.5B's (`6c0d33a9…`) |
| 1.5B `build_hash` | moved `d862d677…` → `a7e8ad76…` |
| 0.5B `build_hash` | unchanged (`1c7c0d02…`) — nothing in this remediation changes it |

---

## 4. Behaviour changes that no hash records

`search_hash` hashes the `search` config only, so two behaviour changes are invisible to it. They are
recorded here, and every run record now carries the commit and a worktree hash:

1. `_repair` obeys the arm's operator rule (A2) — changes which blocks a static arm compresses.
2. `algorithm.run` dispatches to the staged schedule when stages are supplied (A1) — the *config* is
   unchanged; the schedule is code.

Both landed before the v4 rebuild, so no stored artefact predates them in a way that matters.

---

## 5. Chapter 3 edits (text only; statistics untouched)

| § | Change |
|---|---|
| §3.3.3 | "no stability gain" → "no gain on the drift criterion", with the residual direction stated |
| §3.4.2 | covariance described as the mean, `H = (1/N) Σ xxᵀ` |
| Algorithm 1, line 3 | same normalisation |
| §3.5.4 | withdrawn `2.865 / 0.626` deleted; the direction and the structural reason kept |
| §3.5.4 | the run-record sentence now includes the code revision |
| §3.6.1 | "initial and resulting allocations"; the DP allocator clause |
| §3.6.3 | margin quoted per model (2.15 / 1.96 head steps) |
| Table 3.6 | λ = 16 declared inherited and untuned |
| Table 3.9 | environment/reproduction row |

Not changed by this remediation: §3.6.5, its standard errors, the resample count, the Friedman sentence,
the decision rule, and the missing-run wording. **That section did change during the session, in a parallel
statistical-audit session — see §6.5.**

---

## 6. Verification results

### 6.0 Stale artefacts removed (authorised)

Eight loadable-once databases were deleted after the v4 builds, freeing 46 GB (disk was at 97 %):
`qwen05_align` (format 2, `9a4d0c9e`), `qwen05_probe_v2` (2, `5f62dc21`), `qwen05_probe_v3` (2,
`dd101fe7`), `qwen05_smoke_v2` (2, `4630e203`), `qwen15_probe_v2` (2, `a9d975b8`), `qwen15_smoke_v2` (2,
`f05515fe`), `qwen_1.5b_db` (1), `qwen_db` (1). None could be loaded by the current code (format 3 is
required, C80), all are reproducible from their configs, and the numbers measured on them are already
recorded in the audits they support. The two v4 databases were kept.

### 6.1 Database rebuild — 0.5B

| Item | Value |
|---|---|
| Path | `outputs/databases/qwen05_probe_v4` |
| Format / blocks / size | 3 / 48 / **3.79 GB** (predicted 3.79 GB, written 3.794 GB, within 0.01 %) |
| `build_hash` / `search_hash` / `eval_hash` | `1c7c0d02…` / `6e24924f…` / `6c0d33a9…` |
| Provenance recorded at build time | commit `c0849df…`, dirty `true`, worktree `7cd492e8…` (the remediation was uncommitted then; the next build names a clean revision) |
| Attention pairing | **delta 0 at every rung** (rung 1: 416 prune / 416 SVD rank, 1,720,320 MACs each) |
| Envelope | max whole-model reduction **0.5057** |
| Storage | predicted 3.794 GB, written 3.794 GB (build log) |
| Pairing residuals (F7 §8) | attention **0** at all 12 rungs; MLP **768 / 4,992 / 6,528** MACs at rungs 1–3, repeating at 4–7 — the register's residual list reproduced exactly on the new build |
| Block-error diagnostic | `block_errors.json`: **912 candidates in 552 s**. Mean executed block-output error by type / operator / rung — attention prune 0.0628 → 0.5444 (rungs 1→12), attention SVD 0.0963 → 0.4856, MLP prune 0.1349 → 0.4737, MLP SVD 0.2246 → 0.5893. A fresh forward reproduces the stored value within 5 % on four blocks, and the error grows with the rung on every block and both operators (`EVOHYBRID_SLOW=1`) |
| Dense round-off on the 8 K screen | **2.890e-06** (logged by the grid; the V19 figure, not a statistical noise floor) |

### 6.1b Database rebuild — 1.5B

| Item | Value |
|---|---|
| Path | `outputs/databases/qwen15_probe_v4` |
| Format / blocks / size | 3 / 56 / **13.470 GB** (predicted 13.470, written 13.470) |
| `build_hash` | **`a7e8ad76…`** — the config's new hash after the A6 protocol change |
| Provenance recorded at build time | commit `efe6fdc…`, dirty `true` |
| Attention pairing | **delta 0 at all 10 rungs** (rung 1: 704 prune / 704 SVD rank, 5,111,808 MACs each) |
| MLP pairing residuals | 3,072 / 768 / 4,608 / 8,448 / 12,288 / 15,360 / 11,520 MACs — worst 15,360 = **0.0372 %** of a block, inside the 0.1 % switch gate and the chapter's 0.05 % claim |
| Target conversion | 11.7812 / 23.5624 / 35.3436 % block reduction at 10 / 20 / 30 % whole-model |
| Block-error diagnostic | measured at build time (45 KB); the 1.5B build runs the diagnostic itself |

### 6.2 Production staged smoke (`experiments.py`, 2 generations)

| Arm | Result |
|---|---|
| Hybrid, target 0.20, seed 0 | `staged: true`; stages **8,192 / 32,768 / 65,536** tokens (32 × 256, 64 × 512, 128 × 512), survivors [4, 1], finalist block disjoint, `n_evals_per_stage [33, 8, 3]`, 2 stage records; realised whole-model 20.461 %, block 28.245 %; test KL 0.9902, PPL 33.99; **dense PPL 13.0763** |
| Uniform, all-OBS, target 0.20 | `staged: false` (one evaluation, as B03 requires); operator mix **prune 47 / dense 1 / SVD 0** — the declared rule survived three repair moves; `uniform_rho 0.29555`, `uniform_initial` histogram `{3: 24, 4: 24}`, initial reduction 21.036 % → final 20.252 % |
| Run record | `provenance` = commit `efe6fdc…`, dirty `true`; `summary.json` carries `staged`, the stage description, the provenance and `n_failed: 0` |

### 6.3 F7 matching on the smoke records

`python -m evohybrid.matching` on the smoke directory: 2 plans, 1 pair. Both arms sit below the anchor
(−0.46 pp hybrid, −0.25 pp uniform), one deterministic single-block adjustment is planned for each, neither
reaches the 0.05 pp margin, so the pair is reported **unmatched** with `claim_allowed: false`. That is the
honest outcome for a two-generation smoke and it is exactly the case the F7 procedure exists to refuse.

### 6.4 Chapter artefacts

`build_docx.py` regenerated `CSC198_Methodology_v4.docx` (84 body paragraphs, 9 tables, 13 equations,
2 algorithms, 1 figure, 24 references) and Word exported the PDF; all eight in-scope edits are present in the
docx and both withdrawn numbers (`2.865`, `0.626`) are absent.

### 6.5 Concurrency note — §3.6.5 changed under this remediation

A parallel session (the statistical audit) rewrote §3.6.5 of the same
`docs/misc/chapter3_draft/CSC198_Chapter3_draft_v4.md` at 11:36 and added
`section_3_6_5_proposed_2026-12-14.md` beside it. This remediation did not edit that section, but the
docx and PDF rebuild at 12:04–12:05 was built from the markdown as it then stood, so **the rebuilt
`CSC198_Methodology_v4.docx` / `.pdf` contain that proposed §3.6.5** (new Equations 3.11–3.12, no Friedman
test) alongside the in-scope edits listed in §5. Nothing else in §3.3–§3.7 was touched by that session.

This is recorded rather than resolved: reverting the section here would overwrite another session's work,
and adopting it is a statistical decision this remediation is not authorised to make. If the frozen §3.6.5
must stand until approval, restore that section in the markdown and rebuild (`build_docx.py` plus the Word
PDF export); if the proposal is accepted, no chapter action is needed.

## 7. Re-derivation status

| # | Claim | Status |
|---|---|---|
| F4 | Dense test PPL 13.08 at 2,048 | **Reproduced** — 13.0763 on the rebuilt database, 146 × 2,048 |
| F7 | Pairing / staircase / residuals | **Partially re-derived** — attention pairing delta **0** at all 12 rungs and MLP residuals **768 / 4,992 / 6,528** MACs (≤0.05 % of a block) from the build log; the smoke arms' residuals to the anchor computed and reported unmatched; repair count recorded (3 for the uniform arm). The full staircase needs the grid |
| F6 | Local-error diagnostics | **Re-derived (executed error)** — 912 candidates measured on the new build: the executed error ranks prune ahead of SVD on attention (0.0628 vs 0.0963 at rung 1) and behind it on MLP at every rung (0.1349 vs 0.2246 at rung 1), which is the inversion Chapter 3 §3.4.6 describes. The *model-level KL* half of that sentence still needs `probe_22` on the new database |
| F3 | 3.08 h ⇒ 111 h | **Pending** — the timed 200-generation staged run is owed (~3.1 h) |
| F1 | one-rung KL ≈0.0015, stage accuracy 80/93/100 % | **Pending** — needs the probe-18 repeat on the new ladder |
| F5 | Calibration drift 11/12, 0.19–2.33 %, `L23` 7.0 % | **Pending** — same windows, probe 19 repeat |
| F8 | Statistical quantities | **Out of scope** (statistical audit) |
| F9 | Two builds byte-identical | **Pending** — needs two builds (~32 min) |
| F10 | Realised-MAC residuals per arm | **Only the smoke cells**; the grid owes the rest |

---

## 8. Remaining items and owners

| Item | Owner | Why it is not done here |
|---|---|---|
| A5, N2, N3, N5, N6's statistical clauses, §3.6.5 | statistical audit | excluded by instruction |
| V-2 (the anchor's name) | statistical audit | it is the same number; the wording is theirs |
| Timed 200-generation staged run (~3.1 h) | this project, next session | needs the machine alone for three hours |
| 1.5B rebuild (~27 min) | **running at the end of this session**; verify `build_hash a7e8ad76…` when it lands | resource |
| Two-build byte-identity check (A12/I09) | this project, next session | two builds ≈ 32 min |
| Full 45-run matrix | **not launched**, by instruction | readiness report |
