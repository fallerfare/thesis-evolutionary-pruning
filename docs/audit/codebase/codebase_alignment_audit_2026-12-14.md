# Codebase–methodology alignment audit

**Object:** `src/evohybrid/` (4,768 lines), `configs/*.json` (4 files), `tests/` (12 modules, 1,974 lines),
`docs/audit/probes/`, `outputs/results/` — at commit `20fb735` (clean tree; one untracked audit file).
**Specification, in the order of authority:** `AGENTS.md` + `docs/vault/CONTRACT.md` → decision register
revision 3 (`docs/vault/decisions/decision_matrix/01–15`) → Chapter 3 v4
(`docs/misc/chapter3_draft/CSC198_Chapter3_draft_v4.md`, `docs/misc/CSC198_Methodology_v4.docx`).
**Prior findings treated as claims, not facts:** `docs/audit/chapter3/chapter3_v4_audit_2026-12-14.md` (A1–A12) and
`docs/audit/statistics/statistics_365_audit_2026-12-14.md` (S1–S16). Both were re-checked against the code in this pass;
two of this audit's own earlier proposals are corrected below (A5's replacement numbers, A12's scope).
**Nothing was modified.** No source, config, register, chapter, database or probe was written; no model was
loaded and no experiment was run.

### What was executed, and what is static

| Kind | Evidence |
|---|---|
| **Executed** | `pytest -q` → **94 passed, 16 skipped in 36.5 s** (skips are `EVOHYBRID_SLOW` real-checkpoint tests); `load_config` on both configs (parses, validates, hashes: 0.5B build `1c7c0d02`/search `6e24924f`, 1.5B build `d862d677`/search `622f035d`); MAC/band/ladder arithmetic through `contract.*`; `HybridDatabase(...)` on all five on-disk databases → **all refused** (`unsupported database format 2; version 3 is required`); a **synthetic** 0.5B-geometry candidate table driving `_repair` (geometry from `contract`, not the probe database). |
| **Static** | Everything that needs a checkpoint or a format-3 database: the OBS/SVD build path, the attention forward path, the compressor, `evaluate_test`, the staged schedule, the grid. Each such row below says so. |

Because no database on disk loads and no run exists at the current hashes, **no claim in this document is a
claim about a measured compressed model.** Where a decision can only be confirmed by execution, its status
is *Unverified*, not *Aligned*.

---

# Deliverable A — Executive verdict

**The build path conforms. The experiment path does not.** The database side of the implementation — geometry
as an input, the counted-MAC convention, the four covariance spaces, greedy OBS with closed-form
compensation and group credit, whitened SVD with the stored factor split, the architecture-aware ladder with
its derived floors, the pairing rule and its 0.1 % gate, format-3 versioning, the in-sample block-error
diagnostic — is aligned with the register and, where the unit tests can reach it, verified by them. The 94
passing tests include the identities the register asks for (`test_obs_svd_math`, `test_covariance_space`,
`test_contract_accounting`, `test_search_budget`, `test_data_separation`, `test_housekeeping`).

The failures are all on the **experiment-execution side**, and they are of three kinds:

1. **A frozen procedure that the runner does not perform** — the staged fitness schedule (E14/D05) and the
   F7 matching rule (B08/M09). Both are described in Chapter 3 as what happens; neither is on the grid's
   code path. `evolve_staged` exists and works on a synthetic test (`tests/test_staged_search.py`), and the
   200-generation evidence in `f61_staged_t020_s0.json` proves it runs on the real pipeline — but only
   `staged_run.py` calls it, and the grid calls `evolve`.
2. **A comparator that does not keep its own declaration** — the uniform arms' repair assigns the
   *problem-level* operator rule (`alternate`), not the arm's, so an "all-OBS" row can contain SVD blocks.
3. **A statistical rule with no execution path** — §3.6.5's decision rule needs per-window KL and a
   bootstrap; `evaluate_test` returns aggregates only, there is no `stats` module, SciPy is not a
   dependency, and the freeze board still lists the bootstrap as deferred with "no gate depends on it".

| Question | Answer |
|---|---|
| Is the build path aligned? | **Yes**, with two caveats: the 1.5B config's test protocol is the retired 40 × 512 prefix (A6), and the covariance is stored as a mean where the chapter writes Σ (N8). |
| Is the code ready for the v4 **0.5B** rebuild? | **Yes** — nothing in the build path is blocked. The 0.5B build does not depend on A1, A2, A4 or the statistics work. |
| Is it ready for the **1.5B** rebuild? | **Only after A6**, which changes that config's `build_hash` because calibration is inside it. |
| Is it ready for the full 45-run matrix? | **No.** The grid would run a flat 8 K search in place of the frozen staged one (A1), record a `matched` flag that is the superseded rule (A4), and emit no matched-budget table at all. Two of the six comparators would be mis-declared (A2). |
| Is it ready to produce the thesis' statistics? | **No.** §3.6.5 cannot be computed from any result JSON as built (N2/S1). |
| Are the A1–A12 findings still current? | **Yes**, all three HIGH and all three MEDIUM confirmed; A5's *proposed* numbers are corrected here (the correct pair is 0.0067 / 0.0009 at the adopted protocol, not the 8 K figures previously suggested), and A12 splits into one claim that must be re-verified after the rebuild and one that is safe to state now. |
| How many additional findings? | **9** (N1–N9), of which two are medium: the finalist block does not exist under the configured `n_fitness`, and the 1.5B scale-check matrix is not encoded anywhere. |

**Blocking order:** A2 and A6 (one session) → rebuild (0.5B now, 1.5B after A6) → A1 and A4 with its tests →
per-window persistence and `stats.py` → grid → re-derivations → chapter.

---

# Deliverable B — Methodology-to-implementation traceability matrix

Legend — **Prod?** = reached by the production entry points (`experiments.py` grid, `algorithm.run`,
`staged_run.py`, `database.py build`); *static* = confirmed by reading, not by execution; *exec* = executed in
this pass. **Status**: A aligned · P partial · N not implemented · C contradictory · U unverified.

## B1. Model, geometry and MAC accounting

| ID | Requirement | Ch. | Implementation | Prod? | Status | Evidence | Action / consequences |
|---|---|---|---|---|---|---|---|
| S01 | 0.5B primary, pinned revision, bf16 | §3.2.1 | `config.model.{id,revision,dtype}`; `qm.load_model` | yes | A (static) | `configs/qwen05_probe.json:3-6`; `qwen.py:31` | — |
| S02 | 1.5B = one budget, one seed, four configurations | §3.2.1 | config exists and builds | partially | **P** | `qwen15_probe.json` §eval = 40×512 (A6); grid defaults would run 45 | Encode the scale-check matrix or drive it with explicit flags; see N2 |
| S04/S05 | Geometry declared, checked against the checkpoint, no default | §3.2.1 | `config.dims`, `contract.validate_for_model`, `HybridDatabase.check_model` | yes | A (exec: config parse) | `contract.py:177-204`; `database.py:788-799` | Rebuild after any dims edit |
| S06 | `build.layers` all-or-null | — | `validate_config` | — | A | `config.py:241` | — |
| S07 | bf16 forwards, float64 covariance/Cholesky, bf16 factors | §3.4.2, §3.4.4 | `database.damped_hessian`/`obs_group_snapshots`/`whitened_svd_factors` in float64; `STORE_DTYPES` | yes | A (static; `test_obs_svd_math`) | `database.py:47-160,153-160` | — |
| S09 | 48 / 56 searchable blocks | §3.2.1, Table 3.2 | `Qwen2Adapter._discover` | yes | A (static) | `qwen.py:165-187` | — |
| S10 | ΔMACs = Δparams | §3.2.2 | `contract.*_macs` = shape formulas | — | A (math) | `contract.py:300-345` | — |
| M01–M05 | Counted linear-projection MACs, `lm_head` in, exclusions, per token | §3.2.2 | `contract.ModelDims` | — | A (exec) | recomputed 493,961,216 / 1,543,569,408 | — |
| M06 | Never "cost"/"speed-up" | §3.2.2 | prose only | — | A | — | — |
| M07 | 10/20/30 only, 40 % dropped | §3.2.3 | `search.targets` in both configs | yes | P | validation accepts any target ≤ envelope (`config.py:370`) — a 0.4 target would pass | Add a hard 0.10/0.20/0.30 check (N7) |
| M08/M10 | Target → block conversion | Table 3.3 | `contract.budget_whole/budget_blocks/target_block_reduction` | yes | A (exec) | 13.80/27.61/41.41; 11.78/23.56/35.34 | — |
| M09/B08 | Matching at realised MACs, anchor, ±0.05 pp, adjustment, unmatched | §3.6.3 | **none** | — | **N (A4)** | `grep anchor src/` → ∅ | New module; no hash change |
| M11 | Two-sided band, δ = 0.005, feasibility only | §3.2.3 | `contract.budget_band`, `SearchProblem.feasible` | yes | A (exec; fuzz test) | `contract.py:268-278`; `test_search_budget` | — |
| M12 | Enforce on actual MACs; refuse infeasible targets | §3.2.3 | entries store `actual_macs`; `cost()` sums them; `InfeasibleTarget` | yes | A | `database.py:161-165`; `algorithm.py:148-160` | — |
| M13 | Envelope as a whole-model fraction | Table 3.5 | `Config.max_whole_reduction()` | yes | A (exec) | 0.505688 / 0.595593 | — |
| M14/M15 | Target + realised reported; params/size secondary | §3.6.4 | `result_to_dict` (`whole_model_realized`, `target_block_realized`) | yes | A | `algorithm.py:834-854` | — |

## B2. Candidate database

| ID | Requirement | Ch. | Implementation | Prod? | Status | Evidence | Action / consequences |
|---|---|---|---|---|---|---|---|
| C09 | Offline, training-free build | §3.4 | `database.build_database` CLI | yes | A (static) | `database.py:339-500` | — |
| C10 | Entry fields; executed error is a derived file | §3.4.6 | `BlockEntry`; `measure_block_errors` → `block_errors.json` | yes | A | `database.py:595-676` | — |
| C71 | Four covariance spaces, own space per matrix | §3.4.2 | `Qwen2Adapter.collect_covariances`; `build_mlp_block` (`H_mlp` vs `H_int`), `build_attention_block` (`H_lin`, `H_o`) | yes | A (static; slow test) | `qwen.py:208-297`; `database.py:212-264` | — |
| C72/C77 | Executed block error, in-sample, `cov[:16]`, 8 K tokens | §3.4.6 | `measure_block_errors` + `contract.BLOCK_ERROR_WINDOWS` | yes | A (static) | `database.py:595`; `contract.py:34` | — |
| C73 | No rule reads a local error | §3.4.6, §3.5.4 | `OPERATOR_RULES` has no `proxy`; `_operator_for` docstring; test | yes | A (exec test) | `algorithm.py:34-39,210-247`; `test_block_error_proxy` | — |
| C74 | Atomic per-block files + manifest | §3.4.6 | `_atomic_save`/`_atomic_json`, `modules/` | yes | A | `database.py:166-176` | — |
| C75 | Version covers geometry, ladder, covariance split, operators; mismatch refused | §3.4.6 | `Config._build_hash` (model, dims, build); `HybridDatabase` hash check | yes | A (exec) | `config.py:93-98`; `experiments.py:50`; `staged_run.py:153` | Any build-section edit ⇒ rebuild |
| C76 | Switch table per (type, rung) against the model's block size | §3.4.5 | `_switch_table(dims)`, `pairing_ok ≤ 0.1 %` | yes | A (static) | `database.py:506-528` | — |
| C78 | Dense level by absence | §3.4.6 | dense `BlockEntry` only; compressor `set_dense()` | yes | A | `database.py:161-165`; `qwen.py:560` | — |
| C80 | Three splits; format 2 refused; no analytic proxy | §3.3.1 | `load_splits`; `FORMAT_VERSION = 3`; `n_diag` banned | yes | A (exec: all DBs refused) | `qwen.py:59-124`; `database.py:36,686-689`; `config.py:259` | 0.5B and 1.5B rebuilds owed |
| C41/C45/C46 | 32-channel groups, greedy, exact downdate, joint gate/up credit, snapshots | §3.4.3 | `obs_group_snapshots` + `build_mlp_block` | yes | A (static; `test_obs_svd_math` asserts the identities) | `database.py:64-150,222-250` | — |
| C42/C44/C65/C66 | Whole query head per rung; K/V never pruned; ≥1 head per KV group; original query→KV map | §3.4.3, §3.4.5 | `build_attention_block` (`allowed()` floor, `query_to_kv_map`), `SearchedAttention` | yes | A (static; slow D1 tests skipped in this pass) | `database.py:264-326`; `qwen.py:316-450` | Re-run `EVOHYBRID_SLOW=1` before the grid |
| C05/C52 | Cholesky whitening; stored split `A = U_rΣ_r`, `B = V_rᵀS⁻¹` | §3.4.4 | `whitened_svd_factors` returns `(U*S, L⁻¹Vᵀ)` | yes | A (static) | `database.py:153-160` | Matches the chapter; register row still *Proposed* (V-1) |
| C57 | `min_rank` read, not dead | — | `Config.svd_ranks` floor + `svd_max_rank` bound | yes | A (exec) | `config.py:165-190,338-344` | — |
| C67/C68 | Ranks solved from prune rungs; exact attention pairing asserted at build start | §3.4.5 | `cfg.svd_ranks`; `contract.require_exact_attention_pairing(dims)` first statement of the build | yes | A (exec: import path) | `config.py:176-190`; `database.py:366` | — |
| C58/I12 | bf16 payload; disk guard | §3.4.4 | `STORE_DTYPES`; `_storage_guard`/`predict_storage` | yes | A | `database.py:183-210,329-338` | — |
| N8 | Covariance as a mean, chapter says Σ | Eq. 3.4, Alg. 1 l. 3 | `collect_covariances` returns `h / counts` | yes | C (documentation) | `qwen.py:292` | Scale-invariant in every use (damping, saliency order, compensation, whitening) — say "mean" in the chapter or sum in the code |

## B3. Evolutionary search

| ID | Requirement | Ch. | Implementation | Prod? | Status | Evidence | Action / consequences |
|---|---|---|---|---|---|---|---|
| E01 | Elitist (1+λ) | §3.5 | `evolve`, `evolve_staged` | yes | A (static; tests) | `algorithm.py:574,632`; `test_search_budget` | — |
| E02 | One `(operator, rung)` gene per block | §3.5.1 | `Chromosome` | yes | A | `algorithm.py:45-58` | — |
| E03 | Level switch inside one type; Poisson(2) clipped 1–3 | §3.5.4 | `_level_swap`; `mutate` | yes | A (static) | `algorithm.py:387-405,466-478` | — |
| E04 | Operator switch at the same rung, gated by `pairing_ok` | §3.5.4 | `_op_swap` reads `switch_table` | yes | A | `algorithm.py:447-465` | — |
| E05 | Every accepted child in band; rejected draws retried | §3.5.4 | `feasible`; 40-try loops; 10 k fuzz test | yes | A (exec test) | `algorithm.py:154-156`; `test_budget_band_fuzz_10k_mutations` | — |
| E06/E08 | 200 generations, patience 40 as a cost cap | §3.5.4 | config + `evolve` | yes | A (exec: config parse) | both configs | — |
| E07 | λ = 16, declared untuned | Table 3.6 | config | yes | A in code / P in text | `search.lambda: 16` | Chapter clause (A9) |
| E09 | 3 seeds searching, 1 static | §3.6.2 | `seeds: [0,1,2]`; `arm_seeds` | yes | A | `experiments.py:76` | — |
| E10 | Random ×3, lowest-fitness draw | §3.5.4 | `start_chromosome` + `init_restarts: 3` | yes | A (static) | `algorithm.py:533-552` | — |
| E11 | Cross-type move; kept only if the type total changed; split reported | §3.5.4, §3.6.2 | `_cross_type_swap`; `per_type`/`init_per_type`/`attention_share_shift` | yes | A (exec test) | `algorithm.py:407-446,182-207,846-849` | — |
| E12 | Cross-type 0.3, operator 0.3, reported | Table 3.6 | `mutate`; `mutation_counts` | yes | A | `algorithm.py:479-491` | — |
| E13 | Every unsearched arm declares its operator rule; no unnamed default | §3.6.1 | arms pass their rule; **repair ignores it** | yes | **C (A2)** | `algorithm.py:298-299,235,894` | Pass the rule into `_repair`; one parameter |
| E14/D05 | Staged 16 @ 8 K → 4 @ 32 K → 1 @ 64 K on a disjoint block | §3.5.3, Alg. 2 | `evolve_staged` + `stage_tensors` exist; **grid calls `evolve`** | **no** | **N (A1)** | `algorithm.py:980`; `staged_run.py:247`; `experiments.py:81` | Wire it; block B needs `n_fitness = 192` (N1); `search_hash` moves |
| E15 | Repair to the band, operator preserved | §3.5.4 | `_repair` | yes | P (A2) | `algorithm.py:275-326` | As E13 |
| E16 | Strictly lower by > 10⁻¹² | §3.5.4 | both loops | yes | A (exec test) | `algorithm.py:609-612,709-711`; `test_housekeeping` | — |
| E17 | Dense reference cached at 8 K, streamed at 32/64 K | §3.5.2 | `KLFitness(cache=…)`, `_kl_stream` | yes | A (static) | `qwen.py:595-703` | — |
| E18/I10 | Reproducible from seed/config/hash; three hashes | §3.5.4 | `default_rng`; `build_hash`/`search_hash`/`eval_hash` | yes | P | hashes cover configs only, not code — a behavioural fix is invisible | Add a code revision to the record, or state the commit rule (N4) |

## B4. Baselines and comparators

| ID | Requirement | Ch. | Implementation | Prod? | Status | Evidence | Action / consequences |
|---|---|---|---|---|---|---|---|
| B01 | Six comparators + dense, same database/band/splits | §3.6.1 | `experiments.py` default arm list | yes | A | `experiments.py:54-55` (7 arms = 4 searching + 3 static) | 36 + 9 = 45 runs |
| B02 | Same operator scope | §3.6.1 | `operator_filter` / `fixed_operators` | yes | A | `algorithm.py:890-905` | — |
| B03 | Shared fraction → floor snap → deterministic repair; trio at one nominal allocation; declared rules preserved; fields reported | §3.6.1 | `uniform_allocation` + `_repair` | yes | **P** | snap ✓ (`algorithm.py:249-265`); repair rule ✗ (A2); fields 6/8 (A7) | Fix A2; add `uniform_initial` |
| B04 | Fixed rule = SVD attention / OBS MLP, static | Table 3.7 | `uniform_allocation("fixed_rule")` with `per_type_fixed` | yes | A | `algorithm.py:336-337,368-369` | — |
| B05 | Fixed-operator search = prune-only and SVD-only, differing only by the operator gene | §3.6.2 | `operator_filter=("prune",)`/`("svd",)`; separate `fixed_operator` strategy exists | yes | A | `algorithm.py:890-895` | `fixed_operator` is not in the grid's default list (fine; B05 says the two single-family arms are it) |
| B06 | Random feasible allocation, no selection | Table 3.7 | `random_search` = mutations of the start, best kept | yes | A | `algorithm.py:743-780` | Register wording lags (V-4) |
| B07 | Dense reference, same tokenizer/windows | — | `dense_chromosome` + `evaluate_test` dense pass | yes | A | `algorithm.py:554`; `evaluate.py:44-47` | — |
| B08 | See M09 | §3.6.3 | none | — | **N (A4)** | — | — |
| B10 | 45 compressed configurations; 3/1 seeds | §3.6.2 | grid arithmetic | yes | A (exec) | 4×3×3 + 3×3×1 | Register's 1.5B "21 runs/66 configurations" line is stale (V-3) |
| N2 | 1.5B scale check = 4 configurations | §3.6.2 | nothing encodes it | — | **N** | grid defaults = 7 arms × 3 targets × 3 seeds | Add `--scale-check` or a 1.5B arms file |

## B5. Matching and evaluation

| ID | Requirement | Ch. | Implementation | Prod? | Status | Evidence | Action / consequences |
|---|---|---|---|---|---|---|---|
| F7/M09/B08 | Anchor at the target, 0.0005·M, one fitness-blind adjustment, lowest index, per-pair record, re-evaluate, unmatched | §3.6.3 | **none**; grid's `matched` = `ptp(whole) ≤ δ` | yes | **C (A4)** | `experiments.py:148` | Implement; rename the flag now |
| V01/V02 | Test KL + WikiText-2 PPL on the same positions | §3.3.2, §3.6.4 | one streamed pass, same `[:, :-1]` tensor | yes | A (static) | `evaluate.py:27-73` | — |
| V12 | KL divided by the count it sums over; equal counts asserted | Table 3.8 | `evaluate_test` | yes | A (exec test) | `evaluate.py:48-64`; `test_housekeeping` | — |
| V13 | Whole stream at 2,048, 146 windows | §3.3.2 | config `n_test: 146`, `test_seq_len: 2048`; complete tiling `arange` | 0.5B yes / 1.5B no | P (A6) | `qwen.py:50-52,115-124`; `qwen15_probe.json` | Coverage assertion missing (S16); register says "evenly spaced" — it is a complete tiling |
| V14 | Paired bootstrap is the only arm interval | §3.6.5 | **none** | — | **N** | `evaluate.py:66-73` has no per-window output; `grep bootstrap src/` → one comment | Persist per-window vectors; add `stats.py` (N2/S1) |
| V15 | Detection floor | §3.6.5 | text | — | A in text / number wrong | see A5 | Rewrite with 0.0067 / 0.00092 |
| V19 | `dense_roundoff` not a noise floor | Table 3.8 | `KLFitness.dense_roundoff` | yes | P | `qwen.py:633`; `algorithm.main` adds it to the JSON, `experiments.py --test-finalists` does not | Add the field in the grid path (N9) |
| D09 | KL and PPL see the same tokens | §3.3.2 | assertion in `evaluate_test` | yes | A | `evaluate.py:62-63` | — |
| Friedman | "secondary omnibus check … windows as blocks" | §3.6.5 | **none**; not computable as described | — | **N** | S13 (unbalanced: 3 seeds vs 1 static; serially dependent blocks) | Drop or restate (needs approval) |
| Missing runs | Policy for a failed run | — | none; a failed run writes nothing | — | **N** | `experiments.py:77-104` | State: missing seed ⇒ "not evaluable" (S14) |

## B6. Execution, reporting and reproducibility

| ID | Requirement | Ch. | Implementation | Prod? | Status | Evidence | Action / consequences |
|---|---|---|---|---|---|---|---|
| I01/I02 | 8 GB envelope; chunked logits; streamed test; staged fitness | Table 3.9 | `evaluate_test` batching; `_kl_stream`; `cov_chunk_layers` | yes | A (static) | `qwen.py:661-688`; `evaluate.py:42-65` | — |
| I03 | Versions recorded | — | `evaluate.versions()` | yes | A | `evaluate.py:17-24` | SciPy absent (N2) |
| I05 | Module separation | — | contract/config/adapters/database/algorithm/baselines/experiments/evaluate/benchmark/staged_run | — | A | — | — |
| I06 | One record per run: config, hashes, seed, band, realised, allocation, history, timings, versions | §3.5.4 | `result_to_dict` + `meta` | yes | P | no stage record until A1; no per-window data until N2 | — |
| I08 | Slow suite before any grid launch | — | `EVOHYBRID_SLOW=1` | — | P | 16 skipped in this pass | Run it before the grid |
| I09 | Determinism stated and checked | — | `probe_10` (pre-refactor artefact) | — | U | no test in the current suite | Re-run after the rebuild (A12) |
| I10 | Three hashes; artefacts traceable | — | `config.py:93-100` | yes | P | no code revision in any hash (N4) | — |
| I13 | Orphaned-run pitfall recorded | — | docs only | — | A | register I13 | — |
| I14 | Environment caveat | — | none | — | **N (A12)** | — | Chapter row |
| Grid | 45 runs at 0.5B; 4 at 1.5B | §3.6.2 | default arms × targets × seeds = 45 | yes | A / P | `experiments.py:54-57,76` | 1.5B not encoded (N2) |

---

# Deliverable C — A1–A12 verification

| # | Status now | Evidence (re-checked) | Required correction | Tests needed | Hash / rebuild |
|---|---|---|---|---|---|
| **A1** | **Confirmed — not implemented on the production path.** Behaviour checked: it works when `staged_run.py` drives it | `experiments.py:81` → `algorithm.run` → `algorithm.py:980` `evolve(problem, fitness, …)`; `evolve_staged` called only at `staged_run.py:247`; `f61_flat8k` 0.82 h vs `f61_staged` 3.08 h (both 200 gens, `5f62dc21`) | Dispatch to `evolve_staged` when stages are supplied; unwrap `["result"]`; build the three fitness objects; **block B requires rebuilding splits with `n_fitness = 192` and re-verifying block A** (`staged_run.py:101-124`) — the grid currently uses `db.load_calibration()` (64 windows), so B does not exist on its path (N1); give `random_search` the same schedule (screen all, escalate the single best once, no steering) | A grid-level test asserting three stages and a disjoint finalist; a `random_search` staged test; one timed staged run | **`search_hash`** gains the stage settings. No build change from staging itself. Random arm's behaviour changes |
| **A2** | **Confirmed.** Behaviour checked: the leak depends on which blocks the repair raises, but the delegation is unconditional | `algorithm.py:298-299` → `_operator_for(i)` → `self.operator_rule` (`:235`) ← `cfg.search.uniform_operator_rule` (`:894`) = `"alternate"` in both configs. Synthetic 0.5B table: repair-from-dense at 30 % gives 12 `svd` blocks under a prune rule, 1 at 20 %; setting the problem rule to `prune` gives 0 — isolating the cause | `_repair(ch, operator_rule=None, per_type_fixed=None)`; `uniform_allocation` passes its rule; static arms pass theirs. Leave the config default as `alternate` for searching-arm repairs | A test per static arm: `operator_mix` contains only the declared operator after repair | **No hash changes.** Behaviour changes ⇒ record the commit in the run record (N4). Re-run the 9 static rows |
| **A3** | **Confirmed, and unfixable by re-measurement** | `2.8650365` = `probe20_20gen_hybrid.json` `history[0]`, `build_hash 9a4d0c9e`, target 0.20; `0.6256791` = `init_random_smoke.json`, `5f62dc21`, target 0.10; `14_FREEZE_GATE.md` §5 lists the 2.865 run as never-quote; `proxy` is gone from `INIT_MODES`/`OPERATOR_RULES` (`algorithm.py:34-39`) so the prior start cannot be re-run without resurrecting a retired rule | Delete both numbers; keep the direction; add the structural reason (no rule may read a stored local error) | none | Text only |
| **A4** | **Confirmed.** Behaviour checked: nothing in `src/` reads an anchor or a margin | `grep -n "anchor"` and `grep -n "0.0005"` (both return nothing); `experiments.py:148` `matched = ptp(whole) ≤ budget_band_delta` = the superseded "of each other" rule at the *band* width | New `matching.py` (anchor = `budget_whole`, margin 0.0005·M, one deterministic lowest-index single-block move by cost distance, per-pair record, unmatched, re-evaluate); rename/drop `matched` now | Unit tests on a synthetic set of realised costs (inside, just outside, unreachable); a per-pair record test | No build/search hash change; adds a post-grid analysis step |
| **A5** | **Confirmed wrong — and the earlier proposed replacement was also wrong** | §3.6.5 quotes 0.013 "on roughly 20,000 tokens" against 4×10⁻⁴ "at 65,536". Measured at the adopted protocol (`statistics_365_audit` §3, from `probe_25` per-window vectors): marginal **0.006661**, paired for two searched allocations **0.000920**; 0.012690 is the retired 40×512 value; 0.0004308 is probe_18's *one-rung fitness* population | Rewrite with the adopted-protocol pair (0.0067 / 0.0009), the retired pair labelled as such if kept, and the mechanism (independent windows and allocation gap, not token count). The 8 K figures proposed earlier in `chapter3_v4_audit` §IV are **withdrawn** — they mix the fitness split into a test-protocol claim | Re-derive both SEs after the rebuild; add the per-window persistence first | Text; no hash |
| **A6** | **Confirmed** | `qwen15_probe.json`: `n_test: 40`, no `test_seq_len`, `evaluation.test.context_len: 512`; `qwen05_probe.json`: 146 / 2048 | Set 146 / 2048 / `n_windows: 146` on the 1.5B config | A config test asserting both models' test protocol matches | **Changes the 1.5B `build_hash`** (calibration is inside it) ⇒ rebuild 1.5B after the edit |
| **A7** | **Confirmed partial** | `result_to_dict` emits `allocation_repairs`, `uniform_rho`, `per_type`, `init_per_type` (`algorithm.py:841-849`); no initial allocation; `baselines.py:_row` emits none of them | Record the snapped chromosome's rung histogram as `uniform_initial`; print the repair count in `baselines.py` too | A serialization test | Result JSON only |
| **A8** | **Confirmed absent** | no sentence in §3.6.1/§3.7; register B09's "if this changes" expects one | One clause: DP allocator considered, not run, because it assumes additivity the search does not rely on and would need its own validation of the local ranking | none | Text |
| **A9** | **Confirmed partial** | Table 3.6 cites Sieberling/Tang; no statement that λ was not tuned | One clause in Table 3.6's basis cell | none | Text |
| **A10** | **Confirmed** | 246,981/114,688 = 2.1535 at 0.5B; 771,785/393,216 = 1.9628 at 1.5B; §3.6.3 names neither | Name the model or give both | none | Text |
| **A11** | **Confirmed** | §3.3.3 "no stability gain"; G6 records residuals 2.8–15.5 % lower at 2,048 but mixed doubling drift, worse for the failing space | Qualify: no gain *on the drift criterion* | none | Text |
| **A12** | **Split in two** | (i) I14's environment caveat is safe to state now — there is no CI, no container, versions are in the record (`evaluate.py:17-24`). (ii) Build determinism is **not** verified on any current hash: `probe_10` predates the refactor and no test asserts it | Add the environment row; state determinism only after re-running the two-build check post-rebuild | A two-build byte-identity test (or the probe re-run) | Rebuild-dependent for (ii) only |

---

# Deliverable D — Additional findings (beyond A1–A12)

| # | Finding | Conflicts with | Kind | Validity impact | Hash / rebuild | Smallest fix |
|---|---|---|---|---|---|---|
| **N1** | **The finalist block does not exist under the configured `n_fitness = 64`.** `stage_tensors` splits `fitness[:64]` / `fitness[64:]`; block B is only created when the runner rebuilds splits with `n_fitness = 192` and verifies block A (`fitness_blocks`, `staged_run.py:101-124`). `experiments.py` uses `db.load_calibration()` only, so wiring A1 by calling `evolve_staged` alone would fail with "stage finalist: 0 tokens available" | E14/D05 (finalist on a disjoint block) | missing integration | Blocks A1 correctly done; a naive wiring fails loudly (good) | none | Reuse `fitness_blocks` in the grid; keep its block-A identity and disjointness guards |
| **N2** | **No per-window evaluation output, no bootstrap, no SciPy.** `evaluate_test` returns aggregates; `pyproject.toml` has no `scipy`; §3.6.5 promises 10,000 resamples and "NumPy and SciPy" | V14, §3.6.5 | missing implementation | The decision rule cannot be computed from the run records | `eval_hash` covers `raw["evaluation"]` only ⇒ no rebuild | Persist `per_window_kl/nll` (sum over `[:, :-1]`), add `stats.py`, add an `analysis` extra; close freeze card 6.4 |
| **N3** | **Freeze board contradicts the chapter**: card 6.4 still reads "deferred, optional, no gate depends on it" while §3.6.5 makes the paired interval the gate | V14 | register drift | A reviewer comparing the two documents finds the rule declared optional | none | Close 6.4 (or defuse the rule) — the statistics audit says the same |
| **N4** | **No hash covers code behaviour.** `build_hash` includes `BUILD_CODE_VERSION`; `search_hash`/`eval_hash` hash the config dicts only. A repair fix (A2) or staged wiring (A1) changes results with no hash change | E18, I10 | reproducibility gap | Run records cannot prove which code produced them | behavioural | Either add a `SEARCH_CODE_VERSION` to `search_hash` (register change) or require the commit id in every run record — the cheaper, non-breaking option is the latter |
| **N5** | **Friedman is not computable as written** — the design has 3 seeds for searching arms and 1 for static, so "one value per arm per block" does not exist; §3.6.5's "windows as blocks" also assumes independent blocks (acf₁ ≈ 0.47) | §3.6.5, B10 | unimplementable clause | A *p*-value would be computable but not interpretable | none | Drop, or keep descriptive with one stated allocation per arm — approval item |
| **N6** | **No missing-run policy.** A failed run writes nothing (`experiments.py:77-104`); the "every seed must exclude zero" rule is undefined for a missing seed | R05 | undefined behaviour | A dropped seed silently becomes a 2-seed claim | none | State: missing seed ⇒ comparator "not evaluable" at that budget; never impute |
| **N7** | **Validation accepts a withdrawn budget and a retired arm.** `targets` are checked only against the envelope, so 0.40 passes; `strategy` accepts `"uniform"`, which E13 retired as unreportable | M07, E13 | configuration laxity | A typo'd or stale config can run a design the register dropped | none | Hard-check `targets ⊆ {0.1,0.2,0.3}`; remove `uniform` from `STRATEGIES`/validation or map it to an explicit static rule |
| **N8** | **Covariance is the mean, not the sum the chapter writes** (`h / counts`, `qwen.py:292`; Alg. 1 l. 3 says Σ). Harmless: every consumer is scale-invariant (damping is relative, saliency ordering, compensation, whitening) | §3.4.2, Eq. 3.4 | documentation | None — same operators, same order | none (would not change the build) | Say "mean" in the chapter, or note the normalisation |
| **N9** | **Reporting gaps in the baseline table**: `baselines.py:_row` omits `allocation_repairs`, `uniform_rho`, `uniform_initial`; `evaluate_test` carries no `dense_roundoff` (only `algorithm.main` adds it), so `experiments.py --test-finalists` writes a test block without it | B03, V19 | reporting omission | A table built from `baselines.py` cannot show the repair count the chapter promises | JSON only | Add the three fields to `_row`; add `dense_roundoff` in the grid's test path |

Checked and **not** findings (so they are not re-opened): E04's `pairing_ok` gate is implemented; OBS
compensation is exact (Schur downdate, `database.py:131-140`); the SVD factor split matches Eq. 3.7; the
1.5B config's stale `note` field ("deepest rung keeps 4") is inert metadata — the rungs are correct at
10 removals; `init_per_type` for static arms equals the final split, which the code comment states and which
makes `attention_share_shift = 0` the intended check, not a bug.

---

# Deliverable E — Dependency-aware implementation plan

**Hash impact of each change**

| Change | build_hash | search_hash | eval_hash | Runtime only | JSON only |
|---|---|---|---|---|---|
| A2 repair rule | — | — | — | ✓ | — |
| A6 1.5B test protocol | **changes 1.5B** | — | ✓ (evaluation dict) | — | — |
| A1 staged wiring + random schedule | — | **changes** (stage settings, random protocol) | — | ✓ | ✓ (stage record) |
| A4 matching module | — | — | — | post-grid step | ✓ (per-pair record) |
| A7 `uniform_initial` / `_row` fields | — | — | — | — | ✓ |
| N2 per-window + `stats.py` | — | — | — | ✓ | ✓ |
| N4 commit id in the record | — | — | — | — | ✓ (or a new code version field) |
| Chapter edits | — | — | — | — | — |

**Order (corrected from the proposed sequence)**

1. **A2 + N7 + A6** — all three are small, and two of them must precede a build to avoid a second rebuild.
   A2: one parameter through `_repair` + a per-arm test. N7: tighten validation (do it *before* A6 so the
   edited configs are checked by the stricter rule). A6: the 1.5B config edits. **Freeze a commit here** —
   A2 changes behaviour invisibly, and N4 says the record must carry the commit.
2. **Rebuild 0.5B** (~16 min) and **1.5B** (~27 min) at the new hashes. Nothing else depends on them, but
   every later artefact does.
3. **A1 + N1 + the random schedule.** Move `stage_tensors`/`fitness_blocks` to a shared module, dispatch in
   `algorithm.run`, extend `random_search`. Add the grid-level stage test. `search_hash` moves here, so this
   must land before the *search* hash is finalised.
4. **N2 + N3** — per-window persistence, `stats.py`, `analysis` extra, close freeze card 6.4. Independent of
   A1 but required before any interval is printed.
5. **A4** — the matching module and per-pair records; rename the grid's `matched` flag in the same commit so
   no file can be mistaken for the frozen rule.
6. **A7/N9** — the recorded fields (`uniform_initial`, `allocation_repairs`/`uniform_rho` in `baselines.py`,
   `dense_roundoff` in the grid's test path).
7. **Timed staged run** (one run, ~3.1 h) to re-certify the 111 h estimate under the wired schedule, and
   `EVOHYBRID_SLOW=1` to re-run the 16 real-checkpoint gates on the new database.
8. **Grid** (45 runs) → matching pass (A4) → intervals (N2).
9. **Re-derivations** (Deliverable F), then **chapter** (Deliverable G) and the docx rebuild.

Two ordering points the proposed sequence had wrong or missing: **A6 must precede the 1.5B rebuild** (it
changes that build hash), and **A1's dependency is not `evolve_staged` but `fitness_blocks`** — the finalist
block is created by rebuilding the split, so the grid needs that path, not just a dispatch (N1). Also, N2
does not block the grid (it changes no hash and can run off the saved per-window vectors if they are
persisted), but it does block the statistics, so it may proceed in parallel with step 3 provided the
persistence lands before the grid writes its finalists.

---

# Deliverable F — Experimental re-derivation checklist

**Must be re-run or re-measured after the rebuild / after A1**

| # | Claim | Where it is used | Why it must be re-derived | Cost |
|---|---|---|---|---|
| F1 | One-rung KL ≈ 0.0015 nats; stage accuracy 80 / 93 / 100 % | §3.5.3, Table 3.6 | Measured on the pre-F6 ladder; a rung is a different step now | read off one staged run, or a probe-18 repeat |
| F2 | "The parent-versus-finalist decision is made on data the screening stage never saw" | §3.5.3, Alg. 2 l. 16 | Only true once A1 lands; the current grid never reaches a finalist stage | one staged run (evidence in the record) |
| F3 | 3.08 h per 200-generation staged run ⇒ 111 h for 36 runs | §3.6.2 | Measured under the pre-E11 mutation set and pre-F6 database | one timed run after A1 |
| F4 | Dense test PPL 13.08 at 2,048 | §3.6.4 (evaluation anchor) | The anchor must be reproduced on the new test split and hash before any compressed PPL is read | ~1 min |
| F5 | Calibration drift 11/12 spaces, 0.19–2.33 %, `L23` 7.0 % | §3.3.3 | Same windows, so expected to survive; must be re-quoted from the new build | probe 19 repeat (~5 min) |
| F6 | Local error ranks prune ahead / KL ranks SVD ahead | §3.4.6 | Depends on the candidate set, which the ladder changed | `probe_22` on the new database |
| F7 | F7 §8 five checks: staircase, pairing residual, margin reachability, GCD, repair counts | §3.6.1, §3.6.3 | Measured on `dd101fe7` (pre-F6); the register says "must be re-measured after the rebuild" | arithmetic on the manifest + 3 static rows |
| F8 | Marginal SE 0.006661, paired SE 0.000920, block-bootstrap inflation | §3.6.5 | Variances transfer, absolutes do not; re-measure on the rebuilt arm set | `probe_statistics_365` re-run |
| F9 | Build determinism (two builds byte-identical) | I09, §3.4.6 | `probe_10` predates the refactor; no test asserts it now | one double build (~32 min) |
| F10 | Realised-MAC residuals of every arm against the 10/20/30 anchors | §3.6.3 table | No run exists at the new hashes; B08's adjustment must be applied to measured arms | after the grid |

**Correctable by text alone — do not re-run**

| # | Claim | Correction |
|---|---|---|
| T1 | A3's `2.865 / 0.626` | delete; the prior rule no longer exists in code |
| T2 | A5's SE pair | use the measured adopted-protocol pair (0.0067 / 0.0009) |
| T3 | A10's 2.15 head steps | 2.15 at 0.5B, 1.96 at 1.5B — name the model |
| T4 | A11's "no stability gain" | qualify to the drift criterion |
| T5 | A9's λ basis | add "inherited, untuned" |
| T6 | A8's DP clause | add the considered-not-run sentence |
| T7 | "evenly spaced test windows" | it is a complete tiling (`arange`) — say so |
| T8 | "H = Σ xx^T" | it is the mean; either wording or code, not both |
| T9 | 10,000 resamples | keep, but record the bootstrap seed and pin the count |

**Never re-quote** (withdrawn, and no code path can reproduce them): `2.865 / 0.567 / 1.327 / 0.493`,
all-SVD PPL 327.0 / 298,139, "prune dominates SVD", the 42- and 55-run counts, the 40-window "whole test
split", the 54.33 / 59.20 % envelopes, "SVD-LLM (W) is an ablation so prune's win measures strength".

---

# Deliverable G — Chapter 3 revision checklist

Text only; no restructuring. Locators are searchable substrings in the v4 markdown/docx.

| # | Location | Existing claim | Correction | Evidence |
|---|---|---|---|---|
| G1 | §3.5.4 "began at KL 2.865" | prior start 2.865 vs random 0.626 | delete both numbers; "a start steered by a local-error prior was measured and withdrawn; no rule may read a stored local error (Section 3.4.6), so the option no longer exists"; the direction survives | A3; `14_FREEZE_GATE` §5; `algorithm.py:34-39` |
| G2 | §3.6.5 "roughly 20,000 tokens is about 0.013 KL" | marginal 0.013 vs paired 4×10⁻⁴ at 64 K | "at the adopted 146 × 2,048 protocol the marginal standard error is 6.7×10⁻³ and the paired standard error for two searched allocations is 9.2×10⁻⁴; the retired 40 × 512 protocol gave 0.0127. Precision is set by the number of independent windows and the size of the allocation gap, not by the token count." | `statistics_365_audit` §3; `probe_25` per-window vectors |
| G3 | §3.6.5 "resampled 10,000 times" | no seed, no accuracy | add "with a recorded seed" and the ±1 % accuracy | S7/S8 |
| G4 | §3.6.5 "a Friedman (1937) test is computed" | not computable as written | drop, or "reported descriptively on one stated allocation per arm" — **approval item** | S13 |
| G5 | §3.6.5 decision rule | "for each of the three seeds" with no power statement | add one clause: this is an allocation-robustness requirement, deliberately conservative (power p…p³) | S11 |
| G6 | §3.6.5 "computed in Python with NumPy and SciPy" | SciPy absent | "NumPy" until the analysis extra lands; then name it and the module | N2 |
| G7 | §3.6.3 "2.15 single-block query-head steps" | 0.5B value unqualified | "2.15 on the 0.5B ladder (1.96 on 1.5B)" | 246,981/114,688; 771,785/393,216 |
| G8 | §3.6.3 anchor paragraph | correct, but the register calls the anchor a "midpoint" | no chapter change; register row to follow | V-2 |
| G9 | §3.6.1 "the number of blocks the repair moved" | fields 6 of 8 | "their initial and final allocations, …" | A7, F7 §1 |
| G10 | §3.6.1 after the same-scope sentence | no DP clause | add "an additive dynamic-programming allocator was considered and not run: it assumes additivity the search does not rely on, and it would need its own validation of the local ranking" | B09 |
| G11 | Table 3.6 "Offspring per generation λ / 16" | no "untuned" statement | basis: "…inherited practice; λ was not tuned here and no sensitivity claim is made" | E07 |
| G12 | §3.3.3 "showed no stability gain" | over-broad | "showed no gain on the drift criterion (the 2,048-token residuals were lower, but the doubling drift was not improved)" | G6 in `14_FREEZE_GATE` |
| G13 | Table 3.9 last rows | no environment row | add "Reproduction is 'these commands on this machine'; there is no CI or container, and software versions are written into each run record" | I14; `evaluate.py:17-24` |
| G14 | §3.4.6 verification list | determinism unstated | add "two consecutive builds of one configuration are byte-identical" **only after F9 passes** | I09; `probe_10` |
| G15 | §3.3.2 "whole stream" | correct; register says "evenly spaced" | no chapter change; fix the register's word | `qwen.py:50-52,115` |
| G16 | Algorithm 1 l. 3 "accumulate H ← Σ x xᵀ" | code stores the mean | "accumulate the mean input covariance H ← (1/N) Σ x xᵀ" (or leave and note the scale-invariance) | N8 |
| G17 | §3.6.4 "Search fitness / Final-stage fitness on the finalist block" | true only after A1 | no change if A1 lands; otherwise it must read "screening-stage fitness" | A1 |
| G18 | §3.6.2 "45 compressed configurations … 49 in total" | correct for 0.5B + the 4-configuration scale check | no change; but the scale check is not encoded in any runner (N2) — name the flags in the working report, not the chapter | `experiments.py:54-57` |

**Not chapter changes** (register or code): C52's row (V-1), M09/B08's "midpoint" (V-2), B10's 1.5B 21-run
line and 56.7 h cost (V-3), B06's random-arm wording (V-4), `_repair`'s 0.42 pp docstring (V-5), E13's
"the configs set `fixed_rule`" (which would bias searching-arm repairs — amend the row, keep `alternate`),
V13's "evenly spaced", and N7's validation laxity.

---

## What is *not* claimed here

No compressed model was evaluated in this pass; there is no hybrid run at any budget on any current hash, and
no database on disk is loadable. The OBS/SVD *build* path and the attention forward path were confirmed by
reading and by the unit tests that can run without a checkpoint, not by executing a build. The 16 slow tests
(the D1 real-checkpoint gates) were skipped and must be run with `EVOHYBRID_SLOW=1` before the grid. Nothing
in this document authorises a claim about quality, and none of the A-findings' fixes has been applied.
