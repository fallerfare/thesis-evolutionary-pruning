# Initialization fairness of the searching arms — static + init-only audit

**Date:** 2026-12-20
**Object:** whether the five searching arms of the grid (`hybrid`, `prune`, `svd`,
`fixed_operator`/`fixed_rule`, `random`) start from an initialization that is comparable, and whether
the fixed-rule-initialised hybrid ablation (`hybrid_fixed_init`) can be treated as a fairness
comparator.
**Code audited:** `df6303a` (`SEARCH_CODE_VERSION 4`); F1 fixed after the audit in
`SEARCH_CODE_VERSION 5` (probe output regenerated under v5; the seed-0 v4 records remain pre-fix);
`src/evohybrid/algorithm.py`,
`src/evohybrid/experiments.py`. **Database:** `outputs/databases/qwen05_probe_v4`
(`build_hash 1c7c0d02…`, 48 blocks, 0.5B dims). **Config:** `configs/qwen05_probe.json`
(`search.init = random`, `init_restarts = 3`).
**Reproduction:** CPU only, no GPU, no model, no evolutionary search:
`docs/audit/probes/probe_init_fairness_2026-12-20.py` →
`docs/audit/probes/out/probe_init_fairness_2026-12-20.json`.
The probe runs the production `SearchProblem`, `adopt_allocation` and `run(generations=0)` paths on
the synthetic `FineDB` (3 targets × 3 seeds) and on the real `qwen05_probe_v4` manifest (10/20/30 % ×
3 seeds), with deterministic mocked fitness functions that count calls.
**Existing records read:** `outputs/results/audit_fixedop_v4_t020_s0/{hybrid,fixed_operator}_t0.20_s0.json`
and `outputs/results/ablation_hybrid_fixed_init_t020/hybrid_fixed_init_t0.20_s0.json`.

**Method boundary.** Initialization fairness here means *how the starts are constructed*: whether
arms are given the same starting allocation, where they differ by design, and whether the recorded
starts agree with the code. It is established by static code inspection, initialization-only
execution, mocked-fitness runs that stop at generation 0, and existing experiment records. **No
evolutionary search was run, and none is needed for this question.** Whether one initialization
protocol leads to better *search results* than another is a separate research question (§5); a full
search comparison is not initialization-fairness evidence.

---

## 1. Verdict

| Question | Answer | Confidence |
|---|---|---|
| Do all five searching arms get the same starting rung vector per (target, seed) in the grid? | **Yes, by construction and by probe — with one expected-cell exception at 20 %, seed 2**, where the shared start falls outside the band after operator projection and a one-rung repair is applied. As the code stands, four arms (`hybrid`, `prune`, `fixed_operator`, `random`) are repaired and `svd` keeps the shared rungs; after the proposed F1 fix, two arms (`prune`, `fixed_operator`) still need the repair. | Verified on real v4 DB, all 9 planned (target, seed) cells |
| Are the recorded v4 seed-0 starts the "shared" starts the grid intends? | **Yes**: `hybrid` and `fixed_operator` records both carry `init="shared"`, `shared_start=True`, `init_restarts=1`, identical attention MACs (26,836,992), `start_repair_moves=0`; their total block MACs differ by 16,896 (operator projection of the same rungs). | Existing records |
| Is `fixed_operator` given the same random ×3 start as the other searching arms? | **Yes** (S4 fixed): the grid draws one shared start per (target, seed) and passes it to every searching arm except the ablation; `fixed_operator` calls `adopt_allocation(shared_start)` and re-expresses the shared rungs in its pinned attention-SVD / MLP-prune operators. | `experiments.py:156-170`, `algorithm.py:1289-1304, 1372-1378`; probe |
| Does the shared start use the screening fitness (`random ×3`, E10)? | **The rung vector yes**: `start_chromosome(rng, fitness)` pays exactly 3 screening evaluations once per (target, seed) and the chosen chromosome is reused across arms. **The operator map no**: see §2.1 — `adopt_allocation` currently discards the reference operators for every arm, including `hybrid`/`random`. | Probe: `shared_calls_are_3=true`; `ops_equal_shared=false` in all cells |
| Are static arms (`uniform_prune`, `uniform_svd`) initialized fairly? | They have no shared start: `uniform_allocation(rule)` is deterministic and feasible; recorded separately from the searching arms. | `algorithm.py:1355-1370` |
| Is the fixed-rule-init ablation a fair initialization comparator? | **No, by design.** `hybrid_fixed_init` is excluded from the shared start, forces `shared_start=None`, `init_mode="fixed"`, deterministic across seeds, and starts at a different rung vector (L1 107–160 of 48 rungs vs the shared start). It is a sensitivity ablation for a separate question. | `algorithm.py:1290-1293, 1250-1257`; probe |
| Did we run any evolutionary search to answer this? | **No.** | This audit |

---

## 2. Findings

| # | Severity | Finding | Evidence / locator | Remedy |
|---|---|---|---|---|
| **F1** | **High (code defect, FIXED in `SEARCH_CODE_VERSION 5`)** | **`adopt_allocation` treats a dense block's operator code 0 as "not allowed", so it rewrites every compressed-block operator to the arm's rule even when the reference operators would have been usable.** `allowed[i]` contains only `prune`/`svd` entries; a reference chromosome has 8 dense blocks at 0.5B, so `keep = all(op in self.allowed[i])` is always `False`. Consequence: the shared start is a shared **rung vector only**; the operator map is re-assigned by each arm's rule for everyone — including `hybrid` and `random`, whose "operators" become the deterministic `alternate` rule instead of the drawn reference operators. The screening fitness that selected the rung vector (E10 random ×3) was measured on a chromosome whose operators are then discarded. This is also a live fairness consequence: at 20 %, seed 2, the rewrite moves the shared start from cost 392,716,032 (inside band 392,699,165–395,168,972) to 392,693,760 (5,405 MACs below the lower bound), triggering a one-rung repair for `hybrid`, `prune`, `fixed_operator` and `random`. | Static: `algorithm.py:679-684` (`keep = all(int(op) in self.allowed[i] …)`), `allowed` built at `algorithm.py:125-133`, `_operator_for` at 684. Probe: real_v4 targets: `ops_equal_shared=false` for every arm in all 9 cells; `0.20/2` pre-repair costs 392,693,760 (hybrid/random), 392,663,040 (prune/fixed_operator), 392,706,432 (svd) vs band lo 392,699,165. | **Fixed in this change** (`SEARCH_CODE_VERSION 5`): `keep = all((out.rungs[i] == 0 and int(out.ops[i]) == DENSE) or (out.rungs[i] > 0 and int(out.ops[i]) in self.allowed[i]) for i in range(self.N))`; unit test `test_shared_start_keeps_reference_operators_when_dense_blocks_present` added; post-fix probe: `hybrid`/`random` keep the reference operators and all arms keep the shared rungs except `prune`/`fixed_operator` at 20 % seed 2 (one-rung repair). The seed-0 `audit_fixedop_v4_t020_s0` records were produced on the old path (`search_code_version` 4) and are not directly comparable on start operators; rerun the seed-0 pair if a like-for-like baseline is required. |
| **F2** | **Medium** | **Shared rungs are not always identical starts after operator projection.** Independently of F1, operator projection at the same rung changes counted MACs (attention is MAC-matched across arms; MLP prune vs SVD differ). At 20 % seed 2, after the F1 fix `prune` and `fixed_operator` still fall 36,125 MACs below the band lower bound and are repaired by one rung (L1 = 1, block 3); `hybrid`, `svd` and `random` keep the shared rungs. Under the current code, the repaired set is four arms (`hybrid`, `prune`, `fixed_operator`, `random`) and `svd` keeps the shared rungs. This is the only mismatch cell of the 9 planned (target, seed) cells; the other 8 cells have all five arms at L1 = 0. | Probe: `real_v4.rung_mismatch_cells`; per-cell `cost_span_macs` (19,584–93,312 MACs typical; 1,283,328 at the 20 %/2 exception, 0.33 % of whole-model cost). | Record as an initialization exception in the grid results (per-arm `start_repair_moves` / `init_per_type`) and treat the repaired arms as starting one rung away from the shared vector. Do not remove the band repair for starts. |
| **F3** | **Medium** | **Operator projection is a small but real cost asymmetry between arms sharing one rung vector, even without repair.** Attention actual MACs are identical across arms at every cell; differences come only from MLP prune-vs-SVD at the same rung. On the real DB the relative cost span is 5.0×10⁻⁵–2.7×10⁻⁴ (typical) and 3.3×10⁻³ at the 20 %/2 cell; attention share differs by at most ~1.2×10⁻⁵ (1.2×10⁻³ pp). The seed-0 record shows the same: identical attention MACs 26,836,992, share 10.45295 % vs 10.45226 %, total 16,896 MACs apart. | Probe per-cell `cost_span_macs` / `relative_cost_span`; records `init_per_type` | Report it as a known property of projecting a shared rung vector into arm-specific operators; do not describe the starts as bit-identical allocations. |
| **F4** | **Medium** | **The fixed-rule-init ablation is not a fair start comparator and must stay out of the comparator set.** It is deterministic across seeds (`deterministic_across_seeds=true`), has `init="fixed"`, `shared_start=false`, and differs from the shared start in rungs on every real target (L1 107–160 across the 9 cells); its start attention share is 11.61 / 12.81 / 11.82 % at 10 / 20 / 30 % vs the shared starts' 7.71–15.45 %. The existing seed-0 record agrees (`init_repair_moves=3`, attention MACs 33,030,144 = 12.8128 % vs 26,836,992 = 10.4529 % shared at 20 %). | Static: `ABLATION_STRATEGIES`, `algorithm.py:1290-1293, 1250-1257`; probe `real_v4.targets[*].ablation`; `experiments.py:157` excludes `ABLATION` from `shared_start`. | Keep the ablation out of the fairness proof; its comparisons belong to the separate initialization-sensitivity question (§5). Do not run seeds 1–2 merely to establish fairness. |
| **F5** | **Low** | **The grid's shared-start consumption itself is sound.** One `default_rng([seed, 0x1F17])` draw per (target, seed); 3 screening evaluations on the hybrid reference problem; the same chromosome is passed to every searching arm; `run(generations=0)` with mocked staged fitness returns exactly the adopted start as `best`, records `init="shared"` / `shared_start=True`, and makes no mutation; adoption is deterministic across repeats; all adopted starts are feasible; operator codes stay within arm-allowed sets. | Static: `experiments.py:137-170`; `algorithm.py:1289-1399`. Probe: all synthetic and real init-only checks true (`run_best_is_start`, `run_init_is_shared`, `adoption_deterministic`, `all_adoptions_feasible`, `ops_within_allowed`). | No change to the sharing rule itself. |
| **F6** | **Low** | **Existing v4 records carry the fields the probe expects.** `hybrid` and `fixed_operator` (seed 0, 20 %): `init="shared"`, `shared_start=true`, `init_restarts=1`, `init_fitness=null`, `init_repair_moves=0`, `start_repair_moves=0`, identical attention MACs 26,836,992. `hybrid_fixed_init`: `init="fixed"`, `shared_start=false`, `init_restarts=1`, `init_repair_moves=3`, attention MACs 33,030,144. These corroborate the probe; they do not cover seeds 1–2. | Probe `existing_records`; the three JSONs named in the header | Treat the seed-0 records as the only recorded observations; do not extrapolate them to other seeds. |

### Real v4 cell table (probe, mocked screening fitness)

| target | seed | shared start attention share | shared cost | cost span across arms (MACs) | L1 rungs after F1-fix (ideal) | current code L1 > 0 arms |
|---|---:|---:|---:|---:|---|---|
| 0.10 | 0 | 10.5636 % | 442,299,008 | 33,408 | 0 | — |
| 0.10 | 1 | 7.7087 % | 442,615,936 | 34,944 | 0 | — |
| 0.10 | 2 | 9.3586 % | 442,506,240 | 39,936 | 0 | — |
| 0.20 | 0 | 10.9045 % | 392,761,728 | 26,880 | 0 | — |
| 0.20 | 1 | 9.1775 % | 393,564,544 | 19,584 | 0 | — |
| 0.20 | 2 | 10.3700 % | 392,716,032 | 1,283,328 | 1 for prune, fixed_operator | hybrid, prune, fixed_operator, random |
| 0.30 | 0 | 15.4492 % | 345,479,552 | 17,664 | 0 | — |
| 0.30 | 1 | 13.3816 % | 343,542,784 | 93,312 | 0 | — |
| 0.30 | 2 | 12.9154 % | 343,925,120 | 68,736 | 0 | — |

The attention share of a shared start varies widely by seed (7.7–15.4 %); that variation is the
point of the random ×3 start and is carried identically (same rungs) into every searching arm.

---

## 3. What each evidence class established

| Evidence | What it checked | Result |
|---|---|---|
| **Static code inspection** | `experiments.py` shared-start construction; `algorithm.run` wrapping; `adopt_allocation` rewrite/repair; `start_chromosome` ×3 screening; `ABLATION` exclusion; static-arm path | Sharing rule is one draw per (target, seed), reused across all searching arms; `fixed_operator` is projected onto the shared rungs; the ablation is deliberately excluded; **but** `adopt_allocation`'s `keep` test mis-handles dense blocks (F1) |
| **Initialization-only execution + mocked fitness** | `start_chromosome` → `adopt_allocation` on 3 targets × 3 seeds (real v4 DB and synthetic fixture); `algorithm.run(..., stage_fns=[mock, mock], generations=0)` for all five searching arms + ablation; call counts | 3 screening calls once per (target, seed); runs stop at generation 0 with `best == start`; all adopts feasible and deterministic; rungs identical across arms 8/9 on real DB (one repair exception, F2); operator equality fails everywhere (F1) |
| **Existing experiment records** | `audit_fixedop_v4_t020_s0` and `ablation_hybrid_fixed_init_t020` JSONs | Confirm the recorded init fields, shared start for `fixed_operator` and `hybrid`, start repair 0 at 20 % seed 0, and the ablation's distinct fixed start |
| **Not used (and not needed here)** | Full evolutionary searches; seeds 1–2 of the fixed-init ablation; any model forward pass | — |

---

## 4. Recommendation for the grid before it runs

1. **F1 is fixed in `adopt_allocation`** (dense-safe `keep` condition, test added, `SEARCH_CODE_VERSION 5`).
   Note in the grid report that the seed-0 v4 records (`audit_fixedop_v4_t020_s0`) were produced
   under the pre-fix path. Rerun the seed-0 pair only if a directly comparable seed-0 baseline is
   required (the fix changes the hybrid/random start operators, not the rungs).
2. **Keep the band repair**; record `start_repair_moves` / `init_per_type` per arm so the 20 %
   seed-2 exception is visible. Consider reporting L1-from-shared rungs at start per arm if a table
   claims "same start".
3. **Leave the sharing rule and the ablation separation as they are.** Do not add a fixed-init
   arm or run seeds 1–2 of the ablation as fairness evidence.
4. **Do not report the starts as identical allocations.** Say they share a rung vector per
   (target, seed), operators are arm-specific projections, and one planned cell needs a one-rung
   repair for two arms (after the fix; four under the pre-fix code).

---

## 5. Scope boundary: initialization protocol *performance* is a separate research question

- **Question answered here (design/fairness):** are the searching arms initialized on a common,
  inspectable footing, and does the code do what the design says? Evidence: static inspection,
  init-only execution, mocked fitness, existing records. No evolutionary search needed.
- **Separate question (not an initialization-fairness check):** whether the *choice of
  initialization protocol* (random ×3, fixed rule, uniform, proxy) produces different **search
  performance** (fitness, test KL, final allocation) for the hybrid arm. That is an ablation /
  treatment comparison, not a prerequisite for trusting the comparator arms' starts.
- **Current treatment:** `hybrid_fixed_init` (A07) is the first descriptive cell of that separate
  question. Its seed-0 result at 20 % (fitness 0.358275 vs 0.3480; test KL 0.353025 vs 0.346441;
  one compressed block deviating from the rule) is recorded in
  `fixed_init_hybrid_ablation_results_2026-12-20.md`; seeds 1–2 were stopped and are **not**
  required for initialization fairness. Do not cite that ablation as proof that the starts are or
  are not fair, and do not use it for the R12 "rediscovery" claim.
- **If that question is ever opened as a study:** define the protocols as treatments on the same
  database/config/budget/seeds, pair each protocol's seeds on the same test windows, keep the
  comparator set frozen, and pre-register the seeds/budgets. That work is separate from this
  audit.

---

## 6. Applied code patch (`SEARCH_CODE_VERSION 5`)

```diff
--- a/src/evohybrid/algorithm.py
+++ b/src/evohybrid/algorithm.py
@@ -679,7 +679,9 @@ class SearchProblem:
         out = reference.copy()
-        keep = all(int(op) in self.allowed[i] for i, op in enumerate(out.ops))
+        keep = all((out.rungs[i] == 0 and int(out.ops[i]) == DENSE)
+                   or (out.rungs[i] > 0 and int(out.ops[i]) in self.allowed[i])
+                   for i in range(self.N))
         if not keep:
```

Applied with this condition (plus the dense-block unit test and `SEARCH_CODE_VERSION 5`): the
synthetic fixture and the real v4 database keep the reference operators on `hybrid`/`random` and
reproject only `prune`/`svd`/`fixed_operator` (as intended by the docstring: "an operator that this
arm cannot use is replaced by the arm's declared rule"). The 20 % seed-2 exception shrinks from four
repaired arms to two (`prune`, `fixed_operator`).
