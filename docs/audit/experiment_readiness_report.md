# Experiment readiness report — 2026-12-14

**Verdict: READY WITH NON-BLOCKING LIMITATIONS** — the 0.5B grid and the 49-configuration matrix both have
current databases and a conforming runner. Two non-blocking items remain: the timed 200-generation staged run
(certifies the 111 h estimate, changes no result) and the two-build determinism check. The full matrix was
**not launched**, by instruction.

| Gate | State | Evidence |
|---|---|---|
| Blocking code findings resolved | **Yes** — A1, A2, A4, A6, A7, N1, N4, N7 | see `remediation_report.md` §1; 117 fast tests pass |
| Databases are current | **Yes — both geometries** | 0.5B: `outputs/databases/qwen05_probe_v4`, format 3, `build_hash 1c7c0d02…`, 48 blocks, 3.79 GB. 1.5B: `outputs/databases/qwen15_probe_v4`, format 3, `build_hash a7e8ad76…`, 56 blocks, 13.47 GB (predicted 13.470 / written 13.470), attention pairing delta **0** at all 10 rungs, MLP residuals **768–15,360** MACs (≤0.037 % of a block), block errors measured (45 KB). Both built at commit `efe6fdc…`. |
| Production staged search works | **Yes (smoke)** | `experiments.py` on the rebuilt database: stage construction, 2 generations staged, static arm, test evaluation, serialization — see §3 |
| Baselines preserve their declared rules | **Yes** | `test_static_arm_keeps_its_operator_rule_through_repair`, `test_repair_raising_out_of_dense_takes_the_arms_rule`, `test_fixed_rule_arm_keeps_its_per_type_assignment` |
| F7 matching works | **Plan-side yes; adjustment re-evaluation not yet run on real arms** | `matching.py` + 4 tests; the post-grid CLI runs on saved records, `--reevaluate` re-measures the adjusted chromosome |
| Statistical outputs can be generated | **No — out of scope** | the statistical audit owns per-window persistence, the bootstrap and the decision rule |
| Provenance recorded | **Yes** | `provenance` block in every run record and in the build manifest |
| Chapter 3 describes the implementation | **Yes for the in-scope items**; §3.6.5 untouched by instruction | chapter edits §5 of the remediation report |
| Remaining approval items | see §4 | |

## 2. What still stands between this state and the matrix

1. **Timed 200-generation staged run** (~3.1 h, machine alone) — certifies the 111 h grid estimate under the
   current `search_hash`. The 3.08 h measurement it replaces predates the E11 mutation set. Not a
   correctness gate: it changes a calendar, not a result.
2. **Two-build determinism check** (~2 × 40 min) — the claim A12/I09 is allowed to make only after it passes.

## 3. Production smoke test

`experiments.py` on the rebuilt database, 2 generations, target 0.20, one searching arm and one static arm:

| Item | Result |
|---|---|
| Staged dispatch | `staged: true`; stages 8,192 / 32,768 / 65,536 tokens, survivors [4, 1], finalist block disjoint, `n_evals_per_stage [33, 8, 3]`, 2 stage records |
| Searching arm | realised 20.461 % whole-model; test KL 0.9902, PPL 33.99 at 146 × 2,048 |
| Dense anchor (F4) | **13.0763** — the chapter's 13.08 reproduced on the rebuilt split |
| Static arm | one evaluation; mix **prune 47 / dense 1 / SVD 0** after 3 repair moves (the declared rule survived); `uniform_initial` histogram recorded (initial 21.036 % → final 20.252 %) |
| Failure handling | `n_failed: 0`; the failure path is covered by a test |
| Provenance | commit `efe6fdc…`, dirty `true`, worktree hash recorded |
| F7 on the smoke records | 2 plans, 1 pair, both arms outside the 0.05 pp margin, one adjustment each, **unmatched** and `claim_allowed: false` — the procedure refuses the comparison rather than manufacturing one |

## 4. Approval items (isolated, not decided here)

| Item | Why it needs approval |
|---|---|
| Random arm's staged protocol (screen every child, escalate the single best once, no steering) | B01 fixes population, generations and band but does not name the random arm's fidelity schedule; the chapter says "same evaluation schedule". Implemented as the only protocol that keeps the arm no-selection *and* reports it at the finalist fidelity. |
| `search_hash` does not cover code | provenance is recorded instead (N4). A `SEARCH_CODE_VERSION` inside the hash would be the stronger form but changes a frozen identifier. |
| N6's "comparator not evaluable" wording | a statistical decision rule — the statistical audit's. |
| A5, N2, N3, N5, §3.6.5 | the statistical audit's, by instruction. Note: that session's proposed §3.6.5 is already in the chapter markdown and therefore in the rebuilt docx/PDF — see `remediation_report.md` §6.5. |

## 5. Exact commands for the next stage

```bash
# 1.5B database (after the config change; build_hash a7e8ad76…)
./.venv/Scripts/python.exe -m evohybrid.database build \
    --config configs/qwen15_probe.json --out outputs/databases/qwen15_probe_v4
./.venv/Scripts/python.exe -m evohybrid.database annotate \
    --config configs/qwen15_probe.json --db outputs/databases/qwen15_probe_v4

# real-checkpoint gates on the rebuilt 0.5B database
EVOHYBRID_SLOW=1 ./.venv/Scripts/python.exe -m pytest -q

# timed staged certification run (≈3.1 h, machine alone)
./.venv/Scripts/python.exe -m evohybrid.experiments \
    --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v4 \
    --arms hybrid --targets 0.2 --seeds 0 --out-dir outputs/results/timing_v4

# the 45-run grid (NOT launched in this session)
./.venv/Scripts/python.exe -m evohybrid.experiments \
    --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v4 \
    --out-dir outputs/results/grid_v4 --test-finalists

# F7 matching over the grid, then re-measure the adjusted cells
./.venv/Scripts/python.exe -m evohybrid.matching \
    --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v4 \
    --results outputs/results/grid_v4 --out outputs/results/grid_v4/matching.json
```
