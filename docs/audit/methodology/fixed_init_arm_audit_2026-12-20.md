# Proposed fixed-operator-initialised hybrid arm — implications audit

**Date:** 2026-12-20
**Object:** a proposed additional condition: EvoHybrid search whose initial parent is the
fixed rule (attention SVD / MLP OBS-prune, shared-level initialization with budget repair)
instead of the random ×3 parent, with **all three** mutation types still active (level switch,
cross-type move, operator switch). The requester contrasts it with the `fixed_operator` search
baseline, which pins the operators and therefore has no operator switch.
**Register audited against:** `AGENTS.md` (alignment-v2), `docs/vault/CONTRACT.md` §IV.E,
the decision matrix (`B01`, `B04`, `B06`, `B10`, `E10`, `12_ABLATIONS` A02/A03/A07,
`14_FREEZE_GATE`), the statistics audit (`statistics_365_direction_audit_2026-12-14.md` §VIII),
and the source at `3399922` (`src/evohybrid/algorithm.py`, `src/evohybrid/experiments.py`,
`tests/test_run_fairness.py`).
**Reproduction:** CPU probe only, no GPU and no model:
`docs/audit/probes/probe_fixed_init_arm_2026-12-20.py`; output in
`docs/audit/probes/out/probe_fixed_init_arm_2026-12-20.json`. It drives the production
`SearchProblem` on the synthetic `FineDB` at two targets.
**Timing evidence read:** `outputs/results/audit_fixedop_v4_t020_s0/hybrid_t0.20_s0.json`
(search 10,869.1 s = 3.019 h, 4,202 unique evals, peak VRAM 5.83 GB, build `1c7c0d02…`,
search hash `6e24924f…`, code v4) and the retimed chapter record
`outputs/results/f61_staged_retimed_t020_s0.json` (11,248.6 s = 3.1246 h, peak VRAM 9.30 GB).
The `fixed_operator` half of the first grid directory was still running at the time of the
audit; its timing is not used here.

**Not checked:** any model-dependent fitness effect of the proposed arm (it was not run);
the 1.5B per-run figure (scaled from the 0.5B measurement by the counted-MAC ratio 3.1249,
not measured); draft chapters other than Ch. 3.

---

## 1. Verdict

| Question | Answer |
|---|---|
| Is the new arm a clean one-factor contrast against the current `fixed_operator` baseline? | **No.** Two things differ — the starting allocation and the operator-switch permission. |
| Is it a clean one-factor contrast against the current `hybrid` arm? | **Yes** — only the initial-parent distribution differs (fixed rule vs random ×3), provided all other settings are held. |
| Arm or ablation? | **Ablation / robustness check, not a seventh comparator arm.** It tests the sensitivity of the thesis arm to the initialization choice (E10); it answers no named RQ on its own. |
| Hours added as a full arm (0.5B, 9 runs) | **27.2–28.1 h** |
| Hours added if also run at 1.5B (20%, seed 0) | **+9.76 h** (estimate) → **36.9–37.9 h** total |
| Hours as the recommended ablation (20%, seeds 0–2, 3 runs) | **9.1–9.4 h** |
| Register impact if made an arm | B01 ("keep exactly these six arms"), C70, B10, §3.6.1/§3.6.2, arm table, run counts (51 → 60 at 0.5B; 55 → 64 or 65 configurations). The statistics audit names **"any new arm"** among the things it does not recommend. |
| Register impact as an ablation | No change to the six-arm comparator set, R05 family, or the 51/55 count. Needs a costed ablation row only if Ch. 3 promises it (`12_ABLATIONS` scope note; freeze-gate rule). |

**One-line recommendation.** Keep `init: random ×3` as the thesis arm (E10, adviser-accepted) and
run the fixed-rule-initialised hybrid as an **initialization-sensitivity ablation** at 20% with
three seeds (three runs, ≈9 h), reported descriptively; do not add it as a comparator and do not
use it for the R12 "does the search rediscover the fixed rule" claim.

---

## 2. Findings

| # | Severity | Finding | Evidence / locator | Remedy |
|---|---|---|---|---|
| **F1** | **HIGH** | **Two factors separate the proposed arm from the current `fixed_operator` baseline.** `fixed_operator` starts from the grid's shared random rung vector and only projects the operators onto attention-SVD / MLP-prune (`experiments.main` passes `shared_start` to every searching arm; `algorithm.run` calls `problem.adopt_allocation(shared_start)`). The proposed arm starts from the *fixed-rule allocation* (the shared-fraction snap + repair), which is a different rung vector, **and** permits operator switches. A difference attributed to "operator switch" would actually be start + switch. | `experiments.py:136-169`; `algorithm.py:669-692, 1351-1353`; probe: at target 0.04 the shared start rungs are `[1,1,0,1]` vs fixed `[0,1,1,1]` (L1 = 2); at 0.08 `[3,2,0,1]` vs `[3,1,3,1]` (L1 = 4); `adopt_allocation` keeps the shared rungs and changes only the operators to `[2,1,0,1]`. | Compare the new arm to `hybrid` (init only) or, if the intended claim is operator-switch value from the fixed start, add the missing control `fixed_operator` with `init: fixed` too (2×2: init × switch). Otherwise drop the operator-switch reading. |
| **F2** | **HIGH** | **The grid cannot currently express the arm without a code change.** `init_mode="fixed"` already exists and maps to `uniform_allocation("fixed_rule")`, and the mutation code needs no change, but `build_problem` reads the global `config.search["init"]` (`"random"` in `configs/qwen05_probe.json`), and `experiments.main` overrides every searching arm's start with `shared_start`. As written, the grid would still give the new arm the shared random start. | `algorithm.py:694-702` (`init_chromosome`), `experiments.py:155-169`, `configs/qwen05_probe.json` `search.init`/`init_restarts`; probe confirms `init_mode="fixed"` returns the fixed-rule allocation, deterministic across seeds, `init_restarts=1`, feasible. | Implement an arm-specific path (or separate strategy name) that sets `init_mode="fixed"` and **does not** pass `shared_start`; add it to `STRATEGIES` / `EVOLUTIONARY` only if it is an arm, and cover the no-shared-start behaviour with a test. |
| **F3** | **MEDIUM** | **Making it an arm reopens the frozen comparator set and forces a count rewrite.** B01 says keep exactly the six comparator arms (plus dense); the statistics audit §VIII says "any new arm" is not recommended. An arm changes B10 (51 runs → 60; 36 → 45 evolutionary), B01/A–B10 tables, §3.6.1 Table 3.9, §3.6.2, `AGENTS.md`, `README`, `HANDOFF`, and the freeze board. | `11_BASELINES…:9,18,34-37`; `statistics_365…:512`; `AGENTS.md` "Baselines and evaluation". | Treat as ablation (no register change) or obtain an explicit B01/C70 decision before putting it in the grid. |
| **F3b** | **MEDIUM** | **The Chapter 3 draft is already stale relative to B04/B06; adding a new arm must not be patched onto the old counts.** §3.6.1 still describes the fixed rule as a constructed shared-level condition; Table 3.9 lists it as static; §3.6.2 says four searching conditions = 36 runs, three constructed = 9, "45 compressed configurations", scale check "49 in total", "three searching runs" at 1.5B. The register's current baseline is 51 runs (36 evolutionary + 9 random control + 6 static) and 55 configurations (51 + 4 scale-check configs). | `docs/thesis/CSC198_Chapter3_draft.md:390` vs `11_BASELINES…:18,34-37`. | Reconcile §3.6.1–3.6.2 to the register first (B04/B06), then apply any new-arm sentence on top of that baseline. |
| **F4** | **MEDIUM** | **Starting from the fixed rule contaminates the R12/A03 "rediscovery" claim.** If the search starts on the hand assignment, ending there is not evidence it rediscovered it. The only informative direction is departure: operator switches that move away from attention-SVD / MLP-prune would show the hand rule is not a stable optimum under operator mutation (a useful result, but a different claim). | `01_RESEARCH_FORMULATION R12`; `12_ABLATIONS A03`; probe: the fixed-initialised hybrid performs operator switches at `p_op_switch=1.0` (200/200 draws), while the pinned arm performs none (0/200). | Exclude this arm from the rediscovery evidence; if reported, frame it as "stability of the fixed rule under search", not rediscovery. |
| **F5** | **MEDIUM** | **Seeds and pairing change meaning.** With a deterministic fixed start, all three seeds start from the same allocation (probe confirms equality across seeds at both targets), so between-seed spread measures only mutation/later randomness, not initialization variance. In the grid it also breaks S4 ("all searching arms start from one rung vector"), which is deliberate for an init ablation but must be disclosed if it is put in the arm table. | Probe (`same_start_across_seeds: true`); `evolutionary_search_audit_2026-12-17` S4; `AGENTS.md` E10. | State as an initialization exception; keep the 3-seed spread descriptive, do not compare its spread to the hybrid's as if it were the same quantity. |
| **F6** | **LOW** | **Init cost and record.** The random ×3 parent costs three screening evaluations before generation 0; the fixed start costs none there (both parent variants are scored at generation 0 in `evolve_staged`). ≈3 screening evaluations × ~0.9 s is a few seconds against a 3 h run. `init_meta.init_fitness` is `null` for non-random modes; the start value is still `history[0]` (parent final-stage fitness) and the screening value is in the stage records. | `algorithm.py:705-724` (non-random branch returns `init_fitness: None`); `evolve_staged` in `algorithm.py:897-902`; probe output. | For the ablation, quote `history[0]` / `init_per_type`, or have the runner record start fitness explicitly if a table needs the screening value. |
| **F7** | **COST** | **Per-run anchor and added hours.** The fresh current-code 200-generation staged 0.5B run is 3.019 h (10,869 s; peak 5.83 GB, no spill). The chapter's anchor is 3.1246 h (11,249 s; 9.30 GB peak, spill-inclusive). Use **3.02–3.12 h** per full evolutionary run. 1.5B is estimated at 9.76 h (3.1246 × 3.1249), not measured. The 9 random-control runs are much cheaper (screen + one pooled escalation, ≈0.8 h each) and are not part of this delta. | `outputs/results/audit_fixedop_v4_t020_s0/hybrid_t0.20_s0.json`; `outputs/results/f61_staged_retimed_t020_s0.json`; `chapter3_defensibility_reaudit_2026-12-14.md`; `random_search_staged` in `algorithm.py:1022-1093`. | Quote the range; label 1.5B as an estimate; see §3. |

---

## 3. Cost arithmetic

Anchors: **3.02 h** per 200-generation staged run on Qwen2.5-0.5B (fresh current build, no spill)
and **3.12 h** (chapter re-timed record). A full evolutionary arm on 0.5B is 3 targets × 3 seeds
= 9 runs. A 1.5B run is an estimate of 9.76 h. Wall time per run includes a test evaluation that
is under a minute beyond `timings.search_s`, and model load, so the anchors are the search plus
a small constant (in the fresh run the process-to-file interval exceeded `search_s` by 84 s, which includes model load and the test evaluation).

| Cell | Runs added (0.5B) | Hours added at 3.02 h/run | Hours added at 3.12 h/run |
|---|---:|---:|---:|
| Init-sensitivity ablation: 20% × seeds 0–2 (recommended) | 3 | **9.1 h** | **9.4 h** |
| Same ablation at all three budgets × 1 seed (alternative) | 3 | 9.1 h | 9.4 h |
| Full arm: 3 budgets × 3 seeds | 9 | **27.2 h** | **28.1 h** |
| Full arm + 1.5B scale-check run (20%, seed 0) | 9 + 1 | 27.2 + 9.76 = **36.9 h** | 28.1 + 9.76 = **37.9 h** |
| If operator-switch-from-fixed-start is the question: add `fixed_operator` fixed-init control at 20% × 3 seeds | 3 (plus the 3 above) | 6 runs = **18.1 h** | 6 runs = **18.7 h** |

Grid and chapter totals if it is made an arm (current register baseline first):

- **0.5B runs:** 51 → **60** = 45 evolutionary (45 × 3.02–3.12 = **135.9–140.6 h**) + 9 random
  control + 6 static. Delta is +9 evolutionary runs, **+27.2–28.1 h**.
- **1.5B configs:** 55 → **64** if only 0.5B is added; **65** if the 20% scale check also gets
  the arm. (The four existing scale-check configurations are hybrid, OBS-only, SVD-only and the
  searched fixed rule; the new arm would be a fifth.)
- **Equalised-static count:** 63 → 72 runs.
- The chapter's current sentence ("36 planned searching runs ≈112 h; 1.5B adds three at ≈9 h;
  total ≈140 h") becomes, at 0.5B only, "45 evolutionary runs ≈136–141 h" plus the 1.5B scale
  check — roughly **+27–28 h** on the same arithmetic. Any such edit must start from the
  register's 51/55 baseline, not the draft's 45/49 (F3b).

The 3-run ablation is the priced recommendation: one budget (20%) × seeds 0–2, ≈9 h. 20% is the
mid budget where an operator effect is expected above the paired resolution; 10% is the
null-result regime per §3.6.2. If the 20% result is large, a 30% follow-up costs another ≈9 h
(3 runs) before deciding anything.

---

## 4. Arm vs ablation — recommendation and wording

**Recommendation: ablation, not a seventh arm.**

Reasons, in order of weight:

1. **The question it answers is about the thesis arm's robustness, not a comparator's quality.**
   The RQs name the fixed rule, the single-operator searches and the hybrid; initialization is a
   design setting already declared in §3.5.4 and accepted under E10. A fixed-init hybrid is the
   counterfactual to E10 ("would random ×3 have mattered?"), not a new baseline against which
   the hybrid is judged.
2. **A clean comparison against `fixed_operator` does not exist without a second new cell (F1),**
   and the confirmatory pair under R05 is hybrid vs the searched fixed rule with both on the
   shared random start. The ablation against `hybrid` (fixed vs random init, all else equal) is
   clean and costs three runs.
3. **It rips through a frozen comparator set and count chain (F3/F3b).** Adding a seventh arm
   forces a B01/C70, B10, Table 3.9, §3.6.1/§3.6.2 and count revision; the statistics audit
   explicitly lists "any new arm" as not recommended. An ablation costs one costed row in the
   ablation register, if it is promised at all.
4. **A rediscovery claim from it would be invalid (F4).** The arm's most obvious headline is one
   the study cannot use.

**What to run.** A three-run ablation at the 20% budget, seeds 0–2: hybrid search, all three
mutation types, initial parent = fixed rule (`init_mode="fixed"`), no `shared_start`, same band,
λ, generations and staged schedule. Pair each seed with the matching hybrid seed on the same
test windows; report the seed mean and range, the start and final operator maps, the mutation
counts, and the paired interval **descriptively** (not in the R05 confirmatory family). If the
intended claim is specifically "operator switch helps even from the fixed rule", add the
`fixed_operator` fixed-init control (three more runs, total ≈18–19 h); without it, do not make
that comparison.

**How to state it in the methodology.** §3.5.4 already declares the random ×3 initial parent
and Table 3.8 records its basis; that text stays. A design-only sentence about this ablation is
defensible if it is actually scheduled and costed: e.g. in §3.5.4 or §3.6.2, "the sensitivity of
the search to this initialization is checked in an ablation that starts the same search from
the fixed attention-SVD / MLP-OBS allocation"; then report the result in Ch. 4–5 or an appendix.
Two cautions from the standing register: (i) Chapter 3 carries no ablation *results* by the
author's instruction (`12_ABLATIONS…` scope note), and (ii) if Ch. 3 promises an ablation, the
freeze gate must list it as an experiment with a cost. Do not write it into §3.6.2 as an extra
searching condition, and do not describe it as a new comparator.

**If the supervisor wants it as an arm instead.** Then, before running: (a) fix F1 by making
the intended pair one-factor (either call it an init-sensitivity supporting arm vs hybrid, or
add the fixed-init `fixed_operator` control); (b) register the B01/C70/B10 count and arm-table
change and update §3.6.1–3.6.2 from the 51/55 baseline; (c) implement the no-shared-start path
(F2) and a test; (d) budget +9 runs (27.2–28.1 h) at 0.5B and optionally +9.76 h at 1.5B, and
report it as supporting/descriptive, not part of the R05 confirmatory family; (e) keep the E10
random ×3 parent for the thesis arm itself unless a separate decision reopens E10.
