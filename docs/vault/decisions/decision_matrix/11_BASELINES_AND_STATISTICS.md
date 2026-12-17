# 11 · Baselines, matched budgets and statistics

Every comparator is a *restriction of the same database*, with the same band, population, generations and
seeds. That is what makes the comparison controlled — and it is also why a badly defined comparator
(the "uniform" arm, B03) is more damaging than a missing one.

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| B01 | Arm set | hybrid, prune-only, SVD-only, fixed-rule (static), uniform (static), random — with the fixed-operator search arms (B05) named explicitly and the uniform arm split into all-OBS and all-SVD variants at one nominal allocation (B03) | Keep exactly these six; the DP arm (B09) was considered and **withdrawn** on 2026-12-13 | **LIT-B** | `CONTRACT` §III.A; EvoPress and DarwinLM each compare against uniform and error-monotone allocation. The error-monotone comparator was dropped because it is outside the research question and would need its own ranking-stability validation (B09) | Decided | The table a panel reads first |
| B02 | Same-scope rule | Baselines may not get a wider or narrower operator scope than the hybrid | Keep; add a mechanical check: every arm's `allowed[]` must be a subset of the hybrid's | **OWN** | `AGENTS.md` working rule 3; the SVD-only arm is the hybrid restricted to `{svd}`, not a differently-compressed model | Decided | A subset/superset slip silently changes the question |
| B03 | "Uniform" arm | **All-SVD, then repaired**: the operator rule was `proxy` (retired), so even the 10 % snap came out all-SVD; the repair then moved 8 of 24 MLP blocks up a full rung (8 at 19.7 %, 16 at 9.87 %) — neither uniform in level nor neutral in operator | **Shared-level uniform initialization with budget repair**: one shared nominal fraction across blocks, each block floor-snapped to its largest candidate level not exceeding it, then repaired by deterministic single-block rung moves when the result leaves the band. The repair preserves the arm's **declared** operator rule (all-OBS stays all-OBS). Reported as three instances at the **same nominal allocation** — all-OBS, all-SVD, fixed rule — with initial fraction, initial allocation, final allocation, repaired-block count, rung histogram, operator rule and realised MACs (`uniform_rho`, `uniform_initial`, `allocation_repairs` in the run record, 2026-12-14). The result is **not strictly uniform after repair** and is never described as such | **OWN-E** | `audit/f7_uniform_and_matching_2026-12-13` §1: a shared fraction has **no** in-band point at any target (nearest 7.38 / 21.04 / 28.42 % against a 0.50 pp band), because one rung on all 24 MLP blocks moves 6.2689 pp and one head on all 24 attention blocks 0.5572 pp; repair is therefore forced, and its size is reported rather than hidden; `baselines_t010.json` shows the old arm as `{svd: 48}`, and it was three orders of magnitude worse while the SVD path carried the C1 bug (`methodology_audit` §H4) | **Decided (2026-12-13); implemented 2026-12-14** (`_repair` takes the arm's rule; `uniform_initial` recorded) | The baseline table's credibility, and the operator-versus-level decomposition the table exists to support |
| B04 | Fixed rule | Attention = SVD, MLP = prune (static, zero search budget) | Keep | **LIT-A** | LoRAP Table 8 and SPQ Figures 2–3 support the placement of SVD in attention and pruning in the MLP. The fixed baseline borrows that placement and uses the thesis's own whitened SVD, OBS pruning and cost allocation. See the [evidence audit](../../../research/SVD_VS_OBS_LITERATURE_AUDIT.md). | Decided | — |
| B05 | Fixed-operator search | Not a separate arm in the code (the operator filter exists: `operator_filter` in `SearchProblem`) | Add as a named arm: **prune-only search** and **SVD-only search** already are it; make explicit that they differ from the hybrid by the operator bit only | **OWN** | `algorithm.SearchProblem(operator_filter=…)`; this is the arm that answers RQ3 ("search effectiveness" of the operator bit) | Proposed | RQ3's artefact |
| B06 | Random feasible allocation | Mutations of that random start, best kept, no selection (`random_search`); under the staged schedule every child is screened at 8,192 tokens and the single best draw is escalated once at 32,768/65,536 after the last generation (`random_search_staged`, 2026-12-14) | Keep; report the distribution of its outcomes, not one draw | **LIT-A** | EvoPress initialises by uniform sampling; a single random draw is not a baseline, it is an anecdote | Decided | — |
| B07 | Dense reference | The uncompressed model, same tokenizer, same windows | Keep | **LIT-B** | Every KL is defined against it; the dense round-trip test guarantees the reference is the real model | Decided | — |
| B08 | Realised-MAC matching | None. The 0.5 pp band is the only guarantee; existing arms landed within 2×10⁻⁵ of each other **by luck** (they sit at the ceiling) | **Match at realised MACs against a common anchor (±0.05 pp)**: the anchor is the **target midpoint** (10.00 / 20.00 / 30.00 %), so the rule is arm- and order-independent. Hierarchy: prefer a configuration already inside the margin; otherwise allow a bounded sequence of at most **K = 24** deterministic, legal, **fitness-blind** single-block rung moves (each chosen by cost distance to the anchor, then lowest block index, then the smaller move; no state revisited; never outside the band); never select an adjustment by KL; no second search; re-evaluate any adjusted configuration under the full protocol; if nothing lands inside the margin, **report the pair as unmatched**. Recorded per pair: target, anchor, each arm's realised reduction, residual from the anchor, whether the margin holds, and any adjustment. The trio shares one nominal allocation but its realised costs may differ by ≤0.0317 pp (MLP pairing residual), so each arm reports its own. Interpolation is supplementary only | **OWN-E** | 0.05 pp = 246,981 MACs = **2.15 head steps = 8.6 quanta** of the 28,672-MAC (0.0058 pp) cost lattice, so the margin is representable — `audit/f7_uniform_and_matching_2026-12-13` §3, §6. Its price is 0.0012–0.0022 nats, 12–31 % of the smallest claimable effect, measured **at each target** (`mac_tolerance_defense_2026-12-13` §3; `probe_mac_tolerance_slope_t*.json`, R² 0.83–0.95). The GCD is a resolution statement, not an existence one: operational reachability from the target midpoint was 0.0012–0.0023 pp on `dd101fe7…` and must be re-measured after the rebuild. The band is 21.5 head steps: in band ≠ matched | **Decided (2026-12-13); implemented 2026-12-14** (`src/evohybrid/matching.py`: anchor, 0.0005·M margin, deterministic lowest-index single-block adjustment, per-pair record, unmatched reported) | Whether any arm comparison is safe, even after C1–C3 |
| B09 | DP-over-local-errors baseline | **Withdrawn — not run** (2026-12-13). Considered as a supplementary additive-objective allocator, but excluded because it is outside the central research question and would require additional validation of the 8 K-token local-error ranking | Do not implement; do not substitute another arm for it | **LIT-B** | EvoPress's *central* point is that error is not additive, so a DP allocator is a legitimate but secondary comparator: it would test a supplementary strategy, not the model-level KL question. It also carries extra methodological decisions (MAC quantisation, band feasibility, tie-breaking, determinism) that the research question does not need | **Withdrawn** | Amended 2026-12-14: no chapter text names the arm (a withdrawn comparator needs no in-text defence); this register is the record of the withdrawal, and the comparator set is the six of B01; the comparator set stays at six |
| B10 | Seeds, grid size and analysis | 3 seeds for the four searching arms, 1 for the three static arms → **45 runs** = 4×3×3 (36) + 3×3×1 (9) at three targets. The "42 runs" in this register until 2026-12-13 was the pre-B03 arm set, when the uniform arm was a single arm | State **45** (or equalise the static arms: +3×3×2 = 18 runs → **63**); report a circular paired moving-block bootstrap per arm pair (V14). The Friedman test is **withdrawn (2026-12-14)**: it needs one observation per arm per block — three hybrid allocations against one per static arm — and independent blocks, neither of which holds; the paired contrasts are the omnibus in the effect-size metric | **OWN-E** | `experiments.py:22-23,54,76`; recount in `seeds_and_reproducibility_audit_2026-12-13` §2 S2–S3; the earlier 55-vs-42 mismatch is a pure documentation defect but it is in the chapter a panel checks | **Decided** (the count; the 63-run equalisation stays Proposed — `…audit` §5 O1); the Friedman clause withdrawn 2026-12-14 to match Ch. 3 §3.6.5 — adviser ratification owed | Runtime estimate: 21.1 h for the 36 searching runs at flat 8 K (0.66 s/eval) or 26.4 h if the static arms are charged a full search; staged 56.7 h / 70.8 h; the **measured** 200-generation staged run is 3.08 h, i.e. ~111 h for the 36 searching runs (2026-12-14, `f61_staged_t020_s0.json`), which supersedes the projection |

## Arm table as it should be printed

| Arm | Operator choice | Level choice | Search | Seed count | Purpose |
|---|---|---|---|---|---|
| Dense | none | none | none | — | reference for every KL |
| Fixed rule | attention-SVD / MLP-prune | shared fraction, repaired | none | 1 | the field's hand assignment (R12) |
| Uniform level, all-OBS | all prune | shared fraction, repaired | none | 1 | one operator everywhere at one level (B03) |
| Uniform level, all-SVD | all SVD | shared fraction, repaired | none | 1 | the SVD side of the same control (B03) |
| Random feasible | random | random | none | 3 | what a budget-respecting random allocator gets |
| Prune-only search | all prune | searched | (1+λ) | 3 | single-family search (DarwinLM-like) |
| SVD-only search | all SVD | searched | (1+λ) | 3 | single-family search (SVD-LLM-like) |
| Hybrid search | searched | searched | (1+λ) | 3 | the thesis arm |

**Runs per target:** 4 searching arms × 3 seeds + 3 static arms × 1 seed = **15**; three targets ⇒ **45**
for 0.5B. Equalising the static arms to 3 seeds gives 63. The 1.5B scale check is the four configurations of
S02 at one seed — hybrid, both single-operator searches and the fixed rule — so the grid is
**45 + 4 = 49** configurations (the 21-run / 66-configuration line was the pre-S02 matrix and is withdrawn)
(`chapter3_methodology_audit_2026-12-13` E09 row; `seeds_and_reproducibility_audit_2026-12-13` §6).

### Matching protocol (B08/M09) — the three step sizes

Every granularity statement names which of these it means; two earlier register numbers mixed them
(`audit/f7_uniform_and_matching_2026-12-13` §1, §5).

| Step | MACs | pp of whole model |
|---|---|---|
| one query head, **one** attention block | 114,688 | 0.0232 |
| one MLP rung (480 ch × gate/up/down), **one** block | 1,290,240 | 0.2612 |
| cost lattice of arbitrary allocations (`gcd`) | **28,672** | **0.0058** |
| one head on **all 24** attention blocks (a uniform move) | 2,752,512 | 0.5572 |
| one rung on **all 24** MLP blocks (a uniform move) | 30,965,760 | 6.2689 |
| band, `delta = 0.005` | 2,469,806 | 0.50 |

Any allocation sits on the fine lattice; a **shared-fraction uniform** allocation sits on the coarse one.
Hence the shared-fraction row has **no** in-band point at any target (nearest 7.38 / 21.04 / 28.42 %) and is
always repaired, while the ±0.05 pp margin is 2.15 head steps / 8.6 quanta and is reachable for the other
arms by a bounded deterministic, fitness-blind sequence of at most 24 such moves toward the target midpoint
(the two stored 0.20 plans need 8 and 9 moves, and both become matched). No budget is
pre-declared descriptive: the operator claim is decided per pair by the residual-versus-gap diagnostic
(`audit/f7_uniform_and_matching_2026-12-13` §5), using the slope measured at that target.

## Statistics: what the design can and cannot support

- **Paired, always.** Same windows, per-window differences, bootstrap. Marginal CIs on ~20 K tokens (SE 0.0127)
  cannot separate arms that differ by 0.01 KL, and most arm differences will be that size.
- **Power comes from pairing, not from tokens.** Paired SE for a near-identical pair is 0.0006 at 8 K tokens —
  40× smaller than the marginal SE. For a *one-rung* pair it is 0.0012 at 8 K and 0.00043 at 64 K.
- **Three seeds is a spread estimate, not a significance test.** Report mean ± range across seeds and the
  per-seed allocation map; do not compute a t-test over three values.
- **The paired interval is the instrument (V14); the profile is the headline.** A method-level paired SE is
  about 0.0048 nats on these windows, so a two-sided interval resolves gaps above ≈0.009. The expected
  operator effect at 10 % whole-model (≈0.007, R04) is near that resolution, which makes 10 % the
  null-result regime; at 20–30 % the expected effect is larger. Design the tables around that profile
  instead of averaging over budgets. The materiality floor (V15, measured per budget before the grid) is
  a separate, lower number and bounds attribution, not detection.

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-10 | B03 (H4), B08 (H5) registered as high issues | `methodology_audit` §H4–H5 |
| 2026-12-12 | B09 added (recommended extra in `CONTRACT` §III.B); B10's 42-vs-55 reconciled | `sampling audit` §1.1 S6 |
| 2026-12-13 | B08's margin quantified: ±0.05 pp = 0.0012–0.0022 KL (12–31 % of the smallest claimable effect), reachable at 2.2 head steps; the 0.5 pp band is 1.2–3× that effect and cannot serve as a match. Literature: SNIPER CRAFT (adherence as a metric), Lakens 2017 (equivalence bounds from the smallest effect of interest) | `docs/audit/mac_tolerance_defense_2026-12-13.md`; `15_SOURCE_REGISTER` #39–#42 |
| 2026-12-13 | **B10 corrected and closed on the count**: 42 → **45 runs** (three static arms, not two); remedy restated as the 63-run equalisation; cost restated (21.1 h / 56.7 h searching-only, 26.4 h / 70.8 h under the old convention). Seed count itself stays *Proposed* (E09, `CONTRACT`:912) | `seeds_and_reproducibility_audit_2026-12-13` §2 S2–S4, §6; `experiments.py:22-23,54,76` **[code]** |
| 2026-12-14 | B10's remaining defect closed in Ch. 3 §3.6.2: "12 constructed allocations, 48 compressed configurations" corrected to **9 / 45**, matching the runner's three static arms and Table 3.11 | `docs/misc/chapter3_draft/CSC198_Chapter3_draft_v2.md`; `14_FREEZE_GATE` §4 |
| 2026-12-13 | **F7 resolved and frozen.** B03 = *shared-level uniform initialization with budget repair* (one shared fraction, floor snap, deterministic repair preserving the declared operator rule; recorded fields fixed). B08/M09 = matching at realised MACs against the **target midpoint** at ±0.05 pp, with a deterministic fitness-blind single-block adjustment and unmatched pairs reported unmatched. Operator claims decided per pair by `slope × residual`, not by budget: the 10 %/30 % heuristic is withdrawn. Grid unchanged at 45 runs | `docs/audit/f7_uniform_and_matching_2026-12-13.md` §1–§10; `probe_mac_tolerance_slope_t*.json`; `qwen05_probe_v3` manifest |
| 2026-12-14 | **B03 and B08 implemented**: the uniform arms' repair takes the arm's own rule and the run record carries `uniform_rho`, `uniform_initial` and `allocation_repairs`; `src/evohybrid/matching.py` implements the anchor, the 0.0005·M margin, the deterministic lowest-index single-block adjustment, per-pair records and unmatched reporting, with `--reevaluate` writing adjusted configurations to their own records. The grid's old `matched` flag is renamed `band_spread_ok` | `src/evohybrid/matching.py`, `algorithm.py`, `experiments.py`, `baselines.py`; `tests/test_alignment_remediation.py` |
| 2026-12-14 | **B10's Friedman clause withdrawn** and the paired interval specified as moving-block, to match Ch. 3 §3.6.5; card 6.4 re-scoped from "optional, no gate depends on it" to gating every arm claim. Adviser ratification owed on the Friedman withdrawal | `statistics_365_direction_audit_2026-12-14.md` §II, §VI; `docs/misc/chapter3_draft/CSC198_Chapter3_draft_v4.md` §3.6.5 |
| 2026-12-14 | **B08's equaliser widened to a bounded sequence (K = 24)**: one single-block move could not close the residuals the stored plans actually had (0.46 and 0.25 pp need 8–9 moves; both returned `unmatched`), and the margin occupies 0.05 of the 0.50 pp band, so an unadjusted arm lands inside it by chance about one time in ten. Re-planning the stored 0.20 pair with the multi-move equaliser returns `matched: true` at 8 and 9 moves, all intermediate states inside the band. Adviser sign-off (B08/F7) still owed | `src/evohybrid/matching.py` (`MAX_ADJUSTMENT_MOVES`, `equalise`), `tests/test_alignment_remediation.py`; `chapter3_defensibility_audit_2026-12-14` W1/G1.1; `outputs/results/smoke_v4` replanned |
| 2026-12-14 | **Per-window test data persisted**: `evaluate_test` now returns and every record stores `window_kl`, `window_nll`, `window_dense_nll`, `window_tokens` (W2/G1.2), so §3.6.5's paired estimator is computable from the artefacts. Aggregates unchanged; no `eval_hash` change (the hash covers configuration only) | `src/evohybrid/evaluate.py`; `tests/test_housekeeping.py`; real-model smoke on `qwen05_probe_v4` (4 × 512 windows) |
