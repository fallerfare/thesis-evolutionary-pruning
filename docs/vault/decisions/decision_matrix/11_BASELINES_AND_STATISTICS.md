# 11 · Baselines, matched budgets and statistics

Every comparator is a *restriction of the same database*, with the same band, population, generations and
seeds. That is what makes the comparison controlled — and it is also why a badly defined comparator
(the "uniform" arm, B03) is more damaging than a missing one.

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| B01 | Arm set | hybrid, prune-only, SVD-only, fixed-rule (static), uniform (static), random — with the fixed-operator search arms (B05) named explicitly and the uniform arm split into fixed-rule-operator and all-OBS variants (B03) | Keep exactly these six; the DP arm (B09) was considered and **withdrawn** on 2026-12-13 | **LIT-B** | `CONTRACT` §III.A; EvoPress and DarwinLM each compare against uniform and error-monotone allocation. The error-monotone comparator was dropped because it is outside the research question and would need its own ranking-stability validation (B09) | Decided | The table a panel reads first |
| B02 | Same-scope rule | Baselines may not get a wider or narrower operator scope than the hybrid | Keep; add a mechanical check: every arm's `allowed[]` must be a subset of the hybrid's | **OWN** | `AGENTS.md` working rule 3; the SVD-only arm is the hybrid restricted to `{svd}`, not a differently-compressed model | Decided | A subset/superset slip silently changes the question |
| B03 | "Uniform" arm | **All-SVD** because the operator rule is `proxy`; then repaired: the 10 % snap is 2.06 pp short and the repair moves **8 of 24 MLP blocks up a full rung**, so 8 blocks sit at 19.7 % reduction and 16 at 9.87 %. Not uniform in level, not neutral in operator | Redefine: **uniform level × {fixed-rule operators, all-OBS}**, report `allocation_repairs` and the rung histogram, and name the row "uniform level (repaired)" | **OWN-E** | `baselines_t010.json` shows `operator_mix = {svd: 48}`; the arm was also the worst by three orders of magnitude while the SVD path was broken (`methodology_audit` §H4). A comparator that is neither uniform nor neutral, and looks broken, invites distrust of the whole table | **Open** | The baseline table's credibility; nothing else |
| B04 | Fixed rule | Attention = SVD, MLP = prune (static, zero search budget) | Keep | **LIT-A** | SPQ: MLP pruning + attention SVD at matched compression; LoRAP: activation-weighted SVD on MHA + gradient-free FFN channel pruning. Our fixed arm is this published design, which is exactly why it is the right baseline for R12 | Decided | — |
| B05 | Fixed-operator search | Not a separate arm in the code (the operator filter exists: `operator_filter` in `SearchProblem`) | Add as a named arm: **prune-only search** and **SVD-only search** already are it; make explicit that they differ from the hybrid by the operator bit only | **OWN** | `algorithm.SearchProblem(operator_filter=…)`; this is the arm that answers RQ3 ("search effectiveness" of the operator bit) | Proposed | RQ3's artefact |
| B06 | Random feasible allocation | Sampled uniformly in the band, repaired | Keep; report the distribution of its outcomes, not one draw | **LIT-A** | EvoPress initialises by uniform sampling; a single random draw is not a baseline, it is an anecdote | Decided | — |
| B07 | Dense reference | The uncompressed model, same tokenizer, same windows | Keep | **LIT-B** | Every KL is defined against it; the dense round-trip test guarantees the reference is the real model | Decided | — |
| B08 | Realised-MAC equalisation | None. The 0.5 pp band is the only guarantee; existing arms landed within 2×10⁻⁵ of each other **by luck** (they sit at the ceiling) | **Equalise explicitly**: for each finalist, choose the nearest in-band allocation whose realised MACs are within ±0.05 pp of the others; or report KL-vs-realised-MAC curves and compare by interpolation | **OWN-E** | The band is 2.47 M MACs = 0.50 pp at every target, i.e. ±2.5 % relative compression at 10 %; KL is monotone in compression, so a 2.5 % relative difference can exceed the operator effect. Post-hoc test: regress KL on realised MACs; if slope × 0.5 pp > the arm gap, matching failed (`methodology_audit` §H5) | **Open** | Whether any arm comparison is safe, even after C1–C3 |
| B09 | DP-over-local-errors baseline | **Withdrawn — not run** (2026-12-13). Considered as a supplementary additive-objective allocator, but excluded because it is outside the central research question and would require additional validation of the 8 K-token local-error ranking | Do not implement; do not substitute another arm for it | **LIT-B** | EvoPress's *central* point is that error is not additive, so a DP allocator is a legitimate but secondary comparator: it would test a supplementary strategy, not the model-level KL question. It also carries extra methodological decisions (MAC quantisation, band feasibility, tie-breaking, determinism) that the research question does not need | **Withdrawn** | The chapter states the arm was considered and not run; the comparator set stays at six |
| B10 | Seeds, grid size and analysis | 3 seeds for the four searching arms, 1 for the three static arms → **45 runs** = 4×3×3 (36) + 3×3×1 (9) at three targets. The "42 runs" in this register until 2026-12-13 was the pre-B03 arm set, when the uniform arm was a single arm | State **45** (or equalise the static arms: +3×3×2 = 18 runs → **63**); report paired bootstrap per arm pair and a Friedman test across arms/targets | **OWN-E** | `experiments.py:22-23,54,76`; recount in `seeds_and_reproducibility_audit_2026-12-13` §2 S2–S3; the earlier 55-vs-42 mismatch is a pure documentation defect but it is in the chapter a panel checks | **Decided** (the count; the 63-run equalisation stays Proposed — `…audit` §5 O1) | Runtime estimate: 21.1 h for the 36 searching runs at flat 8 K (0.66 s/eval) or 26.4 h if the static arms are charged a full search; staged 56.7 h / 70.8 h |

## Arm table as it should be printed

| Arm | Operator choice | Level choice | Search | Seed count | Purpose |
|---|---|---|---|---|---|
| Dense | none | none | none | — | reference for every KL |
| Fixed rule | attention-SVD / MLP-prune | uniform, repaired | none | 1 | the field's hand assignment (R12) |
| Uniform level | fixed-rule operators | uniform, repaired | none | 1 | isolates "level search" from "operator choice" |
| Uniform level, all-OBS | all prune | uniform, repaired | none | 1 | operator-neutral control for the above (B03) |
| Random feasible | random | random | none | 3 | what a budget-respecting random allocator gets |
| Prune-only search | all prune | searched | (1+λ) | 3 | single-family search (DarwinLM-like) |
| SVD-only search | all SVD | searched | (1+λ) | 3 | single-family search (SVD-LLM-like) |
| Hybrid search | searched | searched | (1+λ) | 3 | the thesis arm |

**Runs per target:** 4 searching arms × 3 seeds + 3 static arms × 1 seed = **15**; three targets ⇒ **45**
for 0.5B. Equalising the static arms to 3 seeds gives 63. The 1.5B scale check at one seed is
4×3 + 3×3 = **21**, i.e. 66 configurations across both models
(`chapter3_methodology_audit_2026-12-13` E09 row; `seeds_and_reproducibility_audit_2026-12-13` §6).

## Statistics: what the design can and cannot support

- **Paired, always.** Same windows, per-window differences, bootstrap. Marginal CIs on ~20 K tokens (SE 0.0127)
  cannot separate arms that differ by 0.01 KL, and most arm differences will be that size.
- **Power comes from pairing, not from tokens.** Paired SE for a near-identical pair is 0.0006 at 8 K tokens —
  40× smaller than the marginal SE. For a *one-rung* pair it is 0.0012 at 8 K and 0.00043 at 64 K.
- **Three seeds is a spread estimate, not a significance test.** Report mean ± range across seeds and the
  per-seed allocation map; do not compute a t-test over three values.
- **The detection floor is the honest headline.** With test KL below ~0.01 invisible to marginal CIs, the
  claimable effect at 10 % whole-model (≈0.007) is marginal; at 30–40 % it is large. Design the tables around
  that profile instead of averaging over budgets.

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-10 | B03 (H4), B08 (H5) registered as high issues | `methodology_audit` §H4–H5 |
| 2026-12-12 | B09 added (recommended extra in `CONTRACT` §III.B); B10's 42-vs-55 reconciled | `sampling audit` §1.1 S6 |
| 2026-12-13 | B08's margin quantified: ±0.05 pp = 0.0012–0.0022 KL (12–31 % of the smallest claimable effect), reachable at 2.2 head steps; the 0.5 pp band is 1.2–3× that effect and cannot serve as a match. Literature: SNIPER CRAFT (adherence as a metric), Lakens 2017 (equivalence bounds from the smallest effect of interest) | `docs/audit/mac_tolerance_defense_2026-12-13.md`; `15_SOURCE_REGISTER` #39–#42 |
| 2026-12-13 | **B10 corrected and closed on the count**: 42 → **45 runs** (three static arms, not two); remedy restated as the 63-run equalisation; cost restated (21.1 h / 56.7 h searching-only, 26.4 h / 70.8 h under the old convention). Seed count itself stays *Proposed* (E09, `CONTRACT`:912) | `seeds_and_reproducibility_audit_2026-12-13` §2 S2–S4, §6; `experiments.py:22-23,54,76` **[code]** |
| 2026-12-14 | B10's remaining defect closed in Ch. 3 §3.6.2: "12 constructed allocations, 48 compressed configurations" corrected to **9 / 45**, matching the runner's three static arms and Table 3.11 | `docs/misc/chapter3_draft/CSC198_Chapter3_draft_v2.md`; `14_FREEZE_GATE` §4 |
