# Resolution plan — Thesis_Review_2026-12-23

|                      |                                                                                                                          |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| Review               | `Thesis_Review_2026-12-23.md` (final-paper review, 2026-12-23)                                                           |
| Paper under review   | `FinalPaperForReview.docx` (repo copy: `docs/thesis/HaganasSerateVillanueva_Thesis.docx`)                                |
| Repo state at review | `a679f51`                                                                                                                |
| Verdict              | **70.0 / 100 — Major revisions needed** (F1 critical, F2–F8 major, F9–F17 minor; + 12 open items from the earlier audit) |
| Plan written         | 2026-12-23                                                                                                               |

**Locked decision (user, 2026-12-23):** **F3 — SVD-only is included in RQ1.** The sub-decisions for
how it enters the decision rule are D3.1–D3.3 below.

## How to use this file

- This file is plain Markdown — **there are no tick boxes**. To answer a decision, write on its
  "Your answer" line, or write your answer in the last column of the Quick approval sheet.
- **Short answers are enough:** `yes` (take the recommended option shown in that row),
  `no` (reject it), or an option letter such as `B`. For `Other`, write free text in the
  "Other" line of the detailed block.
- The **Quick approval sheet** (below) lists all 44 decisions, one row each. The sections after it
  are the same decisions in detail: what the paper currently says, what the change would say,
  and the options.
- **Part A** = the 17 findings F1–F17. **Part B** = the open items from the earlier audit register
  (Review §9) plus two code/literature notes. **Part C** = structure changes (Review §4).
  **Part D** = the work order once decisions are in (no answers needed).
- Anything marked **adviser sign-off** must be agreed with the adviser before it is applied,
  because it changes the design of record, not just wording.

---

## Quick approval sheet

Write `yes`, `no`, or the option letter (e.g. `B`) in the last column.

| ID | Finding / item | Recommended option | Your answer |
|---|---|---|---|
| D1.1 | F1 — disclose the pilot test result | yes (A): add the disclosure paragraph | B |
| D1.2 | F1 — which stream is the confirmatory test | see block (A = keep test; B = validation stream) | B |
| D1.3 | F1 — rerun seed 0 under the final design | yes | yes |
| D2.1 | F2 — starting-allocation design | A (shared start, matches code) | A |
| D2.2 | F2 — apply D2.1 in code, text and test | yes | yes |
| D3.1 | F3 — SVD-only's statistical standing in RQ1 | A (same confirmatory rule: beat all three) | A |
| D3.2 | F3 — propagate wording and counts | yes | yes |
| D3.3 | F3 — Appendix 3.G illustrative-family note | yes | yes |
| D4.1 | F4 — limit superiority claim to allocations found | yes | yes |
| D4.2 | F4 — seed count | A (keep 3 seeds) | A |
| D5.1 | F5 — 21 of 40 studies undiscussed | C (add paragraphs + soften claim) | C |
| D6.1 | F6 — E3 eligibility rule | yes (rewrite as quoted) | yes |
| D6.2 | F6 — E2 eligibility rule | yes (rewrite as quoted) | yes |
| D6.3 | F6 — second screener | B (disclose only) or A (10 % re-screen) | OPEN — check second screener |
| D7.1 | F7 — Table 3.B.1 column label | yes | yes |
| D7.2 | F7 — "60 % of the median" sentence | yes | yes |
| D8.1 | F8 — 1.5B scale-check methods | A (hybrid, OBS-only, SVD-only, fixed-rule) | A |
| D8.2 | F8 — 1.5B timing estimate | A (measure a timed smoke search) | A |
| D9.1 | F9 — Figure 3.1 wording | yes | yes |
| D10.1 | F10 — random search promotion (paper vs code) | A (describe the code: pool of four) | A |
| D11.1 | F11 — materiality-floor clarification | yes | yes |
| D12.1 | F12 — search settings table in §3.4 | yes | leave (no change) |
| D13.1 | F13 — remove 3 comments, fill adviser placeholder | yes | leave (no change) |
| D14.1 | F14 — two formulas (variance, Eq. 2.7) | yes | yes |
| D14.2 | F14 — table column widths | yes | yes |
| D15.1 | F15 — Table 3.1 objective wording = §1.3.2 | yes | yes |
| D16.1 | F16 — analysis scripts in repo + Appendix paths | B | skipped for now |
| D17.1 | F17 — run hours and GPU count | yes | yes |
| D18.1 | N1 — 54 searches vs 51 registered | A (update register to 54/60) | A |
| D19.1 | N9 — register C48 (bias entries with a head) | yes | yes |
| D20.1 | N11 — LoRAPrune outside-review-set label | yes | yes |
| D21.1 | A9 — task tests (paper: 2; contract: 5) | A (keep 2, update contract) | A |
| D22.1 | A10 — missing combined methods | yes | A |
| D23.1 | T15 — AI roadmap citation not verifiable | A (verify or replace) | A |
| D24.1 | V14 — register says percentile; paper studentized | yes | yes |
| D25.1 | W5 — calibration scope sentence in §3.2.3 | yes | skipped for now |
| D26.1 | Code — matching uses hybrid operators for all arms | yes | yes |
| D27.1 | LowRankArena addition | yes | yes |
| D28.1 | §1.4 shorten (move stats to §3.6) | A | A |
| D29.1 | §2.3 retitle + new §2.4 combined methods | B | B |
| D30.1 | §3.6.1 decision-rule box | yes | yes |
| D31.1 | Objectives ↦ RQ mapping | yes | yes |
| D32.1 | §2.4 closing sentence (output-side curvature) | yes | yes |
| D33.1 | Appendix numbering ("3.A inside Appendix C") | B (leave) | leave as is |

**Adviser sign-off required before applying:** D1.2 (test data), D2.1 (start design), D3.1
(confirmatory family — R05 is still Proposed), D4.2 option B (if 5 seeds), D21.1 option B (if
adding three task tests).

---

## Part A — the 17 findings

### D1.1 — Disclose the pilot test result (F1, critical; §3.2.1 + Appendix 3.G)

**What the paper says now:** §3.2.1 ends: "The study uses the test stream for the preliminary
protocol checks in Appendix 3.G and for final evaluation."
**What the pilot found (repo records):** at 20 %, seed 0, hybrid test KL 0.3464 vs fixed-rule
search 0.3442 (fixed rule better by 0.0022; interval excludes zero); both pilot arms started from
a shared allocation. Sources: `docs/audit/methodology/fixed_operator_vs_hybrid_v4_t020_s0_2026-12-20.md`,
`fixed_init_hybrid_ablation_results_2026-12-20.md`.

**Proposed insertion, right after that sentence in §3.2.1:**

> Before this proposal was finalized, one-seed pilot runs at the 20% budget were also scored on the
> test stream. Fixed-rule search obtained a test KL of 0.3442 and EvoHybrid-SLM 0.3464. Both searches
> began from a shared starting allocation. These pilot scores are exploratory and will not enter the
> confirmatory analysis.

**Options:**
- **A (recommended) — yes:** insert the paragraph above and add a pointer to Appendix 3.G
  (pilot records: the two files named above).
- **B — yes, shorter:** one sentence in §3.2.1 ("One-seed pilot runs at 20 % were scored on the test
  stream; they are exploratory and are not part of the confirmatory analysis.") plus a paragraph
  in Appendix 3.G with the numbers.
- **C — no:** do not disclose.
- **Other:** ____________________________________________

**Your answer:** A

### D1.2 — Which stream carries the confirmatory test (F1; adviser sign-off; data change)

**Options:**
- **A (recommended default) — keep the test stream as the confirmatory evaluation.**
  - Add the disclosure (D1.1) and the explanation of the start-design change (F2).
  - Rerun seed 0 under the final design (D1.3).
  - Add to §1.4/§3.2.1: the test stream was seen by one-seed pilot comparison; final claims use fresh
    runs.
  - Numbers unchanged: 146 windows × 2,048 tokens = 298,862 scored positions (2,047 per window);
    dense PPL reference 13.08.
- **B — switch the confirmatory test to the WikiText-2 validation split (fresh stream).**
  - The validation split is unused by this study; the old test stream becomes exploratory
    (including the pilot scores).
  - Redo: window count on the validation stream, dense reference PPL on it, the Appendix 3.G
    bootstrap simulations (the stream length changes), and every number that depends on them
    (§1.4, §3.2.1, §3.5.4, §3.6.1, Table 3.2 "Test" row, Appendix 3.G tables, §3.5.2).
  - The 1.5B scale check also evaluates on the same stream.
  - Do **not** use WikiText-103 test as "fresh" (same text as WikiText-2 test per the review).
- **C — keep test as confirmatory and add the validation stream as a second, descriptive result**
  (both reported; simulations on both streams).
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D1.3 — Rerun seed 0 under the final design (F1)

**Options:**
- **A (recommended) — yes:** the final grid includes fresh seed-0 runs under the chosen F2 design;
  pilot scores appear only in the disclosure (D1.1), never in tables or decisions.
- **B — no:** reuse the pilot seed-0 scores.
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D2.1 — Starting-allocation design for the RQ1 arms (F2, major; adviser sign-off)

**What the paper says now:**
- §3.4.4: "For each evolutionary search, the study draws three candidate allocations … Fixed-rule
  search and the hybrid baseline with fixed-rule initialization share the same three draws and
  winning parent (Section 3.5.5)."
- §3.6.1: "RQ1 compares complete search procedures. Standard EvoHybrid-SLM, fixed-rule search and
  OBS-only search can begin with different parents … Their score differences can reflect both
  initialization and the choices available during evolution."
- §3.5.5: "fixed-rule search and the hybrid baseline share three feasible starting allocations."
**What the code does now:** all searching arms at a given (budget, seed) receive one shared start:
the hybrid's best of three screened draws, same rung vector, expressed in each arm's permitted
operators and band-repaired (`experiments.py` `shared_starts`; `algorithm.py`
`adopt_allocation`). `hybrid_fixed_init` starts from its own deterministic fixed-rule allocation
(no shared parent with `fixed_operator`).

**Options:**
- **A (recommended) — adopt the code's practice: one shared start for all searching arms.**
  - RQ1 arms start from the same screened parent, expressed in each arm's operators; differences
    therefore cannot come from initialization.
  - Rewrite §3.4.4, first sentence block: "For each budget and seed, the study draws three
    candidate allocations that may use either operator. Each draw is repaired into the band before
    screening; the first candidate with the lowest screening KL becomes the shared initial parent
    for every searching arm. Each arm expresses that rung vector in its own permitted operators
    (SVD for attention and OBS for MLP in the fixed-rule search; one operator in the single-operator
    searches) and repairs it into the band (Section 3.5.5)."
  - Rewrite §3.5.5 P519–P521: "Experiment 2 compares the hybrid baseline initialized from the
    deterministic fixed-rule allocation (shared fraction floor-snapped and repaired under the fixed
    rule) with standard EvoHybrid-SLM, whose parent is the screened shared start; the difference
    shows sensitivity to initialization. Because fixed-rule search and standard EvoHybrid-SLM share
    the same screened parent, their difference isolates operator freedom."
  - Delete the "can begin with different parents" paragraph in §3.6.1 (P531) and replace with:
    "RQ1 compares search procedures from a shared starting parent, so a score difference reflects
    operator choices and mutation paths during evolution, not initialization."
  - §3.5.1 fixed-rule paragraph (P491): "Section 3.5.5 compares the fixed rule with a hybrid search
    that begins from the same parent" → either delete that clause or point to §3.5.5 as recast.
- **B — keep the paper's design; change the code.**
  - Code: `experiments.py` key shared starts by arm: `hybrid`, `prune`, `svd` each draw their own
    three starts with their own permitted operators; `fixed_operator` and `hybrid_fixed_init` share
    the same three fixed-rule draws and winning parent; `random` keeps the hybrid's parent (P492).
    Add a test.
  - Text stays as written (§3.4.4, §3.5.5, §3.6.1) — no start confound is removed from RQ1; §3.6.1
    says differences may reflect initialization.
- **C — A plus a real continuation ablation:** `hybrid_fixed_init` starts from the **final
  allocation** of fixed-rule search at the same budget and seed (code + text change), instead of a
  deterministic fixed-rule allocation.
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D2.2 — Carry out D2.1 in code, text and tests

**Options:**
- **A (recommended) — yes:** make the code and the paper agree as chosen in D2.1, including a unit
  test that arms designated to share a parent get a bitwise-identical rung vector.
- **B — text only:** rewrite the paper to match the existing code and touch no code (only valid if
  D2.1 = A; the §3.5.5 contrast is then handled in text only).
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D3.1 — Statistical standing of SVD-only in the RQ1 rule (F3; locked in; adviser sign-off)

**Options:**
- **A (recommended) — same confirmatory rule as fixed-rule and OBS-only.** A budget supports the
  claim only if the hybrid beats all three rivals (each seed's paired 95 % interval below zero,
  seed-mean gap beyond the materiality floor, same sign in all three seeds and the mean). Budget
  p-value = largest of the **nine** component p-values; no within-budget correction; cross-budget
  Holm unchanged (three budgets). Counts: confirmatory pairs 18 → **27** (9 per budget); supporting
  pairs 54 → **45** (27 hybrid-with-other pairs + 18 initialization pairs); total **72 unchanged**.
- **B — three separate confirmatory claims.** Each budget–rival cell is its own hypothesis
  (same three-seed ladder), with Holm across the three rivals within a budget; a sentence spanning
  budgets also carries Holm across budgets. Lower power, more text.
- **C — SVD-only is named in RQ1 but stays a supporting comparison** for the decision rule
  (fixed-rule and OBS-only remain the two confirmatory contrasts). Keeps the current rule; a panel
  can still ask why a named rival is not required.
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D3.2 — Propagate the SVD-only change through the text

**Recommended (yes):** make these exact replacements (quote strings from the draft):

| Where                    | Current text                                                                                                                                                                                                                                                                                                                                  | Replacement                                                                                                                                                                                                                                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| §1.2 RQ1                 | "…than both the fixed-rule and OBS-only searches at matched cost?"                                                                                                                                                                                                                                                                            | "…than the fixed-rule, OBS-only and SVD-only searches at matched cost?"                                                                                                                                                                                                                                                         |
| §1.2 framing (P174)      | "…or a search restricted to pruning."                                                                                                                                                                                                                                                                                                         | "…or a search restricted to one operator family (OBS-only or SVD-only)."                                                                                                                                                                                                                                                        |
| §1.3.1 general objective | "…than both fixed-rule search and OBS-only search…"                                                                                                                                                                                                                                                                                           | "…than fixed-rule, OBS-only and SVD-only searches…"                                                                                                                                                                                                                                                                             |
| §1.4 (P195)              | "…compares standard EvoHybrid-SLM with fixed-rule search and OBS-only search to answer RQ1. SVD-only search, random search and two allocations built from a shared compression fraction provide supporting comparisons."                                                                                                                      | "…compares standard EvoHybrid-SLM with fixed-rule, OBS-only and SVD-only search to answer RQ1. Random search and the two allocations built from a shared compression fraction provide supporting comparisons."                                                                                                                  |
| §1.4 (P197)              | "lower test KL than both confirmatory rivals"                                                                                                                                                                                                                                                                                                 | "lower test KL than all three confirmatory rivals"                                                                                                                                                                                                                                                                              |
| §3.5.1 (P487)            | "RQ1 compares standard EvoHybrid-SLM with fixed-rule search and OBS-only search."                                                                                                                                                                                                                                                             | "RQ1 compares standard EvoHybrid-SLM with fixed-rule, OBS-only and SVD-only search."                                                                                                                                                                                                                                            |
| §3.6.1 (P530)            | "…with fixed-rule search and OBS-only search. The conclusion names both rivals…"                                                                                                                                                                                                                                                              | "…with fixed-rule, OBS-only and SVD-only search. The conclusion names all three rivals…"                                                                                                                                                                                                                                        |
| §3.6.1 (P542)            | "six confirmatory pairs, one for each combination of two rivals and three seeds. Across all budgets, 18 pairs address RQ1. Each standard EvoHybrid-SLM run also pairs with SVD-only search, random search and both shared-level allocations. These 36 pairs and the 18 initialization comparisons in Section 3.5.5 give 54 supporting pairs." | "nine confirmatory pairs, one for each combination of three rivals and three seeds. Across all budgets, 27 pairs address RQ1. Each standard EvoHybrid-SLM run also pairs with random search and both shared-level allocations. These 27 pairs and the 18 initialization comparisons in Section 3.5.5 give 45 supporting pairs." |
| §3.6.1 (P548)            | "beat both confirmatory comparators … largest of the six component p-values"                                                                                                                                                                                                                                                                  | "beat all three confirmatory comparators … largest of the nine component p-values"                                                                                                                                                                                                                                              |
| §3.6.1 (P552)            | "win against both confirmatory comparators"                                                                                                                                                                                                                                                                                                   | "win against all three confirmatory comparators"                                                                                                                                                                                                                                                                                |
| Appendix 3.G (P711)      | "agreement across three seeds and two rivals. … largest of the six component p-values"                                                                                                                                                                                                                                                        | "agreement across three seeds and three rivals. … largest of the nine component p-values"                                                                                                                                                                                                                                       |
| Appendix 3.G (P715)      | "requires agreement against both rivals"                                                                                                                                                                                                                                                                                                      | "requires agreement against all three rivals"                                                                                                                                                                                                                                                                                   |

After editing, grep the text for "both confirmatory", "two rivals", "six confirmatory", "18 pairs",
"both rivals" to catch leftovers. (P547 "for each confirmatory comparator" needs no change.)

**Options:**
- **A (recommended) — yes:** apply all rows above.
- **B — no.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D3.3 — Appendix 3.G illustrative-family note (F3)

**What it is:** the appendix note that describes an illustrative OBS-only/SVD-only/random family and
says it was not adopted.
**Options:**
- **A (recommended) — yes:** reword the note to match the adopted family: confirmatory =
  fixed-rule, OBS-only, SVD-only; random is a control. (If the note is not in the paper's appendix,
  make the same edit in the repo appendix markdown `docs/thesis/evohybrid-revision/Appendices-EG.md`
  and the decision register.)
- **B — no:** leave the note.
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D4.1 — Limit the superiority claim to the allocations found (F4, major; §3.6.1)

**Proposed sentence, added to §3.6.1** (after P552):

> A superiority claim refers to the allocations found by the three seeds. It does not estimate how
> often the search procedure would win over new seeds.

**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D4.2 — Seed count (F4; option B needs adviser sign-off)

**Options:**
- **A (recommended) — keep 3 seeds** for the confirmatory arms, 3 for random, 1 for the two
  constructed uniform arms; add D4.1; report mean and range across seeds. Grid unchanged:
  54 searches, 60 compressed configurations, 61 models (incl. dense), 72 pairs, 122 task
  evaluations.
- **B — 5 seeds (add seeds 3–4) for hybrid, fixed-rule, OBS-only, SVD-only at all 3 budgets:**
  +24 searches (78 total; ~+72 GPU-h at ~3.05 h/search). Recount: 84 compressed configurations,
  85 models, task evaluations 122 → 170, pairs and calendar (Chapter 4). F3's pair counts in D3.2
  become 15 confirmatory pairs per budget (45 total) and adjust supporting counts.
- **C — 5 seeds for hybrid, fixed-rule and OBS-only only** (the review's 18-search figure) — clashes
  with the locked F3 unless SVD-only is outside the confirmatory rule.
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D5.1 — 21 of the 40 studies are never discussed in Chapter 2 (F5, major)

**What the paper says now (§2.1.3, P229):** "Their contributions and limitations are discussed in
detail in Sections 2.2 to 2.5."
**Fact:** 21 of the 40 studies appear only in Table 2.2 (most of the 19 search studies).

**Options:**
- **A — add 1–2 comparison paragraphs to §2.3**, grouping the undiscussed studies in Table 2.2 by
  what they search (levels, ratios, ranks, removed layers/architectures), how they score candidates,
  and what budget they use (the review's first fix).
- **B — soften P229** to: "Representative studies are discussed in Sections 2.2 to 2.5; Table 2.2
  lists all included studies by category."
- **C (recommended) — both:** add the paragraphs for the search studies and soften P229 for the
  rest.
- **Other (say which studies you want discussed):** ____________________________________________

**Your answer:** ____________________________________________

### D6.1 — Rewrite exclusion rule E3 (F6, major; Table 2.1)

**Current E3:** "Uses uniform or heuristic compression levels without a search, or addresses none of
the review tracks"
**Proposed E3:** "Track B only: uses uniform or heuristic levels without a search; or addresses
none of the review tracks"
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D6.2 — Rewrite exclusion rule E2 (F6; Table 2.1)

**Current E2:** "Relies only on quantization, distillation, unstructured or N:M sparsity, token or
KV-cache compression, or derives the compressed structure from training itself (learned masks,
distillation, continued pre-training)"
**Proposed E2:** "Relies only on quantization, distillation, unstructured or N:M sparsity, token or
KV-cache compression, or derives the compressed structure from training itself (learned masks,
distillation, continued pre-training), except under Track D (foundational OBS-family weight-update
methods, including unstructured second-order pruning such as SparseGPT)"
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D6.3 — Second screener (F6; before defence)

**What the paper says now (§2.1.2, P220):** "Claude (Anthropic) assisted with screening. The
screening workbook records decisions and exclusion codes. … The review did not report an
independent second screening or an estimate of agreement between reviewers."

**Options:**
- **A — re-screen a sample:** a second person independently screens a random sample (proposal: 10 %
  of the screened records, ≈141 of 1,410; or all 40 included + 40 random excluded) with the same
  workbook; report percent agreement and Cohen's κ in §2.1.2.
- **B (recommended default for time) — no second screener:** keep the §2.1.2 disclosure and add the
  point to Table 3.11 (limitations). Also add the AI-assisted screening note in §3.7 (Review §4).
- **Other (name sample / screener):** ____________________________________________

**Your answer:** ____________________________________________

### D7.1 — Rename a Table 3.B.1 column (F7, major)

**Current header:** "Probability of picking the worse child" (values 0.94, 0.87, 0.81, 0.74, 0.50, —)
**New header:** "Probability that at least one truly worse child scores better than the parent"
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D7.2 — Fix the "60 % of the median move" sentence (F7)

**Where:** §3.B prose (P662). **Current sentence:** "…its paired standard error of 0.00043 nats
gives a 95 % half-width of about 0.0008, roughly 60 % of the median move, so its own sign is
uncertain for small moves."
**Replacement:** "…its paired standard error of 0.00043 nats gives a 95 % half-width of about 0.0008,
about 58 % of the mean one-rung move (0.00145) and larger than the median move (0.00057), so the
sign of a typical small move is uncertain."
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D8.1 — Which methods run in the 1.5B scale check (F8, major; 20 %, seed 0)

**Where it is promised:** Abstract ("A single-seed experiment on Qwen2.5-1.5B at a 20 % MAC
reduction…"), §1.4 (P198), §3.1.1 (P326: "The separate Qwen2.5-1.5B scale check at the 20 % budget
uses one seed"), §3.5.2 (P495: "The Qwen2.5-1.5B scale check contributes no observations to the
statistical analysis."), Table 4.1 (Weeks 9–10).
**Proposed insertion §3.5.2:** "The scale check runs hybrid, OBS-only, SVD-only and fixed-rule
search at the 20 % budget with seed 0."

**Options:**
- **A (recommended; matches register B10) — hybrid, OBS-only, SVD-only, fixed-rule search**
  (4 configurations; 0.5B matrix 60 + 4 = **64** compressed configurations across both models).
- **B — hybrid only** (1 configuration).
- **C — hybrid, fixed-rule, SVD-only** (drop OBS-only).
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D8.2 — 1.5B time and memory estimate (F8)

**Options:**
- **A (recommended) — measure it:** run a timed 1.5B smoke search (short generation count, e.g.
  `configs/qwen15_probe.json`, 20 %, seed 0), quote measured wall time and peak GPU/host memory, and
  extrapolate the hours for D8.1's configuration count.
- **B — drop the 1.5B scale check** from the abstract, §1.4, §3.1.1, §3.5.2 and Table 4.1; state as
  future work.
- **C — keep the check with an extrapolated estimate**, labelled as extrapolation from the 0.5B
  timing (3.0 h/search on the RTX 4060).
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D9.1 — Fix the two Figure 3.1 captions (F9, minor)

Replace "leaves the budget unchanged" with "nearly unchanged (within 0.1 % of the block)", and
"the test split read only by the reported metrics" with "the test split by preliminary checks and
the reported metrics" (adjust the second phrase if D1.2 = B).
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D10.1 — Random search promotes one candidate in the paper, four in the code (F10, minor)

**What the paper says now:** §3.5.1 P492: "After the final generation, the best screening candidate
proceeds through the higher fidelities." Table 3.11: "Random search promotes its best screening
candidate once."
**What the code does (`random_search_staged`):** screens all draws; promotes the best `pool_size` = 4
screening draws through the remaining fidelities once; the reported finalist is the one with the
lowest final-stage fitness in that pool. Same screening evaluation budget.

**Options:**
- **A (recommended) — describe the code:** rewrite P492 and the Table 3.11 row to the four-candidate
  pool, e.g. "After the final generation, the four best screening candidates proceed through the
  higher fidelities and the best of them is kept."
- **B — change the code:** promote only the single best screening candidate (pool_size = 1).
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D11.1 — Clarify the materiality floor (F11, minor; §3.6.1, Appendix 3.G.5)

**What the paper says now (P544–P545):** "The materiality floor estimates how much of an apparent
gain a difference in compression could explain…"
**Proposed addition (§3.6.1):** "The floor rules out gains that cost mismatch could explain. It is
not a threshold for practical importance; practical relevance is reported through the matching
perplexity change (Equation 3.7) alongside the KL difference."
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D12.1 — Add the main search settings to §3.4 (F12, minor)

**Proposed table in §3.4** (values from Table 3.F.1; cross-reference Appendix 3.F for the rest):

| Setting | Value |
|---|---|
| Offspring λ | 16 |
| Generations (cap) | 200 |
| Patience | 40 generations |
| Initial draws (shared start) | 3 |
| Level switches per child | Poisson(μ = 2), clipped to [1, 3] |
| Cross-type probability | 0.3 |
| Operator-switch probability | 0.3 |
| Mutation attempts | 40 |

**Options:**
- **A (recommended) — yes:** add this table to §3.4.
- **B — move Table 3.F.1 into §3.4** instead of duplicating.
- **C — no.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D13.1 — Remove the three comments and fill the adviser placeholder (F13, minor)

**Comments in the draft:** (1) "study why OBS-only is only mentioned here and not SVD-only."
(answered by the locked F3 decision); (2) "q, is this like in a nutshell kind of framing of our
research questions?"; (3) "q".
**Placeholder:** title page `[Adviser Name, Rank/Title]` (highlighted, P7).
**Options:**
- **A (recommended) — yes:** delete all three comments and replace the placeholder with the
  adviser's name, rank/title (write the exact text under Other if you want me to fill it).
- **B — delete comments only**; leave the placeholder for you to fill.
- **Other (name and title to insert):** ____________________________________________

**Your answer:** ____________________________________________

### D14.1 — Fix two formulas (F14, minor)

- §2.6.8 variance formula currently reads "2Σk=1N−1(1 − k/N)γk" (subscripts/limits lost). Retype in
  the equation editor as 2 Σ_{k=1}^{N−1} (1 − k/N) γ_k (same symbols and kernel, proper
  sub/superscripts).
- Equation 2.7: the left side should be ‖(W − Ŵ) S‖²_F (X is used where the damped/whitening
  matrix S is meant).
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D14.2 — Widen narrow table columns (F14)

Tables 2.3, 3.1 and 4.1 split words ("criterion", "Section"). Widen the columns in Word and check
rendering.
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D15.1 — Make Table 3.1 use the §1.3.2 objective wording (F15, minor)

**Table 3.1 first column currently abbreviates the five objectives.** Replace each row with the
§1.3.2 wording verbatim:
1. "Design and construct an offline candidate database that pairs OBS and whitened SVD at comparable
   compression levels, and verify the counted MACs of each entry against its executable matrix
   dimensions."
2. "Prepare disjoint WikiText-2 splits for covariance estimation, search fitness, and testing,
   verify their separation, and assess the stability of the calibration estimates."
3. "Design and implement the EvoHybrid-SLM search engine, record each run's seed and
   configuration, and verify that each accepted allocation satisfies its whole-model MAC budget."
4. "Measure test KL divergence, perplexity, and realized compression at the three target budgets,
   and record the operator and compression level of each block."
5. "Evaluate EvoHybrid-SLM against the comparison methods at matched costs, estimate paired
   differences in test KL for each seed, and analyze how the search distributes compression across
   attention and MLP blocks."
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D16.1 — Analysis scripts and Appendix paths (F16, minor; also N7)

**Fact:** the repo has no script for the studentized interval or the Holm step, and Appendix 3.G
gives no file paths for its checks.

**Options:**
- **A — commit the scripts and cite their paths in Appendix 3.G** (e.g. the interval/Holm analysis
  and the bootstrap simulations), plus the sentence in §3.6: "The analysis code is fixed before the
  main runs."
- **B (recommended) — A, plus record the deferred status** of the zero-shot evaluation
  (`zero_shot: null`) in Table 3.11.
- **C — no code work**; state the absence as a limitation in Table 3.11.
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D17.1 — Run hours and GPU count (F17, minor; §3.4.5, Chapter 4)

**Proposed sentence (§3.4.5):** "A pilot search took about 3 hours on an RTX 4060, so 54 searches
need at most about 163 GPU-hours if random search takes as long." (Recount if D4.2 = B: 78 searches
≈ 240 GPU-h; or if D2.1 = A and the 9 ablation runs are dropped: 45 searches ≈ 138 GPU-h.)
Also add the GPU count (one RTX 4060, 8 GB) and the weeks mapping in Chapter 4
(Weeks 5–9 for the 54 searches).
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

---

## Part B — open items from the earlier audit register (Review §9) and two notes

### D18.1 — N1: the paper plans 54 searches, the register says 51 runs

**Fact:** the paper's matrix is 54 searches (5 searching arms incl. `hybrid_fixed_init` × 3 seeds ×
3 budgets = 45, plus 9 random) + 6 constructed uniform allocations = **60 compressed
configurations**. The register (B10, `11_BASELINES_AND_STATISTICS.md`) still says **51 runs** =
36 evolutionary + 9 random + 6 static, with 55 configurations including the 1.5B scale check.
**Options:**
- **A (recommended) — update the register** to 54 searches / 60 configs (and 0.5B 60 + 4 scale
  check = 64 across both models): rewrite B10's run count, the B06 note (random counted separately),
  and the arm-table paragraph.
- **B — trim the paper** back to 51 by dropping the 9 `hybrid_fixed_init` searches from the main
  matrix (also removes the §3.5.5 arm).
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D19.1 — N9: register C48 about bias entries

**What the paper says (§2.6.x, P366):** removing a query head "deletes its query rows, their bias
entries and the matching output columns."
**What register C48 (`04_OPERATOR_OBS.md`) says:** "Biases: Not pruned and not compensated; biases
stay dense."
**Options:**
- **A (recommended) — yes:** update C48 to: biases on the kept projections stay dense; the bias
  entries of removed query rows are deleted with the rows (no separate compensation, cost not
  counted in MACs).
- **B — no.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D20.1 — N11: LoRAPrune label

**What the paper says now (§2.3, P241):** "LoRAPrune combines pruning with low-rank
parameter-efficient fine-tuning (Zhang et al., 2023). The present study evaluates the compressed
models before any recovery training."
**Options:**
- **A (recommended) — yes:** add the outside-review-set label used for LS-PRISM (P242), e.g.
  "A related study outside the 40-paper review set, LoRAPrune…".
- **B — no.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D21.1 — A9: two task tests vs five approved in the contract

**What the paper does (§3.5.4, P512–P513):** ARC-Easy and PIQA only (60 compressed models + dense
= 122 model–task evaluations). **What the contract says (CONTRACT.md, V05/V06 approved
2026-12-13):** five tasks — ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande (MMLU optional).
**Options:**
- **A (recommended default) — keep the two-task subset** and update the contract/decision register
  row to record it (ARC-Easy + PIQA; three tasks deferred).
- **B — run all five** (adds ARC-Challenge, HellaSwag, WinoGrande to §3.5.4 and the grid; 61 × 5 =
  305 model–task evaluations).
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D22.1 — A10: combined methods missing; LS-PRISM not in Table 2.3

**Fact:** OATS, ARMOR and OPTISHEAR are absent from Chapter 2; Table 2.3 (approach comparison)
omits LS-PRISM (discussed in §2.3 P242 but outside Table 2.3).
**Options:**
- **A (recommended) — yes:** add OATS, ARMOR and OPTISHEAR to the related-work text/tables
  (Chapter 2, new §2.4 if D29.1 = B) with references to the bibliography; add LS-PRISM to Table 2.3.
- **B — add LS-PRISM to Table 2.3 only.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D23.1 — T15: AI roadmap citation could not be verified

**Where (§1.1, P171):** "In July 2024, the Philippine Department of Trade and Industry launched the
National AI Strategy Roadmap 2.0 and the Center for AI Research (Crismundo, 2024)."
**Options:**
- **A (recommended) — verify or replace:** check an accessible copy of Crismundo (2024); if it
  verifies, keep; otherwise replace with an accessible source or reword without the citation.
- **B — drop the citation** (keep the factual sentence only if sourced elsewhere).
- **Other (source URL):** ____________________________________________

**Your answer:** ____________________________________________

### D24.1 — V14: register says percentile interval; paper uses studentized

**Where:** `10_EVALUATION.md` V14: "…percentile 95 %, bootstrap seed recorded…". The paper
(§3.6.1 P538–P539) uses a nominal 95 % **studentized** circular moving-block bootstrap (b = 10,
10,000 resamples, Bartlett span 20).
**Options:**
- **A (recommended) — yes:** update V14's wording to the studentized interval with Bartlett span 20
  (and the block-length sensitivity at 5 windows).
- **B — no.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D25.1 — W5: calibration scope statement only in Table 3.11

**What §3.2.3 says now (§3.2.3 P343):** the sample-size paragraph ends without the scope caveat.
**Proposed sentence added to §3.2.3:** "The stability check covers layers 0, 11 and 23 of
Qwen2.5-0.5B; eleven of the twelve input spaces met the criterion, while the attention output
projection did not, leaving the other layers and Qwen2.5-1.5B unverified (Appendix 3.A)."
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D26.1 — Code: matching uses the hybrid's allowed operators for every arm

**Where:** `src/evohybrid/matching.py`. The adjustment search validates candidate moves against the
hybrid's allowed operators for every arm. No violation was found in 900 simulated cases (review
§8), so this is a safety change.
**Proposed change:** pass each arm's own `allowed` operators (from its `SearchProblem`) to the
matching step and add a unit test.
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D27.1 — Add LowRankArena to Chapter 2

**What it is (review §8):** `https://arxiv.org/pdf/2608.26389` compares SVD with structured pruning
at matched ratios; on Llama-3.1-8B, several SVD methods lose language-modelling quality sharply
under heavy compression while pruning declines more gradually — directly relevant to the thesis
question.
**Options:**
- **A (recommended) — yes:** add one sentence in Chapter 2 (related work, SVD vs pruning) and the
  reference to the bibliography.
- **B — no.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

---

## Part C — structure changes (Review §4)

### D28.1 — Shorten §1.4 by moving the statistics sentences to §3.6

**What to move (from §1.4):** the bootstrap/studentized-interval sentences (P196: "For each seed,
the nominal 95 % studentized interval from a paired circular block bootstrap describes…") and the
decision-rule sentences (P197: "At a given budget, EvoHybrid-SLM must have lower test KL than both
confirmatory rivals…") → §3.6 (they are already defined there). Keep in §1.4: model, blocks, data
splits, budgets (P190–P195), 1.5B scale check (P198), resource-use and no-speed-claim (P199). Under
D3.2 the two moved sentences also get the "three confirmatory rivals" wording.
**Options:**
- **A (recommended) — yes:** move them as described.
- **B — leave §1.4 as is.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D29.1 — §2.3 title and new §2.4 for combined methods

**Now:** §2.3 is "Single-Operator Non-Uniform and Evolutionary Search Spaces" (and its longest
paragraph is about combined methods); §2.4 "Second-Order Information in Post-Training Compression",
§2.5 gap, §2.6 concepts.
**Options:**
- **A — rename only:** §2.3 → "Search-Based Allocation".
- **B (recommended) — rename and split:** §2.3 → "Search-Based Allocation"; insert new §2.4
  "Methods That Combine Pruning and Low-Rank Compression" carrying LoSparse, LPAF, LoRAPrune and
  LS-PRISM (currently in §2.3 P241–P242) plus the missing combined methods from D22.1; shift the
  old §2.4–2.6 to §2.5–2.7. Renumber the pointers: 19 mentions of "Section 2.6"/"§2.6" (e.g. P204,
  P258, P326, P348, P363, P367, P369, P510, P532), the Table of Contents, and the Appendix
  references.
- **C — no change.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

### D30.1 — Decision-rule box opening §3.6.1

**Proposed box (5 lines, placed at the start of §3.6.1; updated for D3.1 = A):**

> **Decision rule (per budget).** A hybrid-vs-comparator cell supports a claim only if (1) the paired
> 95 % studentized interval for hybrid minus comparator is entirely below zero in every seed; (2) the
> seed-mean difference is more negative than minus the budget's materiality floor; and (3) the sign
> favours the hybrid in all three seeds and in the mean. A budget supports the RQ1 claim only if this
> holds against all three confirmatory rivals (fixed-rule, OBS-only, SVD-only). The budget p-value is
> the largest of the nine component p-values; no within-budget correction is applied. A claim spanning
> budgets carries Holm across 10 / 20 / 30 %.

**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D31.1 — Link each objective to an RQ (Review criterion 1)

**Proposed tags in §1.3.2:** Objective 1 (database) → RQ1; Objective 2 (splits) → RQ1; Objective 3
(search engine) → RQ3; Objective 4 (measure) → RQ1, RQ2; Objective 5 (compare/analyse) → RQ1, RQ2,
RQ3.
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D32.1 — Close §2.4 with the output-side curvature choice

**Proposed closing sentence, end of §2.4 (new §2.5 if D29.1 = B):** "This study uses this local
reconstruction objective with output-side curvature fixed to the identity (G = I), the same choice
for both operators (Sections 2.6.3 and 3.3.3); improvements from output-side curvature are outside
the scope."
**Options:** yes (recommended) · no · other: ______________________
**Your answer:** ____________________________________________

### D33.1 — Appendix numbering ("Appendix 3.A" inside "Appendix C")

**Options:**
- **A — leave as is.**
- **B (recommended) — leave as is for this submission**; note as a future formatting item.
- **C — renumber appendices consistently.**
- **Other:** ____________________________________________

**Your answer:** ____________________________________________

---

## Part D — work order once decisions are in (no answers needed)

1. Obtain adviser sign-off on the flagged items: D1.2 (test data), D2.1 (start design), D3.1
   (confirmatory family / R05), D4.2 if B (5 seeds), D21.1 if B (three extra task tests).
2. Apply the text-only corrections that have no design dependency: D5.1, D6.1, D6.2, D7.1, D7.2,
   D9.1, D11.1, D12.1, D13.1, D14.1, D14.2, D15.1, D17.1, D20.1, D25.1, D28.1, D30.1, D31.1, D32.1.
3. Record the design changes in the decision register: R05 and `01_RESEARCH_FORMULATION.md` (F3),
   `11_BASELINES_AND_STATISTICS.md` (D18.1; D4.2 if B), `12_ABLATIONS_AND_EXTENSIONS.md` (§3.5.5),
   `04_OPERATOR_OBS.md` C48 (D19.1), `10_EVALUATION.md` V14 (D24.1), contract task subset (D21.1).
4. Apply the code changes: D2.1/D2.2 shared parent and start keying, D10.1 random-search promotion,
   D26.1 matching allowed operators, D16.1 analysis scripts; run the test suite.
5. Recount after decisions: searches, configurations, models, pairs, task evaluations, GPU-hours,
   calendar (Chapter 4), §3.5.2, Table 3.11.
6. If D1.2 = B or D1.3 = rerun: update §3.2.1 / Table 3.2, §3.5.4 window counts and the Appendix 3.G
   simulations before the grid; never reuse pilot scores.
7. If D8.1/D8.2 keep the 1.5B check: run the timed 1.5B smoke search and add the figures.
8. If D6.3 = A: second screener sample and agreement statistics before the defence.
9. Regenerate the chapter PDF and re-run the anchor check on changed cross-references.

---

## Decision log (fill as answers arrive)

| Date | Decision | Answer |
|---|---|---|
| 2026-12-23 | F3 standing | LOCKED: SVD-only is in RQ1 (user) |
| 2026-12-23 | D1.1 | B — one disclosure sentence in §3.2.1; numbers + record paths in Appendix 3.G |
| 2026-12-23 | D1.2 | B — confirmatory test moves to WikiText-2 validation split; old test stream becomes exploratory; redo windows, dense PPL, Appendix 3.G simulations and dependent numbers |
| 2026-12-23 | D1.3 | Yes — seed 0 and all runs fresh under the final design; pilot scores only in the Appendix 3.G disclosure |
| 2026-12-23 | D2.1 | A — shared start: one screened parent (best of 3 draws by screening KL) per (budget, seed) for all searching arms; rewrite §3.4.4/§3.5.1/§3.5.5/§3.6.1; state operator-substitution caveat |
| 2026-12-23 | D2.2 | Yes — apply the rewrite in the paper + add shared-parent test; hybrid_fixed_init stays the deterministic fixed-rule allocation |
| 2026-12-23 | D3.1 | A — SVD-only enters the same confirmatory rule: beat all three rivals; budget p = max of nine component p-values; 27 confirmatory / 45 supporting / 72 total |
| 2026-12-23 | D3.2 | Yes — apply all 12 replacement edits and the 27 / 45 pair counts |
| 2026-12-23 | D3.3 | Yes — update the repo appendix note (Appendices-EG.md) to the three-rival confirmatory family |
| 2026-12-23 | D4.1 | Yes — add the scope sentence to §3.6.1 after P552 |
| 2026-12-23 | D4.2 | A — keep 3 seeds; counts 54 searches / 60 configs / 72 pairs / 122 task evals |
| 2026-12-23 | D5.1 | C — soften P229 and draft 1–2 §2.3 paragraphs (verify undiscussed list, read titles/abstracts, show draft first) |
| 2026-12-23 | D6.1 | Yes — E3 rewritten as Track-B-only wording |
| 2026-12-23 | D6.2 | Yes — E2 rewritten with 'except under Track D (… including unstructured second-order pruning such as SparseGPT)' |
| 2026-12-23 | D6.3 | OPEN — user to check whether a second team member is available for a re-screen sample |
| 2026-12-23 | D7.1 | Yes — rename Table 3.B.1 column to 'Probability that at least one truly worse child scores better than the parent' |
| 2026-12-23 | D7.2 | Yes — replace with 58 % of the mean (0.00145) / larger than the median (0.00057) sentence |
| 2026-12-23 | D8.1 | A — 1.5B scale check runs hybrid, OBS-only, SVD-only, fixed-rule at 20 %, seed 0 (4 configs; 64 across both models) |
| 2026-12-23 | D8.2 | A — run a timed 1.5B smoke search; quote measured wall time/peak memory and extrapolate the 4 configs |
| 2026-12-23 | D9.1 | Yes — fix both Figure 3.1 phrases (nearly unchanged within 0.1 % of the block; test split read by preliminary checks and reported metrics) |
| 2026-12-23 | D10.1 | A — describe the code's four-candidate finalist pool in §3.5.1 and Table 3.11 |
| 2026-12-23 | D11.1 | Yes — add floor clarification (§3.6.1 + App. 3.G.5) with the Equation 3.7 log-perplexity difference reported alongside KL |
| 2026-12-23 | D12.1 | Leave F12 unaddressed — settings stay only in Appendix 3.F |
| 2026-12-23 | D13.1 | C — leave comments and adviser placeholder as is (F13 unaddressed for now) |
| 2026-12-23 | D14.1 | Yes — retype variance formula and correct Eq. 2.7 left side to ‖(W − Ŵ) S‖²_F |
| 2026-12-23 | D14.2 | Yes — widen Tables 2.3, 3.1, 4.1 columns |
| 2026-12-23 | D15.1 | Yes — copy §1.3.2 wording into Table 3.1 |
| 2026-12-23 | D16.1 | SKIPPED for now (revisit before defence) |
| 2026-12-23 | D17.1 | Yes — add 3 h pilot / ~163 GPU-h for 54 searches sentence, GPU count, and Chapter 4 weeks mapping |
| 2026-12-23 | D18.1 | A — update the register (B10) to 54 searches / 60 configs (64 across both models) |
| 2026-12-23 | D19.1 | Yes — update C48 to match the paper (removed query-row biases deleted with the rows) |
| 2026-12-23 | D20.1 | Yes — mark LoRAPrune as outside the 40-paper review set in §2.3 |
| 2026-12-23 | D21.1 | A — keep ARC-Easy + PIQA; update contract/register to record the two-task subset and deferred three tasks |
| 2026-12-23 | D22.1 | A — add OATS, ARMOR, OPTISHEAR to Chapter 2 with references; add LS-PRISM to Table 2.3 |
| 2026-12-23 | D23.1 | A — reword §1.1 sentence: Crismundo cites only the CAIR launch; Roadmap 2.0 clause sourced separately or dropped |
| 2026-12-23 | D24.1 | Yes — update register V14 to the studentized interval |
| 2026-12-23 | D25.1 | SKIPPED for now |
| 2026-12-23 | D26.1 | Yes — fix `matching.py` to per-arm allowed operators + unit test |
| 2026-12-23 | D27.1 | Yes — add LowRankArena sentence in Chapter 2 + reference |
| 2026-12-23 | D28.1 | A — move P196 (bootstrap/interval) and P197 (decision rule) from §1.4 to §3.6 |
| 2026-12-23 | D29.1 | B — retitle §2.3 'Search-Based Allocation'; insert new §2.4 combined methods; renumber §2.4–2.6 → §2.5–2.7 + refs |
| 2026-12-23 | D30.1 | Yes — add the five-line decision-rule box at the start of §3.6.1; move simulation detail after it |
| 2026-12-23 | D31.1 | Yes — add RQ tags to the five objectives (1→RQ1; 2→RQ1; 3→RQ3; 4→RQ1,RQ2; 5→RQ1,RQ2,RQ3) |
| 2026-12-23 | D32.1 | Yes — add the closing §2.4 sentence on G = I local objective (new §2.6 under D29.1) |
| | | |
| | | |