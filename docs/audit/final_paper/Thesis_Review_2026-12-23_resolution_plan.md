# Resolution plan — Thesis_Review_2026-12-23

| | |
|---|---|
| Review | `Thesis_Review_2026-12-23.md` (final-paper review, 2026-12-23) |
| Paper under review | `FinalPaperForReview.docx` (repo copy: `docs/thesis/HaganasSerateVillanueva_Thesis.docx`) |
| Repo state at review | `a679f51` |
| Verdict | **70.0 / 100 — Major revisions needed** (1 critical, 7 major, 9 minor findings; plus 12 open items from the earlier audit, Section 9) |
| Plan written | 2026-12-23 |

**Locked decision (user, 2026-12-23):** **F3 — SVD-only is included in RQ1.** The sub-decisions
for how it enters the decision rule are D3.1–D3.3 below.

## How to use this file

1. **Quick pass:** tick **Approve** (or **No**) in the *Quick approval sheet* below. An approved row
   takes the recommended option stated there.
2. **Detailed pass:** each decision block has its own checkboxes (yes/no or multiple choice, plus an
   `Other:` line for free-form answers). Tick one box per decision — or reply with IDs
   (`D2.1=B`, `D4.2=A`, `rest = approve recommended`).
3. Anything marked **adviser sign-off** must be agreed with the adviser before it is applied,
   because it changes the design of record (R05/chapter plan), not just wording.

---

## Quick approval sheet

| ID | Finding / item | Decision (recommended option) | Approve? |
|---|---|---|---|
| D1.1 | F1 — disclose the pilot test result | Add the disclosure paragraph to §3.2.1 + Appendix 3.G | ☐ Yes ☐ No |
| D1.2 | F1 — final test data | **B** (fresh WikiText-2 validation stream) **or A** (keep test, disclose) — see block | ☐ Approve recommended (A) ☐ other in D1.2 |
| D1.3 | F1 — rerun seed 0 | Yes: fresh runs under the final design, pilot not reused | ☐ Yes ☐ No |
| D2.1 | F2 — starting-allocation design | **A** (shared start, as current code) | ☐ Approve A ☐ other in D2.1 |
| D2.2 | F2 — code/paper edit | Yes: implement D2.1 in code + text + test | ☐ Yes ☐ No |
| D3.1 | F3 — statistical standing of SVD-only (in RQ1, locked) | **A** — same confirmatory rule as fixed-rule and OBS-only (intersection of three) | ☐ Approve A ☐ other in D3.1 |
| D3.2 | F3 — propagate wording/counts | Yes: update all listed locations | ☐ Yes ☐ No |
| D3.3 | F3 — Appendix 3.G illustrative-family note | Yes: state the confirmatory third member is SVD-only, not random | ☐ Yes ☐ No |
| D4.1 | F4 — claim scope | Yes: add the allocation-scope sentence to §3.6.1 | ☐ Yes ☐ No |
| D4.2 | F4 — seeds | **A** — keep 3 seeds (add the sentence) | ☐ Approve A ☐ B (5 seeds) ☐ other |
| D5.1 | F5 — 21 of 40 studies undiscussed | **C** — add search-study paragraphs AND soften the claim | ☐ Approve C ☐ other in D5.1 |
| D6.1 | F6 — E3 eligibility rule | Yes: rewrite as reviewer proposes | ☐ Yes ☐ No |
| D6.2 | F6 — E2 eligibility rule | Yes: add "except under Track D" + SparseGPT explicit | ☐ Yes ☐ No |
| D6.3 | F6 — AI-assisted screening | **B** (disclose only) or **A** (second member 10% sample) | ☐ Approve B ☐ A ☐ other |
| D7.1 | F7 — Table 3.B.1 column label | Yes: rename to "Probability that at least one truly worse child scores better than the parent" | ☐ Yes ☐ No |
| D7.2 | F7 — "60% of the median" sentence | Yes: correct to 58% of the mean / larger than median | ☐ Yes ☐ No |
| D8.1 | F8 — 1.5B scale-check methods | **A** — hybrid, OBS-only, SVD-only, fixed-rule at 20%, seed 0 | ☐ Approve A ☐ other in D8.1 |
| D8.2 | F8 — 1.5B timing estimate | **A** — measure a timed 1.5B smoke search and quote it | ☐ Approve A ☐ drop check ☐ other |
| D9.1 | F9 — Figure 3.1 wording | Yes: both corrections | ☐ Yes ☐ No |
| D10.1 | F10 — random search promotion (paper vs code) | **A** — describe the code (four-candidate pool) | ☐ Approve A ☐ change code ☐ other |
| D11.1 | F11 — materiality-floor clarification | Yes: add the sentence + report matching perplexity | ☐ Yes ☐ No |
| D12.1 | F12 — search settings in §3.4 | Yes: add the small settings table to §3.4 | ☐ Yes ☐ No |
| D13.1 | F13 — comments + adviser placeholder | Yes: delete 3 comments, fill name | ☐ Yes ☐ No |
| D14.1 | F14 — two formulas | Yes: retype variance formula; fix Eq. 2.7 left side | ☐ Yes ☐ No |
| D14.2 | F14 — table widths | Yes: widen Tables 2.3, 3.1, 4.1 columns | ☐ Yes ☐ No |
| D15.1 | F15 — objective wording §1.3.2 vs Table 3.1 | Yes: copy §1.3.2 wording into Table 3.1 | ☐ Yes ☐ No |
| D16.1 | F16 / N7 — analysis scripts | **C** — commit scripts, cite paths in App. 3.G, add freeze sentence | ☐ Approve C ☐ other |
| D17.1 | F17 — run hours and GPUs | Yes: add the measured hours sentence to §3.4.5/Ch. 4 | ☐ Yes ☐ No |
| D18.1 | Sec. 9 N1 — 54 searches vs 51 registered | **A** — update the decision register to the paper's 54/60 matrix | ☐ Approve A ☐ trim paper ☐ other |
| D19.1 | Sec. 9 N9 — C48 bias entry | Yes: update decision register C48 | ☐ Yes ☐ No |
| D20.1 | Sec. 9 N11 — LoRAPrune label | Yes: mark LoRAPrune outside the 40 | ☐ Yes ☐ No |
| D21.1 | Sec. 9 A9 — task tests (2 vs 5 approved) | **A** — keep ARC-Easy + PIQA, update contract/register to the two-task subset | ☐ Approve A ☐ add 3 tests ☐ other |
| D22.1 | Sec. 9 A10 — missing combined methods | Yes: add OATS, ARMOR, OPTISHEAR; add LS-PRISM to Table 2.3 (see D29.1) | ☐ Yes ☐ No |
| D23.1 | Sec. 9 T15 — AI roadmap citation | **A** — verify an accessible source, keep or replace | ☐ Approve A ☐ drop ☐ other |
| D24.1 | Sec. 9 V14 — register says percentile, paper studentized | Yes: update register V14 to the studentized interval | ☐ Yes ☐ No |
| D25.1 | Sec. 9 W5 — calibration scope sentence | Yes: add three-layer scope statement to §3.2.3 | ☐ Yes ☐ No |
| D26.1 | Code — matching uses hybrid allowed-operators for every arm | Yes: pass each arm's own allowed operators to `matching.py` | ☐ Yes ☐ No |
| D27.1 | Review §8 — LowRankArena addition | Yes: cite in Chapter 2 (related work) | ☐ Yes ☐ No |
| D28.1 | Sec. 4 — shorten §1.4 | **A** — move bootstrap/Holm/materiality sentences to §3.6 | ☐ Approve A ☐ keep ☐ other |
| D29.1 | Sec. 4 — §2.3 retitle + new §2.4 | **B** — retitle and insert combined-methods section, renumber | ☐ Approve B ☐ rename only ☐ no |
| D30.1 | Sec. 4 — §3.6.1 decision-rule box | Yes: add five-line box opening §3.6.1 | ☐ Yes ☐ No |
| D31.1 | Review criterion 1 — objectives ↦ RQ mapping | Yes: add one RQ tag per objective in §1.3.2 | ☐ Yes ☐ No |
| D32.1 | Sec. 4 — §2.4 output-side curvature closure | Yes: add closing sentence naming the G = I local-curvature choice | ☐ Yes ☐ No |
| D33.1 | Sec. 4 — "Appendix 3.A inside Appendix C" numbering | **B** — leave as is (low priority) | ☐ Approve B ☐ renumber ☐ other |

**Adviser sign-off required before applying:** D1.2 (test data), D2.1 (start design), D3.1 (confirmatory
family — R05 is still Proposed), D4.2 option B (if 5 seeds), D21.1 option B (if adding three task tests).

---

## Part A — The 17 findings

### F1 (Critical) — Pilot test results undisclosed; test stream already used for the main comparison

**Where:** §1.4, §3.1, §3.2.1, Figure 3.1 caption, Appendix 3.G. Repo: `docs/audit/methodology/fixed_operator_vs_hybrid_v4_t020_s0_2026-12-20.md`, `fixed_init_hybrid_ablation_results_2026-12-20.md`.
**Fact:** at 20 %, seed 0, the pilot gave hybrid test KL 0.3464 vs fixed-rule 0.3442 (fixed rule better
by 0.0022; interval excludes zero). Both pilot arms began from a shared start. The paper says the test
stream was used only for protocol checks.

**D1.1 — Disclose the pilot result (§3.2.1 + Appendix 3.G)**
- [ ] **Yes (recommended):** insert the reviewer's disclosure text, adapted to the wording of the paper:
  > "Before this proposal was finalized, one-seed pilot runs at the 20 % budget were also scored on the
  > test stream. Fixed-rule search obtained a test KL of 0.3442 and EvoHybrid-SLM 0.3464. Both searches
  > began from a shared starting allocation. These pilot scores are exploratory and will not enter the
  > confirmatory analysis."
- [ ] Yes, shorter: one sentence in §3.2.1 plus a paragraph in Appendix 3.G pointing to the pilot records.
- [ ] No — do not disclose.
- [ ] Other: ____________________________________________

**D1.2 — Which stream carries the confirmatory test** *(adviser sign-off required; data change)*
- [ ] **A (recommended default; reviewer's first fix):** keep the WikiText-2 **test** stream as the
  confirmatory evaluation; disclose the pilot (D1.1); explain when and why the starting-point design
  changed; rerun seed 0 under the final design; state as a limitation that the test stream was seen by
  the pilot. Counts and windows unchanged (146 × 2,048 = 298,862 positions).
- [ ] **B (fresh test; stronger protection, more work):** make the WikiText-2 **validation** split the
  confirmatory test and treat the old test stream as exploratory (pilot stays where it is). Requires:
  new window count and bootstrap simulations on the validation stream (§3.5.4, Appendix 3.G tables),
  updates to §1.4, §3.2.1, §3.5.4, §3.6.1, Table 3.2, abstract, and the 1.5B scale-check text.
  Do **not** use WikiText-103 test as the "fresh" set (same text as WikiText-2 test per review).
- [ ] **C:** keep test as confirmatory **and** add the validation stream as a second, descriptive
  evaluation (both reported; simulation on both streams).
- [ ] Other: ____________________________________________

**D1.3 — Rerun seed 0 under the final design**
- [ ] **Yes (recommended):** the final grid includes fresh seed-0 runs under the chosen F2 design; the
  pilot scores are not reused anywhere in the confirmatory analysis.
- [ ] No — reuse the pilot seed-0 result.
- [ ] Other: ____________________________________________

### F2 (Major) — Hybrid and its main rivals can start from different allocations; code does something else

**Where:** §3.4.4 (P435), §3.5.1 (P488/P491), §3.6.1 (P531). Code: `experiments.py` (`shared_starts`),
`algorithm.py` (`build_problem`, `run`, `adopt_allocation`, `hybrid_fixed_init`).
**Fact:** the paper says each search draws its own three starts; the code draws the hybrid's best of
three and gives the same rung vector to every searching arm (expressed in each arm's permitted
operators, then repaired to the band). The paper says `fixed_rule` and the hybrid-fixed-init baseline
share their three fixed-rule draws; the code gives `hybrid_fixed_init` its own deterministic fixed start
and no shared parent.

**D2.1 — Starting-point design for the RQ1 arms** *(adviser sign-off required)*
- [ ] **A (recommended; matches current code):** one shared start per (budget, seed) for all searching
  arms — the hybrid's best of three screened draws, same rung vector expressed in each arm's permitted
  operators, band-repaired. Rewrite §3.4.4 (P435), §3.5.1 (P488/P491) and §3.6.1 (P531) so the paper no
  longer claims per-arm starts; the "three draws" belong to the shared screen. RQ1 then compares
  operator freedom and level search from a common start. `hybrid_fixed_init` becomes either a defined
  ablation (starts from fixed-rule's endpoint, see D2.2) or is dropped from the main matrix (45→36
  searches; resolves N1 the other way).
- [ ] **B (keep the paper; change the code):** each searching arm draws its own three feasible starts
  with its own permitted operators; `fixed_operator` and `hybrid_fixed_init` share the three fixed-rule
  draws and the winning parent. Code change in `experiments.py` (key shared starts by arm; share only
  within the fixed-rule pair) + test. §3.6.1 keeps the "complete search procedures" paragraph and its
  initialization limitation; §3.5.5 text stays as written. Run count unchanged (54).
- [ ] **C:** A plus a real initialization ablation — `hybrid_fixed_init` is defined as the standard
  hybrid started from the **final allocation** of fixed-rule search at the same budget and seed
  (needs code + text; adds a post-fixed-rule continuation contrast).
- [ ] Other: ____________________________________________

**D2.2 — Implement the chosen design in code and paper**
- [ ] **Yes (recommended):** apply the edits (code) and rewrite the matching §3.4.4/§3.5.1/§3.5.5/§3.6.1
  paragraphs; add a test that arms designated to share a parent receive a bitwise-identical starting
  allocation.
- [ ] No — text-only change (leave code as it is; only safe if D2.1 = A and the text is rewritten to match).
- [ ] Other: ____________________________________________

### F3 (Major) — SVD-only search is run but is not a required rival

**LOCKED:** SVD-only enters RQ1. No outward reason for excluding it is needed any more; the remaining
question is its statistical standing and the propagation of the change.

**D3.1 — Statistical standing of SVD-only in the RQ1 decision rule** *(adviser sign-off required; changes R05)*
- [ ] **A (recommended; smallest change to §3.6.1):** the **same confirmatory rule** as fixed-rule and
  OBS-only. Within a budget the claim is the intersection over **three** rivals and three seeds: beat
  all three, each seed's paired 95 % interval below zero, seed-mean gap beyond the materiality floor,
  same sign in all three seeds and the mean. Budget p-value = largest of the **nine** component
  p-values; no within-budget correction; cross-budget Holm unchanged. Counts: confirmatory pairs
  18 → **27** (9 per budget); supporting pairs 54 → **45** (27 + 18 initialization); total **72 unchanged**.
- [ ] **B:** three separate confirmatory claims — each rival tested on its own, with Holm across the
  three rivals (or nine cells) within a budget. Stronger multiplicity protection, lower power.
- [ ] **C:** name SVD-only as a rival in RQ1 but keep it "supporting" for the decision rule (fixed-rule
  and OBS-only remain the two confirmatory contrasts). Note: this reads as including SVD-only in RQ1
  while still not requiring it to be beaten; a panel can say the inconsistency remains.
- [ ] Other: ____________________________________________

**D3.2 — Propagate the wording and counts**
- [ ] **Yes (recommended):** update every place that names the confirmatory rivals or counts pairs:
  §1.2 RQ1 (P178); §1.3.1 general objective (P183); §1.4 (P195, P197); §3.5.1 (P487); §3.6.1 (P530,
  P542, P548, P552); Appendix 3.G (P711, P715); Table 3.9 condition captions if they label confirmatory
  arms; §1.3.2 objectives if they name rivals. Then grep the final text for "both confirmatory",
  "two rivals", "six confirmatory", "18 pairs", "both rivals".
- [ ] No.
- [ ] Other: ____________________________________________

**D3.3 — Appendix 3.G illustrative-family note** (currently says an illustrative OBS-only/SVD-only/random
family is not adopted)
- [ ] **Yes (recommended):** reword so the note matches the adopted family (confirmatory = fixed-rule,
  OBS-only, SVD-only; random stays a control).
- [ ] No — leave the note as is.
- [ ] Other: ____________________________________________

### F4 (Major) — Three seeds; "superiority" not limited to the allocations found

**Where:** §1.3.1, §3.6.1, Appendix 3.G.4. **Fact:** intervals cover passage variation, not search
variation; if two methods were equally good, one would still win all three seeds with probability
0.5³ = 12.5 %.

**D4.1 — Add the claim-scope sentence to §3.6.1**
- [ ] **Yes (recommended):**
  > "A superiority claim refers to the allocations found by the three seeds. It does not estimate how
  > often the search procedure would win over new seeds."
- [ ] No.
- [ ] Other: ____________________________________________

**D4.2 — Seed count** *(option B needs adviser sign-off)*
- [ ] **A (recommended; matches the review's Optional list):** keep 3 seeds for the confirmatory block
  (and 3 for random; 1 for the two constructed uniform arms); add D4.1; report mean ± range across seeds.
  Grid stays 54 searches, 60 compressed configurations, 61 models, 72 pairs, 122 task evaluations.
- [ ] **B:** 5 seeds (add seeds 3–4) for the confirmatory set — hybrid, fixed-rule, OBS-only, SVD-only —
  at all three budgets: **+24 searches** (78 total; ~+72 GPU-h at ~3.05 h/search); recount searches,
  configurations (60 → 84), models (61 → 85), task evaluations (122 → 170), pairs, calendar, and §3.5.2.
- [ ] **C:** 5 seeds for hybrid/fixed-rule/OBS-only only (the review's 18-search figure) — conflicts with
  the locked F3 unless SVD-only stays outside the confirmatory rule.
- [ ] Other: ____________________________________________

### F5 (Major) — 21 of 40 studies never discussed in Chapter 2

**Where:** §2.1.3 vs §2.2–2.5. Most of the 19 search studies are in the undiscussed group.

**D5.1 — How to close the gap**
- [ ] **A (reviewer's first fix):** add 1–2 comparison paragraphs to §2.3 grouping studies by what they
  search (layers, ratios, ranks), how they score candidates, and what budget they use.
- [ ] **B:** soften the §2.1.3 sentence to "Representative studies are discussed in Sections 2.2–2.5."
- [ ] **C (recommended):** both — add the search-study paragraphs **and** soften the claim for the
  remaining undiscussed studies.
- [ ] Other (name the studies/paragraphs you want): ______________________

### F6 (Major) — Review eligibility rules (E2, E3) clash with included studies; screening was AI-assisted with no second screener

**Where:** Table 2.1, §2.1.1, §2.1.2.

**D6.1 — Rewrite E3**
- [ ] **Yes (recommended):** "Track B only: uses uniform or heuristic levels without a search; or
  addresses none of the review tracks."
- [ ] No.
- [ ] Other: ____________________________________________

**D6.2 — Rewrite E2**
- [ ] **Yes (recommended):** add "except under Track D" and allow SparseGPT explicitly.
- [ ] No.
- [ ] Other: ____________________________________________

**D6.3 — Second screener** *(can be done before defense)*
- [ ] **A:** have a second member screen a random sample (e.g. 10 % of records; or all 40 included + a
  random excluded sample) and report agreement (counts, κ) in §2.1.2.
- [ ] **B (recommended default for time):** no second screener; keep the §2.1.2 disclosure and add it to
  Table 3.11 limitations.
- [ ] Other (name the sample size / who screens): ______________________

### F7 (Major) — Table 3.B.1 column label and the "60 % of the median" sentence are wrong

**Fact:** the code measures how often *at least one* truly worse child scores better than the parent;
the half-width is 58 % of the **mean** move (0.00084 ÷ 0.00145), 148 % of the median (0.00057).

**D7.1 — Rename the column** to "Probability that at least one truly worse child scores better than the parent"
- [ ] **Yes (recommended)**  - [ ] No  - [ ] Other: ______________________

**D7.2 — Fix the sentence** to "about 58 % of the mean move and larger than the median move (0.00057),
so the sign of a typical small move is uncertain."
- [ ] **Yes (recommended)**  - [ ] No  - [ ] Other: ______________________

### F8 (Major) — The 1.5B scale check has no named methods and no time/memory estimate

**Where:** Abstract; §1.4; §3.1.1; §3.5.2; Table 4.1.

**D8.1 — Methods in the 1.5B scale check (20 % budget, seed 0)**
- [ ] **A (recommended; matches register B10):** hybrid, OBS-only, SVD-only and fixed-rule search
  (4 configurations; 0.5B matrix 60 + 4 = 64 compressed configurations across both models).
- [ ] **B:** hybrid only (1 configuration) — describe as a single-model probe.
- [ ] **C:** hybrid, fixed-rule and SVD-only (drop OBS-only to save time).
- [ ] Other: ____________________________________________

**D8.2 — Time and memory estimate**
- [ ] **A (recommended):** run a timed 1.5B smoke search (short generation count, same config) and quote
  measured wall time and peak memory, then the extrapolated hours for D8.1's configuration count.
- [ ] **B:** drop the 1.5B scale check from the abstract, §1.4, §3.1.1, §3.5.2 and Table 4.1; state as
  future work.
- [ ] **C:** keep the check, state explicitly that no timed 1.5B run exists yet and give the estimate as
  an extrapolation from the 0.5B timing (labelled as such).
- [ ] Other: ____________________________________________

### F9 (Minor) — Figure 3.1 contradicts the text twice

**D9.1 — Correct figure wording**
- [ ] **Yes (recommended):** replace "leaves the budget unchanged" with "nearly unchanged (within 0.1 %
  of the block)" and "only by the reported metrics" with "the test split by preliminary checks and the
  reported metrics" (adjust if D1.2 = B).
- [ ] No  - [ ] Other: ______________________

### F10 (Minor) — Random search promotes one candidate in the paper; the code promotes four

**Where:** §3.5.1 (P492), Table 3.11. Code: `random_search_staged`.

**D10.1 — Which side moves**
- [ ] **A (recommended):** describe the code — four-candidate finalist pool, best kept at the final
  stage; rewrite §3.5.1 and the Table 3.11 row.
- [ ] **B:** change the code to promote only the single best screening candidate.
- [ ] **C:** change the code to a pool of one **and** keep the paper's wording (equivalent to B).
- [ ] Other: ____________________________________________

### F11 (Minor) — Materiality floor is about cost mismatch, not practical importance

**D11.1 — Clarify**
- [ ] **Yes (recommended):** add "The floor rules out gains that cost mismatch could explain. It is not
  a threshold for practical importance." to §3.6.1 / Appendix 3.G.5 and report the matching perplexity
  change.
- [ ] No  - [ ] Other: ______________________

### F12 (Minor) — Main search settings appear only in Table 3.F.1

**D12.1 — Add a small settings table to §3.4**
- [ ] **Yes (recommended):** offspring λ = 16, generations 200, patience 40, three starts, mutation
  probabilities 0.3 / 0.3, cross-type 0.3 — with a pointer to Appendix 3.F for the rest.
- [ ] Yes, but move Table 3.F.1 into §3.4 instead of duplicating it.
- [ ] No  - [ ] Other: ______________________

### F13 (Minor) — Three comments and "[Adviser Name, Rank/Title]" remain

**D13.1 — Clean up**
- [ ] **Yes (recommended):** delete the three comments (comment 1 "study why OBS-only is only mentioned
  here and not SVD-only" is answered by the locked F3 decision; comment 2 "q, is this like in a nutshell
  kind of framing" and comment 0 "q" are removed) and fill in the adviser's name and rank/title.
- [ ] Yes, but keep the comments until after the adviser signs off.
- [ ] Other (give the exact name/title to insert): ______________________

### F14 (Minor) — Formula in §2.6.8 garbled; Equation 2.7 not exact; narrow columns split words

**D14.1 — Formulas**
- [ ] **Yes (recommended):** retype the variance formula "2Σk=1N−1(1 − k/N)γk" in the equation editor with
  proper subscripts and limits; write the left side of Equation 2.7's error as ‖(W − Ŵ)S‖²_F.
- [ ] Fix only the variance formula.
- [ ] No  - [ ] Other: ______________________

**D14.2 — Tables 2.3, 3.1, 4.1 column widths**
- [ ] **Yes (recommended):** widen so "criterion" and "Section" do not split (check in Word).
- [ ] No  - [ ] Other: ______________________

### F15 (Minor) — Objectives worded differently in §1.3.2 and Table 3.1

**D15.1 — Sync Table 3.1**
- [ ] **Yes (recommended):** copy the §1.3.2 wording into Table 3.1 (and whichever objective text D3.2
  changes, if any).
- [ ] Other: ____________________________________________

### F16 (Minor) — No analysis scripts in repo; `zero_shot` is null

**Where:** §3.6.1, §3.5.4; `src/`, `configs/qwen05_probe.json`. Also N7 (Appendix 3.G checks have no file paths).

**D16.1 — Close the reproducibility gap**
- [ ] **A:** commit the studentized-interval and Holm analysis/simulation scripts and cite their paths in
  Appendix 3.G; add a sentence in §3.6 that the analysis code is fixed before the main runs.
- [ ] **B (recommended):** A, plus record the `zero_shot: null` status in Table 3.11 (deferred evaluations).
- [ ] **C:** no code work — accept as a stated limitation.
- [ ] Other: ____________________________________________

### F17 (Minor) — No hours per search and no GPU count

**D17.1 — Add the run-cost sentence**
- [ ] **Yes (recommended):** add to §3.4.5 / Chapter 4: "A pilot search took about 3 hours on an RTX
  4060, so 54 searches need at most about 163 GPU-hours." Recompute the numbers after D4.2 (if B: 78
  searches ≈ 240 GPU-h) and after any F2 change to the run count.
- [ ] No  - [ ] Other: ______________________

---

## Part B — Open items from the earlier audit register (Review §9)

**D18.1 — N1: the paper plans 54 searches; the register says 51 runs**
- [ ] **A (recommended):** update the decision register (B10 in `11_BASELINES_AND_STATISTICS.md`,
  B06/B10 runs counts) to the paper's matrix: 54 searches (5 evolutionary × 3 seeds × 3 budgets = 45,
  including the nine `hybrid_fixed_init` runs of §3.5.5; + 9 random) and 60 compressed configurations
  (54 + 6 uniform constructions).
- [ ] **B:** return the paper to the registered 51 by dropping the nine `hybrid_fixed_init` searches
  from the main matrix (also removes the §3.5.5 arm).
- [ ] Other: ____________________________________________

**D19.1 — N9: decision register C48 (bias entries removed with a head)**
- [ ] **Yes (recommended):** update C48 in the decision register so it matches the paper.
- [ ] No  - [ ] Other: ______________________

**D20.1 — N11: LoRAPrune not marked as outside the 40**
- [ ] **Yes (recommended):** add the outside-review-set label to LoRAPrune in §2.3.
- [ ] No  - [ ] Other: ______________________

**D21.1 — A9: the paper uses ARC-Easy + PIQA; the contract approved five tasks** *(option B needs sign-off)*
- [ ] **A (recommended default):** keep the two-task subset; update the contract/decision register to
  record the two-task subset and why.
- [ ] **B:** add ARC-Challenge, HellaSwag and WinoGrande (the remaining three approved tasks) to §3.5.4.
- [ ] Other: ____________________________________________

**D22.1 — A10: OATS, ARMOR, OPTISHEAR absent; Table 2.3 omits LS-PRISM**
- [ ] **Yes (recommended):** add OATS, ARMOR and OPTISHEAR to the related-work tables/text and add
  LS-PRISM to Table 2.3 (the new §2.4 of D29.1 is the natural home for the combined methods).
- [ ] Add only LS-PRISM to Table 2.3.
- [ ] No  - [ ] Other: ______________________

**D23.1 — T15: AI roadmap citation page would not load**
- [ ] **A (recommended):** verify an accessible copy of Crismundo (2024) / the roadmap citation; keep if
  verified, otherwise replace with an accessible source.
- [ ] **B:** drop the citation.
- [ ] Other (URL/replacement): ______________________

**D24.1 — V14: the register says percentile interval; the paper is studentized**
- [ ] **Yes (recommended):** update register V14 (statistics audit decision matrix) to the studentized
  interval the paper uses.
- [ ] No  - [ ] Other: ______________________

**D25.1 — W5: calibration check covers three layers; only Table 3.11 says so**
- [ ] **Yes (recommended):** add the three-layer (0, 11, 23) scope sentence to §3.2.3.
- [ ] No  - [ ] Other: ______________________

**D26.1 — Code weakness noted in Review §8: `matching.py` checks every arm with the hybrid's allowed operators**
- [ ] **Yes (recommended):** pass each arm's own allowed operators to the matching step and add a test;
  no violation was found in 900 simulated cases, so this is a safety change.
- [ ] No — leave as is.
- [ ] Other: ____________________________________________

**D27.1 — LowRankArena (arXiv 2608.26389)**
- [ ] **Yes (recommended):** add a sentence in Chapter 2 (related work, SVD vs structured pruning at
  matched ratios) and the reference to the bibliography.
- [ ] No  - [ ] Other: ______________________

---

## Part C — Structure changes recommended in Review §4

**D28.1 — Shorten §1.4**
- [ ] **A (recommended):** keep model, data, budgets, compared methods and limits in §1.4; move the
  bootstrap, Holm and materiality-floor sentences to §3.6 (where they are already defined).
- [ ] B: leave §1.4 as is.
- [ ] Other: ____________________________________________

**D29.1 — §2.3 title and the missing combined-methods section**
- [ ] **A:** retitle §2.3 "Search-Based Allocation" only.
- [ ] **B (recommended):** retitle §2.3 and insert a new §2.4 "Methods That Combine Pruning and Low-Rank
  Compression" with LoSparse, LPAF, LoRAPrune, LS-PRISM (and the missing combined methods of D22.1);
  current §2.4–2.6 shift to §2.5–2.7; renumber in-text references, Table of Contents and any pointer
  to "Section 2.6".
- [ ] No change.
- [ ] Other: ____________________________________________

**D30.1 — Decision-rule box in §3.6.1**
- [ ] **Yes (recommended):** open §3.6.1 with a five-line box stating the three-part decision rule
  (updated for D3.1: all three rivals) and move the simulation details after it.
- [ ] No  - [ ] Other: ______________________

**D31.1 — Objective ↦ RQ mapping (Review criterion 1)**
- [ ] **Yes (recommended):** add one RQ tag to each objective in §1.3.2 (objective 1–5 → RQ1/RQ2/RQ3 as
  applicable).
- [ ] No  - [ ] Other: ______________________

**D32.1 — §2.4 ends without the output-side curvature choice**
- [ ] **Yes (recommended):** add a closing sentence in §2.4 (new §2.5 under D29.1-B) naming the study's
  choice: the local reconstruction objective with output-side curvature G = I (cross-referenced to
  §3.3.3).
- [ ] No  - [ ] Other: ______________________

**D33.1 — Appendix numbering ("Appendix 3.A" inside "Appendix C")**
- [ ] **A:** leave as is (low priority; the review rates it "Keep").
- [ ] **B (recommended):** leave as is for this submission; note as a future formatting item.
- [ ] **C:** renumber the appendices consistently.
- [ ] Other: ____________________________________________

---

## Part D — Tentative work order once decisions are in

*(checkboxes are just progress tracking)*

1. [ ] Obtain adviser sign-off on the items flagged above (F1 test data, F2 start design, F3/R05
       confirmatory family, F4 if 5 seeds, D21.1 if 3 extra tasks).
2. [ ] Apply the text-only corrections that have no design dependency: F7, F9, F11, F12, F13, F14, F15,
       D5.1, D6.1, D6.2, D7.x, D13.1, D15.1, D17.1, D20.1, D25.1, D28.1, D30.1, D31.1, D32.1.
3. [ ] Record the design changes in the decision register: R05/01_RESEARCH_FORMULATION.md (F3),
       11_BASELINES_AND_STATISTICS.md (D18.1, F4 if 5 seeds), 12_ABLATIONS_AND_EXTENSIONS.md (§3.5.5),
       C48 (D19.1), V14 (D24.1), contract task subset (D21.1).
4. [ ] Apply the code changes: F2 shared parent / start keying, F10 random-search promotion, D26.1
       matching allowed operators, D16.1 analysis scripts; run the test suite.
5. [ ] Recount after decisions: searches, configurations, models, pairs, task evaluations, GPU-hours,
       calendar (Chapter 4), §3.5.2, Table 3.11.
6. [ ] If D1.2 = B or D1.3 = rerun: update §3.2.1 splits table, §3.5.4 window counts and the Appendix
       3.G simulations before the grid; never reuse pilot scores.
7. [ ] If D8.1/D8.2 = keep the 1.5B check: run the timed 1.5B smoke search and add the measured figures.
8. [ ] If D6.3 = A: second screener sample and agreement statistics before the defense.
9. [ ] Regenerate the chapter PDF and re-run the anchor check on changed cross-references.

---

## Decision log (fill as answers arrive)

| Date | Decision | Answer |
|---|---|---|
| 2026-12-23 | F3 standing | **LOCKED: SVD-only is in RQ1** (user) |
| | | |
| | | |
