# Final paper audit v2 — `finalfinalfinal_paper.docx`

**Date:** 2026-12-21
**Object audited:** `C:\Users\joshua\AppData\Local\hermes\attachments\finalfinalfinal_paper.docx` (2,375,971 bytes; mtime 2026-12-21 20:36). 625 blocks: 591 paragraphs, 34 tables, 7 embedded figures, 92 headings; 26,638 paragraph words (4,916 more in tables). This is the first version that carries §3.5.5, §3.E.2, a rebuilt Appendix 3.G and the 54/60/122/72 counts.
**Previous version at a glance:** `Final_Paper.docx` (1,580,749 bytes, mtime 18:30): 556 blocks = 531 paragraphs + 25 tables, 7 figures, 80 headings, 24,488 paragraph words. It had four evolutionary searches (hybrid, OBS-only, SVD-only, fixed rule), 45 searches + 6 uniform allocations = **51** configurations of Qwen2.5-0.5B, **104** zero-shot evaluations = 2 × (51 + 1), 18 confirmatory + 36 supporting = **54** paired comparisons, no §3.5.5 and no §3.E.2; Appendix 3.G was one heading with four paragraphs and no table (while Chapter 3 cited 3.G.1–3.G.8 and Table 3.G.1); the cover named the three proponents. **Carried over unchanged from that file** (it has the same text as this version unless listed in §1 as changed): A1, A3, A4, A5, A7, A8, A9, A10, A11–A19; T1, T4–T10, T13–T16; W1, W3–W7, W9–W15; the three C.2 slips; the C.41/C.48/I03 compliance rows. **New in this version:** N1–N8, plus the 54/60/122/72 counts.
**Register audited against:** `AGENTS.md` (alignment-v2), `docs/vault/CONTRACT.md`, decision-matrix section files `docs/vault/decisions/decision_matrix/01…15` and `14_FREEZE_GATE.md`, `docs/audit/methodology/initialization_fairness_audit_2026-12-20.md`, at HEAD `7a1d1ee` (working tree otherwise as left by the previous audit commit `61c9e0a`).
**Relationship to the previous audit:** this supersedes the report on `Final_Paper.docx` (`Final_Paper_audit_2026-12-21.md`, commit `61c9e0a`), which audited the 556-block file summarised above and listed A1–A20 and T1–T16. A-numbers and T-numbers below carry that numbering; new findings are N1–N8. §1 records what changed.
**Method:** same as before: `python-docx` extraction in document order (paragraphs, tables, w:t and m:t), mechanical resolution of every Section / Table / Figure / Equation / Algorithm / Appendix pointer, bibliography–cite matching, arithmetic re-derived from printed values and from the register/probe/config/HF files, and the embedded figures read where relevant. Full-text verification of all 40 cited papers was not run (§9).
**Not edited:** the `.docx` was not modified.

---

## 0. Readiness verdict

| Question | Answer |
|---|---|
| Has the missing Appendix 3.G content been supplied? | **Yes.** Appendix 3.G now has 3.G.1–3.G.10 and Tables 3.G.1–3.G.9; every 3.G.n pointer now resolves, and the coverage ranges, trend check, slopes, dense PPL and five-window material are present (A2 fixed). |
| Are the old arithmetic slips gone? | **No.** "retaining 14 complete blocks in each resample" is still there and is now explicitly contradicted by 3.G.2 ("14 blocks … and the first six windows of a fifteenth block"); 31-of-40 (77.5 %) is still there against a bibliography with 32 of 40 (80.0 %) in 2024+; the cover has lost the authors' names. |
| Is the methodology still the registered one? | **No — the biggest new issue is a redesign that is not in the register.** The chapter now runs **five evolutionary searches** (the fifth is "Hybrid with fixed-rule initialization", §3.5.5), 54 searches, 60 configurations, 122 zero-shot evaluations and 72 paired comparisons; B01/B10/E09 still say six comparator arms and 51 runs, 12_ABLATIONS still says the ablation is outside Chapter 3 and A07 was descriptive at 20 %/seeds 0–1 only, and B04 still requires the fixed-rule arm to use the **same starting allocation** as the hybrid — which §3.4.4/§3.5.5 no longer give it. |
| Is the paper internally consistent? | **No, not yet.** A1 (attention path), A3 ("Chapter 4"), A4 (studentized vs percentile), A7 (30 % claim), A8 (test-split held-out claim), A9 (zero-shot subset/deferral), A10 (LS-PRISM), the 14-blocks wording, the empty TOC/lists and the truncated Table 3.11 cell all persist; three new 3.G tables have missing labels; Table 3.F.1's "Length 20 leaves too few blocks" is contradicted by the new 3.G.9. |
| Top five to fix | **N1** (design change: fifth arm + 54/60/122/72 not registered), **N2** (RQ1 arms no longer share a start), **A1** (attention path), **A4** (studentized vs percentile), **A7** (withdrawn 30 % claim). |

**Severity legend:** P0 = wrong, missing or self-contradictory; P1 = precision, compliance or a claim a panel can press; P2 = naming, build or lexical hygiene.

---

## 1. Delta from the previous version (`Final_Paper.docx`, 18:30) to this one

| Item | Previous version (`Final_Paper.docx`, 556 blocks) | This version (`finalfinalfinal_paper.docx`, 625 blocks) | Consequence |
|---|---|---|---|
| Appendix 3.G | One heading, four paragraphs (Dependence and block length; Resolution and power; Materiality floors; Matching diagnostic and interpolation); no 3.G.1–3.G.10 subsections and no table of its own, while Chapter 3 cited `Appendix 3.G.1`, `3.G.3`, `3.G.5`, `3.G.6`, `3.G.7`, `3.G.8` and `Table 3.G.1`. | Rebuilt: subsections 3.G.1–3.G.10, Tables 3.G.1–3.G.9; 3.G.2 separates Bartlett span from block length and states 14 blocks plus the first six windows of a fifteenth; 3.G.3/3.G.8 support the coverage ranges; 3.G.6 supports 13.08; 3.G.9/3.G.10 give sensitivity. | **A2 fixed.** A6 fixed in substance (N6 below remains). The five-window results the chapter promises now exist in 3.G.9/3.G.10. |
| §3.4.4 | Each search drew its own three candidates; fixed-rule and hybrid did not share a start in the text; the section contained the sentence "A raw draw rarely lands inside the band, because one MLP rung changes the whole-model reduction by about half the band width" and did not describe a fixed-rule-initialised hybrid. | Rewritten: per search draw three candidates, repair, screen; "Fixed-rule search and the hybrid baseline with fixed-rule initialization share the same three draws and winning parent"; the "A raw draw rarely…" sentence deleted. | A20 fixed. **New N2**: the shared start is now only between fixed-rule and the new baseline; standard EvoHybrid-SLM, OBS-only and SVD-only draw their own. |
| §3.5.1 / Table 3.9 / §3.5.2 | Four evolutionary searches (hybrid, OBS-only, SVD-only, fixed rule); random search; two uniform rows; Table 3.9 had 8 rows including dense and no "Hybrid with fixed-rule initialization"; 45 searches + six uniform allocations = 51 configurations of Qwen2.5-0.5B; 104 zero-shot evaluations = 2 × (51 + 1); 18 confirmatory + 36 supporting = 54 paired comparisons; no fifth arm. | Five evolutionary searches; new row "Hybrid with fixed-rule initialization"; 54 searches, six uniform allocations, 60 configurations; 122 zero-shot evaluations; 72 paired comparisons. | **New N1/N3**: not in the register (51 runs, six comparator arms, A07 descriptive). |
| §3.5.5 | Not present (the chapter ended §3.5.4 and had no initialization ablation; A07 lived only in the register as an optional descriptive cell). | New section "Ablation of Operator Initialization" with 18 initialization comparisons, departure/deviation rates and a shared-parent design. | New ablation in Chapter 3, contrary to 12_ABLATIONS' scope note; new analysis not pre-registered. |
| §3.5.3–§3.5.4; §3.E | §3.5.4 carried the zero-shot protocol for the 51 configurations (104 evaluations) and two short runtime paragraphs; §3.E had only §3.E.1 and Table 3.E.1; §3.5.3 ended with the "supplementary quality curve" interpolation sentence. | Zero-shot count updated to 60/122; separate timing/memory paragraphs; new §3.E.2 "Measurement of time and memory"; interpolation rules in §3.5.3. | Counts correct. A duplicate sentence in §3.5.4 (N8). |
| Front cover | Named the three proponents: "Haganas, Joshua Ray D.; Serate, Vidal I C.; Villanueva, Joshua Louise R."; `[Adviser Name, Rank/Title]` highlighted. | Authors' names replaced by `[Proponent Name 1][Proponent Name 2]`; `[Adviser Name, Rank/Title]` still there and highlighted. | **New N4** (regression from the 18:30 file). |
| 3.G tables | None: Appendix 3.G had no tables in the previous version. | Tables 3.G.2, 3.G.6 and 3.G.8 have blank column/row labels. | **New N5**. |
| Table 3.F.1 "Bootstrap sensitivity" | Same row: "Block length 5 … Length 20 leaves too few blocks (Appendix 3.G)". | Same text, but 3.G.9 now tabulates lengths 20 and 30 and states "At length 30, only four complete blocks fit." | **New N6** (the previous version's note was consistent with its 3.G, which said length 20 left seven blocks; the new 3.G contradicts the unchanged note). |
| §3.6.1 / Table 3.F.1 / V14 | Previous version: §1.4 and §3.6.1 said "studentized"; Table 3.F.1 said "95% percentile"; V14 said percentile; §3.6.1 said "retaining 14 complete blocks in each resample" and "the first 146 observations are retained". | Same text for all four points; the new 3.G.2 now says 14 blocks plus the first six windows of a fifteenth. | A4 and A5 persist (A5 now explicitly contradicted by 3.G.2). |
| §2.5 / Table 2.3 | Same gap sentences; Tables 2.2 and 2.3 as printed (ASVD twice in 2.3, LoSparse and ASVD in the Fixed-rule row, no LoRAP); LS-PRISM absent from both text and bibliography. | Unchanged. | A10 (and W11/W12) persist. |

---

## 2. Part A — structural and internal-consistency findings (current)

### P0

| ID | Where | Search for (verbatim) | Finding | Fix |
|---|---|---|---|---|
| N1 | §1.4, §3.5.1–2, Table 3.9, §3.5.5 | `54 searches and six uniform allocations yield 60 compressed configurations` | The chapter has promoted "Hybrid with fixed-rule initialization" to a grid condition and added §3.5.5 (18 initialization comparisons; 122 zero-shot evaluations; 72 paired comparisons). Register B01 says "Keep exactly these six comparator arms (plus dense)", B10/E09 say **51 runs** = 4×3×3 + 1×3×3 + 2×3×1, and 12_ABLATIONS says no ablation is promised in Chapter 3. No register row, freeze-gate cost, or pre-registered analysis update mentions the fifth arm or the new counts. | Either write the new arm, counts and cost into B01/B10/E09/V04/V05 and a freeze-gate row (the added 9 runs, 18 comparisons and 18 zero-shot cells need costing), or remove the condition from the grid and keep A07 as the register's optional descriptive cell. |
| N2 | §1.4, §3.4.4, §3.5.1, §3.5.5 | `Fixed-rule search and the hybrid baseline with fixed-rule initialization share the same three draws and winning parent` | The shared start is now given only to fixed-rule and the new baseline. Standard EvoHybrid-SLM (and OBS-only and SVD-only) draw their own three candidates. Register B04 requires fixed-rule and hybrid to have the "same starting allocation, band, population, generations, staged schedule, seeds and evaluation budget"; the initialization-fairness audit says one shared start per (target, seed) goes to every searching arm except the ablation. The RQ1 confirmatory pair therefore no longer has a common start; the operator and initialization effects cannot be separated in the confirmatory comparison. | Restore one shared start for standard hybrid and fixed-rule (and the other searching arms), or re-register the change and move the confirmatory comparison to the common-parent pair; as written §3.5.5's common-parent pair is **not** the confirmatory pair. |
| N3 | §3.5.5 vs 12_ABLATIONS A07 | `share three feasible starting allocations` | Register A07 is `hybrid_fixed_init`, "deterministic fixed-rule start, no shared start", seeds 0–1 at 20 % only (seed 2 not run), "descriptive only"; the chapter's baseline is three **random** fixed-rule draws shared with fixed-rule search at 3 budgets × 3 seeds. This is a different arm design, not the recorded A07. | Decide whether A07 is being redesigned or rerun; update the register row and the existing A07 evidence (the 20 % seeds 0–1 records remain from the old design); do not describe the old A07 numbers as results of this protocol. |
| A1 | §3.1.1 vs §3.3.7 | `attention implementation unchanged` ; `adapted attention module` | Opposite descriptions of the evaluation path; C44 and `SearchedAttention` (`adapters/qwen.py:349`) are the adapted path. | Rewrite §3.1.1: stock HF dense path, adapted attention for pruned blocks that reuses HF RoPE/mask/cache and restores the original query→KV map. Delete "attention implementation unchanged". |
| A3 | App. 3.A.2, 3.A.3 | `reported in Chapter 4` | Two results points send the reader to Chapter 4, which is the Calendar of Activities. | Re-point to the results chapter or say "reported with the results" and fix numbering. |
| A4 | §1.4, §2.6.8, §3.6.1, Table 3.F.1, V14 | `nominal 95% studentized interval` ; `95% percentile` | The chapter and 3.G.3 use the studentized interval; Table 3.F.1 still says "95% percentile"; V14 still records percentile 95 %. | Align V14 and Table 3.F.1 to the studentized algorithm (3.G.2 supplies it); remove "percentile" or rewrite §3.6.1 to percentile. |
| A5 | §3.6.1 vs §3.G.2 | `retaining 14 complete blocks in each resample` ; `the first 146 observations are retained` | 3.G.2 states the draw supplies "14 blocks of ten windows and the first six windows of a fifteenth block". "14 complete blocks" is therefore wrong unless it means 14 complete + 6; the sentence as printed is 140 observations. | "14 complete blocks and the first six windows of a fifteenth (146 observations)". |
| A7 | §2.2 vs §3.3.2 | `up to 30%, substantial performance degradation may occur at compression ratios of 40% and beyond` ; `the 30% upper bound defines the scope of this study, not a limit of the method` | Withdrawn by R15; §2.2 still asserts the limit and §3.3.2 denies it. | Delete the 30 %/40 % claim; state ASVD's demonstrated 10–30 % and SVD-LLM's 20–80 % ranges. |
| A8 | §3.2.1, §3.4.2, §1.4, Fig. 3.1 note, §3.6.1 | `is read only during the final evaluation` ; `Preliminary evaluations used the test stream` ; `the test split only by the reported metrics` | Contradiction: test-stream preliminary evaluations, archived test differences used to set block length, dependence on the held-out stream. | Relabel: "the test split is not used for candidate selection, fitness or budget matching; protocol-development checks on it are disclosed in §1.4 and §3.6.1" (the wording the previous report proposed); remove "read only". |
| A9 | §1.4, §3.5.4 | `zero-shot accuracy on ARC-Easy (Clark et al., 2018) and PIQA (Bisk et al., 2020)` ; `each of the 60 final compressed configurations on the full ARC-Easy test split` | Approved subset is five tasks (ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande) with execution deferred; the paper names two tasks and a 122-evaluation execution protocol. | Restore the five-task subset and mark execution deferred, or record an adviser-approved narrowing; update V05/V06. |
| A10 | §2.5 / Table 2.3 | `None was found that lets a search choose between OBS-based structured pruning and whitened truncated SVD for each decoder block under a whole-model MAC budget.` | LS-PRISM absent; R07/R08 qualifier string and prior-art table absent. | Cite LS-PRISM; adopt the R07 qualifier string; add the prior-art rows. |

### P1

| ID | Where | Search for (verbatim) | Finding | Fix |
|---|---|---|---|---|
| N4 | Cover | `[Proponent Name 1][Proponent Name 2]` ; `[Adviser Name, Rank/Title]` | The authors' names are now template placeholders: the previous version's cover named "Haganas, Joshua Ray D.; Serate, Vidal I C.; Villanueva, Joshua Louise R."; the adviser placeholder remains highlighted (it was already a placeholder there). | Fill in the names and adviser. |
| N5 | App. 3.G tables | `Innovations` (Table 3.G.2 header); `0.0982` (Table 3.G.6 first data row); `1.000` (Table 3.G.8 header) | Three tables cannot be read: Table 3.G.2 has five columns but only four labels (the fifth, containing 0.80 %–1.55 %, is blank); Table 3.G.6's first column is blank for all three data rows; Table 3.G.8 has three blank column labels. A reader cannot tell what the empty column counts or which contrast each row/series is. | Add the missing headers and row labels: name the fifth column of 3.G.2 (above-zero/rejection count), the three contrasts in 3.G.6, and the three comparison series in 3.G.8. |
| N6 | Table 3.F.1 vs §3.G.9 | `Length 20 leaves too few blocks` ; `At length 30, only four complete blocks fit` | The parameter table's rationale for the sensitivity choice is contradicted by the new 3.G.9, which tabulates block lengths 20 and 30. | Change the basis note to "Block length 5; lengths 20–30 have few complete blocks (Appendix 3.G.9)". |
| N7 | App. 3.G.1, 3.G.6 | `Probe 25 recorded` ; `Probe 16 held` | "Probe 25/16/27" are internal artifact names; no references or locations in the paper. | Name each probe with its repository path or replace the label with a description. |
| N8 | §3.5.4 | `records the predicted and correct answers for each item` | The clause appears twice in consecutive paragraphs (the first paragraph already ends with it). | Delete the duplicate. |
| A11 | §2.1.3 / Fig. 2.2 | `31 of the 40 included studies (77.5%) were published from 2024 onwards` | Bibliography: 32 of 40 from 2024 (80.0 %); the difference is the van der Ouderaa entry binned in 2023 in Fig. 2.2 but dated 2024 in the list. | Fix year bin/count or state the counting basis. |
| A12 | Table 3.9 / §3.5.1 / Abstract | `Uniform, all-OBS` ; `these conditions are not strictly uniform after repair` | The table and abstract still call these arms "Uniform"; B03 forbids that description. | Rename to "Shared-level (repaired), all-OBS/all-SVD". |
| A13 | Table 3.11 | `reported with each` | Cell still ends mid-sentence. | Finish "…with each row." |
| A14 | Front matter | `Table of Contents` / `List of Figures` / `List of Tables` | TOC has only the three list entries; the List of Figures and List of Tables are empty headings; only List of Equations is populated. | Regenerate all three lists. |
| A15 | §3.1 | `as a scale check (Section 3.3.1)` | §3.3.1 does not describe the scale check; the 1.5B scale-check configuration set is still unstated. | Point to §3.1.1/§3.5.2 and state the four configurations (B10). |
| A16 | §3.4.4 | `the child lands outside the band` | The cross-type net cost is 1,175,552 MACs (0.48 band); only the cost-increasing direction necessarily leaves the band. | "may land outside; band repair absorbs the remainder". |
| A18 | §3.2.2 vs Tables 3.2/3.7 | `further divided into the screening, mid-stage, and finalist blocks` | Screening is the first 32 of the 64 mid windows (subset, not partition). | Say: "the search-fitness split supplies three stages: the first 32 of 64 windows at 256 tokens, the full 64 at 512, and a disjoint 128-window finalist block" (the wording the previous report proposed). |
| A19 | §2.1.1 / Fig. 2.1 / App. B.1 | `The eight arXiv queries returned 876 hits, of which 771 were unique records` | Fig. 2.1's identification count is 1,453 = 513+169+771; the 105 arXiv-internal duplicates are never shown; App. B.1 repeats "876 (771 unique)". | Show 876 identified and the 105 arXiv duplicates, or say the identification column is post-dedup. |
| T1 | §2.1.2 | `satisfy both inclusion criteria` | Five inclusion rows exist. | "I1 and at least one of the four I2 tracks, and none of E1–E5". |
| T15 | §1.1 | `the Department of Trade and Industry launched the National AI Strategy Roadmap 2.0 in 2024 (Crismundo, 2024)` | The cited PNA article is titled "DTI to finalize updated AI roadmap within the year"; its printed URL returned HTTP 404 on 2026-12-21. | Cite the launch report (3 July 2024) or soften the claim; verify the URL. |

### P2

| ID | Where | Search for | Problem |
|---|---|---|---|
| A17 | §3.4.5, §3.6.1 | `Fitness Evaluation and Reproducibility` ; `KL Divergence Metric` | §3.4.5 duplicates §3.4.2's heading and is not about fitness evaluation; §3.6.1 carries the whole decision rule. |
| T4 | Ch. 2, §3 | `whilst` (×4) ; `favours` ; `favour` ; `uncentred` ; `towards` ; `labelled` vs `favor` ; `favors` | Mixed British/American spelling; choose one. |
| T5 | §2.1.1.1 | `multiply- accumulate` | Space after hyphen in the quoted search term. |
| T6 | §2.2 | `Layer-Aware Hybrid SVD, Pruning, and Quantization (SPQ)` | Source expands SPQ as "SVD-Pruning-Quantization". |
| T7 | Table 2.3 vs §2.4 | `OBD-LLM` ; `Optimal Brain Decomposition` | Two names for Li et al. (2026a). |
| T8 | §3.5.4 | `defined in Sections 2.6.2 and 2.6.7` | Table 3.10 includes metrics not defined there. |
| T9 | Table 3.F.1 | `Covariance and fitness windows` | Screening context is 256 tokens, not the 512-token window length. |
| T10 | Table 3.11 | `Discrete compression levels prevent exact realization of every target MAC budget.` | Only cell in the column ending in a period. |
| T13 | §3.3.2, §3.5.3 | `0.5 percentage points` vs `0.5-pp band` | "pp"/"percentage points"/"0.5-pp"/"0.050-point" mixed. |
| T16 | Table 2.3 | `Sub-1B Model Calibration?` | "Partial" is undefined; the column mixes Yes/No/Partial/"Not directly established". |

### Fixed since the 18:30 version

- **A2** — the previous version's Appendix 3.G had one heading and four paragraphs (no 3.G.1–3.G.10, no Table 3.G.1), while Chapter 3 cited 3.G.1, 3.G.3, 3.G.5, 3.G.6, 3.G.7, 3.G.8 and Table 3.G.1. This version has the subsections and tables, and every 3.G.1–3.G.10 pointer resolves. (Remaining caveat: three new tables lack labels, N5.)
- **A6** — the previous version said "length twenty leaves only seven circular blocks on 146 windows and is not informative" and did not define span vs block length; §3.6.1 still chose a span of 20. This version's 3.G.2 distinguishes the two and 3.G.9 tabulates lengths 20 and 30; only the stale Table 3.F.1 basis note remains (N6).
- **A20** — the previous version's §3.4.4 contained "A raw draw rarely lands inside the band, because one MLP rung changes the whole-model reduction by about half the band width". That sentence is deleted in this version.
- **T2/T3** — the previous version's §3.5.2 said "amongst the conditions in Table 3.9" and "performed in respect to the measurements"; both strings are gone after the §3.5.2 rewrite.
- **Counts** — the previous version's 45 searches / 51 configurations / 104 zero-shot evaluations / 54 paired comparisons are replaced here by 54 searches / 60 configurations / 122 zero-shot evaluations / 72 paired comparisons (not a fix for the register; see N1).

---

## 3. Part B — compliance against the current decision items (updated)

Statuses: `Compliant`, `Compliant, qualified`, `Deviated`, `Under-specified`, `Register superseded`. "Deviated" means the paper and the register disagree; it does not decide which is right.

| ID(s) | Current register | Paper | Status | Evidence |
|---|---|---|---|---|
| B01 | Hybrid + six comparator arms plus dense | Hybrid + seven comparators plus dense: adds "Hybrid with fixed-rule initialization" (Table 3.9) | **Deviated** | Table 3.9 has 8 non-dense rows (one more than B01's 7). N1. |
| B04 | Fixed-rule and hybrid use the same starting allocation, band, population, generations, staged schedule, seeds, evaluation budget | §3.4.4/§3.5.5 give fixed-rule and the new baseline one shared set of three draws; standard hybrid has its own | **Deviated** | N2. This is the confirmatory pair's starting-allocation condition. |
| B10, E09 | 51 runs = 4×3×3 + 1×3×3 + 2×3×1; 3 seeds for four evolutionary arms | 54 searches = 5×3×3 + random 9; six uniform = 60 configs; 18 confirmatory + 36 + 18 init = 72 pairs; 122 model–task evaluations | **Deviated** | N1. Counts internally consistent (see §4), but not registered. |
| Initialization-fairness audit (2026-12-20) | One shared start per (target, seed) is passed to every searching arm except the ablation | Shared start is only fixed-rule ↔ baseline; the ablation is in the grid | **Deviated** | N2/N3. |
| 12_ABLATIONS A07 / scope note | A07 seeds 0–1 at 20 %, deterministic fixed-rule start, no shared start, "descriptive only"; Chapter 3 carries no ablations | §3.5.5 is an ablation in Chapter 3; 3 budgets × 3 seeds; three random fixed-rule draws shared with fixed-rule | **Deviated** | N3. The recorded A07 outcome is for a different arm. |
| R07/R08 | LS-PRISM cited; narrowed gap wording; prior-art table | Absent | **Deviated** | A10. |
| R15 | Withdraw 30 % SVD limit | Asserted in §2.2 | **Deviated** | A7. |
| V05/V06 | Five-task subset approved; execution deferred | Two tasks, full 122-evaluation protocol | **Deviated** | A9. |
| V14 | Circular paired moving-block bootstrap, length 10, 10,000 resamples, **percentile 95 %**, seed recorded, sensitivity at 5/10 | Chapter and 3.G.2/3.G.3 are **studentized**; Table 3.F.1 still says percentile | **Deviated** | A4. |
| C44 | Adapted attention path, explicit query→KV map, labelled adapted | §3.1.1 says unchanged; §3.3.7 says adapted | **Deviated** | A1. |
| C48 | Biases kept dense; list as limitation | "Biases are kept dense" only | **Deviated (omission)** | No bias row in Table 3.11. |
| C41 | State that the 32-channel partition-then-select is this study's adaptation | "the group size used by Tang et al. (2025)" | **Compliant, qualified** | The source constrains the count; the partition is ours. |
| I03 | PyTorch 2.15 / Transformers 5.23 / Python 3.14 in the run records | Table 3.E.1 lists Python 3.11.9, Transformers 5.27.1, NumPy 2.4.6 for "distributed trials" | **Deviated** | Reference environment versions; "distributed trials" undefined. |
| B03 | Shared-level uniform initialization with budget repair; never describe as uniform | "Uniform, all-OBS/SVD" still in Table 3.9 and the abstract | **Deviated (naming)** | A12. |
| M01–M14, C61–C69, E01–E18, D01–D16, V01–V04, V12, V13, V15, V16, V17, B01–B10 except the rows above, A01–A10 except A07, F1–F7 | unchanged | The previous version already matched these, and this version leaves the same positions | Compliant / compliant, qualified | These positions were compliant in the audit of `Final_Paper.docx` and the relevant text did not change (arithmetic and operator definitions unchanged; the new sections are listed above). |
| Adviser §3 | budget string, ladder, random init, adapted forward label, calibration criterion, test protocol, gap wording, 1.5B scope, zero-shot subset | 6 of 9 reflected; adapted path, R07/R08, V05/V06 not | 3 not reflected | A1, A10, A9. |

**Net register position after this revision:** the MAC accounting, ladder, band, matching margin, split sizes, search operators and decision rule remain at the register. The new five-arm design, shared-start reallocation, 60-configuration grid and Chapter-3 ablation are the substantive deviations. The following were already deviations in the previous version (so the previous report also had them): A7 (§2.2 30 % claim), A4 (studentized vs percentile), A9 (two-task zero-shot, deferred), A10 (LS-PRISM absent), C44 (attention path), C48 (bias limitation row), B03 naming, I03 ("distributed trials" software), and R07/R08.

---

## 4. Part C — arithmetic re-derived for this version

### C.1 Verified correct

All items verified in the previous report (`Final_Paper.docx`) still hold: geometry, block/whole MACs, Table 3.4 conversions, Table 3.5 ladder, Table 3.6 values, 3.C.1–3.C.4, band/floor/ceiling, margins 246,981 and 771,785, 2.15/1.96 head steps, materiality slopes and floors, test protocol 146×2,048 / 298,862, 3.A.2 changes, PRISMA sums, 40-study theme counts, 3.B.1 65,408. (These are the same values the previous version (`Final_Paper.docx`, 556 blocks) carried in its unchanged sections; they are re-verified here.) New in this version:

| Item | Printed | Re-derived | Result |
|---|---|---|---|
| Grid | 54 searches + 6 uniform = 60 configs | 5 evol × 3 budgets × 3 seeds = 45; random 9; uniform 6; 45+9+6 = 60 | ✓ |
| 5th-arm run count | "the nine hybrid runs with fixed-rule initialization" (calendar) | 3 budgets × 3 seeds = 9 | ✓ |
| Zero-shot | 122 model–task evaluations | 2 × (60 compressed + 1 dense) = 122 | ✓ |
| Paired comparisons | 72 | 18 confirmatory + 36 supporting + 18 initialization | ✓ |
| Supporting pairs | 54 | 36 (SVD-only/random/uniform) + 18 initialization | ✓ |
| Init comparisons | 18 | 2 contrasts × 3 budgets × 3 seeds | ✓ |
| 3.G.2 block draw | 14 blocks of 10 + 6 of 15th | 14×10 + 6 = 146 | ✓ (wording in §3.6.1 remains A5) |
| 3.G.4 scored positions | 297,840 / 298,424 / 298,716 / 298,862 | 1,168×255; 584×511; 292×1,023; 146×2,047 | ✓ |
| 3.G.6 NLL → PPL | 768,316.3816 nats → 13.076367 | exp(768,316.3816/298,862) = 13.07636669 | ✓ |
| 3.G.7 quarters | 37+37+36+36 | 146 | ✓ |
| 3.G.7 both fixed rows rise | 0.0982→0.1167→0.1356→0.1401; 0.0801→0.1042→0.1215→0.1236 | monotone | ✓ |
| 3.G.9 SD inflation | 0.004780 → 0.007924 at length 10 | 0.004780 × 1.658 = 0.007925 | ✓ |
| 3.G.9 below-one at two longest | 0.938 at 25; 0.817 at 30 | table | ✓ |
| 3.G.10 coverage difference | 0.40 pp (10), 0.05 pp each (5) | 94.40−94.00 = 0.40; 94.05−94.00 = 0.05; 94.35−94.40 = 0.05 | ✓ |
| 3.G.10 counts per row | below+above+covered = 2,000 each | 1,880+72+48; 1,881+71+48; 1,888+75+37; 1,887+74+39 | ✓ |
| 3.G.4 false-pass range | 1.65–3.90 %; coverage 93.90–94.18 % | table values | ✓ |
| 3.G.4 power illustration | Φ(2−1.96)≈0.516; cube 13.7 % | 0.516³ = 0.137 | ✓ |
| 3.G.5 slopes and floors | 0.0219243 / 0.0408387 / 0.0315247; ×0.05 → 0.0010962 / 0.0020419 / 0.0015762 | probe JSONs; ×0.05 | ✓ |
| 3.F.1 rows | unchanged values | unchanged | ✓ |

### C.2 Still wrong or inconsistent

| Item | Printed | Correct / source | Consequence |
|---|---|---|---|
| Blocks per resample | "14 complete blocks" | 3.G.2: 14 complete blocks + first six of a fifteenth | A5 |
| Studies from 2024 | 31/40, 77.5 % | Bibliography: 32/40, 80.0 %; Fig. 2.2 bins van der Ouderaa in 2023 although the list dates it 2024 | A11 |
| arXiv identification | Fig. 2.1 n=1,453; App. B "876 (771 unique)" | 876 hits includes 105 internal duplicates never shown; 513+169+771=1,453 | A19 |

No other printed arithmetic was found wrong in the new sections: the 54/60/122/72 chain is internally exact, as are the new 3.G tables (apart from missing labels, N5).

---

## 5. Part D — weak, exposed or undefensible (updated)

| ID | Weakness | Where / quote | Why a panel presses | Suggested handling |
|---|---|---|---|---|
| W1 | Abstract still pre-commits to a win that the register's own effect sizes call unlikely at 10 % | `the hybrid is expected to beat the fixed rule and OBS-only search on KL divergence`; §3.G.4 `The illustration leaves the power of that combined rule unknown.` | The paper dropped the previous "10 % real operator effect near the interval's resolution" sentence from 3.G, so there is now no caveat at all: the register's R04 puts the attention-rung operator prize at ~0.0002 KL and the 2-SE resolution at ~0.009 nats. An unconditional "expected to beat" is unsupported, especially at 10 %. | State a per-budget expectation, and that no direction is expected at 10 %; a null at 10 % is not equivalence. |
| W2 | Confirmatory power is only qualitative | §3.G.4 now says the combined rule's power is unknown | The previous version's 3.G ended its resolution paragraph with "a real effect of two standard errors is detected in all three seeds about 14% of the time" and gave no joint-rival figure. This version replaces that with "The illustration leaves the power of that combined rule unknown."; still no estimate for the two-rival × three-seed combined rule. | Keep the honest "unknown" plus an illustrative joint calculation, or state that the rule is a conjunction and power is presumably low. |
| W3 | 95 % interval under-covers in the paper's own simulation | `coverage ranged from 92.75% to 93.75%` ; `93.90% to 94.18%` | Still labels a nominal 95 % interval with measured 93–94 % coverage. | "Nominal 95 % studentized interval (measured coverage 93–94 %)". |
| W4 | Test split informed the protocol | `Preliminary evaluations used the test stream`; `block length` set from archived test differences | The previous version had the same contradiction: §3.2.1 "is read only during the final evaluation", §1.4 "Preliminary evaluations used the test stream", §3.4.2 "The search never reads the test split.", and the block length chosen from "archived differences". Unchanged here. | Disclose, freeze the plan, relabel the split. |
| W5 | Calibration stability on 3 of 24 layers, one model; exception is L23.o_input | `The measurement covers three of 24 layers and one model`; `stability is not claimed for L23.o_input` | The previous version had the same §3.2.3/§3.A.2 exception (L23.o_input, 7.03 % on the 128→256 doubling and 4.36 % on 256→512), the same 11-of-12 pass and the same "three of 24 layers and one model" statement. Unchanged here. | Keep the exception; add a downstream check or state the unverified space. |
| W6 | Counted MACs price attention pruning below executed cost, with different credit in search vs test | Table 3.C.1 shares 77.8 / 63.6 / 30.4 % | The previous version had the same Table 3.C.1 shares (77.8 / 63.6 / 30.4 %) and the same §3.3.2 disclosure. This version adds the Table 3.11 row naming the limitation; the shares are unchanged. | Keep disclosure; keep RQ2 in counted currency. |
| W7 | Random control is not a like-for-like search | §3.5.1 `After the final generation, the best screening candidate proceeds through the higher fidelities` | Still a single escalation vs 4+1 per generation for the evolutionary arms; supporting only. | Do not use for effect sizes. |
| W8 | **New:** the three searching arms that do not share the fixed-rule start (standard hybrid, OBS-only, SVD-only) are compared with different initializations | §3.4.4; §3.5.5 | N2. The confirmation claim then attributes to operator freedom what may reflect start differences; the common-parent comparison is not the confirmatory one. | Restore the shared start or change the confirmatory comparison and register it. |
| W9 | "Strongest training-free form" for SVD rests on a C53 derivation not cited | `Each operator is therefore used in its strongest training-free form under the shared objective` | The previous version had the same sentence with no derivation or probe citation. Unchanged here. | Cite the derivation/probe or condition the claim on G=I. |
| W10 | PRISMA screening: single screener with an LLM assistant; no independent re-screen or reliability | `with the assistance of a large language model (Claude, Anthropic)` | The previous version had the same single-screener + Claude-assistant sentence and no reliability check or workbook reference. Unchanged here. | Add the verification procedure and a sample re-screen. |
| W11 | "Equal-MAC Constraint?" mixes semantics; Yes for EvoPress/DarwinLM/ZipLM/LLM-Sieve | Table 2.3 | The previous version had the same Table 2.3 column with Yes for EvoPress/DarwinLM/ZipLM/LLM-Sieve and the same "Partial"/"Not directly established" cells. Unchanged here. | Rename column or correct the four cells. |
| W12 | Table 2.2 vs 2.3 classifications overlap; ASVD twice in 2.3; LoRAP missing from the fixed-rule row | Table 2.3 | The previous version had the same overlap (ASVD twice in 2.3; OBD-LLM/SVD-LLM/SVD-Surgeon across 2.2/2.3; LoRAP absent from the fixed-rule row). Unchanged here. | State overlap or fix rows. |
| W13 | 1.5B "small enough to search on a single consumer GPU" only demonstrated for 0.5B | §3.1.1 | The previous version had the same §3.1.1 sentence and the same 0.5B-only evidence (5.73 GB peak; 1.5B build path only). Unchanged here. | Qualify. |
| W14 | Abstract's "excluding small research groups" | Abstract | The previous version had the same abstract sentence. Unchanged here. | Soften. |
| W15 | Three seeds, one family, one corpus | Table 3.11 | The previous version had the same Table 3.11 limitation rows and the same three-seed design. Unchanged here. | Fine as limited. |
| W16 | New 3.G tables are unusable until labelled | N5 | A reader cannot interpret 3.G.6/3.G.8; the paper's own coverage claims cite 3.G.3/3.G.8. | N5. |
| W17 | New 3.G evidence uses undefined probe names and archived runs | `Probe 25 recorded`; `Probe 16 held`; "archived comparisons" | 3.G.6's 13.08 check and 3.G.1's correlations cannot be re-run without the probe path. | Name the probes/artifacts. |

---

## 6. Part E — typography, lexicon and small errors (current)

Current: T1, T4, T5, T6, T7, T8, T9, T10, T13, T15, T16 above (all already present in the previous version: e.g. the previous version had "in respect to the measurements" and "amongst the conditions", `whilst` ×4, `multiply- accumulate`, the SPQ expansion and the Table 3.11 cell ending "reported with each"). **Fixed from the previous version:** T2 ("in respect to") and T3 ("amongst") — both were in the previous version's §3.5.2 and the rewrite removed them. **Worse than the previous version:** T11 (names) — the previous version's cover named Haganas, Serate and Villanueva; this one has `[Proponent Name 1][Proponent Name 2]` (N4). No new lexical slips were found in the new §3.5.5 or 3.G beyond N5–N8.

---

## 7. Part F — still verified correct (do not fix)

All arithmetic that the previous report verified in §C.1 (the same values appear in this version's unchanged sections) remains verified, and the new 54/60/122/72 chain and the 3.G tables check (see §4 above). The full re-derivation covered:

- geometry and all block/whole MAC counts (Tables 3.3–3.5; 3.C.1–3.C.4; 50.57/59.56 % envelopes);
- band 2,469,807; ceiling 395,168,972; floor 392,699,165; margins 246,981/771,785; 2.15/1.96 head steps;
- materiality slopes 0.0219243/0.0408387/0.0315247 and floors 0.0011/0.0020/0.0016 (probe JSONs);
- test stream 146×2,048; 70 unused; 146×2,047 = 298,862; 299,078 total;
- PRISMA and theme sums: 1,453; 1,410; 1,416; 853; 557; 477; 80; 86; 75; 35; 40; 34+6; 10+9+10+6+5;
- new: 54, 60, 122, 72, 18, 36, 54, 9; 3.G.2 14×10+6; 3.G.4 scored positions; 3.G.6 NLL→PPL; 3.G.7 quarters; 3.G.9 ratios; 3.G.10 counts and coverage differences; 3.G.4 power 13.7 %; 3.G.5 slopes ×0.05.

Not re-checked in this pass: the seven embedded figures, which are the same seven image files as in the previous version (same byte sizes, reordered /word/media names) and were read in the previous pass: Figures 2.1, 2.2, 2.3, 3.1, 3.3; the full text of all 40 papers; page rendering.

---

## 8. Part G — defence questions (updated set)

1. "Your chapter now has five evolutionary searches and 60 configurations; your register says six comparator arms and 51 runs. Which decision authorises the extra arm and the 15 extra configurations?" — N1/N3.
2. "Who shares a starting allocation? §3.4.4 says fixed-rule and the new baseline share it; B04 says fixed-rule and the hybrid share it; the initialization audit says all searching arms share it." — N2.
3. "If standard EvoHybrid-SLM and fixed-rule search have different initial parents, how is the RQ1 comparison isolating operator freedom?" — N2.
4. "What exactly is the new Hybrid-with-fixed-rule-initialization arm — the A07 ablation (deterministic start, 20 %, seeds 0–1) or a new three-random-draw design? Can the existing A07 results be reused?" — N3.
5. "Why is an ablation now inside Chapter 3 when 12_ABLATIONS says Chapter 3 carries none?" — N1/N3.
6. "In which direction does the 0.05 pp matching margin matter for the new arm; is it matched by the same 24-move equalizer?" — §3.5.5/§3.5.3.
7. "Which estimator is the pre-registered 95 % interval: studentized (chapter, 3.G.2) or percentile (Table 3.F.1, V14)?" — A4.
8. "How many blocks per resample — 14 or 14 + 6?" — A5.
9. "Where are the results that Appendix 3.A.2 says are in Chapter 4?" — A3.
10. "Which chapter reports the 18 initialization comparisons — RQ2 or 3.6.1?" — the paper says both.
11. "How is §3.1.1's 'attention implementation unchanged' compatible with §3.3.7's adapted module and the code?" — A1.
12. "LS-PRISM?" — A10.
13. "Why only two zero-shot tasks when the approved subset is five, and why does a deferred evaluation have 122 cells?" — A9.
14. "Which row labels do the blank columns in Tables 3.G.2, 3.G.6 and 3.G.8 have?" — N5.
15. "Is Table 3.F.1's 'length 20 leaves too few blocks' consistent with 3.G.9's length-20 and length-30 rows?" — N6.
16. "What are Probe 16, 25 and 27, and where are they?" — N7.
17. "Why are the authors' names template placeholders?" — N4.
18. "Why is the 30 % SVD limit still in §2.2 when R15 withdrew it?" — A7.
19. "Was the test stream really held out, given §1.4 and the block-length choice?" — A8.
20. "What is the 32-channel group's provenance; is it Tang et al.'s or this study's?" — C41.
21. "Where is the bias limitation row?" — C48.
22. "Which model does the sample-size criterion cover — three layers and one model only?" — W5.
23. "How much does the counted-MAC currency favour attention pruning at 2,048 vs the fitness contexts?" — W6.
24. "Is the random control's escalation the same as the evolutionary arms?" — W7.

---

## 9. Part H — method and limits

**Checked.** The previous version's mechanical pass was repeated on this file, plus: all 3.G headings and table captions; all 92 headings; all 54/60/122/72 combinations; the new 3.G tables (values re-added, NLL->PPL, ratios); the new 3.G tables' header/row-label cells read from the docx XML; the front-matter paragraph text read from the docx; the register cross-check (B01, B04, B10, E09, A07, init-fairness audit); 40 starred entries still present and 32 from 2024; citation matching still one-directional-clean; all old quote tests rerun on the new text.

**Not checked.** Full text of the 40 cited papers; page rendering/pagination and the printed page numbers in the 3.x list; the exact roster/hash of the changed 3.G probe artifacts (`probe_16`–`probe_27` names are from the paper only; I did not reopen `docs/audit/probes/out/probe_*` to confirm every number); whether a 1.5B search fits 8 GB; Figures 3.2/3.4; the correctness of the claimed 3.G.1 permutation p-values (no method detail is given for the permutation p; the printed values are used as data).

---

## 10. Suggested order of work

- **N1–N3** first: decide whether this paper's five-arm redesign is now the design. If yes, update B01/B04/B10/E09/V04/V05 and 12_ABLATIONS, add the cost row, and rewrite the initialization-fairness paragraph; if no, reinstate one shared start and return to the register's 51 runs (51 configurations).
- **A1** (§3.1.1 attention path), **A4** (studentized vs percentile), **A5** (14 blocks + six), **A7** (withdrawn 30 % claim), **A10** (LS-PRISM): all are one-pass edits and are the ones a panelist will raise.
- **A3, A8, A9**: test-stream disclosure, zero-shot subset/deferral, "Chapter 4".
- **N4** (cover names/placeholders), **N5** (three tables' labels), **N6**, **N7**, **N8**.
- **A11–A19 and the T items** listed in §2 (all of them were already present in the previous version; see §2 in this report for their current text); then re-run the pointer/quote checker after renumbering.
- All of the above are text/register work; no model run is needed.

*End of v2 audit.*
