# Final paper audit — `Final_Paper.docx`

**Date:** 2026-12-21
**Object audited:** `C:\Users\joshua\AppData\Local\hermes\attachments\Final_Paper.docx` (1,580,749 bytes; mtime 2026-12-21 18:30). 531 paragraphs, 25 tables, 7 embedded figures, 80 headings, 24,488 paragraph words (29,089 including table words).
**Register audited against:** `AGENTS.md` (alignment-v2), `docs/vault/CONTRACT.md`, the decision matrix section files `docs/vault/decisions/decision_matrix/01…15` and `14_FREEZE_GATE.md`, at HEAD `7a1d1ee` (working tree with untracked audit files). Where the front door (`0_DECISION_MATRIX.md`) or the kanban board contradicted a section file, the section file was taken as current (the register says the folder wins). The front door and board themselves are stale in several places and are not audited here.
**Method:** text extracted with `python-docx` in document order (paragraphs, tables, `w:t` and `m:t`); mechanical cross-reference resolution (Section/Table/Figure/Equation/Algorithm/Appendix pointers against the document's own headings and captions); bibliography–cite matching; arithmetic re-derived from the printed numbers and, where available, from `evohybrid.contract` values, the configs, the probe JSONs in `outputs/runtime/`, and the HF `config.json` of both Qwen2.5 checkpoints; five figures read directly from the embedded images (2.1, 2.2, 2.3, 3.1, 3.3). Full-text verification of every cited paper was **not** run; see §H.
**Not edited:** the `.docx` was not modified.

---

## 0. Readiness verdict

| Question | Answer |
|---|---|
| Is the methodology still the registered one? | Mostly. The MAC accounting, ladder, target string, matching margin, search structure, splits and data separation are at the register and the arithmetic is exact (§C, §F). |
| Is the assembled paper internally consistent? | **No — not yet.** The merge into one document left dependencies on a different version of Chapter 3 and its appendices: seven Appendix 3.G subsection pointers and one table do not exist; two results statements point to "Chapter 4", which is the Calendar; the bootstrap is called both *studentized* and *percentile*; and two arithmetic slips (14-vs-15 blocks; 31-vs-32 studies) survive. |
| Does the paper state the attention path the register decided? | **No.** §3.1.1 says the attention implementation is unchanged, while §3.3.7 and the code (`SearchedAttention`, `adapters/qwen.py:349`) use an adapted attention module. C44 was the adviser-accepted label for the adapted path. |
| Is it compliant with the current decision items? | Mostly, with **ten deviations** that matter to a defence: the withdrawn "30 % SVD limit" is still asserted; LS-PRISM and the narrowed gap wording are absent; the zero-shot subset is two of the five approved tasks and is promised in Chapter 3 although the register records execution as deferred; the "uniform" rows are still called *Uniform*; the bootstrap estimator changed from the register's percentile to a studentized method; and the attention path, bias limitation and 32-channel group provenance are not carried over (see §B). |
| Top three to fix before anyone reads it | **A1** (attention path contradiction), **A2** (Appendix 3.G pointing at nonexistent subsections/table), **A3** ("reported in Chapter 4" where Chapter 4 is the Calendar). For the defence, **A7** (the withdrawn 30 % claim) and **A10** (LS-PRISM) are equally urgent. |

**Severity legend:** **P0** = wrong, missing, or self-contradictory; **P1** = precision, compliance, or a claim a panel can press; **P2** = naming, build or lexical hygiene.

---

## 1. Headline findings (the nine that matter most)

1. **A1 (P0).** §3.1.1 says evaluations use the Qwen2 forward pass "with rotary embeddings, biases, and the attention implementation unchanged", while §3.3.7 says "pruned attention blocks use an adapted attention module". These are opposite descriptions of the same evaluation path, and the register's C44 decision is the adapted path.
2. **A2 (P0).** Chapter 3 cites Appendix 3.G.1, 3.G.3 (three times), 3.G.5, 3.G.6, 3.G.7, 3.G.8 and Table 3.G.1. The paper's Appendix 3.G has no subsections and no table; six of the numbers it is cited for (coverage, rising mean, slopes, 13.08, five-window sensitivity) are not in it. A pointer to a non-existent table is the first thing a panelist checks.
3. **A3 (P0).** Appendix 3.A.2 and 3.A.3 twice say results are "reported in Chapter 4" — Chapter 4 is the Calendar of Activities (and says so itself). There is no results chapter in the document.
4. **A4 (P0).** The interval is described as a **studentized** circular moving-block bootstrap in §1.4 and §3.6.1, as a **percentile** bootstrap in §2.6.8 and Table 3.F.1, and as a 95 % **percentile** interval in the decision register V14. "Bartlett span 20" is then described as the best estimator while Appendix 3.G says "length twenty … is not informative". Those are not the same quantity, and the chapter never distinguishes block length from Bartlett span.
5. **A5 (P0).** §3.6.1 says the resample retains "14 complete blocks in each resample" and, two paragraphs later, "the first 146 observations are retained". With block length 10, 14 blocks are 140 observations; 146 needs 15 blocks. The sibling appendix says "15 drawn blocks per replicate". This is an arithmetic error in the reported method.
6. **A7 (P0).** §2.2 still asserts that whitened/activation-aware SVD "can preserve model fidelity at moderate compression ratios of up to 30%" and degrades at "40% and beyond". Register R15 says this is the withdrawn misreading of ASVD's demonstrated 10–30 % range, and §3.3.2 of the same paper says "the 30% upper bound defines the scope of this study, not a limit of the method". The thesis contradicts itself on its own budget rationale.
7. **A8 (P0).** The paper says the test stream "is read only during the final evaluation", that the test split is read "only by the reported metrics", and that the search "never reads the test split", yet §1.4 discloses that "preliminary evaluations used the test stream", §3.6.1's block length was chosen from "archived differences", and Appendix 3.G reports dependence measured "on the held-out stream". The test split has been used to design the analysis, so the unqualified "held-out" description cannot stand as written.
8. **A9 (P0).** The approved zero-shot subset is five tasks (ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande) and its execution is recorded as deferred; the paper names only ARC-Easy and PIQA and gives a complete execution protocol ("the dense reference and each of the 51 final compressed configurations … 104 model–task evaluations"). Two deviations in one: a narrower subset than the approved one, and a promise Chapter 3 was told not to make.
9. **A10 (P0).** The closest prior work, LS-PRISM (per-layer operator selection), is not cited anywhere; R07/R08 require it, with the narrowed qualifier string and a prior-art table. Table 2.3 is the only near-substitute and it mis-files ASVD and LoSparse under "Fixed Block-Heuristic Rules". A panelist who knows LS-PRISM wins the novelty point from memory.

---

## 2. Part A — structural, cross-reference and internal-consistency defects

| ID | Sev | Where | Search for (verbatim) | Finding | Fix |
|---|---|---|---|---|---|
| A1 | P0 | §3.1.1 vs §3.3.7 | `attention implementation unchanged` ; `adapted attention module` | §3.1.1 says the attention implementation is unchanged; §3.3.7 says pruned attention blocks use an adapted module. C44 and `SearchedAttention` (`adapters/qwen.py:349`) are the adapted path. | Rewrite §3.1.1: the dense path is the stock HF forward; pruned attention uses the adapted module that reuses HF RoPE/mask/cache primitives and restores the original query→KV map. Delete "attention implementation unchanged". |
| A2 | P0 | §3.6.1, §3.5.4, App. 3.G | `Appendix 3.G.1` · `Appendix 3.G.3` · `Appendix 3.G.5` · `Appendix 3.G.6` · `Appendix 3.G.7` · `Appendix 3.G.8` · `Table 3.G.1` | Appendix 3.G in this document has one heading and four paragraphs; no 3.G.n subsection exists and no Table 3.G.1 exists. The coverage values, the rising-mean check, the slopes, the 13.08 dense PPL and the five-window numbers are not in it. | Either import the fuller 3.G from the supporting appendices (which has Table 3.G.1 / 3.G.2 and numbered subsections), or re-point every citation to its paragraph and remove the numbers the paper does not reprint. |
| A3 | P0 | App. 3.A.2, 3.A.3 | `reported in Chapter 4` ; `scheduled in Chapter 4, Calendar of Activities` | Two results claims say the per-space results are "reported in Chapter 4", but Chapter 4 is the Calendar (Table 4.1, Figure 4.1). There is no results chapter. | Change to "reported in Chapter 5" and add the chapter, or change to "reported with the results" and renumber whatever follows the Calendar. |
| A4 | P0 | §1.4, §2.6.8, §3.6.1, Table 3.F.1, §3.G | `95% studentized interval` ; `95% percentile` ; `A percentile interval takes the 2.5th and 97.5th percentiles of the resampled statistic` | Three definitions of the reported interval: percentile (§2.6.8, Table 3.F.1, register V14), studentized (§1.4, §3.6.1), and the register's "percentile 95 %". A studentized interval uses the 2.5th/97.5th percentiles of the *standardized* changes, not of the resampled statistic. | Choose one; if studentized, rewrite §2.6.8, Table 3.F.1 and V14, and give the explicit formula; if percentile, rewrite §3.6.1 and §1.4. The register must record whichever it is. |
| A5 | P0 | §3.6.1 | `retaining 14 complete blocks in each resample` ; `the first 146 observations are retained` | 14 blocks × 10 = 140 observations, not 146. 146 needs 15 blocks (150 draws truncated to 146). The supporting appendices already say 15. | Replace "14 complete blocks" with "15 drawn blocks, the last truncated to the first 146 observations"; or retain 140 and fix the token count. |
| A6 | P0 | §3.6.1 vs App. 3.G | `compared Bartlett spans of 5, 10, 15, and 20` ; `A span of 20 gave the smallest maximum standardized departure` ; `length twenty leaves only seven circular blocks on 146 windows and is not informative` | The chapter says the chosen estimator has a Bartlett span of 20 and "weights covariances through lag 19". A resample of 10 consecutive windows has no pairs beyond lag 9; a span of 20 cannot be realised by that block bootstrap. The appendix then rules "length twenty" out. "Span" and "length" are never distinguished. | State the estimator: either a block bootstrap (bandwidth set by the block length, b = 10) or a kernel HAC estimator with its own span; do not mix. Delete the 5/10/15/20 span sweep or name it as an independent simulation. |
| A7 | P0 | §2.2 vs §3.3.2 | `up to 30%, substantial performance degradation may occur at compression ratios of 40% and beyond` ; `the 30% upper bound defines the scope of this study, not a limit of the method` | The withdrawn 30 %-limit claim survives in §2.2; §3.3.2 says the opposite; register R15 says withdraw it. | Delete the 30 %/40 % claim in §2.2; replace with the ASVD demonstrated 10–30 % range and SVD-LLM's 20–80 % range, and state that 10/20/30 is a coverage choice. |
| A8 | P0 | §3.2.1, §3.4.2, §1.4, Fig. 3.1 footnote, §3.6.1 | `is read only during the final evaluation` ; `Preliminary evaluations used the test stream` ; `the test split only by the reported metrics` ; `A preliminary analysis of archived differences` | The paper claims exclusive final-evaluation use of the test split while itself reporting preliminary test-stream evaluations, an archived test-difference analysis that set the block length, and dependence measured on the held-out stream. The "held-out" claim is therefore overstated. | Relabel: "the test split is not used for candidate selection, fitness or budget matching; protocol-development checks on it are disclosed in §1.4/3.6.1". Remove "read only". Add the block-length choice to the deviation disclosure. |
| A9 | P0 | §1.4, §3.5.4 | `zero-shot accuracy on ARC-Easy (Clark et al., 2018) and PIQA (Bisk et al., 2020)` ; `each of the 51 final compressed configurations on the full ARC-Easy test split` | Approved subset = ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande (MMLU optional); execution deferred. Paper names 2 tasks, describes full execution and 104 model–task evaluations. | Either restore the five-task subset and mark it "deferred until after the freeze", or record an adviser-approved narrowing to ARC-Easy + PIQA and remove the execution protocol/count. Either way, update V05/V06. |
| A10 | P0 | §2.5 | `None was found that lets a search choose between OBS-based structured pruning and whitened truncated SVD for each decoder block under a whole-model MAC budget.` | LS-PRISM is the nearest prior art (per-layer/per-matrix operator selection) and is not in the paper or bibliography. R07/R08 require it, the narrowed qualifier string and the prior-art table. The gap sentence has no "structural / discrete / MLP granularity / model KL" qualifiers. | Cite LS-PRISM in §2.2/2.5 and Table 2.3; adopt the R07 qualifier string; add OATS, ARMOR, OPTISHEAR to the table (R08). |
| A11 | P1 | §2.1.3, Fig. 2.2, Bibliography | `31 of the 40 included studies (77.5%) were published from 2024 onwards` | The count does not match the bibliography: 32 of the 40 starred entries carry a 2024–2026 date (80.0%). Figure 2.2 shows 6 in 2023 and 9 in 2024; the bibliography has 5 in 2023 and 10 in 2024 — van der Ouderaa et al. is arXiv Dec 2023 and listed as 2024. One year bin is inconsistent. | Make the counting basis explicit (arXiv year or publication year); move the one study or change 31/77.5 % to 32/80.0 %. |
| A12 | P1 | Table 3.9, §3.5.1, Abstract | `Uniform, all-OBS` ; `these conditions are not strictly uniform after repair` ; `uniform` | The table and abstract still call the arms "Uniform"; the body says they are not strictly uniform, and B03 says they must never be described as such. | Rename the rows "Shared-level, all-OBS (repaired)" and "Shared-level, all-SVD (repaired)"; add "(repaired)" in the abstract. |
| A13 | P1 | Table 3.11 | `reported with each` | The cell ends mid-sentence: "the initial fraction, repair count, and rung histogram are reported with each". | Finish: "…reported with each row." |
| A14 | P1 | Front matter | `Table of Contents` ; `List of Figures` ; `List of Tables` ; `List of Equations` | The Table of Contents contains only three lines (the three lists); there are no chapter or section entries. The List of Figures and List of Tables are empty headings; only the List of Equations is populated. | Regenerate the TOC and the figure/table lists (they are static text here; no Word fields to update). |
| A15 | P1 | §3.1 | `as a scale check (Section 3.3.1)` | §3.3.1 gives geometry and block count; it does not describe the scale check. The scale-check model is named in §3.1.1. | Point to §3.1.1 and §3.5.2; also state the scale-check configuration set (register B10: four configurations, one seed, 20 %). |
| A16 | P2 | §3.4.4 | `the child lands outside the band` | The cross-type move's net cost is 1,175,552 MACs = 0.48 of the 2,469,807-MAC band. From an in-band allocation the cost-decreasing direction generally stays inside the band; only the cost-increasing direction crosses the ceiling. The unconditional claim is wrong for one direction. | "may land outside the band; when it does, band repair absorbs the remainder". |
| A17 | P2 | §3.4.5, §3.6.1 | `Fitness Evaluation and Reproducibility` ; `KL Divergence Metric` | §3.4.5 repeats the §3.4.2 heading and is not about fitness evaluation; §3.6.1 is titled "KL Divergence Metric" but contains the decision rule and the whole statistical analysis. | Rename §3.4.5 "Run records and reproducibility"; split the decision rule into its own subsection (as the earlier draft's §3.6.5 had). |
| A18 | P1 | §3.2.2 vs Table 3.2/3.7 | `further divided into the screening, mid-stage, and finalist blocks` ; `The first 32 of the 64 mid-stage windows` | "Divided" says the three blocks are disjoint; Table 3.2 and Table 3.7 make the screening windows the first 32 of the 64 mid-stage windows (a subset, not a partition). | Say "the search-fitness split supplies three stages: the first 32 of 64 windows at 256 tokens, the full 64 at 512, and a disjoint 128-window finalist block". |
| A19 | P2 | §2.1.1, Fig. 2.1 | `The eight arXiv queries returned 876 hits, of which 771 were unique records` | Figure 2.1 shows "records identified through database search n = 1,453" = 513 IEEE + 169 ACM + 771 arXiv, and "duplicates removed 43". The 105 arXiv-internal duplicates implied by 876 → 771 are not shown or mentioned in the chart's duplicate box, so the identification count and the de-duplication count use different bases. | Show 876 identified and the 105 arXiv duplicates (or state that the arXiv column is post-dedup) so 1,468 and 1,410 reconcile on the face of the figure. |
| A20 | P2 | §3.4.4 | `A raw draw rarely lands inside the band, because one MLP rung changes the whole-model reduction by about half the band width` | A single block's one-rung move is 0.26 pp; the reason a whole random allocation rarely lands in a 0.5 pp window is the spread of 48 independent rung draws (≈2.6 pp standard deviation), not the size of one block's step. The stated cause is not the cause. | "…because the sum of 48 uniform rung draws spans several percentage points of whole-model reduction." |

---

## 3. Part B — compliance against the current decision items

**Reading the status column.** `Compliant` = the paper states what the section file currently requires. `Compliant, qualified` = compliant in substance with a named caveat. `Deviated` = the paper is at a different position from the current register (it may be behind the register, or an internal change has not been written into it — either way the register and the paper disagree). `Under-specified` = the decision is not contradicted but the paper does not state it. `Register superseded` = the paper follows a newer text than the stale summary row. This audit does not use the phrase "not compliant": these are differences to be reconciled, not a verdict.

| ID(s) | Current register position (source) | Paper position | Status | Evidence / comment |
|---|---|---|---|---|
| R02, R03, R06 | Three RQs, comparison set named, negative result accepted | §1.2, §3.6.1, §3.1 | Compliant | RQs and negative-result stance present. |
| R05 | Falsification condition: both confirmatory rivals, all 3 seeds, interval below zero, mean below floor, sign; intersection within a budget, Holm across budgets | §1.4, §3.6.1 | Compliant, qualified | Wording matches; power cost is understated (W2). |
| R04 | Effect-size expectation to be stated before the grid | not in paper | Under-specified (register status *Proposed*) | Only the materiality floor is stated; the pre-grid operator prize is not. |
| R07, R08 | LS-PRISM cited; narrowed qualifier string; prior-art table with axes | absent | **Deviated** | A10. |
| R13, R14 | Always qualify "second-order in the layer-wise reconstruction objective"; state G=I as shared limitation | §2.6.3–2.6.4, §3.3.3 | Compliant, qualified | The qualification is present; the unqualified label "second-order (OBS-based) structured pruning" (Table 2.1 Track C, §3.1.1) is still used as a category name. |
| R15 | Withdraw "≈30 % SVD limit" | §2.2 asserts it | **Deviated** | A7. |
| S01, S02, S04–S11 | 0.5B primary; 1.5B registered and out of matrix, one-seed scale check; geometry-as-input | §3.1.1, §3.3.1, §3.5.2 | Compliant, qualified | 1.5B "contributes no observations"; but the scale-check configuration set is not stated (A15) and its 4-configuration content exists only in register B10. |
| M01–M06, M15 | Counted linear-projection MACs/token; lm_head included; embedding, QK^T/AV, norms excluded; report whole-model and block reduction | §3.3.2, Table 3.3, Table 3.4 | Compliant | Re-derived, §C. |
| M07 / C69 | 10/20/30 only; 40 % dropped | §3.3.2, Table 3.4 | Compliant | No 40 % target anywhere. |
| M08, M10 | Target→block conversion reported with the whole-model target | §3.3.2, Table 3.4 | Compliant | Six conversions re-derived exactly. |
| M09 / B08 | Realised-MAC matching at ±0.05 pp around the target anchor; deterministic, fitness-blind, K=24; unmatched reported | §3.5.3, Eq. 3.4 | Compliant | Margin 246,981 / 771,785 and 2.15/1.96 head steps verified. |
| M11 | Feasibility band δ = 0.5 pp on actual MACs; band ≠ match | §3.3.2, Eq. 3.2; §3.5.3 | Compliant | — |
| M12 | Actual (not nominal) MACs enforce the budget | §3.3.6, §3.4.1 | Compliant | — |
| M14 | ΔMACs = Δparams with its limit stated | §2.6.2, §3.3.2 | Compliant | Limit (biases/embeddings excluded) stated in §3.3.2. |
| C01, C02, C06, C07, C13, C41–C43, C45, C46 | OBS layer-wise objective, closed-form compensation, four covariance spaces, G=I, λ=1 %, 32-channel group, one-head unit, true group saliency, greedy schedule, snapshot payload | §2.6.4, §3.3.3, §3.3.4 | Compliant, qualified | C41's scope note is missing: "the group size used by Tang et al. (2025)" presents the 32-channel *partition* as the source's; the source only constrains the count to a multiple of 32 (register C41). |
| C44 | Adapted attention forward path, original query→KV identity, labelled adapted | §3.1.1 says unchanged; §3.3.7 says adapted | **Deviated** | A1. |
| C45 | "Optimal" never applied to a mask; greedy stated | §3.3.4, Table 3.11 | Compliant | — |
| C48 | Biases not pruned; list as a limitation | "Biases are kept dense" only | **Deviated (omission)** | No bias/un-modelled-bias row in Table 3.11. |
| C51–C53, C55, C56, C58, C59 | SVD scope; whitening; A=UΣ / B=V^T S^-1; local objective; no missing training-free step; residual identity; bf16 | §2.6.5, §3.3.5 | Compliant | C53's G=I derivation/probe is not cited anywhere in the paper; a panelist will ask for it (W9). |
| C61–C66 | Ladder rule: 10 % step rounded to 32, seven rungs, 30 % floor, derived floor, one head/rung, min_kept_heads=kv_heads | §3.3.6, Table 3.5, App. 3.C.2 | Compliant | All values re-derived. |
| C67, C68, C69 | Shared rank per rung; exact attention pairing; 40 % dropped; envelopes 50.57/59.56 % | §3.3.6, §3.3.1, Table 3.5 | Compliant | 6,528 MAC worst pairing residual = 0.0499 % verified. |
| C71, C72, C73, C80 | Four input spaces with distinct scales; local error retired as diagnostic; no operator prior; three splits | §3.3.3, §3.2.2 | Compliant | Local diagnostic not used anywhere. |
| E01–E05, E09–E18 | Elitist (1+λ); one (operator,rung) gene per block; three mutations; random ×3 init; cross-type move; band repair; stage sizes; elitism tolerance; caching | §3.4.1–§3.4.4, Alg. 3.2, Table 3.8 | Compliant | Verified against `configs/qwen05_probe.json` and `algorithm.py`: Poisson(2) clipped [1,3], p_cross 0.3, p_op 0.3, 40 attempts, 4N repair moves, patience 40. |
| E06, E07 | 200 generations and λ=16 declared caps/inherited, not tuned | §3.4.4, Table 3.F.1 | Compliant | "not tuned" and "no convergence claim" present. |
| E08 | patience 40 as a cost guard | §3.4.4 | Compliant | — |
| E11 | One-rung cross-type move, band repair, keep only if the raised type's total changed | §3.4.4 | Compliant, qualified | A16 overstatement; otherwise consistent. |
| E13 | Unsearched arms name their rule in the label | Table 3.9 | Compliant | All-OBS / all-SVD named. |
| E14, D05 | Staged 8,192 → 32,768 → 65,536 with s1=4 and s2=1, disjoint finalist block | §3.4.3, Table 3.7 | Compliant, qualified | Paper's s1=4, s2=1 matches the register; the contract's "16 → 4 → 1" row counts the 16 screening candidates, not survivors. |
| D01–D04, D06–D16 | Splits, sizes, criteria, contexts, leakage guard | §3.2, Table 3.2 | Compliant | Three splits; 256→32,768→65,536→all; criterion per-space with exception; D16 guard not described; A18 wording issue. |
| D11, D12 | <3 % per space, L23.o_input exception visible | §3.2.3, App. 3.A | Compliant | Threshold and exception present; "reported in Chapter 4" is A3. |
| V01–V04 | KL primary, PPL secondary on same positions, fitness objective, zero-shot supporting only | §3.6, §3.5.4 | Compliant | — |
| V05, V06 | Five-task approved subset; execution deferred after freeze | §3.5.4: two tasks, full execution protocol | **Deviated** | A9. |
| V09, V18 | Latency deferred; promise nothing in Ch. 3 | §3.5.4 "does not measure inference latency or throughput" | Compliant | — |
| V12, V13, V16, V17 | Same token count for KL and PPL; whole stream 146×2,048 = 298,862; protocol stated; no MAC→speed-up | §3.5.4, Table 3.10 | Compliant | 146×2,047=298,862 verified. |
| V14 | Circular paired moving block; length 10; 10,000 resamples; **percentile 95 %**; seed recorded; sensitivity at 5 and 10 | §3.6.1: studentized; Table 3.F.1: percentile | **Deviated** | A4 in full. |
| V15 | Materiality floor, measured per budget before the grid | §3.6.1, §3.G | Compliant | Slopes 0.02192/0.04084/0.03152 and floors 0.0011/0.0020/0.0016 verified from `outputs/runtime/probe_mac_tolerance_slope_t*.json`. |
| V19 | `noise_floor` renamed `dense_roundoff` | not mentioned | Compliant (not applicable) | No old name in paper. |
| B01, B02, B04–B07, B09, B10 | Arm set of 6 comparators + dense; same scope; fixed rule is searched; random is a non-evolutionary control; DP withdrawn; 51 runs at 0.5B / 55 with scale check | §3.5.1, Table 3.9, §3.5.2 | Compliant, qualified | 51 = 45 + 6 ✓; 1.5B four-config set missing; shared start not stated (W8). |
| B03 | Shared-level uniform initialization with budget repair; never describe as uniform | Table 3.9 "Uniform", abstract | **Deviated (naming)** | A12. |
| B08 / E15 | Matching is a separate fitness-blind adjustment, never folded into repair | §3.5.3 | Compliant | — |
| A01–A10 | Chapter 3 promises no ablation; A02/A03 are the fixed-rule baseline; A07 not required | no ablation text | Compliant | No ablation promised. |
| F1–F7 (freeze gate) | All closed; F3 one seed; F4/F5/F6 applied; F7 matching implemented | §3.1–3.7 | Compliant | F3's one-seed/no-pre-registered-rule caveat appears in 3.B.3 only as "one-seed result". |
| I03, I06 | PyTorch 2.15/Transformers 5.23/Python 3.14, versions in every JSON; per-run record fields | Table 3.E.1 (Python 3.11.9, Transformers 5.27.1, NumPy 2.4.6, "distributed trials"); §3.4.5 | **Deviated** | The only software row is for "distributed trials"; it matches neither the repo environment nor I03. |
| Adviser §3 items | Budget string ✓; ladder ✓; random init ✓; adapted forward path, label ✗; calibration wording ✓; test protocol ✓; gap wording ✗; 1.5B out ✓; zero-shot subset ✗ | — | **3 of 9 not reflected (C44, R07/R08, V05)** | Same as A1, A10, A9. |
| `AGENTS.md` working rule 2 | Attention evaluated through HF forward with original query→KV identity restored | §3.1.1 unchanged | **Deviated** | A1. |
| Withdrawn-claims register | "≈30 % SVD limit" never quote; "whole test split" fixed; 55-config count fixed; "jointly" licensed only with reported split | §2.2 still quotes the 30 % claim | **Deviated** | A7; other withdrawn claims are gone. |

**Summary.** Compliant: MAC accounting, target string, band, margin, ladder, operator definitions, split sizes, staged fitness, search settings, 51-run grid, decision rule, Holm, split reporting. Deviated: R07/R08, R15, V05/V06, V14, C44, C48, C41's scope note (qualified), B03 naming, I03. Under-specified: R04's effect-size expectation, the 1.5B scale-check configuration set, the shared starting allocation.

---

## 4. Part C — arithmetic re-derived

### C.1 Verified correct (do not "fix" these)

| Quantity | Printed | Re-derived | Result |
|---|---|---|---|
| Qwen2.5-0.5B geometry (hidden / intermediate / layers / q / kv / head) | 896 / 4,864 / 24 / 14 / 2 / 64 | HF `config.json` | ✓ |
| Qwen2.5-1.5B geometry | 1,536 / 8,960 / 28 / 12 / 2 / 128 | HF `config.json` | ✓ |
| Vocabulary | (implicit 151,936) | 896×151,936 = 136,134,656; 1,536×151,936 = 233,373,696 | ✓ |
| Attention block, 0.5B / 1.5B | 1,835,008 / 5,505,024 | 896²+896·128+896·128+896² / 1,536²+1,536·256+1,536·256+1,536² | ✓ |
| MLP block, 0.5B / 1.5B | 13,074,432 / 41,287,680 | 3·896·4,864 / 3·1,536·8,960 | ✓ |
| All layers, 0.5B / 1.5B | 357,826,560 / 1,310,195,712 | 24·14,909,440 / 28·46,792,704 | ✓ |
| lm_head, 0.5B / 1.5B | 136,134,656 (27.56 %) / 233,373,696 (15.12 %) | shares 0.2756 / 0.1512 | ✓ |
| Whole model | 493,961,216 / 1,543,569,408 | sums | ✓ |
| Table 3.4 block reductions, 0.5B | 13.80 / 27.61 / 41.41 % | 13.8045 / 27.6090 / 41.4135 % | ✓ |
| Table 3.4 block reductions, 1.5B | 11.78 / 23.56 / 35.34 % | 11.78 / 23.56 / 35.34 % | ✓ |
| MLP step and share, 0.5B / 1.5B | 480 (9.87 %) / 896 (10.00 %) | 480/4,864; 896/8,960; MAC 480·896·3 = 1,290,240; 896·1,536·3 = 4,128,768 | ✓ |
| Attention step and share | 114,688 (6.25 %) / 393,216 (7.14 %) | 64·896·2; 128·1,536·2; shares 6.25 % / 7.14 % | ✓ |
| MLP rungs / deepest kept | 7 / 1,504 (30.9 %) ; 7 / 2,688 (30.0 %) | (4,864−1,504)/480 = 7; 1,504/4,864 = 30.9 % | ✓ |
| Attention rungs / kept heads | 12 / 2 ; 10 / 2 | 14−2 and 12−2 | ✓ |
| Envelopes | 50.57 % / 59.56 % | 1−(dense−max)/dense | ✓ |
| Table 3.6 six MAC values | 1,490,944 · 11,784,960 · 1,605,632 · 10,488,960 · 1,376,256 · 11,784,960 | 1,835,008−k·114,688 and MLP paired costs | ✓ |
| One MLP rung / one head, pp of whole model | 0.2612 / 0.0232 | 1,290,240/493,961,216; 114,688/493,961,216 | ✓ |
| Band, ceiling, floor at 20 % | 2,469,807 / 395,168,972 / 392,699,165 | 0.005·493,961,216 = 2,469,806.08; ceil; floor | ✓ |
| Matching margins | 246,981 / 771,785 | 0.0005·493,961,216; 0.0005·1,543,569,408 | ✓ |
| Margin in head steps | 2.15 / 1.96 | 246,981/114,688; 771,785/393,216 | ✓ |
| Table 3.C.1 credited shares | 77.8 / 63.6 / 30.4 % | 114,688/(114,688+128n) at 256/512/2,048 | ✓ |
| Table 3.C.2 ladder arithmetic | 486→480; 3,404; 7.09→7; 30.9 %; MAC columns; 87.7/88.2 % | recomputed | ✓ |
| SVD pairing residual | 768–6,528 MACs = ≤0.0499 % of block | 13,074,432×0.0005 = 6,537; 6,528 printed | ✓ |
| Test stream arithmetic | 146×2,048; 70 unused; 2,047 scored/window; 298,862 | 299,008+70 = 299,078; 146×2,047 = 298,862 | ✓ |
| Splits | 256×512 = 131,072; 32×256 = 8,192; 64×512 = 32,768; 128×512 = 65,536 | all true | ✓ |
| Table 3.A.2 "11 of 12; 0.19–2.76 %; Frobenius 1.39–7.66 %" | — | consistent to 4-decimal rounding with the source probe (supporting appendix: L00 q 0.3075, L00 o 0.8329, etc.) | ✓ |
| 3.B.1 "65,408 scored tokens" | 65,408 | 128×511 = 65,408 (the 65,536 total is 128×512) | ✓ |
| PRISMA arithmetic | 1,410; 1,416; 853; 557; 477; 80; 86; 75; 35; 40; 34+6 | every sum closes | ✓ |
| 40-study theme counts | 10 + 9 + 10 + 6 + 5 | 40 | ✓ |
| 2026 publication count | 12 | 12 starred 2026 entries | ✓ |
| "only one predates 2022" | Wang et al. (2019) | one starred 2019 entry | ✓ |
| 45 searches + 6 constructed | 51 | 36 evolutionary + 9 random + 6 uniform = 51 | ✓ |
| 104 model–task evaluations | 104 | 2 × (51 + 1 dense) | ✓ |
| 18 confirmatory / 36 supporting pairs | 18 / 36 | 2×3×3; (3+3+6)×3 | ✓ |
| Materiality slopes | 0.02192 / 0.04084 / 0.03152 | `probe_mac_tolerance_slope_t*.json` | ✓ |
| Materiality floors | 0.0011 / 0.0020 / 0.0016 | slope × 0.05 pp (rounded) | ✓ |
| Power "two SE → about 14 % in all three seeds" | 14 % | per-seed power at z=2 ≈ 0.516; 0.516³ = 0.137 | ✓ (under independence; see W2) |
| 3.C.4 cross-type net cost | 1,175,552 = 0.48 of band | 1,290,240−114,688; /2,469,807 = 0.476 | ✓ |

### C.2 Wrong or inconsistent arithmetic

| Item | Printed | Correct / source | Consequence |
|---|---|---|---|
| Studies from 2024 onward | 31 of 40 (77.5 %) | 32 of 40 (80.0 %) on the bibliography's own years; Figure 2.2 bins one 2024-listed study (van der Ouderaa) in 2023 | A11 |
| Blocks retained per resample | 14 | 15 blocks × 10 = 150, truncated to 146 (146/10 = 14.6) | A5 |
| arXiv identification | 1,453 database records = 513 + 169 + 771 | The text's own hit count is 876, with 771 unique; the 105 arXiv-internal duplicates are not shown | A19 |
| 14 complete blocks (as printed) vs "first 146 observations" | 14×10 = 140 | needs 15 | A5 |

No other printed arithmetic was found wrong. The MAC, ladder, split and PRISMA sums are exact.

---

## 5. Part D — weak, exposed or undefensible claims

| ID | Weakness | Where / quote | Why a panel will press | Suggested handling |
|---|---|---|---|---|
| W1 | **The abstract pre-commits to a win that the paper's own analysis says is unlikely at 10 %.** | Abstract: `the hybrid is expected to beat the fixed rule and OBS-only search on KL divergence`; §3.G: `At the 10% budget a real operator effect is expected near the interval's resolution` | The register's pre-grid expectations put the operator prize at ~0.0002 KL at attention rung 1 and the 2-SE resolution at ~0.009 nats. The design is a 10 % null-result regime by its own numbers, so "expected to beat" is false at one of the three budgets and unsupported at the others. | State the per-budget expectation (or state that no direction is expected at 10 %) and say a null at 10 % is not evidence of equivalence. |
| W2 | **The power of the *confirmatory* claim is never computed.** | `detected in all three seeds about 14% of the time`; the claim requires beating both comparators (`must beat both confirmatory comparators`) | 14 % is for one comparator and three seeds. The intersection of two comparators is ≈2 % if independent; the three seeds are scored on the same windows, so the "three independent tests" reading is also wrong. The prior external-copy audit flagged the 1.9 % figure and it is still absent. | Add the joint figure with its dependence caveat; report power per budget; don't present 14 % as the design's power. |
| W3 | **The "95 %" interval does not have 95 % coverage in the paper's own calibration.** | `coverage ranged from 92.75% to 93.75%` ; `93.90% to 94.18%` ; `treats the intervals and adjusted decisions as approximate` | If the actual coverage is 93–94 %, the nominal 95 % label is a mislabel, and a rule that requires "the paired 95 % interval lies entirely below zero for each seed" has a higher false-positive rate than advertised. | Call it a "nominal 95 % studentized interval with measured coverage ≈93–94 %"; pre-state whether the decision threshold is calibrated or nominal. |
| W4 | **The test split has been used to choose the evaluation protocol.** | `Preliminary evaluations used the test stream`; `A preliminary analysis of archived differences`; `Checks of the archived sequences found a rising mean difference in two of three comparisons` | Block length 10, the choice of estimator, the coverage checks and the "means by quarter" all come from test-stream or archived-test data. This is protocol tuning on the held-out set; the claim "read only during final evaluation" is false. | Disclose the test-stream reads as protocol development; freeze the analysis plan (block length, estimator, quarter display) in advance; relabel the split as "untouched by selection, used for protocol checks". |
| W5 | **Calibration stability is asserted on 3 of 24 layers and one model, with a named exception in the last layer's output projection.** | `Eleven of the twelve pairs meet the criterion`; `stability is not claimed for L23.o_input`; `The measurement covers three of 24 layers and one model` | The 3 % criterion is borrowed from SVD-LLM's model-quality sensitivity, and the one failing space is the final attention output projection. Adopting 256 windows despite the exception is a choice, not a passed gate. | Keep the exception; add the downstream effect of that space on o_proj or state that the o_proj candidates at layer 23 inherit an unverified metric. |
| W6 | **The two operators are compared in a currency that prices attention pruning below its executed cost, and the search sees a different price from the test.** | `is smaller at the 2,048-token test context than at the 256–512-token fitness contexts`; Table 3.C.1 shares 77.8 % / 63.6 % / 30.4 % | Attention pruning is credited 77.8 % of its executed saving at screening, 63.6 % at mid/finalist and 30.4 % at test. The operator map and the attention/MLP split are therefore selected in a currency that flatters attention pruning relative to the final evaluation. The paper discloses this but still asks RQ2 "how operators vary". | Keep the disclosure; do not interpret RQ2's attention share as an efficiency statement; report the counted/executed credit next to the split. |
| W7 | **The random control is not budget- or schedule-matched to the search.** | `the single best screening draw is escalated once through the higher fidelities after the last generation`; `is not a like-for-like search` | A single finalist evaluation per seed versus four mid-stage and one finalist per generation for the evolutionary arms. A gap to random supports only "selection helps", not an estimate of how much the evaluation budget buys. | Keep it as a lower-bound supporting control; do not use it in an effect-size comparison. |
| W8 | **The shared starting allocation across the searching arms is not stated.** | `The four evolutionary searches also share the same fitness schedule, search settings and seeds`; only random's start is named | The initialization-fairness audit (2026-12-20) says the five searching arms share one starting rung vector per (target, seed), with one repair exception, and that `fixed_operator` re-expresses the same start under its pinned operators. Without that sentence the fairness of the hybrid-vs-fixed-rule comparison is invisible. | Add: "all searching arms draw one shared start per (budget, seed); pinned arms project its operators onto their rule; one 20 %/seed-2 cell repairs by one rung." |
| W9 | **"Strongest training-free form" for SVD is asserted without its derivation.** | `Each operator is therefore used in its strongest training-free form under the shared objective`; register C53 rests on H̃ = I ⇒ δσ_S = 0 | A panelist will ask why SVD-LLM's sequential parameter update and SVD-Surgeon's repair are not missing training-free steps. The register has a derivation file and a probe; the paper cites neither. | Add one sentence plus a pointer to the derivation/probe; or state explicitly that the claim is conditional on G=I. |
| W10 | **PRISMA screening used an LLM assistant with no dual screening or reliability statistic.** | `Screening and full-text assessment were carried out with the assistance of a large language model (Claude, Anthropic)` | PRISMA 2020 expects the number of independent screeners and a check; "every decision recorded in a workbook" is not a reliability check, and the workbook is not in the appendices. | Add a sentence on single-screener plus LLM assistance, the verification procedure, and the unavailable screening workbook; consider an independent re-screen of a random sample. |
| W11 | **Table 2.3's "Equal-MAC Constraint?" column has mixed semantics.** | `Single-Operator Evolutionary / Adaptive Search` row has `Yes` for EvoPress, DarwinLM, ZipLM, LLM-Sieve; `Not directly established`, `Partial` in other cells | EvoPress/DarwinLM use parameter or level budgets; ZipLM uses latency; LLM-Sieve uses parameters. If the column means "has a global cost budget" the four Yes cells are defensible but the name is wrong; if it means MACs, those four Yes cells are wrong. The column also mixes Yes/No, Partial and "Not directly established". | Rename the column ("Global budget?") or correct the four cells; make each column a defined yes/no. |
| W12 | **The two literature tables do not use one classification.** | Table 2.2: one topic per study; Table 2.3: ASVD in two categories, OBD-LLM/SVD-LLM/SVD-Surgeon filed under "Second-Order Information" though Table 2.2 calls them activation-aware SVD | The same study appears in two categories; a reader can double-count. Table 2.3's "Fixed Block-Heuristic Rules" row includes ASVD (uniform SVD) and LoSparse (a composite within a matrix) and omits LoRAP, the literal fixed block rule. | State that 2.3 categories overlap by axis; move ASVD/LoSparse to a defensible row; add LoRAP to the fixed rule row. |
| W13 | **"Small enough to search on a single consumer GPU" is only demonstrated for 0.5B.** | `models are small enough to search on a single consumer GPU`; §3.1.1 "the scale-check model is Qwen2.5-1.5B" | The register certifies a 0.5B search profile (5.73 GB peak) and a 1.5B *build* path; no 1.5B search profile is reported. The 1.5B probe database is 15–17 GB on disk. | Qualify: "0.5B search fits an 8 GB card; 1.5B is built, and its search is a single-seed scale check whose peak is reported with it." |
| W14 | **The abstract's motivation is a sweeping unsupported generalisation.** | `Large language models exceed the memory of a single graphics processing unit (GPU), excluding small research groups.` | Not every LLM exceeds one GPU (the thesis itself runs 0.5B on one), and "excluding small research groups" is not in the cited sources. | "Models at the scale studied here can exceed a single device's memory; groups with one consumer GPU may be unable to run them uncompressed." |
| W15 | **Three seeds, one model family, one corpus, no fine-tuning.** | Table 3.11 rows; §3.6.1 | Properly limited, but the decision rule is a "must win in all three seeds" conjunction and the paper also reports seed mean/range. The limitation table says "seed-level results and paired confidence intervals are reported" — check consistency with the all-seed rule. | Keep the limitations; add "three seeds estimate spread, not power" to the abstract's claim boundary. |
| W16 | **A supporting condition can be lost without the confirmatory claim changing.** | `SVD-only search, the two uniform allocations, and random search are supporting comparisons and do not carry the confirmatory claim.` | If a uniform reference is unavailable, all three supporting pairs that share it are lost; if a confirmatory run is lost, the budget is unevaluable. The paper's "incomplete comparisons" paragraph covers this, but the abstract/summary does not. | Ensure the final table marks unavailable pairs; ok as designed. |

---

## 6. Part E — typography, lexicon, naming and small errors

| ID | Where | Search for (verbatim) | Problem | Fix |
|---|---|---|---|---|
| T1 | §2.1.2 | `satisfy both inclusion criteria` | There are five inclusion rows (I1 + four I2 tracks); "both" is impossible. | "satisfy I1 and at least one of the four I2 tracks, and none of E1–E5". |
| T2 | §3.5.2 | `in respect to the measurements` | Wrong idiom. | "with respect to the measurements". |
| T3 | §3.5.2 | `amongst the conditions` | British form used once; "among" everywhere else. | "among the conditions". |
| T4 | whole paper | `whilst` (×4, §2.2); `favours`; `favour`; `uncentred`; `towards`; `labelled` vs `favor`; `favors` | Mixed British/American spelling. | Choose one (American is dominant) and normalise: while, favors/favor, uncentered, toward, labeled. |
| T5 | §2.1.1.1 | `multiply- accumulate` | A space after the hyphen inside the quoted search term (also the term appears without it in the query appendix). | "multiply-accumulate". |
| T6 | §2.2 | `Layer-Aware Hybrid SVD, Pruning, and Quantization (SPQ)` | The source's own expansion is "SPQ (SVD-Pruning-Quantization)" (arXiv:2602.18420). | Use "SPQ (SVD-Pruning-Quantization)", or state the expansion as this review's description. |
| T7 | Table 2.3 vs §2.4 | `OBD-LLM` ; `Optimal Brain Decomposition` | Two names for one paper (Li et al., 2026a). | Use one name, with the other in parentheses on first use. |
| T8 | §3.5.4 | `which are defined in Sections 2.6.2 and 2.6.7` | Table 3.10 includes search fitness, split, operator map, checkpoint size and resource use, none defined in §2.6.2/2.6.7. | "the metrics are defined where they occur; §2.6.2 and §2.6.7 give the MAC, KL, PPL and compression definitions". |
| T9 | Table 3.F.1 | `Covariance and fitness windows` | The screening fitness uses 256-token context, not the 512-token training-window length; the row implies 512 for all fitness. | "Covariance and mid/finalist fitness windows; 256-token screening in Table 3.7". |
| T10 | Table 3.11 | `Discrete compression levels prevent exact realization of every target MAC budget.` | Only cell in the column that ends in a period (others have none). | Remove the period for consistency. |
| T11 | Cover | `Serate, Vidal I C.` | Initials have no periods while the other names use them. | `Serate, Vidal I. C.` or as the contributor's preferred form. |
| T12 | §2.1.1 / Fig. 2.1 | Figure 2.1 reads "n = 1,453"; text: `The eight arXiv queries returned 876 hits, of which 771 were unique records` | 105 arXiv-internal duplicates are not shown (same as A19). | See A19. |
| T13 | §3.3.2, §3.5.3 | `0.5 percentage points` vs `0.5-pp band` | The paper uses "pp", "percentage points", "0.5-pp" and "0.050-point" interchangeably. | Pick one and hyphenate consistently ("0.5 pp band", "0.05 pp margin"). |
| T14 | Appendix 3.A.2, 3.A.3 | `Chapter 4` | Wrong chapter pointer (A3). | See A3. |
| T15 | §1.1 | `the Department of Trade and Industry launched the National AI Strategy Roadmap 2.0 in 2024 (Crismundo, 2024)` | The cited PNA article's own title says "DTI to finalize updated AI roadmap within the year", not "launched"; its printed URL returns HTTP 404 (checked 2026-12-21). | Cite the launch report (the Inquirer piece of 3 July 2024) or soften to "was finalising/updating the Roadmap 2.0"; verify the URL. |
| T16 | Table 2.3 | `Sub-1B Model Calibration?` | Not a property the listed methods are usually assessed on, and "Partial" has no definition. | Define "Partial" or drop the column; the register's concern is the physical sub-1B validation, not a binary. |

---

## 7. Part F — things that reproduce and should not be "fixed"

- The complete MAC arithmetic (Table 3.3, Table 3.4, Table 3.5, Table 3.C.2) — see §C.1. Every number was recomputed from `q/k/v/o/gate/up/down/lm_head` and the HF config; all six target conversions, both envelopes, the six Table 3.6 values, the pairing residual and the band arithmetic hold.
- The ladder values and floor: 480/896; seven MLP rungs; 1,504/2,688 kept; 12/10 attention rungs; 2 kept heads; 30.9/30.0 %.
- The split sizes and test protocol: 256×512; 32×256; 64×512; 128×512; 146×2,048 with 70 unused; 146×2,047 = 298,862.
- The PRISMA sums in both the text and Figure 2.1: 1,453 = 513+169+771; 1,410+6 = 1,416; 853+557 = 1,410; 477+80 = 557; 80+6 = 86; 75 assessed; 35+11 = 46; 34+6 = 40; theme counts 10+9+10+6+5 = 40; Figure 2.2 bars 1+2+6+9+10+12 = 40; Figure 2.3 slices 10+9+10+6+5 = 40.
- The 40 starred entries in the bibliography and the 40-study count.
- The 51-run grid arithmetic: 45 searches + 6 constructed = 51; 104 zero-shot model–task evaluations = 2 × 52; 18 confirmatory pairs; 36 supporting pairs.
- Materiality slopes and floors (from the three `probe_mac_tolerance_slope_t*.json` files): 0.021924 / 0.040838 / 0.031525; ×0.05 pp → 0.001096 / 0.002042 / 0.001576; printed as 0.0011 / 0.0020 / 0.0016.
- The 20 % ceiling 395,168,972, floor 392,699,165 and band 2,469,807; margins 246,981 (2.15 head steps) and 771,785 (1.96 head steps).
- `Table 3.A.2`'s internal changes (0.19–2.76 %; 1.39–7.66 % Frobenius); the 11/12 pass; the `L23.o_input` exception at 7.03 % and 4.36 %.
- `Table 3.B.1`'s "65,408 scored tokens" (128×511) and the "three seeds report spread, not power" statement.
- The config values: targets 0.1/0.2/0.3; band 0.005; λ 16; generations 200; seeds 0/1/2; patience 40; p_op 0.3; p_cross 0.3; random init ×3; test 146×2,048; no zero-shot in the config.

---

## 8. Part G — defence question bank (the ones the current text invites)

1. "Your §3.1.1 says the attention implementation is unchanged; your §3.3.7 says a pruned attention block uses an adapted module. Which is it?" — Answer with A1: adapted path that reuses HF primitives and restores the original query→KV map; cite C44 and `SearchedAttention`.
2. "Which estimator is pre-registered for the 95 % interval — studentized or percentile?" — A4: the register says percentile, the chapter says studentized; choose and align §2.6.8, §3.6.1, Table 3.F.1 and V14.
3. "How many blocks does a length-10 bootstrap draw from 146 windows, and how many observations survive?" — A5: 15 blocks, 150 draws, first 146 retained (not 14).
4. "If the block length is 10, how can the estimator weight covariances through lag 19?" — A6: it cannot; say which estimator has the span-20 sweep, or drop it.
5. "What does 'the study chose ten windows' mean if the appendix says 20 is not informative?" — A6.
6. "Why does §2.2 say low-rank fidelity holds up to 30 % when your R15 decision withdrew that claim?" — A7.
7. "Was the test split really untouched by the analysis?" — A8: no; disclosed protocol checks.
8. "Why are only ARC-Easy and PIQA named when the approved subset is five tasks, and why does a 'deferred' task have a 104-evaluation protocol?" — A9.
9. "Where is LS-PRISM in your related-work table, and what is your gap sentence's qualifier?" — A10.
10. "Why does Figure 2.2 report 31 studies from 2024 when your own bibliography lists 32?" — A11.
11. "Which of your three uniform/constructed row names is the arm actually called in the results tables?" — A12.
12. "Where are the per-space calibration results that the appendix says are in Chapter 4?" — A3.
13. "Which subsection of Appendix 3.G reports the 92.75–93.75 % coverage, and where is Table 3.G.1?" — A2.
14. "Why does the paper claim a 95 % interval when its measured coverage is 92.75–94.18 %?" — W3.
15. "What is the probability of winning both confirmatory comparisons and all three seeds, not just one comparator?" — W2: about 14 % per comparator, about 2 % for the intersection under independence; the paper should say this.
16. "Why should a 10 % budget be expected to show a win when your own §3.G says the effect is at the resolution threshold?" — W1.
17. "Does the random control get the same evaluation budget as the evolutionary arms?" — W7: no; single escalation; supporting only.
18. "Did all searching arms start from the same allocation, and what happens when the fixed-rule arm has to project it onto its pinned operators?" — W8.
19. "Show me the derivation that SVD has no missing training-free step under G=I." — W9: cite the register's derivation/probe; the paper currently gives only the assertion.
20. "How were records screened, by whom, and what was the agreement?" — W10.
21. "Which of ASVD and LoSparse enforces a block-to-operator rule, and why is LoRAP missing from that row?" — W11/W12.
22. "Can the 1.5B model be searched on an 8 GB card, or only built?" — W13.
23. "What are the 'distributed trials' and 'dashboard trials' in Appendix 3.E, and where does the reference-environment software table live?" — I03 (B: Deviated).
24. "Why is 'uniform' in the abstract if B03 says never to describe the arm as uniform?" — A12.

---

## 9. Part H — method, coverage and limits

**What was checked mechanically.** All 80 headings enumerated; all 83 `Section x.y` references resolved against the document's own headings; every `Table`, `Figure`, `Equation` and `Algorithm` pointer in the text resolves to an existing caption or number (the sole exception is Table 3.G.1, reported at A2); all 24 table captions and 8 figure captions present; all bibliography entries matched to at least one in-text pattern; first-author surname/year pairs matched in both directions (no cite without a reference; the one apparent in-text item was the date "December 2026"); 40 starred entries counted; year distribution compared with Figure 2.2 (read from the embedded image); PRISMA sums re-added; the 40-study theme counts compared with Table 2.2; every numeric value in §C.1 recomputed; the four runtime slope JSONs read; both Qwen configs fetched from Hugging Face; 25 of the 40 starred arXiv IDs fetched (all returned HTTP 200; the remaining 15 were not re-tested after a rate limit); five figures (2.1, 2.2, 2.3, 3.1, 3.3) read with the image reader.

**What was not checked.** Full text of all 40 included papers against the sentences attributing claims to them (only ASVD, LoRAP and SPQ abstracts were opened; the ASVD resilience claim was confirmed in the ASVD HTML); the accuracy of the 2026 arXiv metadata beyond the checked set; page layout, pagination and the printed page numbers in the TOC; Figures 3.2 and 3.4; the exact rendering of tracked changes (none are live in the body — the only highlight is on the adviser placeholder); whether 1.5B search actually fits an 8 GB GPU; the truth of the "13.08" dense-PPL gate beyond the register's 13.076; the external `docs/vault/decisions/0_DECISION_MATRIX.md` and `FREEZE_BOARD.md` statuses (stale against the section files in places — C52 still "Proposed", E08 still "Open"), which were not audited.

**A note on the register's own health.** While checking compliance it was noticeable that the front door still lists C52 as Proposed, E08 as Open, R05 as Proposed and the whole "what is not" paragraph still has F7 open. Those stale summaries do not change the section-file positions used here, but if a panel reads the front door it will get a different picture from this report. This is a repo-documentation finding, not a paper finding.

---

## 10. Suggested order of work

- **A1** (§3.1.1 attention path) — two sentences; removes a contradiction with the code and with C44.
- **A2** (Appendix 3.G) — either import the full 3.G tables/subsections or re-point the seven subsection references and delete the numbers the paper does not print; **A3** ("Chapter 4") and **A4** (bootstrap estimator) in the same editing pass.
- **A5/A6** — say 15 blocks; distinguish block length from Bartlett span; delete the span-20 sentence or rewrite it.
- **A7/A10/A9** — delete the 30 %/40 % claim; add LS-PRISM and the R07/R08 qualifiers/prior-art row; decide zero-shot (restore five tasks + mark deferred, or record the narrowing and delete the execution count).
- **A11–A18, A19–A20 and Part E** — the one-year-bin fix, "Uniform" renaming, truncated cell, TOC/lists, heading duplicate, division wording, and the small lexicographic run (in respect to / whilst / multiply- accumulate / SPQ expansion).
- **Part B items** — add the scale-check configuration set, the shared-start sentence, the bias limitation row, the 32-channel scope note, the C53 derivation/probe pointer, and replace the "distributed trials" software row with the reference environment's (or define both environments).
- **Part D items** — rewrite the abstract's expectation, add the confirmatory power and the measured coverage, relabel the test split as touched by protocol checks, and rename the "Equal-MAC" column.
- Re-run this audit's pointer checks after any appendix renumbering; no model run is required for any item in this report.

*End of audit.*
