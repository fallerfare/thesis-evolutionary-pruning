# Final Paper Audit v3 — `FinalPaperEdited-2.docx` (22 December 2026)

**Object audited:** `C:\Users\joshua\AppData\Local\hermes\attachments\FinalPaperEdited-2.docx` (2,369,524 bytes; mtime 2026-12-22 00:27; sha256 `7fa9cb2814f428de…`). 628 blocks = 594 paragraphs (92 headings + 502 body paragraphs) + 34 tables, 7 embedded figures, 92 headings; 23,650 paragraph words + 4,978 table words = 28,628 words.

**Previous version at a glance:** `finalfinalfinal_paper.docx` (2,375,971 bytes; 2026-12-21 20:36; sha256 `1e42ae958f938d01…`), audited in v2: 625 blocks = 591 paragraphs + 34 tables, 7 figures, 92 headings; 26,638 paragraph words + 4,916 table words = 31,554. It carried the five-arm package (5 evolutionary searches, 54 searches, 60 configurations, 122 zero-shot evaluations, 72 paired comparisons), §3.5.5 "Ablation of Operator Initialization", §3.E.2, Appendix 3.G.1–3.G.10, template placeholders on the cover, and three unlabelled tables in Appendix 3.G. This version keeps every heading except two renames (§3.4.5 and §3.6.1), rewrites Table 2.3, and cuts 2,926 words of prose.

**Register audited against:** `AGENTS.md` (alignment-v2), `docs/vault/CONTRACT.md`, decision-matrix section files `docs/vault/decisions/decision_matrix/01…15` and `14_FREEZE_GATE.md`, `docs/audit/methodology/initialization_fairness_audit_2026-12-20.md`, at HEAD `bef5e4f`. The decision matrix has not changed since the previous audit (`7fa44bc` adds chapter-1 audit files and docx revisions only); the register's counts, V14 wording and A07 row are still those quoted below.

**Relationship to the previous audit:** this supersedes the report on `finalfinalfinal_paper.docx` (`Final_Paper_audit_2026-12-21_v2.md`, committed `afbc0ef` and amended in `bef5e4f`). A-, N-, T- and W-numbers below carry that numbering; new findings are N9–N12. The earlier reports on `Final_Paper.docx` remain in place as the record.

**Bottom line.**

- This is a copy-editing revision, not a design revision. 24 of the 36 open v2 items are fixed in the text, 5 are partly fixed, 7 remain, and 4 new findings appear (N9–N12).
- The three structural decisions that conflict with the register (N1 five-arm grid, N2 shared start, N3 §3.5.5 ablation) are unchanged and are still internally consistent in the paper's own arithmetic. The paper now says openly that RQ1 compares complete procedures that can start from different parents; the register still says B04 shares one start.
- Most of the remaining compliance gaps are now register-side or one-line text matters: A9 (two zero-shot tasks vs five), A12 (the word "uniform" survives once, in the abstract), A14 (front matter), A15 (1.5B scale-check configurations), N4 (cover names), N5 (three unlabelled 3.G tables).
- New N9: §3.3.1/§3.3.4 now say query-head bias entries are omitted with the head; C48 says biases stay dense. The paper's treatment is the mathematically consistent one, so the register row and the missing limitation row need to move, not the paper.
- New N11: LoRAPrune is cited in §2.3 as an application method but is not starred or labelled as outside the 40-study review set, unlike LS-PRISM.

---

## 1. What changed since the v2 file (625 → 628 blocks)

No heading was added, removed or renumbered. Two headings were renamed: "3.4.5Fitness Evaluation and Reproducibility" → `3.4.5Run Records and Hardware Assignment`; "3.6.1KL Divergence Metric" → `3.6.1Paired KL Comparisons and Decision Rule`. Thirty-one of the fifty-two v2 anchor strings no longer occur; the copy edit changed prose and tables as in the tables below.

### Fixed in this version

| ID | Previous version (625 blocks) had | This version has | Note |
|---|---|---|---|
| A1 | "attention implementation unchanged" described one path while §3.3.7 described an adapted one | `When pruning changes the number of query heads, an adapted attention module maps each retained head to its original key and value heads`; §3.3.7 likewise | Fixed; C44 is now reflected. |
| A3 | Two Appendix 3.A results pointers sent the reader to Chapter 4 for results | No Chapter-4 results pointer; 3.A.2 and 3.A.3 report the figures directly | Fixed. |
| A4 | §1.4/§3.6.1 said studentized, while Table 3.F.1 and V14 said percentile | `nominal 95% studentized interval` in both §3.6.1 and Table 3.F.1 | Paper internally fixed. The register V14 still says percentile 95 %; that deviation remains (see §3). |
| A5 | "retaining 14 complete blocks in each resample" and `the first 146 observations are retained` | `Each resample uses 14 complete blocks and the first six windows of a fifteenth, for 146 observations` | Fixed. |
| A7 | §2.2 asserted a 30 % SVD limit and "up to 30%, substantial performance degradation may occur at compression ratios of 40% and beyond" | §2.2 says `Results at a particular compression ratio cannot establish a general threshold at which SVD ceases to preserve model quality`; §3.3.2 says the targets `imply no general limit on pruning or low-rank factorization` | Fixed; R15 reflected. |
| A8 | "is read only during the final evaluation"; "the test split only by the reported metrics" | §1.4 and §3.2.1 disclose preliminary use of the test stream and state the study excludes test outcomes from selection, fitness and matching; §3.4.2 says `Search uses no gradients, weight updates or test windows` | Fixed as disclosure. The test stream still informed block length and coverage; that is now disclosed rather than denied. |
| A11 | "31 of the 40 included studies (77.5%) were published from 2024 onwards" without qualification | `Using the publication years in the bibliography, 32 of the 40 included studies (80%) date from 2024 onward. Figure 2.2 counts 31 (77.5%) because it places The LLM Surgeon in 2023` | Fixed honestly; the figure is unchanged and the basis is stated. |
| A13 | Table 3.11 cell ended "reported with each" | Every Table 3.11 cell is a complete clause | Fixed. |
| A16 | "the child lands outside the band" for every cross-type move | `Whether the child leaves the band depends on the direction of the move, the selected candidates and the parent’s cost` | Fixed. |
| A17 | Heading §3.4.5 duplicated §3.4.2 and §3.6.1 was titled "KL Divergence Metric" | Renamed as in §1 | Fixed. |
| A18 | "further divided into the screening, mid-stage, and finalist blocks" | §3.2.2: `Within the fitness split, screening uses the first 256 tokens of the first 32 mid-stage windows. The mid-stage evaluation uses all 512 tokens in each of its 64 windows. The finalist evaluation uses 128 separate windows` | Fixed. |
| A19 | 876 arXiv hits and 105 internal duplicates were not reconciled with Figure 2.1's 1,453 | `The eight arXiv queries returned 876 hits. Removing 105 repeated arXiv hits left 771 records from that source. Figure 2.1 therefore starts with 1,453 database records` | Fixed as proposed. Figure 2.1 still begins at the post-dedup 1,453, which is now explicitly explained. |
| N6 | Table 3.F.1 said "Length 20 leaves too few blocks (Appendix 3.G)" while 3.G.9 tabulated length 20 | Table 3.F.1: `Five windows test sensitivity to shorter runs of dependence. Appendix 3.G.9 uses longer blocks to examine archived standard errors` | Fixed. |
| N8 | `records the predicted and correct answers for each item` printed twice | One occurrence | Fixed. |
| T1 | "satisfy both inclusion criteria" | `meet criterion I1, fall under at least one of the four tracks in I2 and meet none of the exclusion criteria E1–E5` | Fixed. |
| T4 | Mixed British/American spelling: `whilst` ×4, `favours`, `uncentred`, `labelled`, `towards` | American spelling throughout; `uncentered`, `favor`, `neighboring` | Fixed. |
| T5 | `multiply- accumulate` in the keyword list | `multiply-accumulate` in all five occurrences | Fixed. |
| T6 | "Layer-Aware Hybrid SVD, Pruning, and Quantization (SPQ)" | `SPQ (SVD-Pruning-Quantization)` | Fixed. |
| T7 | `OBD-LLM` and `Optimal Brain Decomposition` as two names | `Optimal Brain Decomposition LLM (OBD-LLM)` at first use | Fixed as a single name. |
| T8 | "defined in Sections 2.6.2 and 2.6.7" left task accuracy and resource use undefined | `Section 2.6.2 defines counted MACs, and Section 2.6.7 defines KL divergence and perplexity. The following paragraphs describe task accuracy and resource use` | Fixed. |
| T9 | Table 3.F.1 row called both covariance and fitness windows 512 tokens | `Covariance, mid-stage and finalist windows. Screening uses 256 tokens per window` | Fixed. |
| T10 | One Table 3.11 cell ended in a period | All Table 3.11 cells are consistent | Fixed. |
| T13 | `0.5-pp`, `0.5 percentage points`, `0.05-point` and `percentage points` mixed | `0.5 percentage points` and `0.05 percentage points` used in the prose; Table 3.F.1 uses the same unit | Fixed. |
| T16 | Table 2.3 mixed Yes/No/Partial/Not directly established under "Sub-1B Model Calibration?" | Table 2.3 is replaced by "Approach / Examples / Operator choice / Unit / Allocation or cost criterion / Evidence used / Question for this study" | Fixed by replacement. |

Earlier fixed items remain fixed: A2, A6, A20, T2 and T3.

### Partly fixed

| ID | Previous version had | This version has | What remains |
|---|---|---|---|
| A10 | LS-PRISM absent; the gap sentence unqualified; no prior-art table | `A related study outside the 40-paper review set, LS-PRISM (Tao et al., 2025)` is cited; the gap sentence is narrowed to `Among the 40 studies reviewed, we found no study that offered OBS structured pruning and activation-whitened SVD as alternatives for each attention and MLP block under a common whole-model projection-MAC budget` | R07's wording is substantially adopted. R08's prior-art list is still incomplete: OATS, ARMOR and OPTISHEAR do not appear anywhere, and LS-PRISM, LPAF and LoSparse are in prose but not in Table 2.3. |
| A12 | Table 3.9 and the abstract called the two constructed arms `Uniform, all-OBS` and `Uniform, all-SVD` | Table 3.9 now says `Shared level with repair, all OBS` and `Shared level with repair, all SVD`; §3.5.1 calls them constructed baselines | The abstract still says `fixed-rule, uniform, random and single-operator baselines`. B03 says never describe these arms as uniform. One word remains. |
| A15 | §3.1 pointed to "as a scale check (Section 3.3.1)", which did not describe it | §3.1 points to `The separate Qwen2.5-1.5B scale check at the 20% budget uses one seed (Sections 3.1.1 and 3.5.2)` | Neither section names the conditions. B10 defines the scale check as four configurations at one seed (hybrid, both single-operator searches and the fixed rule); the paper states none of them. With the fifth hybrid arm added, the scale-check arm list also needs a decision. |
| N7 | "Probe 25 recorded", "Probe 16 held", `Probe 27` used without a location | `Table 3.G.5 identifies three preliminary evaluations by their archive numbers`; the words are now `Check 25 recorded` and `Check 16 held` | The reader is told these are archive numbers but is given no repository path, file or record identifier. Still not reproducible from the paper. |
| T15 | The Crismundo reference was a 404 URL and an article titled "DTI to finalize updated AI roadmap within the year" | Reference now: `Crismundo, K. (2024, July 3). DTI wants AI research center to be revenue-generating.`; sentence: `In July 2024, the Philippine Department of Trade and Industry launched the National AI Strategy Roadmap 2.0 and the Center for AI Research (Crismundo, 2024)` | The article (checked 2026-12-22) reports the launch of CAIR on Wednesday 3 July 2024 but does not mention the National AI Strategy Roadmap 2.0. The roadmap half needs the DTI release of 3–5 July 2024 or the NEDA release; the CAIR half is now supported. |

### Still present from v2 (details in §2)

N1 (five-arm grid), N2 (starting-allocation split), N3 (§3.5.5 ablation), A9 (two zero-shot tasks and 122 evaluations), A14 (empty List of Figures and List of Tables; TOC carries only the three list entries), N4 (cover placeholders), N5 (three unlabelled 3.G tables). The weak items W1, W2, W3, W5, W14 and W17 also persist, some now with more candid wording (§5).

### New findings in this version

| ID | Severity | Where | Anchor | Problem and fix |
|---|---|---|---|---|
| N9 | P0 | §3.3.1, §3.3.4 vs C48 | `Biases are not independent search variables.` and `Removing it deletes its query rows, their bias entries and the matching output columns.` | The previous version said "Biases are kept dense." The new text says query-head bias entries are omitted with the head. That is the only mathematically consistent treatment once q rows are removed, but C48 says biases are not pruned and stay dense, and Table 3.11 still has no bias limitation row. Update C48 to record that query-head bias entries are removed with their head and add the un-modelled bias-term limitation to Table 3.11; do not revert the paper. |
| N10 | P2 | §3.3.2 | `Attention pruning is thus cheaper in counted than in executed MACs` | Reverses the direction established two sentences earlier: counted MACs credit only part of a pruned head's executed saving, so pruning reduces counted MACs *less* than it reduces executed cost. Replace with "Attention pruning therefore appears less valuable in counted MACs than in executed cost" and keep the tested currency claim. |
| N11 | P1 | §2.3 | `LoRAPrune combines pruning with low-rank parameter-efficient fine-tuning (Zhang et al., 2023).` | LoRAPrune is an unstarred application method cited in the literature chapter, but unlike LS-PRISM it is not labelled as outside the 40-study review set, and §2.6.1's "foundational references" disclaimer covers only §2.6. Either label it outside the review set with the exclusion reason (PEFT/recovery training) or justify its exclusion from the 40. |
| N12 | P2 | Table 3.A.2 | `L00 MLP input` row and the two other MLP-input rows have `—` in the `Change, 256 → 512` column | The three missing 256→512 cells are printed as em dashes with no note. §3.A.1 says a supplementary run extends to 512 windows, and the text says "when the sample doubled, residual changes ranged from ...", so a reader cannot tell "not measured" from "not applicable". Put the footnote in the caption or complete the cells. |

---

## 2. Current open findings (merged register)

### P0

| ID | Where | Anchor | Finding | Fix |
|---|---|---|---|---|
| N1 | §1.4, Table 3.9, §3.5.1–2, §3.5.5, Table 4.1 | `The resulting 54 searches and six shared-level allocations yield 60 compressed configurations`; `Hybrid with fixed-rule initialization` | Five evolutionary searches including the new hybrid baseline, 54 searches, 60 configurations, 122 zero-shot evaluations and 72 paired comparisons. Register B01 requires exactly six comparator arms plus dense, B10/E09 give 51 runs, and A07 is not a grid arm. The paper's internal counts are exact (see §4). | Either re-register the five-arm grid in B01, B04, B10, E09, V04/V05, the cost rows and 12_ABLATIONS, or remove the fourth hybrid arm and return to 51. |
| N2 | §1.4, §3.4.4, §3.5.1, §3.5.5, §3.6.1 | `Fixed-rule search and the hybrid baseline with fixed-rule initialization share the same three draws and winning parent`; `Standard EvoHybrid-SLM, fixed-rule search and OBS-only search can begin with different parents` | Standard EvoHybrid-SLM (and OBS-only/SVD-only) draw their own three starts; only fixed-rule and the baseline share. B04 requires fixed-rule and the hybrid to share the starting allocation, and the initialization-fairness audit passes one shared start to every searching arm. The paper now explicitly treats RQ1 as a comparison of complete procedures, so the text is coherent, but the decision item is unchanged. | Decide whether shared-start fairness is being withdrawn for the confirmatory comparison; if so update B04 and the initialization-fairness audit. Otherwise restore one shared start for standard hybrid and fixed-rule. |
| N3 | §3.5.5 vs 12_ABLATIONS A07 and its scope note | `Ablation of Operator Initialization`; `These 18 comparisons describe the quality associated with the operator maps for RQ2` | Chapter 3 now carries an ablation the register says Chapter 3 does not carry. A07 is a deterministic fixed-rule start with no shared start, seeds 0–1 at 20 % only, "descriptive only"; §3.5.5 is three random fixed-rule draws shared with fixed-rule search at three budgets × three seeds and 18 comparisons. The recorded A07 numbers are for a different arm. | Re-register §3.5.5 as a new arm/ablation with its cost and analysis plan, or move it out of Chapter 3 and keep A07 as the descriptive 20 %/seeds 0–1 record it is. |
| A9 | §1.4, §2.4, §3.5.4, Table 3.10 | `zero-shot accuracy on ARC-Easy (Clark et al., 2018) and PIQA (Bisk et al., 2020)`; `each of the 60 final compressed configurations on the full ARC-Easy test split and PIQA validation split, giving 122 model–task evaluations for a complete grid` | Approved V05 subset is five tasks (ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande), with execution deferred. The paper names two tasks and promises full execution. | Restore the five-task subset and mark execution deferred, or record an adviser-approved narrowing of V05/V06 and justify why "deferred" became a 122-cell protocol. |
| N9 | §3.3.1, §3.3.4 vs C48 | `Removing it deletes its query rows, their bias entries and the matching output columns.` | Described above: register C48 says biases stay dense; paper removes query-head bias entries; no bias limitation in Table 3.11. | Update C48 and add the limitation row. |

### P1

| ID | Where | Anchor | Finding | Fix |
|---|---|---|---|---|
| A10 | §2.5, Table 2.3, Bibliography | `Among the 40 studies reviewed, we found no study that offered OBS structured pruning and activation-whitened SVD as alternatives for each attention and MLP block under a common whole-model projection-MAC budget` | R07 wording is substantially there and LS-PRISM is now cited. R08's prior-art acknowledgement is still incomplete: no OATS, ARMOR or OPTISHEAR; Table 2.3 does not contain LS-PRISM, LPAF, LoSparse, ZipLM or the rest of R08's list. | Add the R08 names with the axis on which each differs, or record a narrower R08 agreement in the register. |
| A12 | Abstract | `fixed-rule, uniform, random and single-operator baselines` | The constructed arms are shared-level-plus-repair, not uniform. Table 3.9 and §3.5.1 have been fixed; the abstract still carries the forbidden description. | Replace "uniform" with "shared-level" or name the two constructed baselines as shared-level with repair. |
| A14 | Front matter | `Table of Contents`; `List of Figures`; `List of Tables` | TOC still has only the three list entries; the List of Figures and List of Tables headings are empty; only List of Equations is populated. | Regenerate static lists (or insert Word fields and update them) after the final numbering. |
| A15 | §3.1, §3.5.2 | `The separate Qwen2.5-1.5B scale check at the 20% budget uses one seed (Sections 3.1.1 and 3.5.2)` | The scale check's configuration set is never stated; §3.5.2 adds only `contributes no observations to the statistical analysis`. B10 specifies four configurations at one seed and predates the fifth hybrid arm. | State the scale-check arms, budget, seed and evaluation; decide whether the new hybrid baseline is included. |
| N4 | Front cover | `[Proponent Name 1][Proponent Name 2]`; `[Adviser Name, Rank/Title]` | The previous version's cover already had placeholders after the earlier file named the three proponents; this version repeats them. | Fill in names and adviser. |
| N5 | Tables 3.G.2, 3.G.6, 3.G.8 | `Innovations` header; blank first column of the 3.G.6 data rows; blank header row of 3.G.8 | Table 3.G.2 has five columns and four labels; Table 3.G.6's Contrast labels are blank for all three rows; Table 3.G.8 has three blank column labels. The reader cannot tell what the 0.80–1.55 % fifth column, the three contrasts, or the three standard-error ratios are. | Label the fifth 3.G.2 column (above-zero / false-pass rate), the three 3.G.6 contrasts, and the three 3.G.8 series. |
| N7 | Appendix 3.G | `Table 3.G.5 identifies three preliminary evaluations by their archive numbers` | "Check 16/25/27" are archive numbers with no repository path or record location; the previous "Probe" labels were replaced but the traceability gap remains. | Give the archive file paths or a single appendix reference to the archived checks. |
| N11 | §2.3 | `LoRAPrune combines pruning with low-rank parameter-efficient fine-tuning (Zhang et al., 2023)` | Application method cited outside the 40 without an outside-review label; §2.6.1's foundational-reference disclaimer does not cover §2.3. | Label as outside the 40 or justify exclusion. |
| T15 | §1.1, Reference list | `In July 2024, the Philippine Department of Trade and Industry launched the National AI Strategy Roadmap 2.0 and the Center for AI Research (Crismundo, 2024)` | The cited PNA article now supports the CAIR launch but not the National AI Strategy Roadmap 2.0 launch. | Add the DTI release of 3–5 July 2024 (or NEDA, 4 July 2024) for both, or keep Crismundo for CAIR and cite the roadmap separately. |

### P2

| ID | Where | Anchor | Finding | Fix |
|---|---|---|---|---|
| N10 | §3.3.2 | `Attention pruning is thus cheaper in counted than in executed MACs` | "Cheaper" is the opposite of what the preceding sentence establishes. | Replace with "appears less valuable in counted MACs than in executed cost". |
| N12 | Table 3.A.2 | `L00 MLP input` row | Three `—` values in the 256→512 column have no note; the text refers to doubled-sample ranges without saying which spaces were measured. | Explain "not measured" or fill the cells. |
| A14 | Front matter | see P1 | Same | Same. |

No other P0/P1/P2 typographical items remain from v2: T2, T3, T4, T5, T6, T7, T8, T9, T10, T13 and T16 are fixed, and no doubled words were found in the new prose.

---

## 3. Part B — compliance against the current decision items

Status vocabulary: `Compliant`, `Compliant, qualified`, `Deviated`, `Under-specified`, `Register superseded`. "Deviated" means paper and register disagree; it does not decide which side should move.

| ID(s) | Current register | Paper | Status | Evidence |
|---|---|---|---|---|
| B01 | Hybrid + six comparator arms plus dense | Hybrid + seven comparators plus dense: adds Hybrid with fixed-rule initialization | **Deviated** | Table 3.9 has 8 non-dense rows, one more than B01's 7. N1. |
| B04 | Fixed-rule and hybrid use the same starting allocation, band, population, generations, staged schedule, seeds and evaluation budget | Fixed-rule and the new baseline share three draws; standard hybrid has its own | **Deviated** | N2. The text now markets RQ1 as a complete-procedure comparison; the register still requires one start. |
| B10, E09 | 51 runs = 4×3×3 + 1×3×3 + 2×3×1; 3 seeds for four evolutionary arms and random; 1 seed for static | 54 searches = 5×3×3 + random 9; six shared-level allocations = 60 configurations; 122 zero-shot; 72 paired comparisons | **Deviated** | N1. The 54/60/122/72 chain is internally exact. |
| Initialization-fairness audit (2026-12-20) | One shared start per (target, seed) to every searching arm except the ablation | Shared start only fixed-rule ↔ baseline; the five-arm grid is in the paper | **Deviated** | N2/N3. |
| 12_ABLATIONS A07 / scope note | A07 seeds 0–1 at 20 %, deterministic fixed-rule start, no shared start, descriptive only; Chapter 3 carries no ablations | §3.5.5 is an ablation in Chapter 3; 3 budgets × 3 seeds; three random fixed-rule draws shared with fixed-rule | **Deviated** | N3. The existing A07 records cannot be presented as this arm's results. |
| R07 | Narrow the gap wording; treat two structural MAC-reducing operators as per-block search variables under exact counted MACs and model KL | §2.5: `Among the 40 studies reviewed, we found no study that offered OBS structured pruning and activation-whitened SVD as alternatives for each attention and MLP block under a common whole-model projection-MAC budget.` | **Compliant, qualified** | Qualifiers are truncated relative to R07 (model KL, discrete search variable) but the narrowed claim is in place. |
| R08 | Cite LS-PRISM and the listed prior art with the axis on which each differs | LS-PRISM is cited outside the 40; LPAF, LoSparse, ZipLM, LLM-Sieve and SPQ/LoRAP are discussed; Table 2.3 has only 8 examples; OATS, ARMOR and OPTISHEAR are absent | **Deviated (partial)** | A10. |
| R15 | Withdraw the 30 % SVD limit | 30 %/40 % claim gone; both 2.2 and 3.3.2 disclaim a general limit | **Compliant** | A7 was fixed. |
| V05, V06 | Five-task subset approved, execution deferred | Two tasks (ARC-Easy, PIQA), full 122-evaluation protocol | **Deviated** | A9. |
| V14 | Circular paired moving-block bootstrap, length 10, 10,000 resamples, **percentile 95 %**, seed recorded, sensitivity at 5 and 10 | Paper uses a circular **studentized** interval in §1.4, §2.6.8, §3.6.1, §3.G.2 and Table 3.F.1 | **Deviated** | The paper is now internally consistent (A4 fixed in paper), but the register still says percentile. The register or the paper must move. |
| C41 | 32-channel partition-then-select is this study's adaptation | §3.3.4 says the study partitions MLP channels into groups of 32 before scoring; Table 3.F.1 says Tang et al. motivate the channel-count constraint | **Compliant, qualified** | The adaptation is now explicitly stated. |
| C44 | Adapted attention path, explicit query→KV map, labelled adapted | §3.1.1 and §3.3.7 both describe the adapted module; "attention implementation unchanged" is gone | **Compliant** | A1 fixed. |
| C48 | Biases not pruned; biases stay dense; list as a limitation | §3.3.1 says `Biases are not independent search variables`; §3.3.4 says `Removing it deletes its query rows, their bias entries and the matching output columns`; Table 3.11 has no bias row | **Deviated** | N9. The paper's treatment is what head removal requires; the register row is stale. |
| I03 | PyTorch 2.15, Transformers 5.23, Python 3.14 in the run records | Table 3.E.1 lists Python 3.11.9, PyTorch 2.15.0+cu132, Transformers 5.27.1, NumPy 2.4.6, safetensors 0.8.0 for "preliminary distributed trials" | **Deviated** | Unchanged from v2; "distributed trials" is still undefined. |
| B03 | Shared-level uniform initialization with budget repair; never describe as uniform | Table 3.9 renamed to `Shared level with repair, all OBS`; abstract still says `uniform` | **Deviated (one word)** | A12. |
| B10/S02 scale check | Four configurations at one seed: hybrid, both single-operator searches, fixed rule | One budget/one seed stated; no configuration set | **Under-specified** | A15. |
| Adviser §3 | budget string, ladder, random init, adapted forward label, calibration criterion, test protocol, gap wording, 1.5B scope, zero-shot subset | Adapted path and gap wording now in place; 1.5B scope stated but configurations not; zero-shot subset not | **8 of 9 reflected, with qualifications** | A1/A10 fixed; A9/A15 remain. |
| M01–M14, C61–C69, E01–E18, D01–D16, V01–V04, V12, V13, V15, V16, V17, B02, B05–B09, B11, A01–A06, A08–A10, F1–F7 | unchanged | Matches the register and the previous audit | **Compliant / compliant, qualified** | No change in this version. |

**Net register position.** The counted-MAC accounting, ladder, band, matching margin, splits, search operator, SVD pairing, adaptation labels and gap wording remain at the register. The substantive deviations are the five-arm grid and its counts (N1), the starting-allocation split (N2), the Chapter-3 ablation (N3), the bias treatment (N9, new), the two-task zero-shot protocol (A9), the percentile/studentized mismatch (V14, now paper-internal fixed), the incomplete prior-art list (R08), and the underspecified 1.5B scale check (A15). The paper's own numbers are internally consistent throughout.

---

## 4. Part C — arithmetic re-derived for this version

### Verified correct

The values from the v2 report still hold (unchanged text or unchanged tables): geometry and block/whole MACs; Table 3.4 conversions; Table 3.5 ladder; Table 3.6 values; §3.C.1–3.C.4; band 2,469,807; ceiling 395,168,972; floor 392,699,165; margins 246,981/771,785; 2.15/1.96 head steps; materiality slopes and floors; test stream 146×2,048, 70 unused, 298,862 scored, 299,078 total; §3.A.2 residual ranges 0.19–2.76 % and Frobenius 1.39–7.66 %; §3.B.1 65,408; §3.G.1–3.G.10 as re-added; PRISMA sums 1,453/1,410/1,416/853/557/477/80/86/75/35/40/34+6; theme counts 10+9+10+6+5; 40 starred references; 32 of 40 from 2024.

New or changed values checked this pass:

| Item | Printed | Re-derived | Result |
|---|---|---|---|
| Grid | 5 evolutionary searches × 3 budgets × 3 seeds plus 9 random | 45 + 9 = 54 searches | ✓ |
| Configurations | 54 searches + 6 shared-level allocations | 60 | ✓ |
| Zero-shot | 122 model–task evaluations | 2 × (60 + 1 dense) | ✓ |
| Paired comparisons | 72 | 18 confirmatory + 36 supporting + 18 initialization | ✓ |
| Supporting pairs | 54 | 36 + 18 | ✓ |
| Table 3.C.2 MLP step | 480 × 896 × 3 = 1,290,240 | 1,290,240; 9.87 % of 13,074,432 | ✓ |
| Table 3.C.2 head step | 64 × 896 × 2 = 114,688 | 114,688; 6.25 % of 1,835,008 | ✓ |
| 1.5B step shares | 4,128,768 and 393,216 | 10.00 % and 7.14 % | ✓ |
| Rung ranks | 5,760 MACs per matrix per rank; 17,280 per block; max mismatch 6,528 (0.05 % of block) | 896+4,864 = 5,760; ×3 = 17,280; 6,528 / 13,074,432 = 0.0499 % | ✓ |
| Matching border | 0.05 pp of 493,961,216 | 246,980.6 → 246,981; /114,688 = 2.15 | ✓ |
| 1.5B margin | 0.05 pp of 1,543,569,408 | 771,784.7 → 771,785; /393,216 = 1.96 | ✓ |
| Table 3.G.4 dense PPL | 13.076255/13.076367/13.076256; 13.08 | exp(768,316.3816/298,862) = 13.076367 | ✓ |
| Table 3.G.9 coverage math | 0.40 and 0.05 pp; 2,000 per row | 94.40−94.00, 94.05−94.00, 94.35−94.40; row sums 2,000 | ✓ |
| Table 3.G.10 ratios and counts | as printed | rows sum to 2,000 | ✓ |

### Not verifiable from the paper or not re-checked

- `Increasing the sample from 128 to 256 windows increased the covariance pass from 5.04 to 9.10 seconds` (§3.A.2) has no appendix table or archive ID. It is consistent with the window count but cannot be traced from the paper; the earlier audit did not re-open the underlying timing records.
- The three em-dash cells in Table 3.A.2 (N12).
- The seven embedded figures are the same seven image files as the previous version (same byte sizes; media names reordered); with no figure re-read this pass, Figures 2.1–4.1 are taken as unchanged. Full text of the 40 papers and page rendering were not checked.

---

## 5. Part D — weak, exposed or undefensible (current)

| ID | Weakness | Where / anchor | Why a panel presses | Suggested handling |
|---|---|---|---|---|
| W1 | The abstract still pre-commits to a win that the register's R04 effect sizes call unlikely at 10 % | `the hybrid is expected to beat the fixed rule and OBS-only search on KL divergence` | No per-budget qualification; §3.G.4 itself says the power of the combined rule is unknown. | State a per-budget expectation and that no direction is expected at 10 %; a null at 10 % is not equivalence. |
| W2 | Confirmatory power is only qualitative | `The illustration leaves the power of that combined rule unknown.` | Honest, but no joint-rival or multi-seed calculation is given. | Keep the honesty and add an illustrative joint calculation or say the rule is a conjunction and power is presumably low. |
| W3 | Nominal 95 % intervals have measured coverage below 95 % | `coverage ranged from 92.75% to 93.75%`; `coverage of 93.90% to 94.18%` | The paper now discloses this and labels the interval nominal; the remaining risk is over-reading "95 %" in the claim. | Keep the disclosure; in the results sentence call them nominal intervals and repeat that decisions are approximate. |
| W5 | Calibration stability is checked at three layers of one model; L23.o_input is the exception | `The check covers layers 0, 11 and 23 of Qwen2.5-0.5B` | Main §3.2.3 still says only "most measured input spaces"; the scope is in Appendix 3.A.2 and Table 3.11, not the summary sentence. | Add "three sampled layers of Qwen2.5-0.5B; L23.o_input exception" to §3.2.3 as well. |
| W14 | Abstract says compression needed for an 8 GB GPU is `excluding small research groups` | `excluding small research groups` | Absolute prediction from one model family and one budget; no measured evidence. | Soften to "a constraint for small research groups" or "can exclude". |
| W8 | The RQ1 confirmatory pair does not share a starting allocation | §3.6.1 `can begin with different parents`; N2 | The text now admits it, but the register still defines the comparison as sharing a start. | If this is the design, update B04/fairness audit; otherwise restore the shared start. |
| W17 | Archive-number provenance for the preliminary checks | `Table 3.G.5 identifies three preliminary evaluations by their archive numbers` | A panelist asking for the checks cannot locate them. | Provide the archive path or replace the numbers with descriptions. |

These v2 weaknesses are now addressed in the text: W4 (test-stream use disclosed), W6 (the counted-vs-executed limitation is named in §3.3.2 and Table 3.11), W7 (random-control limitation row), W9 (the "strongest training-free form" claim is removed), W10 (Claude screening and absence of a second screen disclosed), W11/W12 (Table 2.3 replaced and themes allowed to overlap), W13 (1.5B single-GPU claim removed), W15 (limitation rows retained). W5 is partly addressed as above. W16 is N5.

---

## 6. Part E — typography, lexicon and small errors (current)

No new spelling or lexical errors were found after the copy edit. The American spelling is consistent (`uncentered`, `favor`, `neighboring`); `whilst`, `favours`, `towards`, `labelled`, `uncentred` and `multiply- accumulate` are gone; `SPQ (SVD-Pruning-Quantization)` and `Optimal Brain Decomposition LLM (OBD-LLM)` are single expansions; Table 3.10 definitions, the Table 3.F.1 screening row, the Table 3.11 cell and the `0.5 percentage points` / `0.05 percentage points` units are consistent.

Remaining: the cover placeholders (N4), the three unlabelled 3.G tables (N5), the residual "uniform" in the abstract (A12) and the Crismundo citation-scope issue (T15). There is also the Table 3.A.2 em-dash note (N12) and the "cheaper" wording (N10).

---

## 7. Defence questions (updated)

1. "The paper now has five evolutionary searches, 54 searches, 60 configurations, 122 zero-shot cells and 72 paired comparisons. Which decision authorises the fourth hybrid arm and those counts?" — N1.
2. "Standard EvoHybrid-SLM and fixed-rule search now start from different parents. How does that isolate operator freedom from initialization, and why does B04 still say the hybrid shares the fixed-rule start?" — N2.
3. "Is §3.5.5 the registered A07 ablation, or a new three-seed, three-budget, shared-random-draw design? Can the A07 seeds-0–1 results be cited for it?" — N3.
4. "Why does Chapter 3 carry an ablation when 12_ABLATIONS's scope note says it carries none?" — N3.
5. "Why only two zero-shot tasks and a full 122-evaluation execution when V05 approved five tasks and deferred execution?" — A9.
6. "Which estimator is V14's pre-registered interval: percentile or studentized? The paper says one, the register the other." — A4/V14.
7. "Where are the OATS, ARMOR and OPTISHEAR prior-art comparisons R08 promised?" — A10/R08.
8. "Which configurations run in the 1.5B scale check, and does the fifth hybrid arm belong there?" — A15.
9. "What is the bias treatment? §3.3.4 removes query-head bias entries with the head; C48 says biases stay dense; why is there no bias row in Table 3.11?" — N9.
10. "What does 'Attention pruning is thus cheaper in counted than in executed MACs' mean when the counted metric credits only part of the saving?" — N10.
11. "Why is LoRAPrune excluded from the 40-study set without being labelled outside it, when LS-PRISM is labelled?" — N11.
12. "What are Check 16, 25 and 27, and where are the records?" — N7.
13. "Why are the authors' names still placeholders?" — N4.
14. "What do the blank labels in Tables 3.G.2, 3.G.6 and 3.G.8 stand for?" — N5.
15. "How was the 5.04 → 9.10 second covariance-pass figure measured?" — §3.A.2.
16. "Why does the Crismundo article support the CAIR launch but not the National AI Strategy Roadmap 2.0?" — T15.

---

## 8. Part H — method and limits

**Checked.** Block-level diff against the v2 625-block file (628 blocks; 92 headings; 34 tables); all 34 tables read for shape and labels; all 628 blocks extracted; every `Section`, `Table`, `Figure`, `Equation` and appendix pointer resolved against the new heading and caption sets (no missing pointers); 40 starred references still present, 32 of 40 dated 2024 onward; in-text citations matched to the bibliography; the register rows B01, B04, B10/E09, V14, V05/V06, C41, C44, C48, I03, B03, R07/R08, R15, A07 and the initialization-fairness audit re-read at HEAD; the three new prose findings N9–N12 checked against the register and tables; the Crismundo article and the DOST-ASTI page re-opened (2026-12-22); all quantitative tables and replacement text re-derived as in §4; all quote anchors below checked against the extracted text; no tracked changes, comments, highlights in the document XML (the 3 highlights are the cover placeholders).

**Not checked.** Full text of the 40 cited papers; the seven embedded figures (same image bytes as the v2 file, not re-read this pass); page rendering and the printed TOC/List pages; the exact archive records behind `Check 16/25/27` and the `5.04 → 9.10` timing; whether a 1.5B search fits 8 GB; the correctness of the 3.G.1 permutation p-values beyond the printed values.

**Suggested order of work.**

1. Decide the design question once, with the adviser: N1 (five arms), N2 (shared start), N3 (§3.5.5). If the new paper design is the design, update B01/B04/B10/E09/V04/V05, the cost rows, 12_ABLATIONS and the initialization-fairness audit together; if not, re-instate the 51-run shared-start design.
2. One-pass text fixes: A12 (abstract "uniform"), A14 (front matter), N4 (cover), N5 (three table labels), N7 (archive locators), N9 (C48 + Table 3.11 bias row), N10 ("cheaper"), N11 (LoRAPrune), N12 (Table 3.A.2 note), T15 (roadmap citation).
3. Register-side or scoped decisions: A9 (five tasks or approved narrowing), A10/R08 (prior-art list), A15 (1.5B configurations), V14 (percentile vs studentized), I03 (versions/"distributed trials").
4. Re-run the full pointer/anchor checker after any renumbering; then freeze.

*End of v3 audit.*
