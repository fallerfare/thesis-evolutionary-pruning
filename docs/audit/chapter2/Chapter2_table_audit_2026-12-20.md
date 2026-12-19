# Chapter 2 table audit — the "16" and Table 2.3

Object: `Chapter2_for_review.pdf` (33 pp.) + `prisma_included_studies-4.bib`. Read-only; no file edited.

## 0. Correction of the premise (important)

The 16 works I called "cited in thematic prose" **are all in Table 2.2**; Table 2.2 contains **all 40** bib entries (verified: 40/40 author–year tokens matched, including `van der Ouderaa et al. (2024)`). Nothing among the 40 is missing from Table 2.2. The gap is the other way round:

| table | works it names | of the 40 included |
|---|---|---|
| Table 2.2 (Literature Mapping) | 40 | 40 |
| Table 2.3 (Thematic Comparison) | 12 distinct (SPQ, ASVD, LoSparse, EvoPress, DarwinLM, ZipLM, LLM-Sieve, LLM Surgeon, SparseGPT, SVD-LLM, OBD-LLM, SVD-Surgeon) | 12 |

**28 of the 40 included works are absent from Table 2.3.** Of the 16 prose-cited works, 12 are in Table 2.3 and **4 are not**: GPTQ, LPAF (Ren & Zhu), LoRAP, SVD-LLM V2.

## 1. The 16 prose-cited works — where each sits in Table 2.2 (audit)

All 16 are in Table 2.2, in the following categories; "category OK?" checks whether the Table 2.2 category fits the paper's actual method.

| work | Table 2.2 category | cited in § | category fit | note |
|---|---|---|---|---|
| EvoPress (Sieberling 2024) | Evolutionary | 2.2, 2.3, 2.4, 2.5, 2.6 | ✓ | |
| DarwinLM (Tang 2025) | Evolutionary | 2.2, 2.3, 2.5, 2.6 | ✓ | |
| LLM-Sieve (Reda 2025) | Evolutionary | 2.2, 2.3, 2.5 | ✓ (GA) | GA, not strictly evolutionary-family naming; fine |
| LLM Surgeon (van der Ouderaa 2024) | Second-Order (OBS-Family) | 2.2, 2.4, 2.5, 2.6 | ✓ | |
| GPTQ (Frantar 2022) | Second-Order (OBS-Family) | 2.4 | partial | GPTQ is *quantization* via OBS; Track D of Table 2.1 says "even when applied to quantization" — OK but the category name says "Pruning" |
| SparseGPT (Frantar & Alistarh 2023) | Second-Order (OBS-Family) | 2.2, 2.4, 2.5, 2.6 | ✓ | |
| ZipLM (Kurtić 2023) | Second-Order (OBS-Family) | 2.2, 2.3, 2.5, 2.6 | ✓ | but also hardware-aware search; prose mis-words it (see claim audit) |
| LoSparse (Li 2023) | Hybrid | 2.2, 2.3, 2.5 | ✓ (composite sum) | Table 2.3 puts it in Fixed Block-Heuristic — contradiction |
| LPAF (Ren & Zhu 2023) | Hybrid | 2.3 | ✓ (sequential) | |
| LoRAP (Li 2024) | Hybrid | 2.2 | ✓ (fixed per sub-layer type) | |
| SPQ (Yao & Gultepe 2026) | Hybrid | 2.2, 2.5 | ✓ (fixed per sub-layer type + PTQ) | Table 2.3 "Fixed Block-Heuristic" fits here, unlike LoSparse |
| ASVD (Yuan 2023) | Activation-Aware and Whitened SVD | 2.2, 2.4, 2.5 | ✓ | Table 2.3 puts it in Fixed Block-Heuristic — it is neither block-heuristic nor a hybrid; **misplaced in Table 2.3** |
| SVD-LLM (Wang 2024) | Activation-Aware and Whitened SVD | 2.2, 2.4, 2.5, 2.6 | ✓ | |
| SVD-LLM V2 (Wang 2025) | Activation-Aware and Whitened SVD | 2.2, 2.5 | ✓ | |
| OBD-LLM (Li 2026a) | Activation-Aware and Whitened SVD | 2.4, 2.5 | ✓ | |
| SVD-Surgeon (Safari & Hutter 2026) | Activation-Aware and Whitened SVD | 2.4, 2.5 | ✓ | |

So the 16 are correctly placed in Table 2.2 except **two naming problems**: (a) the "Second-Order (OBS-Family) Pruning" category contains GPTQ (quantization only) — the category name should be "Second-Order (OBS-Family) Methods" or a footnote is needed; (b) ZipLM is both second-order and a hardware-aware search method; it sits in Second-Order in Table 2.2 but in "Single-Operator Evolutionary / Adaptive Search" in Table 2.3 — the same work is in two categories across the two tables.

### How to put the 16 "into" the tables
They are already in Table 2.2. What is actually missing:
1. Table 2.2 has no **Section** column: add one (`§2.2`, `§2.3`, …) showing where each work is discussed, so a reader can see the 24 that have no prose section (empty cell) — this surfaces the under-use without adding text.
2. If you want each of the 16 to also appear in Table 2.3, add them as rows (see §3 for a restructured design), not as a list in a cell.

## 2. The 4 prose-cited works absent from Table 2.3

| work | why it matters to the comparison |
|---|---|
| GPTQ (Frantar 2022) | the quantization exemplar of second-order OBS-family; currently Table 2.3's "Second-Order" row cites only pruning methods |
| LoRAP (Li et al., 2024) | the archetype of the "fixed attention-SVD / MLP-prune rule" the proposed study is compared against — must be in the comparison table |
| LPAF (Ren & Zhu, 2023) | the sequential prune-then-factorize exemplar |
| SVD-LLM V2 (Wang et al., 2025) | the per-matrix heterogeneous SVD allocation the theory cites as the SVD-only baseline family |

## 3. Does Table 2.3 need improvement? Yes — four structural problems and a proposed redesign

**Problems:**
1. **Coverage.** 12 of 40 works; 28 included studies (all 9 "Other Search", 7 of 10 evolutionary, 6 of 10 hybrid, 3 of 6 OBS-family) are absent, so the table that "positions the proposed study as the unifying framework" compares against a hand-picked 12. Include at least the category representatives (one or two per Table 2.2 category) or all 40 in the category rows.
2. **Categories contradict Table 2.2.**
   - LoSparse: Table 2.2 Hybrid ↔ Table 2.3 "Fixed Block-Heuristic Rules".
   - ASVD: Table 2.2 Activation-Aware SVD ↔ Table 2.3 "Fixed Block-Heuristic Rules" (ASVD is not a block-heuristic; it is a per-layer sensitivity rank allocator).
   - ZipLM: Table 2.2 Second-Order ↔ Table 2.3 "Single-Operator Evolutionary / Adaptive Search".
   - "Fixed Block-Heuristic Rules" is not one thing: SPQ/LoRAP assign operators by sub-layer type; LoSparse is a composite representation; ASVD is uniform-to-adaptive rank selection. It merges three different ideas.
3. **Column semantics are undefined and some cells are wrong.**
   - **Equal-MAC Constraint?** — EvoPress/DarwinLM constrain a *nominal level sum*, not MACs; ZipLM targets *latency/throughput*; LLM-Sieve targets a *parameter/pruning ratio*. "Yes" for the whole row is not right. Either rename the column **Budget constraint?** with values `MAC / params / latency / none`, or say "No (level/param budget)".
   - **Sub-1B Model Calibration?** — literal reading is "did the method run calibration on a sub-1B model", and then ASVD (OPT-125M experiments) is not "No"; the intended meaning is probably "evaluated on a sub-1B SLM", which the proposed study does. "Partial" (row 3) is unexplained. Rename to **Evaluated on a sub-1B model?** and answer Yes/No/Partial with a footnote naming the model.
   - **Mixed Pruning/SVD Space?** — SPQ contains both pruning and SVD but with a *fixed* assignment; "No" for SPQ under this reading is defensible only if the column means "searched as alternatives". Define: `Contains both operators as search alternatives`.
   - **Joint Operator Search?** — define (per-block joint choice of operator and level) — none of the 12 has it; the column is unanimous "No", which is the point but then it can be merged into the prose gap.
   - **"Not directly established"** in the Equal-MAC column of row 3 is not a value the other rows use; use `No` + footnote or `—`.
4. **No column for the property the thesis actually claims**: none has (i) a per-block operator choice, (ii) under a whole-model MAC budget, (iii) training-free, (iv) on an SLM. Add columns **Training-free?** and **Search-object (per-block operator / per-layer level / none)** — this separates the 40 far more cleanly than the current four Yes/No columns.

**Proposed redesign of Table 2.3 (two-block table):**

Block A — *Thematic comparison* (one row per literature group, works consistent with Table 2.2 categories):

| Group (Table 2.2 category) | Representative works | Operator choice per block? | Search over operators? | Budget constraint | Training-free? | Sub-1B model? |
|---|---|---|---|---|---|---|
| Fixed block-heuristic hybrid (Hybrid, fixed sub-layer assignment) | LoRAP (Li 2024), SPQ (Yao & Gultepe 2026), ASVD (Yuan 2023) | fixed | No | No | mixed (ASVD yes; LoRAP needs FT) | No |
| Composite / sequential hybrid | LoSparse (Li 2023), LPAF (Ren & Zhu 2023), Wang 2019 | fixed | No | — | No/Yes | No |
| Single-operator allocation search — evolutionary | EvoPress, DarwinLM, LLaMA-NAS, GeLaCo, EvoP, SliMOO, Týr, Self-Pruner, Search-for-Efficient, LLM-Sieve | one family | No | level sum / params / latency | mixed | No |
| Single-operator allocation search — other | Ji, Sukthanker, Su 2025, Ali, Goel, La, Malettira, Su 2026, Thoma | one family | No | params / latency / MACs (some) | mixed | No |
| Second-order operators (OBS-family) | SparseGPT, GPTQ, OBS-BERT, ZipLM, SlimGPT, LLM Surgeon | one operator | No | No | SparseGPT/ZipLM no; GPTQ yes | partial |
| Activation-aware / whitened SVD | ASVD, SVD-LLM, SVD-LLM V2, OBD-LLM, SVD-Surgeon | one operator | No | No | SVD-LLM no (LoRA step) | partial |
| **Proposed study** | — | **searched per block** | **Yes** | **whole-model MAC** | **Yes** | **Yes (0.5B, 1.5B)** |

Block B — *per-work matrix* (all 40 works as rows, the six columns of Block A as cells): this is the "how to put them in the table" answer. The data is already in the bib keywords (Track A/B/C/D) and the abstracts; the classification is mechanical except for the training-free column (LoRAP/Ren/Su/Ji etc. need a per-paper look).

**Minimum fix if you keep the current 4-row shape:** (1) move ASVD and LoSparse out of "Fixed Block-Heuristic Rules" and add a "Composite/sequential hybrid" row; (2) rename Equal-MAC → Budget constraint with values `MAC / level / params / latency / —`; (3) rename Sub-1B → Evaluated on sub-1B model? with Yes/No (footnote for `Partial`); (4) add rows for Other-search and the rest of the evolutionary works, or state explicitly "representative works, not exhaustive".

## 4. What checks out
- Table 2.2: all 40 bib entries present, category counts 10/9/10/6/5 sum to 40, every work's category is defensible against its paper except the GPTQ naming point and ZipLM's double membership across tables.
- The 16 prose-cited works are exactly: EvoPress, DarwinLM, LLM-Sieve, LLM Surgeon, GPTQ, SparseGPT, ZipLM, LoSparse, LPAF, LoRAP, SPQ, ASVD, SVD-LLM, SVD-LLM V2, OBD-LLM, SVD-Surgeon.
- Table 2.3's claim "None has joint operator search" is true for the 12 it names (and for the 40, from the abstracts).
