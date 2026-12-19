# Chapter 2 audit — `Chapter2_for_review.pdf` vs `prisma_included_studies-4.bib`

Audited: `C:/Users/joshua/AppData/Local/hermes/attachments/Chapter2_for_review.pdf` (33 pp., Google Docs render, 19 Dec 2026).
No file was edited. Sources checked against `docs/misc/sources/` (40 PDFs, one per bib arXiv ID).

## 1. Reference ↔ bibliography reconciliation

| ID | p. | anchor | finding | fix |
|---|---|---|---|---|
| R1 | 30 | `LoRAPrune: Pruning meets low-rank` | **Included-list / bib mismatch.** The chapter's "Studies included in the systematic review" list has **41** entries and contains LoRAPrune (arXiv:2305.18403, Zhang et al., 2023). The bib has 40 entries and does **not** contain LoRAPrune; its 40 are exactly the other 41−1. | Either add the LoRAPrune entry to the bib or remove the LoRAPrune reference from the list. |
| R2 | 3, 5, 6, 7 | `final selection of 40` / `40 studies` / `totals 40` / `(10)`… | **Count contradiction.** Text and Table 2.2 all say **40** included (31/40 = 77.5%, 12 in 2026, categories 10+9+10+6+5 = 40), but the included reference list has **41** distinct works (the extra is LoRAPrune, which is in no Table 2.2 category). | Decide whether LoRAPrune is included; if not, delete its reference entry and fix the dangling citation in R3. |
| R3 | 9 | `Zhang et al., 2024` | **Dangling citation.** No `Zhang … (2024)` exists in the reference list; LoRAPrune is `Zhang et al. (2023)`. Claim: "high rank of fine-tuned language model weight tensors poses a structural limitation…" — no local PDF source (LoRAP, SVD-LLM) states this in those words. | `(Li et al., 2024; Zhang et al., 2023)` — and verify which source actually supports the claim (current support is thin). |
| R4 | 28 | `2505.18350v2` | Version mismatch inside one reference: Reda et al. shows `(arXiv:2505.18350v1)` but the URL is `/abs/2505.18350v2`; the bib has no version. | Make inline and URL versions agree (or drop both). |
| R5 | 26–31 | reference list | Formatting drift: Safari & Hutter has no inline arXiv id, and ends the URL with a period; Ren & Zhu uses `arXiv preprint arXiv:2306.14152.` with no URL/version; the rest use `(arXiv:…). arXiv. https://…`. | Normalize all 40 to the dominant pattern. |
| R6 | 1 | `PRISMA) 2020 guidelines` | **PRISMA 2020 is not cited.** The chapter names PRISMA 2020 but the reference list has no Page et al. (2021) / PRISMA statement entry (the chapter's earlier md draft cites it). | Add Page et al. (2021) to the foundational list or a citation note. |

**All 40 bib entries are cited at least once in the chapter** — no uncited bib entry. Reverse direction: 41 list entries, 40 cited.

### Where the 40 included works are actually used

| status | n | works |
|---|---|---|
| Cited in thematic prose (2.2–2.5) or theory (2.6) | 16 | Frantar 2022/2023, Kurtić 2023, Li 2023, Li 2024, Li 2026a, Ouderaa 2024, Reda 2025, Ren 2023, Safari 2026, Sieberling 2024, Tang 2025, Wang 2024, Wang 2025, Yao 2026, Yuan 2023 |
| Listed only in Table 2.2 / Table 2.3 (and 2.1.3) | 24 | Ali, Barker, Goel, He & Lin, Huang W, Huang X, Ji, Kurtić 2022, La, Li 2025, Li 2026b, Ling, Malettira, Ponce, Sarah, Shen, Smith, Su 2025, Su 2026, Sukthanker, Thoma, Wang 2019, Wu, Yang |
| Uncited anywhere | 0 | — |

Finding: **24 of the 40 included studies are named only in the mapping table (plus 2.1.3), never discussed in the thematic sections 2.2–2.4** that the review claims to synthesise (Section 2.1 says "The selected studies form the basis of the thematic analysis in Sections 2.2 to 2.5"). Wang 2019 also appears in 2.1.3 text, and MoE-I² / La / Barker / Yang are cited in 2.1.3 prose, but none of the 24 get substantive treatment in 2.2–2.4. Update the 2.1 sentence or discuss (or explicitly place) them.

## 2. Claim spot-checks against local PDFs (`docs/misc/sources/`)

Verified correct: Wang 2019 rank-one factorisation; LoRAP activation-weighted SVD for MHA + channel pruning for FFN + non-uniform MHA allocation; SPQ variance-retained SVD + activation-based MLP neuron pruning + PTQ; ASVD attention-more-resilient + activation outliers; SVD-LLM truncation-aware whitening + sequential update; SVD-LLM V2 per-matrix ratio from truncation loss + loss-optimized truncation; EvoPress (1+λ) + level-switch mutation + KL objective + linear-fitness convergence + multi-step selection; DarwinLM level-switch + training-aware multi-step; LLM-Surgeon KFAC; SVD-Surgeon retained-singular-value correction; OBD-LLM second-order Hessian/K-FAC; ZipLM latency table; LLM-Sieve genetic algorithm; Týr evolutionary search; Self-Pruner (Huang 2025) evolutionary; Shen 2024 evolution-based search; GPTailor zero-order search; Olica low-rank SVD residual reconstruction (hybrid category OK); TraceNAS, Goel, Ali, Thoma, Ji, Sukthanker classification consistent with abstracts.

Not verified / questionable:
- R3 claim wording (see above).
- Table 2.3 "Sub-1B Model Calibration? **Partial**" is unexplained (which source has a sub-1B calibration?); spell it out or use Yes/No with a footnote.
- Table 2.3 places LoSparse under "Fixed Block-Heuristic Rules" while Table 2.2 puts it under "Hybrid Pruning and Low-Rank Compression" — the two tables disagree on its category. Fix one.

## 3. Internal consistency of the PRISMA numbers

- 513 + 169 + 771 = 1,453; + 15 = 1,468 ✓; − 43 = 1,410 ✓; + 6 = 1,416 ✓; 1,410 − 853 = 557 ✓; − 477 = 80 ✓; 80 + 6 − 11 = 75 ✓; 75 − 35 = 40 ✓; 34 + 6 = 40 ✓.
- Table A.1 arXiv column sums to 876 ✓ (232+97+184+94+91+71+17+90); IEEE block sum 567 ≠ reported union 513 (union of blocks can be less than the sum — the text does say "union", so OK, but the IEEE block counts are not labelled as overlaps; mention that in the caption).
- All arithmetic checks out except the 40-vs-41 reference list problem (R1–R2).

## 4. Language / consistency (P1–P2)

| ID | p. | anchor | finding | fix |
|---|---|---|---|---|
| L1 | 8 | `concentrate much of its information` | Subject–verb agreement (plural subject, singular pronoun). | `MHA projections concentrate much of their information` |
| L2 | 8–10 | `whilst` (4×) | British variant in an otherwise American draft (behaviour/optimize/analyze are American). | `while` (4×) |
| L3 | 20 | `uncentred` / p.23 `neighbourhood` | British spellings. | `uncentered`, `neighborhood` |
| L4 | 1 | `organized across four key sub-domains` (line-broken in the PDF: `organized across four key sub-` / `domains`) | Enumerated items: 2.2, 2.3, 2.4 = three sub-domains, with 2.5 as synthesis. | Either "three sub-domains" or include 2.5 explicitly as the fourth. |
| L5 | 12–15 | `van der Ouderaa et al., 2024` vs `Ouderaa` spacing | Mixed "van der Ouderaa" / "van 
der Ouderaa" (line-wrap only) — cosmetic. | OK if line-wrap; verify one spacing in the source docx. |
| L6 | 29 | `Kurtic, E.` in reference entries | Text uses `Kurtić` with the diacritic; reference list entries (Sieberling, Tang) write `Kurtic`. | Make the diacritic consistent or drop it everywhere. |
| L7 | 6 | `Sarah et al. (2024)` | First-author surname "Sarah" is the paper's actual surname (Anthony Sarah), but reads as a given name; harmless, flag only for the reader. | Leave. |

## 5. Verified correct — do not change
- Table 2.2 counts 10 / 9 / 10 / 6 / 5 = 40; 31/40 = 77.5%; 12 in 2026; only one pre-2022 (Wang 2019).
- Equations 2.1–2.9 all referenced in order; M_factorized = r(din + dout); Hλ damping; group saliency Eq 2.5–2.6 index `[H^-1]_GG` consistent with Section 2.6.4 text.
- Section cross-refs 2.6.1–2.6.8, 3.3.1, 3.3.2, 3.3.4, 3.5.4 all present as headings or Chapter-3 pointers.
- All 12 foundational entries are cited in 2.6; all 40 bib entries cited at least once.

## Suggested order of work
1. R1–R3 (40 vs 41; missing LoRAPrune in bib; dangling Zhang 2024) — decide inclusion and fix both lists.
2. R6 (PRISMA citation), R4–R5 (reference formatting/version).
3. Section 2.1 "basis of the thematic analysis" vs 24 table-only studies.
4. L1–L4 spelling/grammar; Table 2.3 LoSparse category and "Partial".
5. Mention IEEE block-sum vs union in Table A.1 caption.

## What was not checked
- No claim-by-claim support check of every sentence against every PDF (16 prose-cited works spot-checked; 24 table-only works checked at abstract level only).
- No full-text verification of the 12 foundational references (Gao software, etc.).
- `CSC198_Chapter2_revised.docx` (the source docx) was not opened; page anchors in this report are the PDF's printed page numbers.
