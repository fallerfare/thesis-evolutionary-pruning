# Trimmed Chapter 3 appendices — what changed and where each cut item went

**Built:** 2026-12-19 from `docs/thesis/appendices_build/CSC198_Chapter3_Appendices_revised-3.pre-trim.docx`
(md5 `dc553a973a9b…`) by `docs/thesis/appendices_build/trim_appendices_2026-12-19.py`
(plus two follow-up cell edits: table 3.F.1 "Bootstrap"/"Multiplicity" cells now cite
Künsch, Politis & Romano and Holm in full, and 3.E Table 3.E.1 "Dense-reference chunk" note is
"Chunk size changes memory only"). Output: `docs/thesis/CSC198_Chapter3_Appendices_trimmed.docx`
(52,051 bytes before the last edits; 78 paragraphs, 8 tables, 0 figures).
Nothing outside `docs/thesis/appendices_build/` and the new `_trimmed.docx` was touched; the
chapter (`CSC198_Chapter3_revised-2.docx`) is unchanged.

## Kept, by appendix

| Appendix | Kept | Why (which chapter sentence depends on it) |
|---|---|---|
| 3.A | everything: 3.A.1 protocol table, 3.A.2 12-row results + exception, 3.A.3 window-length | §3.2.3 "11 of 12 ... L23.o_input 7.03% ... 256-window sample adopted ... 512-token window retained"; Table 3.1 check cell; 3.F rows |
| 3.B | 3.B.1 pilot table, 3.B.2 limits, 3.B.3 **one sentence** | §3.4.3 "stage sizes set from a pilot"; 3.B.3 result sentence carries the staged-vs-flat fact (one seed, 0.0137 nats, 3.77×) |
| 3.C | 3.C.1 counted vs executed (table + closing), 3.C.2 ladder table + "Step size bounds" + "SVD pairing", 3.C.3 band/margin, 3.C.4 first two paragraphs | §3.3.2 "derivation and credit at each context (3.C.1)"; §3.3.6 "step, depth, pairing, storage, reachability (3.C.2)"; §3.5.3 "margin representable (3.C.3)"; §3.4.4/Table 3.11 "reachable range (3.C.4)" |
| 3.D | Table 3.D.1 **10 rows** (geometry → split isolation) | §3.3.7 "three groups of checks must pass ... Appendix 3.D lists each check" |
| 3.E | **3.E.1 table only** + rewritten closing sentence | §3.1.1 "run-time settings listed in 3.E"; §3.4.2 "batch/chunk change memory not the estimate (3.E)" |
| 3.F | Table 3.F.1 **41 rows** (Data/Database/Search/Evaluation; Implementation group gone) | §3.4 intro "settings named in Algorithm 3.2, adopted values and selection bases in 3.F" |
| 3.G | Dependence/block length, Resolution/power, Materiality floors, Matching diagnostic | §3.5.5 "dependence re-verified (3.G)", "floors measured before the grid (3.G)", "14% ... near resolution (3.G)"; §3.5.3 "interpolation (3.G)" |

## Removed (and where it went)

| Removed | From | Why |
|---|---|---|
| "Rejected alternative" paragraph (cost-matched move: 0.017475 raw, 0.008048 matched, 6.7×) | 3.C.4 | rejected design; no chapter claim needs it. The numbers are still in the chapter's own §3.4.4 cross-type bullet (unchanged from revised-2) and the audit record `p_cross_ab200_results_2026-12-18.md` |
| "Level-switch residual" paragraph (~960 switches, 586–679 zero, max 17,280, 33–43 rejected) | 3.C.2 | probe result, not a derivation; chapter's level-switch bullet already says residuals are small vs the band and the child is band-checked |
| Table 3.B.2 (staged vs flat, 4 rows) + closing paragraph (226.7 h / 70.8 h estimate) | 3.B.3 | the four rows collapse to the one-sentence result now in 3.B.3 |
| 3.E.2 Distributed Backend | 3.E | engineering architecture; chapter §3.4.5 already states the backend, Ray, and the one-environment rule. (Moritz et al. reference entry dropped too) |
| 3.E.3 Validation Status + Table 3.E.2 (two-GPU numbers), trial-suite counts | 3.E | §3.4.5 already states "values differed by up to ~0.005 nats; one environment". The per-stage table is drift-support only |
| 3.E.4 Run Record Fields | 3.E | 20-field enumeration; §3.4.5's reproducibility paragraph covers the record |
| "Attention module" and "Cached generation" rows | Table 3.D.1 | implementation unit tests, not contract identities; the remaining 10 rows are the identities §3.3.7 names |
| "Implementation (Section 3.4.5)" group + "Batch sizes, chunks, precision" + "Scheduler" rows | Table 3.F.1 | point at the shrunk 3.E / distributed backend that left |
| "Removed omnibus test" paragraph (Friedman) | 3.G | rejected design; §3.5.5 mentions no Friedman; the audit trail holds it |
| Reference entries `Moritz` (and reinstating `Holm`, `Künsch`, `Politis & Romano`) | References | Moritz uncited after 3.E.2 removal; Holm / Künsch / Politis are still cited by Table 3.F.1 cells, so they stay |

## Edits made for accuracy (not cuts)

- **3.C.3** "so an unadjusted arm falls inside it by chance about one time in ten" → "so an unadjusted arm that is otherwise near the ceiling can fall inside it by chance, at most about one time in ten" (measured on the built 0.5B/20% database: 14/600 random feasible starts = 2.3%, not 10%; the 10% ratio is the width ratio, a ceiling not a rate).
- **3.E.1** closing paragraph rewritten: the chunk size changes memory and setup passes only; the grid value is recorded in every run record (the old "three entry points currently use different defaults ... not yet adopted" is a transient state, not a method statement).
- **Table 3.F.1** "Cross-type probability" basis cell: "One-rung variant retained over a cost-matched variant (Appendix 3.C.4)" → "One-rung variant with band repair; declared, not tuned" (the cell would otherwise cite a deleted appendix paragraph).
- **Table 3.F.1** Bootstrap / Multiplicity cells cite Künsch (1989); Politis & Romano (1992); Holm (1979) in place of the shorthand that pointed at deleted appendix text.
- **Table 3.E.1** "Dense-reference chunk" note: "See below" → "Chunk size changes memory only".
- **3.E** heading renamed "Appendix 3.E Run-Time Evaluation Settings" (was "...Implementation and Distributed Evaluation" — the distributed half is gone).
- **3.B.3** heading kept; body now one sentence.

## Counts

Word count fell from ~5,190 to ~4,330 (≈ -17%); tables 10 → 8; paragraphs 93 → 78. Appendix
numbering is unchanged (3.A–3.G); no section inside an appendix was renumbered except 3.E's
subsection list, which now contains only 3.E.1.

## Follow-up: `Chapter3_updated.docx` reference fix (2026-12-19)

Input: `docs/thesis/appendices_build/Chapter3_updated.pre-fix.docx` (the attachment, md5 identical);
output `docs/thesis/Chapter3_updated.docx`; script `update_chapter3_refs_2026-12-19.py`.

Every `Appendix 3.x` pointer in the updated chapter was checked against the trimmed appendices:

- **deleted** §3.4.5 sentence "The distributed architecture, preliminary engineering trials, and
  outstanding validation requirements are documented in Appendix 3.E." — 3.E no longer documents
  the distributed backend (3.E.2–3.E.4 were removed); the preceding paragraph in §3.4.5 already
  states the experimental backend and the single-GPU reference environment. No renumbering needed.
- **reworded** §3.5.3 "how often an unadjusted arm falls inside it" → "how often an unadjusted arm
  can land inside it" (3.C.3 now gives the bound "at most about one time in ten", not a rate).
- **checked, still true, unchanged**: §3.1.1 "Run-time settings are listed in Appendix 3.E" (3.E.1
  table remains); §3.4.2 "(Appendix 3.E)" for batch/chunk settings (Table 3.E.1); §3.2.3 and
  Table 3.1/3.11 Appendix 3.A; §3.3.2 and Table 3.11 Appendix 3.C; §3.3.6/§3.5.3 Appendix 3.C;
  §3.4.2/§3.4.4 Appendix 3.C; §3.3.7 Appendix 3.D; §3.4 intro Appendix 3.F; §3.5.3/§3.5.5
  Appendix 3.G; Table 3.11 rows 3.B / 3.C; §3.4.3 Appendix 3.B (3.B.3's result sentence is
  retained; "the staged-versus-flat comparison" is still in 3.B.3).
- **no** reference to the removed items remains (`3.C.4` rejected paragraph, `3.E.2`–`3.E.4`,
  `Table 3.E.2`, `Table 3.B.2`): grep of the saved docx returns 0.
- The chapter's own `Moritz et al. (2018)` citation stays (the Ray sentence is still in §3.4.5 and
  the chapter reference list); only the appendix reference list dropped the entry.

Checks: `pandoc` extraction diff vs the attachment shows exactly the two edits; docx zip valid;
1 comment, 4 images, 13 tables unchanged.
