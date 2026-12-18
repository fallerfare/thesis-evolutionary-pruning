# Chapter 3, external copy — change summary for revision pass 10 (2026-12-18)

Cost-matched cross-type mutation, the three fairness corrections, and the preliminary *p* choice.
The tracked master `CSC198_Chapter3.docx` is unchanged; this pass exists only in
`CSC198_Chapter3_External.docx` (backup: `CSC198_Chapter3_External.pre-pass10.docx`).

## 1. What changed

| # | Section | Change | Evidence |
|---|---|---|---|
| 1 | §3.4.5 reachable split | 4.25–17.17 % → **4.25–17.13 %**; range is the exact enumeration of per-type MAC totals inside the band (was "24-generation cross-type probe") | `probe_reachable_split_v4.json` |
| 2 | §3.5.4 Initialization | searching arms start from **one shared allocation** per (budget, seed), projected into each restricted arm's operator scope | `experiments.py` shared_starts; cross_type audit S4 |
| 3 | §3.5.4 Cross-type move | one bullet → lead + five steps: direction; **k priced from stored entries** (11 at 0.5B, 10 at 1.5B); *k* rungs allocated (repeats allowed); **k−2…k+2** fallback; in-band + sign check, **no general repair**, infeasible draws rejected; why the types are exchanged this way | `algorithm.py:540-737`; signal: production = reference 400/400 draws; fuzz 5,000/5,000 per cell, 0 out of band, 0 sign failures; both directions 200/200 |
| 4 | §3.5.4 Level switch | "rejected" → "discarded" if outside the band (no repair on this path) | `_level_swap` |
| 5 | §3.5.4 Operator switch | "skipped in favour of another candidate block" → cost from the stored pair, kept only if in band | `_op_swap` |
| 6 | §3.5.4 new paragraph | **p_cross = 0.30** as a **preliminary** 50-generation comparison of 0.05/0.15/0.30 (shared start, one seed, common 65,536-token finalist); declared, not asserted optimal | `p_cross_pilot_results_2026-12-17.md` |
| 7 | §3.5.4 Band repair | repair is **start-only**; mutation children are checked, never repaired (with the reason per mutation) | `_repair` call sites; cross_type audit §16b (`k` adjust: 0 adjustments, 0 rejections) |
| 8 | §3.5.4 Selection | one sentence: the cross-type design rests on a preliminary comparison, not a converged one | pilot: all four arms still improving at gen 50 |
| 9 | Figure 3.3 (image + caption) | panel (c) redrawn for the matched exchange; "no general band repair: a draw out of band is rejected" | caption + SVG; media hash matches the regenerated PNG |
| 10 | Figure 3.4 (image + caption) | mutation box "cost-matched cross"; feasibility box "start repaired; each child / in band, or discarded" | caption updated the same way |
| 11 | Table 3.7 | cross-type row rewritten; repair row rescoped; new "Feasibility check" row | — |
| 12 | §3.5 Run record | per-generation split, per-type realized MACs, band headroom/position, cross-type attempts/returned/**rejections by reason/acceptances by direction**/residuals/rung steps/genes | `_generation_record`, `cross_type_stats` |
| 13 | §3.6.1 Conditions | every searching condition scored at the finalist fidelity; the random condition draws independent feasible allocations | `algorithm.run` static branch; `random_search_staged` |
| 14 | §3.6.1 Random search | rewritten: independent draws, top screening draws carried to the finalist stage, and why it does not share the start | same |
| 15 | §3.6.2 runs | four searching conditions → **three**; 36 → **27** runs, 84 h; 36 → **40** configurations; 140 → ≈**111 h**; +2 A/B runs (≈6 h) declared outside the matrix | `experiment_readiness_report.md` grid arithmetic at 3.12 h/run |
| 16 | Table 3.8 | rebuilt with "Starting allocation of the searching arms", "Cross-type move", "Operator switch", "Reported search fitness" | — |

Verification: Word opened and exported 45 pages, 13 tables, 4 figures (well-formedness gate); text
diff against the backup shows 15 changed paragraphs, all accounted for; no markup markers left; figure
media hashes equal the regenerated PNGs.

## 2. Remaining unresolved claims

| # | Claim | Status |
|---|---|---|
| U1 | That the matched mutation performs **no worse** than the one-rung exchange over 200 generations (adoption gate: ≤ 0.0012 nats worse on the common 64K finalist, same start/seed) | **Not run.** The chapter therefore does not claim it; it describes the design and says the confirmatory runs are what its behaviour is read from |
| U2 | That the matched mutation is **better** | Not claimed. Pilot gap is −0.000145 nats at 50 generations, inside the adoption margin, single seed |
| U3 | Multi-seed / statistical superiority of the mutation | Not run (grid, 3 seeds) |
| U4 | That **0.30** is the best *p* | Not claimed; declared preliminary choice |
| U5 | That the search is a KL preference for the split's direction | Not claimed. Structural evidence is reachability (both directions returned from every tested start, 200/200); the pilot's acceptance is attention-heavy (0.05/0.15 accept zero MLP moves, 0.30 accepts two in 50 generations) |
| U6 | Distributed backend (§3.5.5 referenced but absent from this document) | Pre-existing gap in the external copy; left untouched, your call |
| U7 | Band width 0.5 pp still justified by the *old* cross-type residual | Not in the chapter text (it never named the residual). The bracket rewrite ("0.5 retained, not unique") was drafted and withdrawn; if you want it, it is one paragraph |
| U8 | Comment threads survived? | `word/comments.xml` count unchanged (25); python-docx reads 23, Word reports 23. Confirm parity in Google Docs before submission |

## 3. Files

| File | Status |
|---|---|
| `docs/thesis/CSC198_Chapter3_External.docx` | **Revised** (this pass) |
| `docs/thesis/CSC198_Chapter3_External.pdf` | Re-exported by Word; `.pdf` is git-ignored |
| `docs/thesis/CSC198_Chapter3_External.pre-pass10.docx` | Backup of the pre-change file |
| `docs/thesis/figures/fig3_3_mutations.svg` / `.png`, `fig3_4_workflow.svg` / `.png` | Redrawn (panel c, two boxes) |
| `docs/thesis/figures_v2_backup_2026-12-18/` | Pre-pass10 copies of both figures |
| `docs/thesis/chapter3_revision_log.md` | Pass 10 entry, newest first |
| `docs/misc/chapter3_build/revise_chapter3_pass10_external_2026-12-18.py` | The edit as code (documentation; not re-run from this path) |
| `docs/thesis/CSC198_Chapter3.docx`, `CSC198_Chapter3_draft.md` | **Untouched**; they now lag the external copy |
