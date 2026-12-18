# Chapter 3 — revision log

Append-only. Every change to the draft gets an entry here, newest pass first. Current filenames are
`docs/thesis/CSC198_Chapter3.docx` (the deliverable) and `docs/thesis/CSC198_Chapter3_draft.md`
(the markdown view); the names quoted inside pass 1 are the ones the files carried at the time.

---

## Revision pass 10 — 2026-12-18 (external copy only: cost-matched cross-type mutation, fairness fixes, p_cross)

#### Whole chapter (external copy only)

- [ ] ported to docx

**Where this landed.** `docs/thesis/CSC198_Chapter3_External.docx` only. The tracked master
`CSC198_Chapter3.docx` is untouched, so the two now diverge; promoting this pass is revision pass 11
when the experiment is finished. Backup of the pre-change file:
`CSC198_Chapter3_External.pre-pass10.docx`. Script (rebuilds from that backup on every run):
`docs/misc/chapter3_build/revise_chapter3_pass10_external_2026-12-18.py`, which holds every changed
string as a constant. The pass was authored in a session scratch directory and shipped as that one
self-contained file; it was **not** re-executed from this repo path in this session, so treat it as
documentation of the edit, and use the scope diff below as the verification.

**Why.** The search now runs the cost-matched *k*-for-1 cross-type exchange (`SearchProblem.cross_type
= 'matched'`, `cross_adjust = 'k'`; `src/evohybrid/algorithm.py:674-737`, `:540-569`), not the one-rung
exchange the chapter described. Three audit fixes also change sentences the chapter carries: shared
starting allocation across searching arms, independent random allocations for the random arm, and one
finalist fidelity for every arm (`experiments.py:150-158`, `algorithm.run` static branch). The claim
boundary is unchanged: structure and a 50-generation pilot are evidence; the 200-generation comparison
and multi-seed power are not run.

**Changed, by section**

| Where | Change |
|---|---|
| §3.4.5 reachable-split paragraph | 4.25–17.17 % → **4.25–17.13 %**, and the range's meaning is the exact enumeration of per-type MAC totals inside the band (was "24-generation cross-type probe") |
| §3.5.4 Initialization | adds the shared starting allocation: one rung vector per (budget, seed), projected into each restricted arm's operator scope |
| §3.5.4 Cross-type move | one bullet replaced by a lead paragraph and five steps: direction; *k* priced from stored entries (11 at 0.5B, 10 at 1.5B); allocation of the *k* rungs with *k*−2…*k*+2 fallback; the in-band + sign check with no general repair; why the types are exchanged this way |
| §3.5.4 Level switch | "…rejected if it falls outside it" → "…discarded if it falls outside it" (the code has no repair on that path) |
| §3.5.4 Operator switch | sample-block wording ("skipped in favour of another candidate block") replaced by what the code does: compute the cost from the stored pair, keep only if in band |
| §3.5.4 new paragraph after the mutation set | the 0.30 probability as a preliminary 50-generation comparison of 0.05/0.15/0.30 at one shared start, one seed, scored on the common 65,536-token finalist; declared, not asserted optimal |
| §3.5.4 Band repair | one call site (random starts); mutation children are checked, never repaired, and why for each mutation |
| §3.5.4 Selection | one sentence: the cross-type design rests on a preliminary comparison, not a converged one |
| Figure 3.3 (image + caption) | panel (c) redrawn: `+1 rung` on attention, `−1` on MLP, further attention rungs recovered to match, "no general band repair: a draw out of band is rejected"; caption matches |
| Figure 3.4 (image + caption) | mutation box "level switch 1-3; cost-matched cross / and operator switch p = 0.3"; feasibility box "start repaired; each child / in band, or discarded"; caption "checks each child against the band" |
| Table 3.7 | cross-type row rewritten; repair row rescoped to random starts; new row "Feasibility check" |
| §3.5 Run record | per-generation split, per-type realized MACs, band headroom/position, cross-type attempts/returned/rejections by reason/acceptances by direction/residuals/rung steps/genes |
| §3.6.1 Conditions | two sentences: every searching condition scored at the finalist fidelity; the random condition draws independent feasible allocations |
| §3.6.1 Random search | rewritten: independent feasible draws, top screening draws carried to the finalist stage, and why it does not share the start |
| §3.6.2 runs | four searching conditions → **three** (27 runs, 84 h); 36 configurations → **40**; ≈111 h searching; +2 one-seed 200-generation A/B runs (≈6 h), not part of the matrix |
| Table 3.8 | rebuilt: new rows "Starting allocation of the searching arms", "Cross-type move", "Operator switch", "Reported search fitness"; old combined row removed; band basis now "This study (Equation 3.3)" |

**Deliberately not changed (and why).**

- **§3.2.3 band paragraph.** A bracket-derived rewrite was drafted and withdrawn. The chapter
  already states this as a tolerance; two independent audits of that paragraph exist, and the current
  wording matches the binding contract. The cross-type residual no longer threatens the band (0.0070 pp
  at its worst at 0.5B, against a 0.5 pp band), and nothing the chapter claims about the band depends on
  the old residual. If you want the bracket ("0.5 is retained, not unique"), it is one paragraph —
  ask and it goes in as pass 11.
- **Table 3.8 "Budget band" basis.** "This study (Equation 3.3)" keeps the code and the chapter on
  the formula. Note that `contract.budget_band`'s docstring says the lower bound is the anti-undershoot
  rule and that matching is separate — which is also what §3.2.3 and §3.6.3 say; the code comment is
  the inconsistency, not the chapter.
- **§3.5.5.** The external copy's body, draft and revision log all lack a §3.5.5, yet §3.6.2 and the
  limitations table cite it for the distributed backend. Pre-existing, unrelated to this pass, and
  left for you to decide (a deck-merge artefact or a real gap).
- **"Offspring and feasibility" paragraph.** "repaired into it, or rejected before it is scored" reads
  as if children are repaired; with the repair now start-only, the accurate reading is "built or
  checked into it, or rejected". Left as-is in this pass to keep the edit set to what the audit named.
- **§3.1 intro sentence.** "and Section 3.6 the controlled comparison and the statistical analysis,
  and Section 3.6 the controlled comparison…" repeats a clause (pre-existing).
- **§3.3.3 twice in the external copy.** "Version 2:" / "Version 3:" alternatives are still in the
  body (pre-existing; pass 9's port never reached this copy).

**Numbers used, and where they come from.**

| Number | Source |
|---|---|
| *k* = 11 (0.5B), 10 (1.5B) | `_choose_cross_k` on the built ladders: 1,290,240 / 114,688 = 11.25; 4,128,768 / 393,216 = 10.5; `docs/audit/probes/out/probe_cross_type_models.json` (§ fuzz `k` values 11 and 10–11) |
| one MLP rung 1,290,240; one head 114,688; band 2.47 M; step ≈1.17 M | `contract` + manifest, recomputed this session |
| residual 0.0070 pp (0.5B) / 0.0130 pp (1.5B) | `probe_cross_type_models.json`, `max_abs_residual` 34,432 / 200,448 |
| 4.25–17.13 %, dense 12.31 % | `probe_reachable_split_v4.json` (`min_share` 0.042504, `max_share` 0.171317) |
| 0.2612 pp / 0.0232 pp / 87.7 % | `contract` arithmetic at 0.5B |
| 27 runs, 36 configurations, 40 total, 84 h, 111 h, 6 h | `experiment_readiness_report.md` grid recomputation (3 searching arms × 3 seeds × 3 budgets; 3.12 h/run; 3 × 3.1 h at 1.5B); 2 × ≈3.1 h |
| 0.30 selection pilot | `p_cross_pilot_results_2026-12-17.md`, `outputs/results/p_cross_pilot_2026-12-17.json` |

**Verification performed.**

- Word (COM) opened the file read-only and exported 45 pages, 15 954 words, 23 comment threads,
  13 tables, 4 inline figures; opening is the well-formedness gate.
- Scope diff of text paragraphs against `pre-pass10`: 15 removed, all of them the paragraphs rewritten
  here; 21 added, all identified; no other paragraph text changed.
- Comment count 25 → 23 under python-docx's reader (Word reports 23); no thread removed from
  `word/comments.xml`, whose count is unchanged. Re-verify parity before shipping.
- Table shapes: 13 tables before and after; Table 3.7 9 → 10 rows, Table 3.8 12 → 15 rows.
- Media: `image3.png` / `image4.png` hashes equal `fig3_3_mutations.png` / `fig3_4_workflow.png`
  (sha256 prefixes `6a5e5cac…`, `9d0584c3…`). Figures 3.1 and 3.2 byte-identical to before.
- No markup markers left in the body or cells (`**`, `~`, `^` zero; `c*`, `4*N*` are the master's own).
- `.venv` python-docx and Word agree on 212 paragraphs / 13 tables.

**Word-level fragments (representative; the script holds the full strings).**

- `replace` §3.4.5 "4.25–17.17% … by a 24-generation cross-type probe" → "4.25–17.13% … by enumerating every per-type MAC total the ladder admits inside the band"
- `replace` §3.5.4 cross bullet "the mutation raises one block type one rung and lowers the other one rung … the repair absorbs the remainder" → "one block type is raised by one rung and the other is lowered by the number of its rungs whose stored costs match that rung … the general band repair … plays no part in the construction"
- `insert` §3.5.4 five bullets: "Raise and lower.", "Price the raised rung…", "Allocate the rungs…", "Check, then keep or reject.", "Why the two block types are exchanged this way."
- `insert` §3.5.4 "The probability of the cross-type move is 0.30. …"
- `replace` §3.5.4 repair "Repair is applied to every random start and to every cross-type child; …" → "Repair has one call site: every random start is repaired before it is scored. Mutation children are not repaired. …"
- `replace` §3.6.2 "the four searching conditions run with three seeds at each budget (36 runs) … about 140 hours" → "the three searching conditions run with three seeds at each budget (27 runs) … about 111 hours. Two further one-seed 200-generation runs compare the cost-matched cross-type move with the one-rung exchange …"

**Figures.** `fig3_3_mutations.svg` / `fig3_4_workflow.svg` regenerated from a copy of
`make_ch3_figures_2026-12-16.py` (only panel (c) and three box strings changed); PNGs rasterised at
3× (~320 dpi for a 6 in placement) with Pillow because no SVG renderer is installed on this box. The
raster was cross-checked against the Chromium render of the same SVG (same content bands, edges and
ink mass). The pre-pass10 PNG/SVG pair is preserved in `docs/thesis/figures_v2_backup_2026-12-18/`.

**Not claimed anywhere in this pass.** That the matched mutation is better, that 200 generations show
it, or that 0.30 is optimal. The unresolved claims are listed in the change summary delivered with
this pass.


---

## Revision pass 9 — 2026-12-16 (external copy promoted to the master; block-error diagnostic removed)

Two things happened in one pass: the tracked master was rebuilt from the adviser-annotated copy so
that the whole chapter is in one file, and the block-error diagnostic was taken out of the chapter
text (part B).

### A. Port of the external copy into the tracked master

- [x] ported to docx

**Change (summarised, as requested).** `CSC198_Chapter3.docx` was rebuilt from
`CSC198_Chapter3_external.docx`, which carried revision pass 6 (see the entry above) plus the
adviser's 31 comment threads, and the result was reconciled against the latest export,
`CSC198_Chapter3_external.pdf` (Google Docs render, 2026-12-16 20:04). The port itself is the pass 6
change set, which is documented section by section in the entry above: §3.5.1 retitled *Chromosome
Representation and Candidate Mapping*, §3.5.4 rewritten as input → change → output per operation,
Tables 3.6–3.9 renumbered 3.8–3.11, Figures 3.2–3.4 embedded. Nothing about the method changed in
the port.

**Reconciliation against the PDF.** The PDF differs from the external `.docx` in exactly two
substantive places (everything else in a text diff is hyphenation at PDF line breaks and repeated
table-header rows). Both PDF readings were adopted, because the PDF is the later export:

| Where | Before (external `.docx`) | After (PDF, now in the master) |
|---|---|---|
| §3.2.3 | "These budgets lie inside the range over which training-free low-rank compression has been demonstrated (10–30% in Yuan et al., 2023; 20% and above in Wang et al., 2024) and over which evolutionary structured pruning has been evaluated (Tang et al., 2025); they are a coverage choice, not a claimed limit of either operator. Budgets stop at 30% because on the 0.5B model a deeper target would consume most of the MLP ladder's depth and pin the attention blocks near their floor, leaving the search almost no allocation freedom: the study would then demonstrate the extent of the ladder rather than the allocation it is built to compare." | "These targets were selected to evaluate the proposed method across increasing compression levels, consistent with the ranges examined in prior work on training-free low-rank compression (Yuan et al., 2023; Wang et al., 2024) and evolutionary structured pruning (Tang et al., 2025). The 30% upper bound defines the experimental scope of this study and does not represent a compression limit of the proposed method." |
| §3.3.2 | a paragraph beginning "A prefix of the stream is not used: the bias of a prefix is not a constant that can be corrected …" | absent; the paragraph was deleted |

**Two defects fixed while promoting.**

- The adviser's margin note had been pasted into the body as a paragraph at the top of §3.2 ("Add
  separate discussion under Research Design for experimental setup before Section 3.1 …"). It was
  a note, not chapter text, and both the PDF and the `.docx` carried it. Deleted.
- The external copy had lost the Künsch (1989) reference entry while its body still cites
  "(Efron & Tibshirani, 1993; Künsch, 1989)" in §3.6.5. The entry was restored from the pre-port
  master, in its alphabetical position.

**Files removed.** `CSC198_Chapter3_external.docx` and `CSC198_Chapter3_external.pdf` are deleted
after the port; both are recoverable at commit `9767e21`. The 31 comment threads were not carried
into the master: the deliverable carries no comment balloons, and the threads remain in that
commit's history.

### B. Block-error diagnostic removed from the chapter

- [x] ported to docx

#### §3.3.1, Table 3.4, §3.4.6, Table 3.9

**Change:** the executed block-output error was removed from the chapter text. It is a derived file
(`block_errors.json`) that no rule, objective, initialization or ranking reads — the code path is
`algorithm._operator_for`, whose docstring says so, and two tests assert the search is invariant when
the stored value is inverted. It was measured in-sample on `cov[:16]`, and the one claim it was
carried to support — that the executed number ranks pruning ahead of SVD on attention blocks while
model-level KL ranks SVD ahead — holds only at attention rungs 1–2 and reverses from rung 3
(`docs/audit/chapter3/arbitrary_decision_values_audit_2026-12-16.md`, F4). A diagnostic that no
reported number depends on, stated as a limitation, was therefore removed from the methodology. The
implementation keeps measuring it as an internal check; no reported number changes.

**Before** (§3.3.1):

The experimental corpus is organized into three disjoint data splits: covariance, search fitness, and test. The search-fitness split is further divided into screening, mid-stage, and finalist evaluation stages, as detailed in Table 3.4. The block-error diagnostic does not constitute an additional data split; it is computed using the first 16 windows of the covariance split. Consequently, this diagnostic is in-sample with respect to the activation covariance used to construct the corresponding candidates. This limitation is explicitly acknowledged wherever the diagnostic is reported (Section 3.4.6).

**Before** (§3.4.6):

Each entry stores its block, operator, rung, kept indices or rank, the compressed payload, and the actual counted MACs computed from the executable shapes. One local number is recorded per candidate, in a separate derived file rather than as an entry field: the **executed block-output error**, measured by rebuilding one block at a time inside the real forward pass on the first 16 windows of the covariance split, so it is in-sample with respect to the covariance that built the candidate. It is a diagnostic of individual candidates, and neither the search nor the evaluation reads it: the search's objective is model-level KL (Section 3.5.2), and local errors are not comparable across the two operators, as a pilot measurement showed — the executed number ranks pruning ahead of SVD on attention blocks while model-level KL ranks SVD ahead.

**After** (§3.3.1 keeps the two split sentences; §3.4.6 keeps the entry-field sentence; the Table 3.4
Role cell keeps only the covariance role; the Table 3.9 row is deleted):

The experimental corpus is organized into three disjoint data splits: covariance, search fitness, and test. The search-fitness split is further divided into screening, mid-stage, and finalist evaluation stages, as detailed in Table 3.4.

Each entry stores its block, operator, rung, kept indices or rank, the compressed payload, and the actual counted MACs computed from the executable shapes.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `delete` §3.3.1 "The block-error diagnostic does not constitute an additional data split; it is computed using the first 16 windows of the covariance split. Consequently, this diagnostic is in-sample with respect to the activation covariance used to construct the corresponding candidates. This limitation is explicitly acknowledged wherever the diagnostic is reported (Section 3.4.6)."
- `replace` Table 3.4, Covariance row, Role cell "Input-activation covariances for both operators; the first 16 windows also carry the in-sample block-error diagnostic (Section 3.4.6)" => "Input-activation covariances for both operators"
- `delete` §3.4.6 "One local number is recorded per candidate, in a separate derived file rather than as an entry field: the **executed block-output error**, measured by rebuilding one block at a time inside the real forward pass on the first 16 windows of the covariance split, so it is in-sample with respect to the covariance that built the candidate. It is a diagnostic of individual candidates, and neither the search nor the evaluation reads it: the search's objective is model-level KL (Section 3.5.2), and local errors are not comparable across the two operators, as a pilot measurement showed — the executed number ranks pruning ahead of SVD on attention blocks while model-level KL ranks SVD ahead."
- `delete` Table 3.9 row "The local error measure is in-sample and not comparable across operators | Recorded as a diagnostic for implementation checks only, in a derived file; no ranking, objective, or initialization reads it"

**Not touched by this pass:** the measurement itself (`database.measure_block_errors`), the derived
file, the `block_error` field in the per-block run record, and the four tests that pin the
no-rule-reads-it property. The two decision-register rows that cite the chapter as the wording's
home (C72/C77/C80) still describe the code, not the chapter; they should be read as code-internal.

---

## Revision pass 8 — 2026-12-16 (§3.2.3: where the 0.5-point band width comes from)

#### §3.2.3

- [x] ported to docx

**Change:** §3.2.3 defined the band of Equation 3.3 and stated that its width is 0.5 percentage points
of the dense whole model, but gave no reason for that number: a reader could only treat it as an
arbitrary constant. The revision adds one paragraph after Equation 3.3 that derives the interval the
width may occupy from two exact step sizes of the chromosome, and reports the measured price of the
choice.

Nothing about the method changed: no operator, ladder, budget, band bound, repair rule or matching
margin was altered, and no new measurement was taken for this pass. Every number in the new paragraph
is read from the built probe database (build hash `1c7c0d02…`, `configs/qwen05_probe.json`,
`outputs/databases/qwen05_probe_v4`) via `contract.budget_band`, `contract.attention_prune_macs`,
`contract.mlp_prune_macs` and `algorithm._cross_type_swap`, or from the probes catalogued in
`docs/audit/methodology/feasibility_band_0p5_defense_2026-12-16.md` §4.

**Before** (end of the feasibility paragraph)

> … with the band width *δ* set to 0.5 percentage points of the dense whole-model count. The upper
> bound enforces the budget … Feasibility is always evaluated on the actual MACs recorded for each
> stored candidate, never on nominal levels.

**After** — the same paragraph, followed by

> The width *δ* is fixed by what the chromosome has to be able to express, not by a quality criterion.
> A repair stops at the first legal single-block move, so it leaves an allocation at most one MLP rung
> below the ceiling, 0.2612 percentage points on the 0.5B model, and a cross-type mutation – the only
> mutation that moves counted MACs between attention and MLP, and therefore the only one that can
> change the attention/MLP split the search reports – shifts the whole-model count by 0.2380
> percentage points, one MLP rung less one query head. A band narrower than 0.2612 + 0.2380 = 0.4992
> percentage points cannot hold that pair: measured from the repaired uniform start, the cross-type
> draw survives every attempt at *δ* = 0.49 percentage points and about 46% of them at 0.48 on the 0.5B
> model at the 20% budget. In the other direction the band must stay below the spacing of the uniform
> staircase, 0.5572 percentage points, because one shared fraction moves every attention block
> together, so two different uniform levels would both be admissible in a wider band. The widths that
> keep the mutation alive and still identify a single uniform level are therefore 0.499 < *δ* < 0.557
> percentage points, and *δ* = 0.5 percentage points is used throughout; the same figure is the
> granularity at which a realized level is reported as off target in this literature (Sieberling et
> al., 2024, mark sparsity more than 0.5 percentage points below nominal). The price of the width is
> measured rather than assumed: a 0.5-point slip is worth 0.011, 0.020 and 0.016 nats of KL at the
> 10%, 20% and 30% budgets (Section 3.6.2), which at 10% exceeds the 0.009-nat resolution of the paired
> test, so membership in the band is never reported as a budget match and Section 3.6.3 enforces
> comparability at 0.05 percentage points, one tenth of the band.

Word-level fragments: one paragraph added to §3.2.3 (315 words), no deletions; §3.2.3 word count
372 → 687; §3.6.3 unchanged.

---

## Revision pass 6 — 2026-12-16 (§3.5: the chromosome as a data structure, and one mapping per operation)

#### §3.5.1 and §3.5.4

- [x] ported to docx (`CSC198_Chapter3_external.docx` only — the adviser-annotated copy)

**Change:** The adviser's comment on §3.5.4 (comment id 11, J. J. Montemayor, 2026-12-15) asked the
chapter to *show what the data structure looks like and how it is mapped for each operation of the
Evolutionary Search Algorithm*. The old §3.5.1 described the chromosome in a single paragraph and
§3.5.4 listed the mutations as three bullets, so a panel member had to infer the object a mutation
acts on. The revision states the data structure first, then states every operation as the same
input → change → output transformation on it.

Nothing about the method changed: no operator, ladder, budget definition, fitness, selection rule,
or mutation was altered, and no crossover was introduced. Every number added to the prose is read
from the built probe database (`outputs/databases/qwen05_probe_v4/manifest.json`: ladder MACs, the
`switch_table` pairing deltas, the 48-block order) or from `contract.budget_band`; none was measured
for this pass.

**Structure after the pass**

| Location       | Change                                                                                                                                                                                                                                                                                                  |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 3.5.1          | Retitled *Chromosome Representation and Candidate Mapping*; one paragraph became six, plus Figure 3.2 and Table 3.6                                                                                                                                                                                     |
| 3.5.2, 3.5.3   | unchanged                                                                                                                                                                                                                                                                                               |
| 3.5.4          | New opening paragraph; *Initialization* and *Mutation* rewritten; the three mutation bullets rewritten so each states input, genes changed, genes unchanged, output and the check applied; new *Offspring and feasibility* paragraph; *Selection* rewritten; Figure 3.3, Table 3.7 and Figure 3.4 added |
| Tables 3.6–3.9 | renumbered 3.8–3.11, with their in-text references, because the two new tables take 3.6 and 3.7                                                                                                                                                                                                         |
| Figures        | 3.2 chromosome and candidate mapping, 3.3 the three mutations before/after, 3.4 the search workflow. Vector sources: `docs/thesis/figures/fig3_2_chromosome.svg`, `fig3_3_mutations.svg`, `fig3_4_workflow.svg`                                                                                         |

**Before** (the whole of §3.5.1, and the operations part of §3.5.4)

An allocation (chromosome) is a vector of *N* genes, one per block (*N* = 48 for the 0.5B model). Each gene *g*i = (*o*i, *k*i) holds an operator *o*i ∈ {OBS, SVD} and a rung *k*i; rung 0 means the block is dense. The cost of an allocation is the language-model head count plus the stored actual MACs of the chosen entries (Equation 3.8), and an allocation is feasible when that cost satisfies Equation 3.3.

Mutation. Each child is produced from the parent by three mutation types, applied in sequence; the level switch may repeat within one child, the other two are attempted once each:

•  Level switch: one block is raised one rung and another block of the same type is lowered one rung. Because steps are equal within a block type, this is cost-neutral, which is the construction of Sieberling et al. (2024) and Tang et al. (2025). The number of switches per child is drawn from a Poisson(2) distribution, clipped to 1–3.

•  Cross-type move (probability 0.3): one block type is raised one rung and the other lowered one rung, and the band repair absorbs the difference. The move is kept only if it actually changes the MAC total of the block types, so the split of the budget between attention and MLP is itself searched.

•  Operator switch (probability 0.3): one compressed block changes operator at the same rung. Because rungs are cost-matched, the budget is essentially unchanged.

Band repair. If a child leaves the band, the fewest single-rung moves needed to return to it are applied, keeping each block's operator. A child that cannot be repaired is discarded and redrawn.

Selection. Elitist (1+λ): the finalist replaces the parent only if its final-stage fitness is strictly lower by more than 10−12; otherwise the parent survives, so the search does not drift along flat regions. Every evaluated allocation is cached by its gene vector, so it is never evaluated twice at the same fidelity. The run stops after 200 generations, or earlier if 40 consecutive generations bring no improvement. The 40-generation rule only caps cost; it is not evidence of convergence, and convergence is judged from the fitness curve each run records. Algorithm 2 gives the full procedure, and Table 3.6 lists every setting with its basis. The 200-generation cap binds: on every 200-generation run recorded so far the best fitness was still falling at the cap, so the cap is reported as a cost limit and no claim of convergence is made.

**After** — §3.5.1 now says, in order: (i) what a gene is and that a dense gene carries no operator
choice; (ii) that the chromosome stores choices only, as two parallel integer arrays, and that the
weights stay in the database; (iii) the gene order, gene 2*l* attention and 2*l* + 1 MLP, matching the
database's own block order; (iv) the pointer to Figure 3.2 and Table 3.6, with the values labelled
illustrative; (v) the rung range per block type and the operator range per arm; (vi) cost and
feasibility, with one worked band (20%: ceiling 395,168,972, floor 392,699,165). §3.5.4 now opens by
naming the object every operation acts on, and each bullet states what it receives, what changes, what
does not, what it returns and which check decides — the level switch (two rungs, same type, band
check, 114,688 and 1,290,240 MACs per rung), the cross-type move (two types, repair absorbs, kept only
if the split moved), the operator switch (rung fixed, `pairing_ok` at 0.1% of a block, band check, and
inert in the single-operator arms), the repair (single-rung moves, 4*N* bound), and selection (16
children, 10−12 margin). Table 3.7 restates all of it as an input/modification/output table, and
Figure 3.4 places it in generation order.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` heading "3.5.1 Representation and Constraint" => "3.5.1 Chromosome Representation and Candidate Mapping"

- `replace` the single §3.5.1 paragraph => six paragraphs plus Figure 3.2, Table 3.6 and captions (the paragraph is quoted in full above; the six replacements are new text)

- `replace` "Each child is produced from the parent by three mutation types, applied in sequence; the level switch may repeat within one child, the other two are attempted once each:" => "…applied in sequence to the same copy: within-type level switches, whose number is drawn from a Poisson(2) distribution clipped to 1–3; a cross-type move, attempted once with probability 0.3; and an operator switch, attempted once with probability 0.3."

- `insert` "No crossover and no recombination are used: the only source of variation is mutation of a single parent, which makes the method a (1+λ) evolution strategy rather than a genetic algorithm."

- `insert` "Each attempt is also bounded in redraws — an operation that cannot find a legal change within 40 tries is skipped rather than forced — so a child can carry fewer mutations than were drawn…"

- `delete` the level-switch bullet's closing sentence "The number of switches per child is drawn from a Poisson(2) distribution, clipped to 1–3." (it moved into the *Mutation* lead, to avoid stating the count twice)

- `insert` "Offspring and feasibility." paragraph (a child is the same 48 genes; mutation never adds, removes or reorders a gene)

- `replace` Selection's opening "the finalist replaces the parent only if its final-stage fitness is strictly lower by more than 10−12" => "the sixteen children of one parent compete, and the finalist — the survivor of the staged schedule — replaces the parent only if…"

- `replace` "Table 3.6 lists every setting" => "Table 3.8 lists every setting"

- `insert` Table 3.7 (Operation / Input / Modification / Output) and its lead sentence; `insert` Figure 3.3 and Figure 3.4 with captions

- `insert` Figure 3.2 caption, Table 3.6 (six illustrative genes with their counted MACs)

- `replace` the renumbering: Table 3.6 => 3.8, 3.7 => 3.9, 3.8 => 3.10, 3.9 => 3.11, captions and every in-text reference (2 occurrences each)

Equations 3.1–3.13, every citation, and every other section are untouched; §3.5.2 and §3.5.3 are
byte-identical to pass 5.

**Not done here.** `docs/thesis/CSC198_Chapter3.docx` (the tracked deliverable) was not modified, and
`CSC198_Chapter3_draft.md` was not regenerated: this pass was applied to the adviser-annotated
`_external.docx` copy, which carries the comment being answered. If the revision is accepted, the same
two sections have to be ported to the tracked docx before it is handed in.

---

## Revision pass 5 — 2026-12-16 (§3.2.3: the band's two bounds, and the "one-sided" label)

#### Paragraph

- [x] ported to docx

**Change:** The sentence after Equation 3.3 had the two bounds doing each other's jobs — "the upper
bound enforces the budget; the lower bound prevents a condition from winning on quality simply by
compressing less than its target" — which reverses them: under
`M_max − δM ≤ L + ΣᵢMᵢ(gᵢ) ≤ M_max`, *no* feasible allocation compresses less than its target, because
the ceiling forbids it. Each bound now carries its own duty: the ceiling stops under-compression (so no
condition can win on quality by spending more), and the floor caps over-compression at *δM* (so every
arm is evaluated at the counted cost its label claims). That second duty is what `contract.budget_band`
already documents — "the lower bound implements the matched-budget comparison".

The "one-sided band" label was also dropped. The chapter called the band one-sided because all
tolerance lies on the more-compressed side of the target; `AGENTS.md` and `contract.budget_band` call
the same object two-sided because it has two bounds. Both are true of different properties, and no
single label carried both without inviting a contradiction, so the paragraph now states the interval
("at most the ceiling and at most *δM* below it") and drops "more compression by at most δ, never
less", whose "never less" could be read as a floor on how much extra compression is allowed.

This closes **Flag 1** of pass 1 ("§3.2.3, band paragraph — half-fixed"). That flag's own motive
clause, "it stops an arm from buying quality with headroom below the ceiling", is not adopted:
compressing deeper than target cannot buy quality, it costs quality; the floor's job is comparability.

**Before**

A candidate allocation is **feasible** when its realized whole-model count lies inside a one-sided band below the ceiling (Equation 3.3: more compression by at most δ, never less), with the band width *δ* set to 0.5 percentage points of the dense whole-model count. The upper bound enforces the budget; the lower bound prevents a condition from winning on quality simply by compressing less than its target.

**After**

A candidate allocation is **feasible** when its realized whole-model count lies in the band of Equation 3.3 — at most the ceiling and at most *δM* below it — with the band width *δ* set to 0.5 percentage points of the dense whole-model count. The upper bound enforces the budget: no allocation may count more MACs than the ceiling, so no condition can win on quality by compressing less than its target. The lower bound caps over-compression at *δM*, so every arm is evaluated at the counted cost its label claims.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "inside a one-sided band below the ceiling (Equation 3.3: more compression by at most δ, never less), with the band width *δ*" => "in the band of Equation 3.3 — at most the ceiling and at most *δM* below it — with the band width *δ*"

- `replace` "The upper bound enforces the budget; the lower bound prevents a condition from winning on quality simply by compressing less than its target." => "The upper bound enforces the budget: no allocation may count more MACs than the ceiling, so no condition can win on quality by compressing less than its target. The lower bound caps over-compression at *δM*, so every arm is evaluated at the counted cost its label claims."

- `insert` *δM* italicised twice (after "at most" and after "over-compression at"), matching the paragraph's *δ*.

The rest of the paragraph — the envelope/design-choice sentence and the actual-MACs sentence — is
unchanged. No table, figure or equation touched.

---

## Revision pass 4 — 2026-12-16 (§3.4.3: the coupled-row removal is exact, not a loss)

#### Paragraph

- [x] ported to docx

**Change:** "removed without compensation" described an exact reshape as if it were an approximation.
Dropping the coupled *gate*/*up* rows — or a removed head's *q* rows — leaves the block's output
identical to zeroing the matching *down*/*o* columns, so it adds no error of its own; the whole error
of a group is carried by the surviving output columns, which Equation 3.6 corrects. The old wording
was also the only place in the chapter that framed the operation as lossy: §3.4.6's verification list
already asserts "removing *gate* and *up* rows equals zeroing the matching *down* columns; removing a
head equals zeroing its *o* columns", so the two sections now say the same thing.

Raised in review. The grounding quote was checked against `docs/misc/cited/ZipLM.pdf` §3.1 —
"Once these column-structures are zeroed out, corresponding rows in previous layers can be safely
removed without any output change" (Kurtic, Frantar & Alistarh, 37th NeurIPS 2023) — but **no
citation was added**: the equality is proved by this project's own identity test, and ZipLM is not in
the chapter's reference list. The reviewer's draft wording ("the block output is unchanged once the
output columns are dropped") was not adopted: zeroing the output columns is exactly what changes the
output, so the sentence states the comparison explicitly instead.

Outside the chapter, the same finding was recorded in the register: `04_OPERATOR_OBS.md` C41 and C42
gained an **Exactness note** and the decision log gained a 2026-12-16 row.

**Before**

Biases are kept dense. In the MLP the matching gate and up rows are removed without compensation, and in attention the q rows of a removed head are removed without compensation; only the surviving columns of the output matrix are corrected by Equation 3.6. This is the group-structured form of OBS: the error of a removed group is absorbed by the output columns the block actually writes.

**After**

Biases are kept dense. In the MLP the matching *gate* and *up* rows are removed, and in attention the *q* rows of a removed head, but the removal is exact rather than approximate: dropping those rows leaves the block's output identical to zeroing the corresponding *down* (or *o*) columns, so it introduces no error of its own. The error of a removed group is absorbed by the surviving columns of the output matrix, which Equation 3.6 corrects: this is the group-structured form of OBS.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "In the MLP the matching gate and up rows are removed without compensation, and in attention the q rows of a removed head are removed without compensation; only the surviving columns of the output matrix are corrected by Equation 3.6. This is the group-structured form of OBS: the error of a removed group is absorbed by the output columns the block actually writes." => "In the MLP the matching *gate* and *up* rows are removed, and in attention the *q* rows of a removed head, but the removal is exact rather than approximate: dropping those rows leaves the block's output identical to zeroing the corresponding *down* (or *o*) columns, so it introduces no error of its own. The error of a removed group is absorbed by the surviving columns of the output matrix, which Equation 3.6 corrects: this is the group-structured form of OBS."

- `insert` matrix names italicised in the rewritten clause (*gate*, *up*, *q*, *down*, *o*), matching the first mention in the same section; they were upright in the sentence replaced.

No table, figure or equation touched in this pass.

---

## Revision pass 3 — 2026-12-16 (§3.2.2: the channel-cost clause is corrected)

#### Paragraph

- [x] ported to docx

**Change:** The identity sentence said "a removed channel costs and stores *mn*", which reads as if
removing one channel takes a whole matrix's work and storage with it — *mn* is the cost of the entire
*m* × *n* matrix, not of a channel. Replaced with the statement that makes the identity visible
instead of asserting it: a dense matrix costs and stores *mn*, a rank-*r* factorisation *r*(*m* + *n*)
of each, and pruning removes weight elements one for one, so an output channel takes *n* of each and
an input channel *m*. The colon that introduced the faulty clause became a full stop.

Checked before applying, on the 896 × 896 projections: removing one row saves 896 parameters and 896
counted MACs per token; removing 64 rows and 64 columns saves 110,592 of each, which is
64·896 + 64·896 − 64² — the intersection cell removed once, so a two-sided cut still obeys the
identity.

**Before**

Because both operators only remove or factorize weight matrices, and because biases and embeddings lie outside both counts, the reduction in counted MACs inside the blocks equals the reduction in their weight parameters exactly: a matrix kept at rank *r* costs and stores *r*(*m* + *n*), and a removed channel costs and stores *mn*. That identity is why the percentages reported here are commensurable with the parameter ratios used in the low-rank literature (Yuan et al., 2023; Wang et al., 2024), and it holds only under the stated exclusions.

**After**

Because both operators only remove or factorize weight matrices, and because biases and embeddings lie outside both counts, the reduction in counted MACs inside the blocks equals the reduction in their weight parameters exactly. A dense *m* × *n* matrix costs *mn* counted MACs per token and stores *mn* parameters; kept at rank *r*, it costs and stores *r*(*m* + *n*) of each; and structured pruning removes whole weight elements, one counted MAC per token and one parameter at a time, so an output channel of that matrix takes *n* of each with it and an input channel takes *m*. That identity is why the percentages reported here are commensurable with the parameter ratios used in the low-rank literature (Yuan et al., 2023; Wang et al., 2024), and it holds only under the stated exclusions.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "exactly: a matrix kept at rank *r* costs and stores *r*(*m* + *n*), and a removed channel costs and stores *mn*." => "exactly. A dense *m* × *n* matrix costs *mn* counted MACs per token and stores *mn* parameters; kept at rank *r*, it costs and stores *r*(*m* + *n*) of each; and structured pruning removes whole weight elements, one counted MAC per token and one parameter at a time, so an output channel of that matrix takes *n* of each with it and an input channel takes *m*."

No table, figure or equation touched in this pass.

---

## Revision pass 2 — 2026-12-16 (§3.2.2: the exclusion clause is split)

#### Paragraph

- [x] ported to docx

**Change:** The single exclusion sentence was split so that each excluded item carries its true
reason, and so that it agrees with the asymmetry paragraph pass 1 appended. Pass 1 added "Removing
one query head also removes that head's share of the attention score and value products" while
leaving "…are also excluded: neither operator edits them" earlier in the *same* paragraph — which
contradicts itself, because a pruned head does edit exactly those two products. The products are now
excluded because they depend on sequence length; the four elementwise operations are excluded because
neither operator edits them.

**Before** (as pass 1 delivered it)

The attention score product, the attention-weighted value product, normalization, activations, softmax, rotary position embedding, and residual additions are also excluded: neither operator edits them, and the two attention products depend on sequence length, which would make the metric length-dependent.

**After**

The attention score product and the attention-weighted value product are also excluded because they depend on sequence length, which would make the metric length-dependent; normalization, activations, softmax, rotary position embedding, and residual additions are excluded because neither operator edits them.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "The attention score product, the attention-weighted value product, normalization, activations, softmax, rotary position embedding, and residual additions are also excluded: neither operator edits them, and the two attention products depend on sequence length, which would make the metric length-dependent." => "The attention score product and the attention-weighted value product are also excluded because they depend on sequence length, which would make the metric length-dependent; normalization, activations, softmax, rotary position embedding, and residual additions are excluded because neither operator edits them."

Unchanged by this pass: the asymmetry paragraph pass 1 inserted in the same section, and the Table 3.9
row added with it.

---

## Revision pass 1 — 2026-12-15 (v1 → v2 remediation)

Input `CSC198_Chapter3_Working_Final.docx` (v1) → output `CSC198_Chapter3_Working_Final_v2.docx`
(now `CSC198_Chapter3.docx`).

Extracted with python-docx in document order (paragraphs and tables), aligned with `difflib` over the sequence of block texts, then diffed word by word inside each replaced block. Headings are identical in both files: **no section was added, removed, renamed, or renumbered**; every change sits inside an existing paragraph or table.

### Summary

| | v1 | v2 |
|---|---|---|
| non-empty blocks (paragraphs + tables) | 178 | 179 |
| headings | 34 | 34 (identical) |
| tables | 11 | 11 |
| paragraphs changed | - | 27 |
| paragraphs added | - | 1 (Section 3.6.2) |
| table cells changed | - | 10 |
| table rows added | - | 4 (Table 3.9) |
| reference entries added / removed | - | 1 / 1 |

Direction of the edits: v2 removes decision provenance ("was considered and rejected", "named by the falsification condition"), attaches measurements to claims that v1 asserted bare (calibration drift, one-rung KL, runtime, the reachable attention-share range), adds four explicit limitations, and repairs two reference-list defects (an uncited Friedman entry removed, a missing Kuensch entry added).

---


### 3.1 Research Design

#### Paragraph

- [x] ported to docx

**Change:** Navigational sentence added: Sections 3.3 and 3.4 follow the data-to-database build order, not the objective numbering (objective 2 sits in 3.3, objective 1 in 3.4).

**Before**

Phases. The study proceeds in four phases: (1) data preparation and split isolation, (2) candidate database construction, (3) implementation of the evolutionary search engine, and (4) controlled evaluation. Phase 2 depends on Phase 1, because the database is built from the covariance split. The four phases are executed on Qwen2.5-0.5B; Qwen2.5-1.5B repeats them at one budget with one seed as a scale check (Section 3.2.1). Table 3.1 maps each specific objective to the section that carries it out and to its output and check.

**After**

Phases. The study proceeds in four phases: (1) data preparation and split isolation, (2) candidate database construction, (3) implementation of the evolutionary search engine, and (4) controlled evaluation. Phase 2 depends on Phase 1, because the database is built from the covariance split. The four phases are executed on Qwen2.5-0.5B; Qwen2.5-1.5B repeats them at one budget with one seed as a scale check (Section 3.2.1). Table 3.1 maps each specific objective to the section that carries it out and to its output and check. Sections 3.3 and 3.4 follow the data-to-database build order rather than the objective numbering, so objective 2 is carried by Section 3.3 and objective 1 by Section 3.4; Table 3.1 names the section for each objective.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "Sections 3.3 and 3.4 follow the data-to-database build order rather than the objective numbering, so objective 2 is carried by Section 3.3 and objective 1 by Section 3.4; Table 3.1 names the section for each objective."


#### Table block

- [x] ported to docx

**Change:** Table 3.1 evidence cell qualified: acceptance now "for 11 of the 12 measured matrix/input-space pairs, with the named exception reported".

- **cell 5 of row 3**  
  before: Disjointness asserted; the covariance split passes the error-stability criterion (Section 3.3.3)  
  after: Disjointness asserted; the covariance split passes the error-stability criterion for 11 of the 12 measured matrix/input-space pairs, with the named exception reported (Section 3.3.3)



### 3.2.2 Counted MACs

#### Paragraph

- [x] ported to docx

**Change:** New paragraph: the counted-MAC metric is not neutral across block types (a pruned head also removes its share of the QK^T and value products: 262,144 MACs/token at 2,048 context vs 114,688 credited, so 30.4% is credited); the operator contrast at a fixed rung is unaffected and the RQ2 allocation is read in this currency.

> **Superseded in part — see revision pass 2 (2026-12-16) at the top of this log.** The sentence this
> pass appended sits earlier in the same paragraph as a clause it contradicts; both were rewritten.

**Before**

The counted operations are the q, k, v, o, gate, up, and down projections of every layer and the language-model head. The embedding lookup is excluded because it is an indexed read, not a matrix multiplication. The attention score product, the attention-weighted value product, normalization, activations, softmax, rotary position embedding, and residual additions are also excluded: neither operator edits them, and the two attention products depend on sequence length, which would make the metric length-dependent. The count is therefore an accounting metric for the compressed projections, not a measurement of inference cost, and no speed-up will be claimed from it. The convention is defined by this study, which is why it is stated in full.

**After**

The counted operations are the q, k, v, o, gate, up, and down projections of every layer and the language-model head. The embedding lookup is excluded because it is an indexed read, not a matrix multiplication. The attention score product, the attention-weighted value product, normalization, activations, softmax, rotary position embedding, and residual additions are also excluded: neither operator edits them, and the two attention products depend on sequence length, which would make the metric length-dependent. The count is therefore an accounting metric for the compressed projections, not a measurement of inference cost, and no speed-up will be claimed from it. The convention is defined by this study, which is why it is stated in full. The exclusion is not neutral across block types. Removing one query head also removes that head's share of the attention score and value products, which at a 2,048-token context is 262,144 MACs per token against the 114,688 the budget credits, so the metric credits 30.4% of a pruned head's saving at that context and attention compression is cheaper in counted MACs than in executed MACs. The operator contrast at a fixed rung is unaffected, because both operators act on the same projections; the attention/MLP allocation reported for RQ2 is measured in this currency and is interpreted accordingly.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "The exclusion is not neutral across block types. Removing one query head also removes that head's share of the attention score and value products, which at a 2,048-token context is 262,144 MACs per token against the 114,688 the budget credits, so the metric credits 30.4% of a pruned head's saving at that context and attention compression is cheaper in counted MACs than in executed MACs. The operator contrast at a fixed rung is unaffected, because both operators act on the same projections; the attention/MLP allocation reported for RQ2 is measured in this currency and is interpreted accordingly."



### 3.2.3 Budgets

#### Paragraph

- [x] ported to docx

**Change:** Rewritten: the reason budgets stop at 30% is now stated positively ("Budgets stop at 30% because ...") instead of "a deeper target was considered and is not adopted". Decision provenance removed.

**Before**

Budgets are stated as reductions of whole-model counted MACs: 10%, 20%, and 30%. These budgets lie inside the range over which training-free low-rank compression has been demonstrated (10–30% in Yuan et al., 2023; 20% and above in Wang et al., 2024) and over which evolutionary structured pruning has been evaluated (Tang et al., 2025); they are a coverage choice, not a claimed limit of either operator. A deeper target was considered and is not adopted: on the 0.5B model it would consume most of the MLP ladder's depth and pin the attention blocks near their floor, leaving the search almost no allocation freedom, so the study would demonstrate the extent of the ladder rather than the allocation it is built to compare.

**After**

Budgets are stated as reductions of whole-model counted MACs: 10%, 20%, and 30%. These budgets lie inside the range over which training-free low-rank compression has been demonstrated (10–30% in Yuan et al., 2023; 20% and above in Wang et al., 2024) and over which evolutionary structured pruning has been evaluated (Tang et al., 2025); they are a coverage choice, not a claimed limit of either operator. Budgets stop at 30% because on the 0.5B model a deeper target would consume most of the MLP ladder's depth and pin the attention blocks near their floor, leaving the search almost no allocation freedom: the study would then demonstrate the extent of the ladder rather than the allocation it is built to compare.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "deeper" => "stop"
- `replace` "considered and is not adopted:" => "because"
- `replace` "it" => "a deeper target"
- `replace` "freedom, so" => "freedom:"


#### Paragraph

- [x] ported to docx

**Change:** Band corrected from "two-sided" to "one-sided", with Equation 3.3 spelled out ("more compression by at most delta, never less"). The following sentence still argues the old two-sided logic (see Flags).

**Before**

A candidate allocation is feasible when its realized whole-model count lies inside a two-sided band below the ceiling (Equation 3.3), with the band width δ set to 0.5 percentage points of the dense whole-model count. The upper bound enforces the budget; the lower bound prevents a condition from winning on quality simply by compressing less than its target. The band is a design choice of this study and a feasibility envelope only: Section 3.6.3 governs comparability, which is a separate and tighter requirement. Feasibility is always evaluated on the actual MACs recorded for each stored candidate, never on nominal levels.

**After**

A candidate allocation is feasible when its realized whole-model count lies inside a one-sided band below the ceiling (Equation 3.3: more compression by at most δ, never less), with the band width δ set to 0.5 percentage points of the dense whole-model count. The upper bound enforces the budget; the lower bound prevents a condition from winning on quality simply by compressing less than its target. The band is a design choice of this study and a feasibility envelope only: Section 3.6.3 governs comparability, which is a separate and tighter requirement. Feasibility is always evaluated on the actual MACs recorded for each stored candidate, never on nominal levels.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "two-sided" => "one-sided"
- `replace` "3.3)," => "3.3: more compression by at most δ, never less),"



### 3.3.2 Test Protocol

#### Paragraph

- [x] ported to docx

**Change:** Rewritten with numbers: "was considered and rejected after it was measured" replaced by a declarative statement plus measurements (perplexity moves -3.5 to -4.0 for every configuration, KL moves 0 to +0.014 nats depending on the allocation, so no single correction transfers).

**Before**

A prefix of the stream was considered and rejected after it was measured: a small prefix understates perplexity for every configuration and shrinks the measured differences between conditions, while its bias on KL changes sign with the allocation, making a general correction unreliable (pilot measurement of this study).

**After**

A prefix of the stream is not used: the bias of a prefix is not a constant that can be corrected. On this model it moves perplexity by -3.5 to -4.0 for every configuration and moves KL by 0 to +0.014 nats depending on the allocation (pilot measurement of this study), so no single correction transfers.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "considered" => "not"
- `replace` "rejected" => "the"
- `replace` "after" => "bias of a prefix is not a constant that can be corrected. On this model"
- `replace` "was measured: a small prefix understates" => "moves"
- `insert` "" => "by -3.5 to -4.0"
- `replace` "shrinks" => "moves KL by 0 to +0.014 nats depending on"
- `replace` "measured differences between conditions, while its bias on KL changes sign with the allocation, making a general correction unreliable" => "allocation"
- `replace` "study)." => "study), so no single correction transfers."



### 3.3.3 Calibration Size and Acceptance Criterion

#### Paragraph

- [x] ported to docx

**Change:** Calibration criterion: the test rung is now the probe rung (960 MLP channels, three query heads) instead of "deepest rung"; the token count (65,536-131,072) is added; the 3% bound is anchored to the sensitivity figure SVD-LLM reports instead of "this study's pilot measurements".

**Before**

The calibration split is accepted on an error-stability criterion rather than on convergence of the covariance matrix itself: for every measured matrix and input space, the whitened-SVD reconstruction residual at the deepest rung must change by less than 3% when the calibration sample is doubled from 128 to 256 windows. A sample of 128–256 calibration sequences is the common choice in this literature (Frantar et al., 2022; Frantar & Alistarh, 2023; Wang et al., 2024); the stability criterion itself is this study's, set from pilot measurements, and it is placed on the reconstruction error because that error, not the covariance entries, is what the database stores and the operators use.

**After**

The calibration split is accepted on an error-stability criterion rather than on convergence of the covariance matrix itself: for every measured matrix and input space, the whitened-SVD reconstruction residual at the probe rung (960 MLP channels removed in the MLP; three query heads in attention) must change by less than 3% when the calibration sample is doubled from 128 to 256 windows. A sample of 128–256 calibration sequences (65,536–131,072 tokens at the 512-token window) is the common choice in this literature (Frantar et al., 2022; Frantar & Alistarh, 2023; Wang et al., 2024); the 3% bound is the same sensitivity figure SVD-LLM reports for calibration-data changes (Wang et al., 2024), applied here to the reconstruction residual rather than to final quality; it is placed on the reconstruction error because that error, not the covariance entries, is what the database stores and the operators use.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "deepest" => "probe"
- `insert` "" => "(960 MLP channels removed in the MLP; three query heads in attention)"
- `insert` "" => "(65,536–131,072 tokens at the 512-token window)"
- `replace` "stability" => "3%"
- `replace` "criterion itself" => "bound"
- `replace` "study's," => "same"
- `replace` "set" => "sensitivity"
- `replace` "from" => "figure"
- `replace` "pilot" => "SVD-LLM"
- `replace` "measurements," => "reports"
- `replace` "and" => "for calibration-data changes (Wang et al., 2024), applied here to the reconstruction residual rather than to final quality;"

#### Paragraph

- [x] ported to docx

**Change:** Numbers corrected and coverage completed: eleven/twelve -> 11/12, range 0.19-2.33% -> 0.19-2.76%, the exception named explicitly (L23.o_input drifts 7.03%); new sentence that the three MLP-input spaces carry the same residual (0.83-2.76%), so every whitened space is covered.

**Before**

At 256 windows the criterion holds for eleven of the twelve measured matrix/space pairs on Qwen2.5-0.5B (0.19–2.33%); the whitening of the output projection in the final layer drifts by 7.0% and is reported as a named exception rather than averaged away. A universal pass-or-fail threshold cannot be written for the data that exists, so the result is reported as a per-space table with the exception visible. The relative change of the covariance in Frobenius norm is reported as a diagnostic only: no affordable sample meets a 1% threshold on it, so it certifies nothing and is not used as the acceptance rule.

**After**

At 256 windows the criterion holds for 11 of the 12 measured matrix/input-space pairs on Qwen2.5-0.5B (0.19–2.76%); the whitening of the output projection in the final layer is the named exception (L23.o_input drifts by 7.03%), reported rather than averaged away. The three MLP-input spaces — the covariance that whitens the gate and up projections, the largest matrices in the model — carry the same truncated-SVD residual as the other spaces (0.83–2.76%), so the criterion covers every space the database whitens. A universal pass-or-fail threshold cannot be written for the data that exists, so the result is reported as a per-space table with the exception visible. The relative change of the covariance in Frobenius norm is reported as a diagnostic only: no affordable sample meets a 1% threshold on it, so it certifies nothing and is not used as the acceptance rule.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "matrix/space" => "matrix/input-space"
- `replace` "(0.19–2.33%);" => "(0.19–2.76%);"
- `insert` "" => "is the named exception (L23.o_input"
- `replace` "7.0% and is" => "7.03%),"
- `delete` "as a named exception" => ""
- `insert` "" => "The three MLP-input spaces — the covariance that whitens the gate and up projections, the largest matrices in the model — carry the same truncated-SVD residual as the other spaces (0.83–2.76%), so the criterion covers every space the database whitens."



### 3.4.1 Shared Local Objective

#### Paragraph

- [x] ported to docx

**Change:** Claim corrected: "does not favour either of them" replaced by "gives them the same objective rather than one that favours either", and the asymmetry is stated (SVD attains the optimum of that objective at its rank, the OBS mask is greedy, Section 3.4.3).

**Before**

Both operators minimize the same layer-wise reconstruction error of a weight matrix W on its calibration inputs X (Equation 3.4), where Ŵ is the compressed matrix. This objective is used by the source methods of both operators (Tang et al., 2025; Wang et al., 2024). Its curvature is the input Gram matrix H = XXT, which is the Hessian of this layer-wise problem (Frantar & Alistarh, 2023), with the output-side curvature taken as the identity. Calling OBS "second-order" in this study therefore means second-order in this layer-wise objective, not in the model loss. The approximation is shared by both operators, so it does not favour either of them; loss-aware curvature (van der Ouderaa et al., 2023; Li et al., 2026) is outside the scope of the study and is named as future work.

**After**

Both operators minimize the same layer-wise reconstruction error of a weight matrix W on its calibration inputs X (Equation 3.4), where Ŵ is the compressed matrix. This objective is used by the source methods of both operators (Tang et al., 2025; Wang et al., 2024). Its curvature is the input Gram matrix H = XXT, which is the Hessian of this layer-wise problem (Frantar & Alistarh, 2023), with the output-side curvature taken as the identity. Calling OBS "second-order" in this study therefore means second-order in this layer-wise objective, not in the model loss. The approximation is shared by both operators, so it gives them the same objective rather than one that favours either; the SVD side attains the optimum of that objective at its rank, while the OBS mask is greedy (Section 3.4.3); loss-aware curvature (van der Ouderaa et al., 2023; Li et al., 2026) is outside the scope of the study and is named as future work.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "either" => "same objective rather than one that favours either; the SVD side attains the optimum"
- `replace` "them;" => "that objective at its rank, while the OBS mask is greedy (Section 3.4.3);"

#### Paragraph

- [ ] ported to docx

**Change:** Equation 3.4 retyped: spacing plus italic/subscript markup only (the formula itself is unchanged).

**Before**

minŴ ‖ W X − Ŵ X ‖F2	(3.4)

**After**

min Ŵ ‖ W X − Ŵ X ‖_F²	(3.4)



### 3.4.3 Operator A: OBS Structured Pruning

#### Paragraph

- [x] ported to docx

**Change:** New closing sentences: gate/up rows (MLP) and q rows (attention) are removed without compensation, only the surviving output columns are corrected by Equation 3.6, and this is named "the group-structured form of OBS".

**Before**

After a group is removed, the remaining columns are corrected in closed form by Equation 3.6, which is the exact least-squares refit of the retained columns. Removal is greedy, a sequential schedule chosen by this study (the source method states a joint choice of groups): the lowest-saliency group is removed, H−1 is downdated exactly, the remaining groups are re-scored, and the process repeats. One pass to the deepest rung produces every rung as a snapshot, the updated output matrix together with the kept indices. Because the sequence is greedy, the mask at rung k is a sequence of locally optimal removals, not the best of all subsets of that size. Biases are kept dense.

**After**

After a group is removed, the remaining columns are corrected in closed form by Equation 3.6, which is the exact least-squares refit of the retained columns. Removal is greedy, a sequential schedule chosen by this study (the source method states a joint choice of groups): the lowest-saliency group is removed, H−1 is downdated exactly, the remaining groups are re-scored, and the process repeats. One pass to the deepest rung produces every rung as a snapshot, the updated output matrix together with the kept indices. Because the sequence is greedy, the mask at rung k is a sequence of locally optimal removals, not the best of all subsets of that size. Biases are kept dense. In the MLP the matching gate and up rows are removed without compensation, and in attention the q rows of a removed head are removed without compensation; only the surviving columns of the output matrix are corrected by Equation 3.6. This is the group-structured form of OBS: the error of a removed group is absorbed by the output columns the block actually writes.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "In the MLP the matching gate and up rows are removed without compensation, and in attention the q rows of a removed head are removed without compensation; only the surviving columns of the output matrix are corrected by Equation 3.6. This is the group-structured form of OBS: the error of a removed group is absorbed by the output columns the block actually writes."



### 3.4.4 Operator B: Whitened SVD

#### Paragraph

- [x] ported to docx

**Change:** Storage split rewritten: now gives both the source method's balanced form (U_r Sigma_r^1/2, Sigma_r^1/2 V_r^T S^-1) and this build's form (A = U_r Sigma_r, B = V_r^T S^-1), with "the split changes conditioning, not the approximation".

**Before**

The split of Σ between the two stored factors is a storage convention rather than part of the method: any split whose product is Σ yields the same matrix, and this chapter states the one the build stores, in which A carries Σ and B carries the whitening inverse. Both factors are stored in bfloat16 and the factorization is computed in float64.

**After**

The split of Σ between the two stored factors is a storage convention rather than part of the method: the source method stores the balanced form UrΣr1/2 and Σr1/2VrTS-1, and this build stores A = UrΣr and B = VrTS-1, which reconstructs the same matrix at every rank; the split therefore changes conditioning, not the approximation. Both factors are stored in bfloat16 and the factorization is computed in float64.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "split" => "source"
- `replace` "whose" => "method"
- `replace` "product" => "stores"
- `replace` "yields" => "form UrΣr1/2 and Σr1/2VrTS-1, and this build stores A = UrΣr and B = VrTS-1, which reconstructs"
- `replace` "matrix," => "matrix"
- `replace` "chapter states" => "rank;"
- `replace` "one" => "split therefore changes conditioning, not"
- `replace` "build stores, in which A carries Σ and B carries the whitening inverse." => "approximation."

#### Paragraph

- [ ] ported to docx

**Change:** Weakened claim: "Both operators are therefore used in their strongest training-free form" -> "Each operator is used in its source method's strongest training-free form", with OBS greediness recorded as a limitation (Section 3.7).

**Before**

No sequential parameter update and no low-rank adaptation are applied. This is not a weakened variant: with identity output curvature the whitened basis already diagonalizes the objective, so the training-free singular-value correction of Safari and Hutter (2026) is identically zero here. Both operators are therefore used in their strongest training-free form under the shared objective.

**After**

No sequential parameter update and no low-rank adaptation are applied. This is not a weakened variant: with identity output curvature the whitened basis already diagonalizes the objective, so the training-free singular-value correction of Safari and Hutter (2026) is identically zero here. Each operator is used in its source method's strongest training-free form under this objective: the truncated whitened decomposition is optimal for the shared layer-wise loss, while the OBS mask is greedy (Section 3.4.3), which Section 3.7 records as a limitation.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "operators" => "operator"
- `replace` "are therefore" => "is"
- `replace` "their" => "its source method's"
- `insert` "" => "this objective: the truncated whitened decomposition is optimal for"
- `replace` "objective." => "layer-wise loss, while the OBS mask is greedy (Section 3.4.3), which Section 3.7 records as a limitation."



### 3.4.5 The Cost-Matched Ladder

#### Paragraph

- [x] ported to docx

**Change:** New quantitative paragraph: MLP blocks carry 87.7% of block MACs, one MLP rung is 0.2612 whole-model points vs 0.0232 per attention head, and the reachable attention share at 20% is 4.25-17.17% (dense 12.31%) from a 24-generation cross-type probe.

**Before**

The largest reachable reduction exceeds the 30% budget in both geometries, so no budget sits at the edge of the ladder, and each of the three budgets can be reached by concentrating depth on some blocks rather than by placing every block at the deepest rung.

**After**

The largest reachable reduction exceeds the 30% budget in both geometries, so no budget sits at the edge of the ladder, and each of the three budgets can be reached by concentrating depth on some blocks rather than by placing every block at the deepest rung. The two block types do not have equal allocation freedom, and that bounds how far the split can move: MLP blocks carry 87.7% of the block MACs, so one MLP rung step is 0.2612 points of the whole model while one attention head is 0.0232 points. On the 20% budget the reachable attention share of the target-block MACs was measured at 4.25–17.17% (dense 12.31%) by a 24-generation cross-type probe, so the split is searched but within that range, and every result reports it.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "The two block types do not have equal allocation freedom, and that bounds how far the split can move: MLP blocks carry 87.7% of the block MACs, so one MLP rung step is 0.2612 points of the whole model while one attention head is 0.0232 points. On the 20% budget the reachable attention share of the target-block MACs was measured at 4.25–17.17% (dense 12.31%) by a 24-generation cross-type probe, so the split is searched but within that range, and every result reports it."



### 3.5.3 Staged Fitness Schedule

#### Paragraph

- [x] ported to docx

**Change:** One-rung KL figure corrected 0.0015 -> 0.0014; provenance of the 80/93/100% ranking added (16/64/128 windows of 512 tokens; the production screening stage reaches the same 8,192 tokens as 32 windows of 256).

**Before**

A one-rung change typically moves the KL by about 0.0015 nats per token, which a single 8,192-token sample ranks correctly only about 80% of the time. Measuring every child on a large sample would make the search unaffordable, so the fitness is staged, following the multi-fidelity selection of Sieberling et al. (2024) and Tang et al. (2025), who grow the token count as candidates are eliminated: all λ children are screened on 8,192 tokens (32 windows at 256-token context); the best four are re-scored on 32,768 tokens (the same windows at 512-token context); and the best of those is compared with the parent on 65,536 tokens of a disjoint finalist block. The stage sizes are this study's, set from pilot measurements. On the 0.5B model, these three fidelities rank a one-rung change correctly 80%, 93%, and 100% of the time. The parent-versus-finalist decision is therefore made on data the screening stage never saw.

**After**

A one-rung change typically moves the KL by about 0.0014 nats per token, which a single 8,192-token sample ranks correctly only about 80% of the time. Measuring every child on a large sample would make the search unaffordable, so the fitness is staged, following the multi-fidelity selection of Sieberling et al. (2024) and Tang et al. (2025), who grow the token count as candidates are eliminated: all λ children are screened on 8,192 tokens (32 windows at 256-token context); the best four are re-scored on 32,768 tokens (the same windows at 512-token context); and the best of those is compared with the parent on 65,536 tokens of a disjoint finalist block. The stage sizes are this study's, set from pilot measurements. On the 0.5B model, these three fidelities rank a one-rung change correctly 80%, 93%, and 100% of the time (measured as 16, 64, and 128 windows of 512 tokens; the production screening stage reaches the same 8,192 tokens as 32 windows of 256). The parent-versus-finalist decision is therefore made on data the screening stage never saw.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "0.0015" => "0.0014"
- `replace` "time." => "time (measured as 16, 64, and 128 windows of 512 tokens; the production screening stage reaches the same 8,192 tokens as 32 windows of 256)."



### 3.5.4 Initialization, Mutation, and Selection

#### Paragraph

- [x] ported to docx

**Change:** New sentence: the 200-generation cap binds (best fitness still falling at the cap on every recorded 200-generation run), so the cap is a cost limit and no convergence claim is made.

**Before**

Selection. Elitist (1+λ): the finalist replaces the parent only if its final-stage fitness is strictly lower by more than 10−12; otherwise the parent survives, so the search does not drift along flat regions. Every evaluated allocation is cached by its gene vector, so it is never evaluated twice at the same fidelity. The run stops after 200 generations, or earlier if 40 consecutive generations bring no improvement. The 40-generation rule only caps cost; it is not evidence of convergence, and convergence is judged from the fitness curve each run records. Algorithm 2 gives the full procedure, and Table 3.6 lists every setting with its basis.

**After**

Selection. Elitist (1+λ): the finalist replaces the parent only if its final-stage fitness is strictly lower by more than 10−12; otherwise the parent survives, so the search does not drift along flat regions. Every evaluated allocation is cached by its gene vector, so it is never evaluated twice at the same fidelity. The run stops after 200 generations, or earlier if 40 consecutive generations bring no improvement. The 40-generation rule only caps cost; it is not evidence of convergence, and convergence is judged from the fitness curve each run records. Algorithm 2 gives the full procedure, and Table 3.6 lists every setting with its basis. The 200-generation cap binds: on every 200-generation run recorded so far the best fitness was still falling at the cap, so the cap is reported as a cost limit and no claim of convergence is made.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "The 200-generation cap binds: on every 200-generation run recorded so far the best fitness was still falling at the cap, so the cap is reported as a cost limit and no claim of convergence is made."


#### Table block

- [x] ported to docx

**Change:** Table 3.6 basis cells revised: the offspring count is attributed to EvoPress's lightweight setting (its main configuration uses 64, Table 6) and fixed rather than tuned; the generation count becomes "cost cap that binds ... no convergence claim"; the mutation counts become "declared settings, not tuned; realised counts reported per run".

- **cell 3 of row 3**  
  before: Sieberling et al. (2024); Tang et al. (2025)  
  after: EvoPress's lightweight setting (its main configuration uses 64 offspring and it ablates the count, Table 6); fixed here, not tuned
- **cell 3 of row 4**  
  before: Cost cap; a convergence curve is reported per run  
  after: Cost cap that binds; every fitness curve is reported, and no convergence claim is made
- **cell 3 of row 6**  
  before: Sieberling et al. (2024); the count per child is this study's  
  after: Declared settings, not tuned; the realised counts are reported per run
- **cell 3 of row 7**  
  before: Declared settings, reported per run  
  after: Declared settings, not tuned; the realised counts are reported per run

#### Paragraph

- [x] ported to docx

**Change:** New sentence: comparability across arms holds only within one commit, because every record now carries the code revision that produced it.

**Before**

Run record. Every run writes one structured record containing the configuration, the database version, the seed, the budget and band, the realized MACs at whole-model and block level, the per-block allocation, the attention/MLP split at the start and at the end of the run, the counts of each mutation type, the fitness history, wall-clock times, peak memory, and the test metrics. The engine is executed from the command line rather than from an interactive session, so that runs are unattended and reproducible from the seed, the configuration, and the database version.

**After**

Run record. Every run writes one structured record containing the configuration, the database version, the seed, the budget and band, the realized MACs at whole-model and block level, the per-block allocation, the attention/MLP split at the start and at the end of the run, the counts of each mutation type, the fitness history, wall-clock times, peak memory, and the test metrics. The engine is executed from the command line rather than from an interactive session, so that runs are unattended and reproducible from the seed, the configuration, and the database version. Comparability across arms is therefore within one commit: every record carries the code revision that produced it, so a behaviour change that left the configuration hashes unchanged is visible in the record.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "Comparability across arms is therefore within one commit: every record carries the code revision that produced it, so a behaviour change that left the configuration hashes unchanged is visible in the record."



### 3.6.1 Conditions

#### Paragraph

- [x] ported to docx

**Change:** New sentences: the fixed-rule row is a shared-level allocation as well as an operator assignment, so hybrid-vs-fixed answers "does search improve on that assignment" while hybrid-vs-OBS-only is the pair that isolates the operator gene; SVD-only is supporting, not confirmatory, because the MLP ladder cannot be traversed by SVD at these ratios without a rank collapse.

**Before**

All conditions are restrictions of the same database and use the same band, splits, and evaluation protocol. The searching conditions also share the fitness schedule, λ, the number of generations, and the seeds; the constructed rows have no search, so the fitness schedule does not apply to them. No baseline gets a wider or narrower operator scope than the hybrid; the SVD-only search uses exactly the hybrid's SVD candidates.

**After**

All conditions are restrictions of the same database and use the same band, splits, and evaluation protocol. The searching conditions also share the fitness schedule, λ, the number of generations, and the seeds; the constructed rows have no search, so the fitness schedule does not apply to them. No baseline gets a wider or narrower operator scope than the hybrid; the SVD-only search uses exactly the hybrid's SVD candidates. The fixed-rule row is a shared-level allocation as well as an operator assignment, so the hybrid-versus-fixed-rule pair answers whether search improves on that assignment, not what the operator assignment alone is worth; the hybrid-versus-OBS-only pair is the one that isolates the operator gene at a searched allocation. The SVD-only search is supporting rather than confirmatory because the MLP ladder cannot be traversed by SVD at these ratios without a rank collapse, so the binding single-operator comparator is OBS-only.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "The fixed-rule row is a shared-level allocation as well as an operator assignment, so the hybrid-versus-fixed-rule pair answers whether search improves on that assignment, not what the operator assignment alone is worth; the hybrid-versus-OBS-only pair is the one that isolates the operator gene at a searched allocation. The SVD-only search is supporting rather than confirmatory because the MLP ladder cannot be traversed by SVD at these ratios without a rank collapse, so the binding single-operator comparator is OBS-only."


#### Table block

- [x] ported to docx

**Change:** Table 3.7, random-search row: "Same evaluations, no selection" -> "Same screening evaluations, no selection".

- **cell 4 of row 6**  
  before: Same evaluations, no selection  
  after: Same screening evaluations, no selection


#### Paragraph

- [x] ported to docx

**Change:** Random search paragraph rewritten: same candidate space, same starting allocation, same tokens per generation, but no selection steers it; the single best screening draw is escalated once through the higher fidelities; its selection cost is smaller; "a control for what the evaluation budget buys without selection, not a like-for-like search".

**Before**

Random search. Random search uses the same candidate space, initialization, fitness-evaluation budget, and evaluation schedule as the evolutionary conditions. However, it does not use fitness-based selection to guide subsequent exploration. It therefore serves as a control for evaluating the contribution of evolutionary selection beyond the computational budget allocated to search.

**After**

Random search. Random search draws from the same candidate space, starts from the same allocation, and is screened on the same tokens per generation as the evolutionary conditions, but no selection steers it: every child is scored at the screening fidelity and the single best screening draw is escalated once through the higher fidelities after the last generation, so its final number is measured under the same protocol as the arms it is compared with. Its selection therefore uses the screening fidelity only, and its selection cost is correspondingly smaller; it is a control for what the evaluation budget buys without selection, not a like-for-like search.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "uses" => "draws from"
- `replace` "initialization," => "starts"
- `replace` "fitness-evaluation" => "from"
- `replace` "budget," => "the same allocation,"
- `replace` "evaluation" => "is"
- `replace` "schedule" => "screened on the same tokens per generation"
- `replace` "conditions." => "conditions,"
- `replace` "However," => "but no selection steers it: every child is scored at the screening fidelity and the single best screening draw is escalated once through the higher fidelities after the last generation, so its final number is measured under the same protocol as the arms"
- `replace` "not" => "compared"
- `replace` "fitness-based" => "Its"
- `delete` "to guide subsequent exploration. It" => ""
- `replace` "serves" => "uses"
- `replace` "as" => "the screening fidelity only, and its selection cost is correspondingly smaller; it is"
- `replace` "evaluating" => "what"
- `replace` "contribution of evolutionary selection beyond the computational" => "evaluation"
- `replace` "allocated" => "buys"
- `replace` "to" => "without selection, not a like-for-like"



### 3.6.2 Experiments and Runs

#### Paragraph block: two paragraphs revised, one paragraph added

- [x] ported to docx

*(Experiment 3 gained a sentence that every operator map is reported next to the attention/MLP split it produced (per_type, init_per_type, attention_share_shift).)*

**Before (1)**

Experiment 1 (main comparison, RQ1). All conditions of Table 3.7 at 10%, 20%, and 30% whole-model budgets. Experiment 2 (allocation analysis, RQ2). For every hybrid run, the operator and rung of each block are tabulated by depth and block type, together with the attention/MLP split of the counted MACs at the start and at the end of the search and its shift; the final allocations are compared block by block with the fixed rule to show where the search agrees with it and where it departs. Experiment 3 (search effectiveness, RQ3). The hybrid is compared with the OBS-only and SVD-only searches, which differ from it only by the operator gene, and with random search; the fitness curve of every run is reported.

*(Run accounting re-timed and extended: 3.08 -> 3.12 h per 200-generation staged search on the current database and code revision; 111 -> ~112 h for the 36 0.5B searching runs; three 1.5B searches at ~9 h each, ~140 h total; caveat added that the per-run figure is one measured seed and the totals are indications, not measurements.)*

**Before (2)**

On Qwen2.5-0.5B, the four searching conditions run with three seeds at each budget (36 runs). The three constructed conditions are deterministic and therefore run once per budget (9 runs), for 45 compressed configurations plus the dense reference. The scale check adds the 20% budget on Qwen2.5-1.5B with one seed: the hybrid, OBS-only, and SVD-only searches plus the fixed rule, four configurations, 49 in total. Based on the measured runtime of a 200-generation staged search on Qwen2.5-0.5B (3.08 hours), the 36 planned searching runs are estimated to require approximately 111 hours on the target machine. This estimate provides an indication of the computational resources required for the experimental search procedure. The 1.5B search has not been profiled; scaling the measured 0.5B run by the ratio of counted MACs, about 3.1, gives roughly nine hours per run, which is an estimate and not a measurement.

**After (1)**

Experiment 1 (main comparison, RQ1). All conditions of Table 3.7 at 10%, 20%, and 30% whole-model budgets. Experiment 2 (allocation analysis, RQ2). For every hybrid run, the operator and rung of each block are tabulated by depth and block type, together with the attention/MLP split of the counted MACs at the start and at the end of the search and its shift; the final allocations are compared block by block with the fixed rule to show where the search agrees with it and where it departs. Experiment 3 (search effectiveness, RQ3). The hybrid is compared with the OBS-only and SVD-only searches, which differ from it only by the operator gene, and with random search; the fitness curve of every run is reported. Every operator map is reported next to the attention/MLP split it produced (per_type, init_per_type, attention_share_shift), because the reachable share range of Section 3.4.5 bounds how far the allocation can move.

**After (2)**

On Qwen2.5-0.5B, the four searching conditions run with three seeds at each budget (36 runs). The three constructed conditions are deterministic and therefore run once per budget (9 runs), for 45 compressed configurations plus the dense reference. The scale check adds the 20% budget on Qwen2.5-1.5B with one seed: the hybrid, OBS-only, and SVD-only searches plus the fixed rule, four configurations, 49 in total. Based on the measured runtime of a 200-generation staged search on Qwen2.5-0.5B (3.12 hours, re-timed on the current database and code revision), the 36 planned searching runs are estimated at approximately 112 hours on the target machine. The 1.5B scale check adds three searching runs at roughly nine hours each, so the total searching compute is about 140 hours. The per-run figure is a measurement on one seed; the totals are indications of what the grid will cost, not measurements of it.

**After (3)**

Power profile by budget. The paired standard error of a method-level gap on these 146 windows is about 0.0048 nats, so a two-sided 95% interval excludes zero only when the gap exceeds about 0.009 nats. The KL that a 0.05-point budget mismatch can manufacture, measured on the fitness split at each budget before the grid, is 0.0011 at 10%, 0.0020 at 20% and 0.0016 at 30% nats; these are the materiality floors of Section 3.6.5. At 10% a real operator effect is expected to sit near the interval's resolution, which is why the 10% cells are the hardest and why a null there is reported as not detected, never as equivalence.

The third "After" paragraph ("Power profile by budget": paired standard error 0.0048 nats on 146 windows, 95% interval excludes zero only above ~0.009 nats, materiality floors 0.0011 / 0.0020 / 0.0016 at 10/20/30%) is new in v2.



### 3.6.3 Budget Matching

#### Paragraph

- [x] ported to docx

**Change:** Margin stated on both ladders: "2.15 single-block query-head steps on this ladder" -> "on the 0.5B ladder and 1.96 on the 1.5B ladder".

**Before**

Matching is therefore enforced separately, against a common anchor: the target budget itself, 10.00, 20.00 or 30.00% of the whole model. Every compared arm must lie within 0.05 percentage points of that anchor (Equation 3.10), which is 2.15 single-block query-head steps on this ladder, so the margin is representable. Because the anchor is also the band's upper bound, a compared arm sits at the anchor or at most 0.05 points below it, and no arm may exceed the budget. Anchoring every arm at the same number, rather than matching each arm to the others, makes the rule independent of which arm is measured first and gives a transitive bound: a pair is compared only if both sides lie inside the margin of the same anchor.

**After**

Matching is therefore enforced separately, against a common anchor: the target budget itself, 10.00, 20.00 or 30.00% of the whole model. Every compared arm must lie within 0.05 percentage points of that anchor (Equation 3.10), which is 2.15 single-block query-head steps on the 0.5B ladder and 1.96 on the 1.5B ladder, so the margin is representable. Because the anchor is also the band's upper bound, a compared arm sits at the anchor or at most 0.05 points below it, and no arm may exceed the budget. Anchoring every arm at the same number, rather than matching each arm to the others, makes the rule independent of which arm is measured first and gives a transitive bound: a pair is compared only if both sides lie inside the margin of the same anchor.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "this" => "the 0.5B ladder and 1.96 on the 1.5B"


#### Paragraph

- [x] ported to docx

**Change:** Matching procedure rewritten: one deterministic adjustment -> a bounded sequence of at most K = 24 fitness-blind single-block rung moves (lowest block index, then the smaller move), never changing the operator restriction or leaving the band, no state revisited, every adjusted arm re-evaluated, every move recorded; new rationale added (the margin is 0.05 of the 0.50-point band, so an unadjusted arm lands inside it by chance about one time in ten).

**Before**

Matching is applied in a fixed order. An arm that already satisfies the margin is left unadjusted. Otherwise one deterministic, legal, fitness-blind adjustment is allowed inside the same arm and the same operator restriction: a single-block rung move, lowest block index first, chosen by distance in cost to the anchor. No adjustment is ever chosen by KL, no second search is run to find one, and any adjusted configuration is re-evaluated under the full protocol before it enters a table. If no legal configuration lands inside the margin, the comparison is reported as unmatched and no comparative claim is drawn from it. Each compared pair records its target, anchor, both realized reductions, both residuals from the anchor, whether the margin holds, and any adjustment made.

**After**

Matching is applied in a fixed order. An arm that already satisfies the margin is left unadjusted. Otherwise it is brought toward the anchor by a bounded sequence of at most K = 24 deterministic, legal, fitness-blind single-block rung moves, each chosen by cost distance to the anchor (lowest block index first, then the smaller move), never changing the arm's operator restriction and never leaving the feasibility band; no state is revisited, no move is chosen by KL, and no second search is run. Every adjusted configuration is re-evaluated under the full protocol before it enters a table. If no sequence of at most K moves lands inside the margin, the comparison is reported as unmatched and no comparative claim is drawn from it. Each compared pair records its target, anchor, both realized reductions, both residuals from the anchor, every move made, whether the margin holds, and any adjustment. The margin is 2.15 single-block query-head steps at 0.5B and 1.96 at 1.5B and occupies 0.05 of the 0.50-point band, so an unadjusted arm lands inside it by chance about one time in ten; the adjustment is the rule that makes the comparison systematic rather than lucky.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "one" => "it is brought toward the anchor by a bounded sequence of at most K = 24"
- `delete` "adjustment is allowed inside the same arm and the same operator restriction: a" => ""
- `replace` "move," => "moves,"
- `replace` "lowest" => "each chosen by cost distance to the anchor (lowest"
- `replace` "chosen by distance in cost to" => "then"
- `replace` "anchor." => "smaller"
- `replace` "adjustment" => "never changing the arm's operator restriction and never leaving the feasibility band; no state"
- `replace` "ever" => "revisited, no move is"
- `replace` "to find one, and any" => "Every"
- `replace` "legal" => "sequence"
- `replace` "configuration" => "of at most K moves"
- `insert` "" => "every move made,"
- `insert` "" => "adjustment. The margin is 2.15 single-block query-head steps at 0.5B and 1.96 at 1.5B and occupies 0.05 of the 0.50-point band, so an unadjusted arm lands inside it by chance about one time in ten; the"
- `replace` "made." => "is the rule that makes the comparison systematic rather than lucky."



### 3.6.4 Metrics

#### Table block

- [x] ported to docx

**Change:** Table 3.8 resource-metric cell: "Wall-clock time and peak GPU and host memory for building, searching, and evaluating" -> "recorded with each search run".

- **cell 2 of row 10**  
  before: Wall-clock time and peak GPU and host memory for building, searching, and evaluating  
  after: Wall-clock time and peak GPU and host memory recorded with each search run



### 3.6.5 Statistical Analysis and Decision Rule

#### Paragraph

- [x] ported to docx

**Change:** Attribution of the confirmatory pair changed: "the two comparisons named by the falsification condition" -> "the two confirmatory comparisons this study declares in advance (Section 3.6.5)".

**Before**

The statistical analysis determines whether EvoHybrid achieves better compression-quality trade-offs than the single-operator and fixed-rule alternatives at matched counted-MAC budgets. The primary metric is held-out test KL divergence to the dense model, with lower values indicating better preservation of the dense model's output distribution. The confirmatory comparisons are EvoHybrid against the fixed attention-SVD/MLP-OBS assignment and EvoHybrid against the OBS-only search, the two comparisons named by the falsification condition. The SVD-only search, the two uniform allocations, and random search are reported as supporting comparisons: they establish what searching within one operator family and what budget-respecting allocation achieve, and they do not carry the confirmatory claim.

**After**

The statistical analysis determines whether EvoHybrid achieves better compression-quality trade-offs than the single-operator and fixed-rule alternatives at matched counted-MAC budgets. The primary metric is held-out test KL divergence to the dense model, with lower values indicating better preservation of the dense model's output distribution. The confirmatory comparisons are EvoHybrid against the fixed attention-SVD/MLP-OBS assignment and EvoHybrid against the OBS-only search, the two confirmatory comparisons this study declares in advance (Section 3.6.5). The SVD-only search, the two uniform allocations, and random search are reported as supporting comparisons: they establish what searching within one operator family and what budget-respecting allocation achieve, and they do not carry the confirmatory claim.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "confirmatory"
- `replace` "the" => "declares"
- `replace` "falsification" => "in"
- `replace` "condition." => "advance (Section 3.6.5)."


#### Paragraph

- [x] ported to docx

**Change:** New sentence: the paired standard error and the correlation between the two arms' per-window KL are reported with every pair.

**Before**

A negative value means that EvoHybrid is closer to the dense model than the comparator; a positive value favours the comparator. Because every window contributes the same 2,047 scored positions to both KL and perplexity, the mean of the per-window differences and the token-weighted difference coincide. Pairing removes the window difficulty common to any two models, which a comparison of absolute KL values would not; the estimate describes the difference between the evaluated allocations on the held-out test stream.

**After**

A negative value means that EvoHybrid is closer to the dense model than the comparator; a positive value favours the comparator. Because every window contributes the same 2,047 scored positions to both KL and perplexity, the mean of the per-window differences and the token-weighted difference coincide. Pairing removes the window difficulty common to any two models, which a comparison of absolute KL values would not; the estimate describes the difference between the evaluated allocations on the held-out test stream. The paired standard error and the correlation between the two arms' per-window KL are reported with every pair, because the size of the pairing gain depends on how similar the two allocations are.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "The paired standard error and the correlation between the two arms' per-window KL are reported with every pair, because the size of the pairing gain depends on how similar the two allocations are."

#### Paragraph

- [x] ported to docx

**Change:** Block-bootstrap basis changed from "the calibration data examined for this design" to the held-out stream; added that block length ten inflates the paired standard error about 1.6x; sensitivity lengths changed from five/twenty to five/ten (twenty leaves only seven circular blocks on 146 windows).

**Before**

Interval estimation. Uncertainty in the paired difference is estimated with a circular paired moving-block bootstrap over test windows (Efron & Tibshirani, 1993; Künsch, 1989). Consecutive windows are segments of one continuous stream and are not independent observations: in the calibration data examined for this design the lag-1 autocorrelation of per-window KL is about 0.5, and the dependence is exhausted within three windows. A block length of ten consecutive windows is adopted, with 10,000 resamples; the same resampled window indices are applied to both models so that pairing is preserved, and the 95% percentile interval of the mean difference is reported. Intervals at block lengths of five and twenty windows are reported as a sensitivity check, and the dependence characteristics are re-verified on the final data. The paired interval is the only interval reported for an arm comparison.

**After**

Interval estimation. Uncertainty in the paired difference is estimated with a circular paired moving-block bootstrap over test windows (Efron & Tibshirani, 1993; Künsch, 1989). Consecutive windows are segments of one continuous stream and are not independent observations: on the held-out stream the lag-1 autocorrelation of per-window KL is about 0.5, most of the dependence is captured within three windows, and a block length of ten still inflates the paired standard error of a method-level gap by about 1.6 relative to the independent case. A block length of ten consecutive windows is adopted, with 10,000 resamples; the same resampled window indices are applied to both models so that pairing is preserved, and the 95% percentile interval of the mean difference is reported. Intervals at block lengths of five and ten windows are reported as a sensitivity check (a length of twenty leaves only seven circular blocks on 146 windows, so it is not informative); the dependence characteristics are re-verified on the final data. The paired interval is the only interval reported for an arm comparison.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "calibration" => "held-out"
- `replace` "data examined for this design" => "stream"
- `replace` "and" => "most of"
- `replace` "exhausted" => "captured"
- `replace` "windows." => "windows, and a block length of ten still inflates the paired standard error of a method-level gap by about 1.6 relative to the independent case."
- `replace` "check," => "check"
- `replace` "and" => "(a length of twenty leaves only seven circular blocks on 146 windows, so it is not informative);"


#### Paragraph

- [x] ported to docx

**Change:** Decision rule rewritten: "practical significance against a smallest effect of interest" replaced by a materiality floor (the KL the 0.05-point margin can itself manufacture, measured on the fitness split before the grid) plus an explicit three-part ladder (per-seed interval, seed-mean beyond the floor, sign agreement in all seeds and the mean); added that a 2-SE real effect is detected in all three seeds only about 14% of the time, so a null is "not detected", not equivalence.

**Before**

Decision rule. Statistical evidence of improvement requires the paired 95% interval to lie entirely below zero. Because the search is stochastic, the improvement must also survive search variability: the interval must lie entirely below zero for each of the three seeds, not merely give a negative point estimate. A cell in which the seeds disagree in sign is reported as allocation-dependent rather than as a win, and a cell whose interval includes zero is reported as no detected difference. Practical significance is assessed against a smallest effect of interest, defined as the KL difference that the 0.05-point matching margin of Section 3.6.3 can itself manufacture; it is measured from calibration data at each budget before the grid is run, so that the threshold is fixed by a pre-declared rule rather than chosen after inspection. A constructed comparator is evaluated once and compared with each hybrid seed, because it is a fixed rule rather than a search.

**After**

Decision rule. Statistical evidence of improvement requires the paired 95% interval to lie entirely below zero. Because the search is stochastic, the improvement must also survive search variability: the interval must lie entirely below zero for each of the three seeds, not merely give a negative point estimate. A cell in which the seeds disagree in sign is reported as allocation-dependent rather than as a win, and a cell whose interval includes zero is reported as no detected difference. A difference is material when the seed-mean difference is more negative than a materiality floor: an effect no larger than the KL the 0.05-point matching margin of Section 3.6.3 can manufacture (measured at each budget on the fitness split before the grid) is reported as detected but not attributable to the operator, because a budget mismatch of that size can produce it. The floor is a bound on what may be claimed, not a claim about practical importance; the effect sizes at which each budget could plausibly separate these operators are discussed in Section 3.6.2. The three-part ladder is therefore: (i) the paired interval excludes zero for each seed; (ii) the seed-mean difference is more negative than minus the floor; (iii) the sign agrees in all three seeds and in the mean. A constructed comparator is evaluated once and compared with each hybrid seed, because it is a fixed rule rather than a search. The all-seeds conjunction is conservative: a real effect of two standard errors is detected in all three seeds about 14% of the time, so a cell that fails to reject does not establish that the two operators are equivalent.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `replace` "Practical" => "A"
- `replace` "significance" => "difference"
- `replace` "assessed" => "material"
- `replace` "against" => "when the seed-mean difference is more negative than"
- `replace` "smallest" => "materiality floor: an"
- `replace` "interest," => "larger"
- `replace` "defined as" => "than"
- `delete` "difference that" => ""
- `replace` "itself" => "manufacture"
- `replace` "manufacture; it is measured from calibration data" => "(measured"
- `insert` "" => "on the fitness split"
- `replace` "run," => "reported"
- `replace` "so" => "as detected but not attributable to the operator, because a budget mismatch of"
- `replace` "threshold" => "can produce it. The floor"
- `replace` "by" => "bound on what may be claimed, not"
- `replace` "pre-declared" => "claim"
- `replace` "rather" => "practical importance; the effect sizes at which each budget could plausibly separate these operators are discussed in Section 3.6.2. The three-part ladder is therefore: (i) the paired interval excludes zero for each seed; (ii) the seed-mean difference is more negative"
- `replace` "chosen" => "minus"
- `replace` "inspection." => "floor; (iii) the sign agrees in all three seeds and in the mean."
- `insert` "" => "The all-seeds conjunction is conservative: a real effect of two standard errors is detected in all three seeds about 14% of the time, so a cell that fails to reject does not establish that the two operators are equivalent."

#### Paragraph

- [x] ported to docx

**Change:** New closing sentence: the negative outcome is declared in advance (the RQ is answered negatively if no budget wins against both confirmatory comparators).

**Before**

The confirmatory comparisons are made at the three adopted whole-model targets of 10%, 20%, and 30%, under the matching rule of Section 3.6.3: a pair that cannot be brought inside the 0.05-point margin is reported unmatched and is not interpreted as a matched-budget comparison. Within a budget the claim is an intersection, since EvoHybrid must beat both confirmatory comparators, and each cell additionally requires the agreement of three seeds, so no further multiplicity correction is applied within a budget. A statement that spans budgets, such as a claim that EvoHybrid beats a comparator at some budget, carries a Holm adjustment across the three budgets and is always accompanied by the results at all three. Results are reported for every budget and every seed, including the cases in which EvoHybrid does not outperform a comparator.

**After**

The confirmatory comparisons are made at the three adopted whole-model targets of 10%, 20%, and 30%, under the matching rule of Section 3.6.3: a pair that cannot be brought inside the 0.05-point margin is reported unmatched and is not interpreted as a matched-budget comparison. Within a budget the claim is an intersection, since EvoHybrid must beat both confirmatory comparators, and each cell additionally requires the agreement of three seeds, so no further multiplicity correction is applied within a budget. A statement that spans budgets, such as a claim that EvoHybrid beats a comparator at some budget, carries a Holm adjustment across the three budgets and is always accompanied by the results at all three. Results are reported for every budget and every seed, including the cases in which EvoHybrid does not outperform a comparator. This study declares its negative outcome in advance: the research question is answered negatively if no budget yields a win against both confirmatory comparators under the rule above.

Word-level fragments (`replace` = old text replaced by new, `insert` = new text only, `delete` = old text dropped):

- `insert` "" => "This study declares its negative outcome in advance: the research question is answered negatively if no budget yields a win against both confirmatory comparators under the rule above."



### 3.7 Ethical Considerations and Limitations

#### Table block

- [x] ported to docx

**Change:** Table 3.9 (limitations): four rows added, three cells revised - see the table block.

- **cell 2 of row 8**  
  before: Realized MACs are reported next to every target, and comparisons require the 0.05-point match of Section 3.6.3  
  after: Realized MACs are reported next to every target, and comparisons require the 0.05-point match of Section 3.6.3; the band admits, the margin compares, and they are different rules
- **cell 2 of row 11**  
  before: Matching is 0.05 points at the target; when nothing lands inside the margin the pair is reported unmatched, and interpolated values are labelled estimates  
  after: The margin occupies 0.05 of the 0.50-point band, so an unadjusted arm lands inside it by chance about one time in ten; unmatched cells are listed with the grid and carry no comparative claim
- **cell 2 of row 16**  
  before: Chunked logits, cached or streamed teacher outputs, and staged fitness; peak memory is reported per phase  
  after: Chunked logits, cached or streamed teacher outputs, and staged fitness; peak memory is recorded in every run record
- **Row added:** The search is run to a cost cap, not to convergence | 200 generations is a cost cap; every fitness curve is reported, and no claim is made that the search converged
- **Row added:** The random control selects at the screening fidelity only | Stated in Section 3.6.1; its final number is measured at the full test protocol
- **Row added:** Three seeds bound spread, not power | The all-seeds conjunction's power cost is stated in Section 3.6.5, and a null is reported as not detected, not as equivalence
- **Row added:** Attention compression is priced below its executed cost | Stated in Section 3.2.2; no speed-up is claimed, and the attention/MLP allocation is interpreted in the counted currency



### References Cited in This Chapter

- **Entry removed:** Friedman, M. (1937). The use of ranks to avoid the assumption of normality implicit in the analysis of variance. Journal of the American Statistical Association, 32(200), 675–701.

- **Entry added:** Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. The Annals of Statistics, 17(3), 1217–1241.

---

### Flags found while diffing

1. **§3.2.3, band paragraph — half-fixed.** The label was corrected from "two-sided" to "one-sided" and Equation 3.3 was spelled out ("more compression by at most δ, never less"), but the next sentence was left as it was: *"the lower bound prevents a condition from winning on quality simply by compressing less than its target."* Under Eq. 3.3 (`Mmax − δM ≤ L + Σᵢ Mᵢ(gᵢ) ≤ Mmax`) no allocation can compress less than the target — the upper bound does that. The lower bound caps *extra* compression, i.e. it stops an arm from buying quality with headroom below the ceiling. As written the sentence contradicts the wording it was just given.

2. **§3.6.5, confirmatory-pair paragraph — self-reference.** It now reads "the two confirmatory comparisons this study declares in advance (Section 3.6.5)", and the paragraph sits inside §3.6.5. Drop the cross-reference or point at the sub-rule that carries the declaration.

3. **Two comments were orphaned by the rewrite.** v1 had 15 comments, all anchored; v2 keeps all 15 in `word/comments.xml` but `word/document.xml` references only 13. Comment **id 1** (on the old §3.3.2 prefix paragraph) and **id 10** (on the old "On Qwen2.5-0.5B, the four searching conditions…" paragraph) lost their anchors when those paragraphs were replaced, so they will not show in Word while still travelling inside the file. Delete or re-anchor before the file is shared.

4. **Five live comments now sit on rewritten text.** Ids 3 and 4 (calibration criterion), 6 and 7 (one-rung KL / stage sizes) and 9 (selection) are still anchored, but the paragraphs they annotate changed in this revision. Several of those notes look addressed by the new text ("not sure how to frame basis for this" → the 3 % bound is now attributed to SVD-LLM; "these percentages describe how frequently the evaluation correctly identifies the better candidate" → the 16/64/128 × 512 decomposition was added); they need a read-and-resolve pass rather than being treated as open.

5. **Reference repairs verified.** In v1, Friedman (1937) had no in-text citation anywhere (entry only) and is removed in v2 — correct. Künsch (1989) *was* cited in the interval paragraph in v1 with no entry, and v2 adds the entry — correct. The other 24 entries were not re-audited against the body.

6. **The remediation report's own count of Table 3.9 is slightly off.** `docs/audit/chapter3/chapter3_remediation_report_2026-12-14.md` says Table 3.9 is "21 rows (4 new, 2 amended)" and, earlier, "five Table 3.9 rows added". Measured here: 17 → 21 rows, so **4 added** and **3 amended** (the ladder/band row, the unmatched-arms row, the 8 GB row). The chapter is fine; the working report's count should be corrected.

7. **Numbers spot-checked, and they hold.** One MLP rung = 1,290,240 MACs per token = 0.2612 points of the 493,961,216 whole model; one query head = 114,688 = 0.0232 points; a head's credited share of its executed saving at 2,048 context = 114,688 / (114,688 + 262,144) = 30.4 %, as §3.2.2 now states; 0.05 points = 2.15 head steps at 0.5B and 1.96 at 1.5B, as §3.6.3 now states. The reachable-share range traces to `docs/audit/probes/out/probe_20_cross_type_split.json` and the re-timed 3.12 h to `outputs/results/f61_staged_retimed_t020_s0.json`.

### What did not change

Front matter and title page, all 34 headings and the section numbering, the two algorithm listings, and every equation paragraph except 3.4 (which is retyped with identical content). Table 3.1 changed in one cell; Tables 3.2, 3.3, 3.4 and 3.5 are untouched in full (geometry/MACs, target conversions, data splits, ladders). Table 3.6 and 3.7 and 3.8 changed only in the cells listed; Table 3.9 gained four rows. No figure, caption, header, footer or footnote changed, and the budget/geometry arithmetic of §3.2 and §3.4.5 is untouched.
