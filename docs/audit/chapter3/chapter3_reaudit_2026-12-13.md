# Chapter 3 re-audit — after the 2026-12-13 decisions (F6, C68, C69, C80, B09)

**Date:** 2026-12-13 (evening) · **Supersedes the status columns of**
`chapter3_methodology_audit_2026-12-13.md`, which was written before F6 landed.
**Chapter 3 file:** `docs/misc/CSC198_Methodology_v2.docx`, unchanged since 13:20 — this is a re-audit
against a **new decision state**, not a new draft. Every correction still has to be applied to the chapter.
**Commits reviewed:** `bd8b892` (F6), `80cff7c` (C68), `733f66c`/`25dcc43` (42→45), `8a5b777` (G4/A06b),
`5596965` (adviser pack), `7399737` (6.4 deferred), `d5bda8f` (diag split retired, B09 withdrawn).

**Amended 2026-12-13 (evening).** Two things changed after this re-audit was written:
1. **N2 and N3 are fixed** in the register, the freeze gate and the adviser pack (see §III, marked *Fixed*).
2. **The chapter's omissions are intentional**, per `docs/misc/methodology_v2_working_report.md` §1 and §7:
   the draft was written to "skip ablations and extensions" and to "skip legitimately open items". Ablations
   (A01/A02/A06/A06b), latency/throughput (V09) and SmolLM (S03) were **excluded by instruction**, not
   forgotten. §IV is corrected accordingly: those are now recorded as scope decisions to be declared in the
   register, not as defects to be fixed in the chapter.

---

## I. Verdict

**Better than it was, in a different place than before.** The four decisions that the first audit called
"chapter ahead of the artefacts" are now real: the ladder is applied and enforced by `validate_config`, the
budget string is one string in four documents, 40 % is decided rather than implied, and C68 is asserted at
build start. Chapter 3's §3.4.5 / Table 3.5 are now *true of the configs*.

But today's decisions also **invalidated one section of Chapter 3 outright**: the diagnostic split was
retired (`C80`, commit `d5bda8f`, 20:07), and Chapter 3 is built on four splits — in the section
introduction, in Table 3.1, in Table 3.4, in §3.3.1 and in §3.4.6. That is now a contradiction with
`CONTRACT` §III.C, `AGENTS.md` working rule 1, and register rows C80/C72/C77 — not a stale build.

**Second-order damage:** the adviser pack and the rebuild plan were written 80 minutes *before* the split
was retired, so they still schedule "D10: document `diag` as the fourth split; `n_diag` 16 → 32" into the
v4 rebuild. Following the pack as written would rebuild a database containing a split the register has
already deleted.

**Status counts:** 11 first-audit findings resolved · 9 new inconsistencies (1 critical, 3 high) ·
10 Chapter 3 defects unchanged · 8 adviser items · 3 experiment items.

---

## II. Resolved since the first audit

| # | First-audit finding | What closed it | Now |
|---|---|---|---|
| 1 | Ladder values in §3.4.5/Table 3.5 described an unbuilt artefact | `bd8b892`: seven-step ladder in both configs, derived `min_kept_channels`, `min_kept_heads = kv_heads`, validation asserts uniform steps and derived floors | **RESOLVED** — recomputed: 480/896, deepest 3360/6272, keeping 1504/2688, envelopes 50.57 % / 59.56 %. Chapter 3's table is correct |
| 2 | 40 % dropped with no reason (M07/C69/C62) | C69 decided 2026-12-13; `CONTRACT` §III.A amended with the reason; AGENTS.md amended | **RESOLVED** — and my first-audit reason was **wrong**: I compared 55.22 % *block* reduction against a 50.57 % *whole-model* envelope. 40 % is reachable; it was dropped because it consumes ~86 % of the MLP ladder depth. C69's wording is right, mine was not |
| 3 | One budget string missing | `CONTRACT` §III.A, AGENTS.md, Ch. 3, both configs now all say 10/20/30 | **RESOLVED** (M07 text); signature outstanding |
| 4 | B10: 42 vs 45 | Recount applied in register, Ch. 3 and audits: 45 = 36 searching + 9 static; 21 at 1.5B; 66 total | **RESOLVED** on the count (the cost line is a new problem — N4) |
| 5 | C68 assertion absent | `contract.require_exact_attention_pairing` at build start | **RESOLVED** |
| 6 | B09 DP baseline "MISSING" from Ch. 3 | Withdrawn as outside the research question; AGENTS.md updated | **RESOLVED** — Ch. 3's absence is now correct |
| 7 | A06b independent-rank ablation absent | Archived as optional, not run; G4 moved to the board's Archive | **RESOLVED** — absence is correct |
| 8 | D13/G6 still "Needs experiment" | Closed 2026-12-13; Ch. 3 §3.3.3 already reports the 512 vs 2,048 matched-token comparison | **RESOLVED** in Ch. 3; register row cleaned |
| 9 | E14/D05/F3 "Needs experiment" | F3 closed by 6.1; Ch. 3's staged schedule (16 @ 8,192 → 4 @ 32,768 → 1 @ 65,536, disjoint block B) matches the adopted rule | **RESOLVED in substance**, still stale in two files (N3) |
| 10 | The chapter described a database that did not exist | The rebuild is now the only outstanding artefact step, tracked as a board card | **DOWNGRADED** to a rebuild task, not a decision |
| 11 | R09's "5×10⁻⁵ of a block" typo | Not fixed | **STILL OPEN** (trivial; 6,528/13,074,432 = 4.99×10⁻⁴) |

---

## III. New issues created by today's decisions

### N1 — CRITICAL · Chapter 3 still describes four splits; the fourth was retired

`C80` (commit `d5bda8f`) retires the diagnostic split: three splits (`cov`, `fitness`, `test`), and the
executed block-output error is measured **in-sample** on the first 16 windows of `cov`. `CONTRACT` §III.C
now says "no fourth role may be introduced without a re-proposal"; `AGENTS.md` working rule 1 says "exactly
three splits".

Chapter 3 says the opposite in five places:

| Location | Current text | Required change |
|---|---|---|
| §3.1 introduction | "Section 3.3 prepares the four disjoint data splits" | "the three disjoint data splits" |
| Table 3.1, objective 2 | "build disjoint calibration, diagnostic, search-fitness, and test splits"; check "Four disjoint, seeded, recorded splits" | drop `diagnostic`; "Three disjoint … splits" |
| Table 3.4 | row "Diagnostic — train, 32 windows × 512 — 16,384 — executed block-output error … never read by the search" | **delete the row** |
| §3.3.1 | "assigned to the calibration, diagnostic, and search-fitness splits" | "calibration and search-fitness" |
| §3.4.6 | "the executed block-output error measured on the diagnostic split" | "measured on the first 16 calibration windows, so it is in-sample with respect to the covariance that built the candidate" |

This is worse than a stale number: the chapter currently claims the local diagnostic is **out-of-sample**,
which is the one thing C80/C72/C77 exist to prevent. A reader would believe the block error is measured on
data the covariance never saw.

### N2 — HIGH · The adviser pack and the v4 rebuild plan are stale on D10 — **Fixed 2026-12-13**

The pack now reads: "v4 = F6 ladder + D02 (cov 256)"; the D10 row is gone from §3; the §6 log row is `D02`
only; and §5 carries the explicit note that the fourth split is not part of v4. The clause quoted below is
kept as the record of what was wrong.

`ADVISER_PACK.md` §3 (before the fix): "D10 — Document `diag` as the fourth split; `n_diag` 16 → 32 …
`CONTRACT` §III.F currently says three separate datasets; there are four, and the proxy already reads
`diag`." §5 (before the fix): "v4 = F6 ladder + D02 (cov 256) + D10 (diag 32)".

All three clauses were false: the split was retired, the proxy is retired (C73), and `n_diag` no longer
exists in the configs. A database built to the old plan would have carried a split the register had already
deleted.

### N3 — HIGH · Today's edits left the register internally contradictory — **Fixed 2026-12-13**

All six rows are corrected. What each now says:

| Row | Fixed to |
|---|---|
| E14 | `08_SEARCH.md`: **Supported** — F3 closed by 6.1, with the one-seed and pre-E11 qualifier; removed from the "not yet closed" table |
| D05 | removed from the "not yet closed" table (it was already *Supported*; the "blocking yes" was the bug) |
| D08 | `cov` / `fitness` / `test`, with the C80 retirement noted in the same row |
| D10 | **Retired** (superseded by C80) in `09_DATA_SPLITS`; removed from the open-row table and from the freeze gate's adviser list |
| M07 | **Decided (2026-12-13) — signature only** in the open-row table; the freeze snapshot no longer calls the string "moving" |
| 6.1 date | 2026-12-13 in the adviser pack and in the freeze gate's F3 row and §3 list |

Two related stale statements were fixed in the same pass, because they were the same defect: the freeze
gate's F3 row still said "running", and the register's closing "three things a reader should take away"
still said "four disjoint splits", "the ladder's values are not yet a rule" and "six blocking items".

The table below is kept as the record of what was wrong.

| Row | File | Said | Contradicted by |
|---|---|---|---|
| E14 | `08_SEARCH.md:24`, `0_DECISION_MATRIX.md:91` | "Needs experiment (6.1, running)" | F3 closed; `14_FREEZE_GATE` §1.1; `ADVISER_PACK` §0 ("closed 2026-12-12") |
| D05 | `0_DECISION_MATRIX.md:94` | "Supported … blocking **yes**" | Retired from the approval list; F3 closed |
| D08 | `09_DATA_SPLITS_AND_SAMPLING.md:20` | "`cov` / `diag` / `fitness` / `test`" | C80 (three splits) |
| D10 | `0_DECISION_MATRIX.md:96` | "Adviser-gated … `diag` is a fourth split" | C80 (retired, not adviser-gated) and `CONTRACT` §III.C |
| M07 | `0_DECISION_MATRIX.md:79` | "Proposed (adviser)" | `03_MAC_ACCOUNTING.md` M07 "Decided (2026-12-13)"; `CONTRACT` §VII |
| 6.1 date | `ADVISER_PACK.md:23` | "Closed **2026-12-12**" | `14_FREEZE_GATE` §1.1 "closed on 2026-12-13" |

The register is the freeze artefact; six rows disagreeing with themselves is what a panel reads first when
it asks "which version was frozen?".

### N4 — HIGH · The grid cost table contradicts itself by ~2×

`13_ENGINEERING_AND_REPRO.md` now prints, in the same table:

- "200-generation run, staged ≈3.4 h" (and exp. 6.1 measured **3.08 h**);
- "Full 45-run grid, staged **56.7 h** searching-only" → 56.7/36 = **1.58 h per searching run**.

Both cannot hold. Using the measured per-run cost: 36 × 3.08 = **110.9 h** for the 0.5B searching arms,
before the 1.5B arm. The 21.1 h flat-8K figure has the same problem (0.82 h/run measured ⇒ 29.5 h, not
21.1 h). Chapter 4's calendar and the "feasibility" paragraph will inherit whichever number is used, so this
should be reconciled before either is written. My first audit flagged the same gap; today's recount fixed
the run count but re-derived the cost from probe 17's per-evaluation model instead of the 6.1 measurement.

### N5 — HIGH · F5's test protocol is applied to 0.5B only

`configs/qwen05_probe.json`: `test_seq_len: 2048`, `n_test: 146` ✓.
`configs/qwen15_probe.json`: **no `test_seq_len`**, `n_test: 40`.
Chapter 3 says both models are evaluated on "the whole WikiText-2 test stream, 146 windows × 2,048". True for
one model. Either the 1.5B config gets the same pair or the chapter must not state it for both.

### N6 — MEDIUM · `n_cov` is still 128 in both configs

Chapter 3 says 256 windows (D02, Supported). The adviser pack schedules the change with the rebuild, which is
the right ordering — but until the rebuild runs, the chapter's calibration table describes a build that does
not exist. Not a contradiction to fix in prose; a checklist item for the rebuild card.

### N7 — MEDIUM · V09 has two incompatible statuses, and the pack does not ask

- `10_EVALUATION.md` V09: "**Adviser-gated** — scope".
- `0_DECISION_MATRIX.md`: "Adviser-gated".
- `ADVISER_PACK.md` §4: "Latency / throughput (V09). Deferred; Ch. 3 promises nothing" — listed under
  *deliberately not asked*.
- `CONTRACT` §VII: "Runtime evaluation protocol — Proposed (Adviser approval)"; §III.D.4 rates inference
  latency **High**; §VIII.C lists it as Supporting.

So the drop is being made by the chapter and the pack, while the status vocabulary says the adviser owns it
and the pack never puts it to them. **Given the working report (§7: latency excluded under V18's "deferred,
promise nothing"), the chapter is doing what it was told; the defect is the two statuses, not the chapter.**
Resolve by labelling V09 "Deferred by scope (V18)" in `10_EVALUATION` and the open-row table, or by adding
one line to the pack. Do not add a latency table.

### N8 — MEDIUM · Adviser pack mechanics — **Fixed 2026-12-13**

The pack's §3 now has one commit (D02), with the retired D10 recorded in the same row; §6's log row is `D02`
only; §5 states that the `diag` split is not part of v4. The 6.1 date was corrected to 2026-12-13 in §0.

What was wrong: "D02 / D10 — commits, **no decision attached**" was wrong for D10 after C80 (it was a
decision, now retired), and §0 dated 6.1 one day earlier than the gate.

### N9 — LOW · `0_DECISION_MATRIX` did not follow `03_MAC_ACCOUNTING` on M07

One row says Decided, the other Proposed. Same class as N3; listed separately because it predates C80 and
will survive the split fix.

---

## IV. Chapter 3 defects unchanged by today's decisions

Correction: three rows that appeared in the first version of this section were **not defects**. The working
report (`methodology_v2_working_report.md` §1, §7) records that the chapter was written to "skip ablations
and extensions" and to "skip legitimately open items". Ablations (A01, A02, A06/A06b) and SmolLM (S03) were
excluded by instruction; latency (V09) was excluded under V18's "defer, promise nothing". They are now
recorded as **scope decisions** rather than findings — the action is to declare them once in the register
(done: `12_ABLATIONS` §"Chapter 3 scope note"), not to add them to the chapter.

| # | Defect | Evidence | Severity |
|---|---|---|---|
| 1 | Eq. 3.7 documents `A = U_r Σ_r^{1/2}`, `B = Σ_r^{1/2} V_r^T S^{-1}` | `database.whitened_svd_factors` returns `U * S, B` (A = UΣ) — C52 still Proposed; the working report's F-15 names the choice | HIGH |
| 2 | §3.5.4 "strictly lower … equal does not replace" | `algorithm.py:609` `kid_fits[j] <= parent_fit`; `:707` `accepted = fin_fit <= prev_fit` — E16 still Open (working report F-14) | HIGH |
| 3 | Eq. 3.8 divides by \|T\| | `evaluate.py` sums KL over T positions, divides by `n_tok = T−1` — V12 (F-22) | HIGH |
| 4 | 1.5B presented as 21 committed configurations | S02 adviser-gated; the pack asks (§1.2). **Note:** the working report §4 commits to it deliberately, with a fallback (20 % only) if profiling fails — so the issue is the missing approval, not the chapter's arithmetic | HIGH |
| 5 | Uniform arm definition differs from the register | Ch. 3: all-OBS + all-SVD pair. B03 (Open) still proposes "uniform level × {fixed-rule, all-OBS}". The working report's F-4 says it followed the *code* (commit `f881758`), which is newer than the row — so the row should follow the code, not the chapter change | MEDIUM |
| 6 | Random arm is mutation-without-selection | B06 asks uniform resampling; Ch. 3 follows `random_search` in the code (F-17) | MEDIUM |
| 7 | Algorithm 2 line 12 "discard and redraw" vs §3.5.4 "repair into the band" | internal | MEDIUM |
| 8 | §3.5.1 "the cost … is the **head count** plus …" | reads as attention heads; means `lm_head` | LOW |
| 9 | §3.6.5 "for each of the three seeds" cannot apply to the 1.5B arm (1 seed) | internal | LOW |
| 10 | Table 3.4 "8,192 (32 × 256)" with 512-token windows | wording; say "the first 256 tokens of 32 windows" | LOW |
| 11 | V16 strided-window warning absent; V19 `dense_roundoff` absent | wording | LOW |
| 12 | Zero-shot "may be reported" | V05 says "retain"; the pack asks for the subset | LOW |

Also unchanged and still true: the arithmetic in Table 3.2, Table 3.3, Eq. 3.2, Eq. 3.3 and Table 3.5 was
recomputed again against the post-F6 configs and is exact.

**One chapter-level consequence of the intentional exclusions.** The working report's §2 knock-on list says
"Ch. 1 §1.3.2, objective 2 says *three data splits*. It must say four (D10)". After C80 that instruction is
reversed: Ch. 1 should stay at three. Worth fixing in Ch. 1 before anyone acts on the working report.

---

## V. Decision state, as of this commit

**Closed, applied or decided today:** F1, F2, F3, F4 (wording), F5 (code/protocol), F6, G1, G3, G4, G6,
C53, C61–C66, C68, C69, M07, M13, B09 (withdrawn), B10 (count), A06b (archived), D13, E11/R10.
**Open/blocking:** F7 (uniform arm + equalisation) — the only freeze blocker.
**Open, not blocking:** M09, C52, C57, E06, E07, E08, E16, V12, V15, V16, B03, B08, D02, D11, D12, D14,
D15, A06, R07, R09.
**Adviser-gated:** C44, D07/V13, E10, S02, V05/V06, M07 signature, C61–C66 signature. V09 is *not* on this
list in practice — the pack's §4 says it is deliberately not asked and Ch. 3 was written to V18's "defer,
promise nothing" — but `10_EVALUATION` and the open-row table still class it as adviser-gated. Pick one
status; see N7.
**Retired / excluded by scope (not open):** D10 (`diag` split, C80), B09 (DP arm), A06b (archived), and the
Chapter 3 ablations (author's instruction, `methodology_v2_working_report.md` §1/§7).
**Needs experiment:** E06/E07 (G2), E14's multi-seed confirmation (6.1 seeds 1–2), and the grid cost
re-derivation (N4, which is arithmetic, not an experiment).

---

## VI. Corrections, in the order that matters

### Before the rebuild (same session)

1. ~~**Fix N2 first.**~~ **Done 2026-12-13:** the pack now reads v4 = F6 + D02; the D10 row is gone from §3
   and §5 carries the explicit note.
2. ~~**Fix N3.**~~ **Done 2026-12-13:** E14 → Supported; D05 and D10 removed from the open-row table; D08 →
   `cov`/`fitness`/`test`; M07 → Decided (signature only); 6.1 date → 2026-12-13. D13 also moved to closed
   and the freeze gate's F3 row and the register's closing summary were reconciled.
3. **Add the missing config pair (N5):** `test_seq_len: 2048`, `n_test: 146` in `qwen15_probe.json`, or
   state in Ch. 3 that the protocol is 0.5B-only until then.
4. **Re-derive the grid cost (N4)** from the 6.1 per-run measurement, not from probe 17's per-eval model, and
   make the two lines of the I13 table agree. One number, used by Chapter 4.

### In Chapter 3, before adviser review

5. **Rewrite the split material for three splits (N1):** §3.1 intro, Table 3.1 objective 2, Table 3.4 (delete
   the Diagnostic row), §3.3.1, §3.4.6. The §3.4.6 replacement sentence must say **in-sample** — this is the
   one place where the wording carries a methodological claim, not just a count.
6. **Do not add an ablation subsection.** It was excluded by instruction (`methodology_v2_working_report.md`
   §1: "Skip ablations and extensions"), and the register now records that as a scope decision
   (`12_ABLATIONS` §"Chapter 3 scope note"). A01's 4.1× result stays available for Chapter 4–5 or a
   supplementary table; A02/A03 are partly answered by the OBS-only/SVD-only arms already in the chapter.
7. **Resolve Eq. 3.7 one way** (C52): either rebuild with the √Σ split or print the stored `UΣ` split.
   The working report's F-15 lists this as the open choice.
8. **Decide V09's status once.** Latency was excluded deliberately (V18, working report §7), and the pack's
   §4 says it is not asked. Either change `10_EVALUATION`/the open-row table from "Adviser-gated" to
   "Deferred by scope (V18)", or add one line to the pack asking the adviser to confirm the reduction. The
   chapter itself needs no change.
9. **Flag 1.5B as pending** (S02). SmolLM needs nothing: its exclusion is intentional (working report §1),
   and `CONTRACT` §VIII.D already carries it as "subject to approval".
10. **State the uniform and random arm definitions explicitly** (defects 5, 6), and fix the Algorithm 2
    line-12 mismatch and the `lm_head` wording (7, 8).

### Code, independent of the chapter

11. E16 strict `<`; V12 KL divisor + `n_kl_tokens == n_ppl_tokens` assert; C57 wire-or-delete; the two
    wording items in Table 3.4 and §3.6.5.

---

## VII. Readiness

1. **Methodologically consistent with the current contract?** The *method* is; the *data-split section* is
   not, and that is the only outright contradiction in the chapter today. Everything else is either an
   implementation the chapter is ahead of (n_cov, the 1.5B test config, Eq. 3.7, strict `<`, the KL divisor)
   or a scope decision that was made deliberately and never declared in the register (ablations, latency,
   SmolLM).
2. **Ready for adviser review?** After corrections 5, 8 and 9, and with the pack corrected (done), yes.
3. **Before freeze:** F7 only, plus the rebuild at v4 = F6 + D02, plus the C52/E16/V12 resolutions in one
   direction each.
4. **What today bought:** the four findings a panel would have found first — budget string, ladder values,
   40 % rationale, run count — are now decided and, apart from the rebuild, applied. The audit's remaining
   weight sits in the split retirement, the ablation gap, and the latency question that nobody is formally
   asking.

**One correction to the record:** the first audit's C69 recommendation ("40 % is arithmetically infeasible")
was wrong — it compared a block-level requirement to a whole-model envelope. C69's decision is right and its
reasoning is right; the earlier note should not be quoted.
