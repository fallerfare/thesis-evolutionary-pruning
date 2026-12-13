# Chapter 3 re-audit — after the 2026-12-13 decisions (F6, C68, C69, C80, B09)

**Date:** 2026-12-13 (evening) · **Supersedes the status columns of**
`chapter3_methodology_audit_2026-12-13.md`, which was written before F6 landed.
**Chapter 3 file:** `docs/misc/CSC198_Methodology_v2.docx`, unchanged since 13:20 — this is a re-audit
against a **new decision state**, not a new draft. Every correction still has to be applied to the chapter.
**Commits reviewed:** `bd8b892` (F6), `80cff7c` (C68), `733f66c`/`25dcc43` (42→45), `8a5b777` (G4/A06b),
`5596965` (adviser pack), `7399737` (6.4 deferred), `d5bda8f` (diag split retired, B09 withdrawn).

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

### N2 — HIGH · The adviser pack and the v4 rebuild plan are stale on D10

`ADVISER_PACK.md` §3: "D10 — Document `diag` as the fourth split; `n_diag` 16 → 32 … `CONTRACT` §III.F
currently says three separate datasets; there are four, and the proxy already reads `diag`." §5: "v4 = F6
ladder + D02 (cov 256) + D10 (diag 32)".

All three clauses are now false: the split was retired, the proxy is retired (C73), and `n_diag` no longer
exists in the configs. The rebuild plan must become "v4 = F6 ladder + D02 (cov 256)" before anyone runs it,
or the rebuild produces a `build_hash` that contradicts the register on the day it is created.

### N3 — HIGH · Today's edits left the register internally contradictory

| Row | File | Says | Contradicted by |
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
and the pack never puts it to them. Your chosen resolution (drop, with an explicit approval sentence) is not
achievable through this pack as written.

### N8 — MEDIUM · Adviser pack mechanics

"D02 / D10 — commits, **no decision attached**" is wrong for D10 after C80 (it was a decision, now retired),
and the pack's §0 dates 6.1 one day earlier than the gate. Small, but the pack is the document the adviser
signs.

### N9 — LOW · `0_DECISION_MATRIX` did not follow `03_MAC_ACCOUNTING` on M07

One row says Decided, the other Proposed. Same class as N3; listed separately because it predates C80 and
will survive the split fix.

---

## IV. Chapter 3 defects unchanged by today's decisions

These are exactly as the first audit left them; none was touched today.

| # | Defect | Evidence | Severity |
|---|---|---|---|
| 1 | Eq. 3.7 documents `A = U_r Σ_r^{1/2}`, `B = Σ_r^{1/2} V_r^T S^{-1}` | `database.whitened_svd_factors` returns `U * S, B` (A = UΣ) — C52 still Proposed | HIGH |
| 2 | §3.5.4 "strictly lower … equal does not replace" | `algorithm.py:609` `kid_fits[j] <= parent_fit`; `:707` `accepted = fin_fit <= prev_fit` — E16 still Open | HIGH |
| 3 | Eq. 3.8 divides by \|T\| | `evaluate.py` sums KL over T positions, divides by `n_tok = T−1` — V12 | HIGH |
| 4 | No ablation section | `CONTRACT` §III.B (two *High*); `12_ABLATIONS` says "compensation ablation is **not** deferred (A01)"; the 4.1× measurement is the project's strongest number | HIGH |
| 5 | Latency dropped outright | See N7 | HIGH |
| 6 | 1.5B presented as 21 committed configurations | S02 still adviser-gated; the pack asks (§1.2) but has no answer yet | HIGH |
| 7 | SmolLM never named as out of scope | S03; absence is defensible only if stated | MEDIUM |
| 8 | Uniform arm definition differs from the register | Ch. 3: all-OBS + all-SVD pair. B03 (Open) proposes "uniform level × {fixed-rule, all-OBS}". F7 is in progress | MEDIUM |
| 9 | Random arm is mutation-without-selection | B06 asks uniform resampling; Ch. 3 says "each child is a mutation of the starting allocation" | MEDIUM |
| 10 | Algorithm 2 line 12 "discard and redraw" vs §3.5.4 "repair into the band" | internal | MEDIUM |
| 11 | §3.5.1 "the cost … is the **head count** plus …" | reads as attention heads; means `lm_head` | LOW |
| 12 | §3.6.5 "for each of the three seeds" cannot apply to the 1.5B arm (1 seed) | internal | LOW |
| 13 | Table 3.4 "8,192 (32 × 256)" with 512-token windows | wording; say "the first 256 tokens of 32 windows" | LOW |
| 14 | V16 strided-window warning absent; V19 `dense_roundoff` absent | wording | LOW |
| 15 | Zero-shot "may be reported" | V05 says "retain"; the pack asks for the subset | LOW |

Also unchanged and still true: the arithmetic in Table 3.2, Table 3.3, Eq. 3.2, Eq. 3.3 and Table 3.5 was
recomputed again against the post-F6 configs and is exact.

---

## V. Decision state, as of this commit

**Closed, applied or decided today:** F1, F2, F3, F4 (wording), F5 (code/protocol), F6, G1, G3, G4, G6,
C53, C61–C66, C68, C69, M07, M13, B09 (withdrawn), B10 (count), A06b (archived), D13, E11/R10.
**Open/blocking:** F7 (uniform arm + equalisation) — the only freeze blocker.
**Open, not blocking:** M09, C52, C57, E06, E07, E08, E16, V12, V15, V16, B03, B08, D02, D11, D12, D14,
D15, A06, R07, R09.
**Adviser-gated:** C44, D07/V13, E10, S02, S03, V05/V06, M07 signature, C61–C66 signature, and — newly —
V09's status (N7).
**Needs experiment:** E06/E07 (G2), E14's multi-seed confirmation (6.1 seeds 1–2), and the grid cost
re-derivation (N4, which is arithmetic, not an experiment).

---

## VI. Corrections, in the order that matters

### Before the rebuild (same session)

1. **Fix N2 first.** `ADVISER_PACK.md` §3 and §5: delete the D10 line and the `diag` leg of v4. v4 = F6 + D02.
   Otherwise the rebuild plans a split that no longer exists.
2. **Fix N3.** Six register rows: E14 → Supported (F3, single-seed caveat); D05 → drop the "blocking yes";
   D08 → `cov`/`fitness`/`test`; D10 → *Retired, superseded by C80*; M07 → Decided; 6.1 date → 2026-12-13.
3. **Add the missing config pair (N5):** `test_seq_len: 2048`, `n_test: 146` in `qwen15_probe.json`, or
   state in Ch. 3 that the protocol is 0.5B-only until then.
4. **Re-derive the grid cost (N4)** from the 6.1 per-run measurement, not from probe 17's per-eval model, and
   make the two lines of the I13 table agree. One number, used by Chapter 4.

### In Chapter 3, before adviser review

5. **Rewrite the split material for three splits (N1):** §3.1 intro, Table 3.1 objective 2, Table 3.4 (delete
   the Diagnostic row), §3.3.1, §3.4.6. The §3.4.6 replacement sentence must say **in-sample** — this is the
   one place where the wording carries a methodological claim, not just a count.
6. **Add the ablation subsection** (A01 compensation / A02 operator bit / A03 fixed rule; A04 diagnostic is
   allowed if labelled in-sample; A06/A06b named as deferred). `12_ABLATIONS` explicitly does not defer A01.
7. **Resolve Eq. 3.7 one way** (C52): either rebuild with the √Σ split or print the stored `UΣ` split.
8. **Add the latency sentence you chose** — "deferred, and named as future work; reported as a reduction of
   the supporting evaluation" — *and* put it in the adviser pack, since N7 shows the pack currently neither
   asks for nor records it.
9. **Flag 1.5B as pending** (S02) and **name SmolLM as out of scope** (S03) in one sentence each.
10. **State the uniform and random arm definitions explicitly** (defect 8, 9), and fix the Algorithm 2 line-12
    mismatch and the `lm_head` wording (10, 11).

### Code, independent of the chapter

11. E16 strict `<`; V12 KL divisor + `n_kl_tokens == n_ppl_tokens` assert; C57 wire-or-delete; the two
    wording items in Table 3.4 and §3.6.5.

---

## VII. Readiness

1. **Methodologically consistent with the current contract?** The *method* is; the *data-split section* is
   not, and that is the only outright contradiction in the chapter today. Everything else is either an
   implementation the chapter is ahead of (n_cov, 1.5B test config, Eq. 3.7, strict `<`) or a missing
   subsection (ablations).
2. **Ready for adviser review?** After corrections 5, 6, 8 and 9 and the register fixes (2), yes — the pack
   can go as written once D10 is removed from it.
3. **Before freeze:** F7 only, plus the rebuild at v4 = F6 + D02, plus the C52/E16/V12 resolutions in one
   direction each.
4. **What today bought:** the four findings a panel would have found first — budget string, ladder values,
   40 % rationale, run count — are now decided and, apart from the rebuild, applied. The audit's remaining
   weight sits in the split retirement, the ablation gap, and the latency question that nobody is formally
   asking.

**One correction to the record:** the first audit's C69 recommendation ("40 % is arithmetically infeasible")
was wrong — it compared a block-level requirement to a whole-model envelope. C69's decision is right and its
reasoning is right; the earlier note should not be quoted.
