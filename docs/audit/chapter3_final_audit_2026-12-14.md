# Chapter 3 — audit of `CSC198_Chapter3_Working_Final.docx`

**Date:** 2026-12-14. **Auditor:** Hermes (audit only — no edits applied to the chapter).
**Object:** `docs/misc/CSC198_Chapter3_Working_Final.docx` (167 paragraphs, 11 tables, 1 figure,
10,184 words, 24 references; generated 2026-12-14 05:58 UTC by python-docx).
**Authority order used:** AGENTS.md / `docs/vault/CONTRACT.md` → decision register →
this chapter → audit findings → implementation.
**Method:** full text extraction (paragraphs, tables, algorithm pseudocode, references) compared
against the register row by row; every numeric claim recomputed from the accounting arithmetic and
from the stored probes (`docs/audit/probes/out/`); every claim about the build re-read from
`src/evohybrid/`; structure and citation hygiene checked against the CSC198 template.

---

## Verdict

**Substantively sound, not yet defensible as submitted.** The design statements that carry the
thesis all match the frozen register and the code: the accounting metric, both operators, the
ladder, the paired database, the search, the comparator set, the matching rule, and the honest
scope limits. Every number in Tables 3.2, 3.3, 3.4, 3.5 and the run arithmetic is correct.

What would cost marks is narrower: **two claims that the study's own stored probes contradict and one
that its own record does not contain** (C1, C2, C3), **two claims the current configuration cannot
honour** (C4, C15), **two citation defects** (C5), and **one dangling cross-reference into a
statistical section that is being audited separately** (C9). None of them is a design error; all are
fixable without touching the frozen methodology.

**Recommendation:** fix C1, C2, C3, C5 before submission and decide C4/C6/C15 with the adviser.
Do not reintroduce the rejected-option narration (C14) while fixing C2 — the same sentence carries
both problems.

---

## A. Findings that would be attacked first

### C1 — HIGH — the calibration acceptance rate is not what the probes measured (§3.3.3)

> "At 256 windows the criterion holds for eleven of the twelve measured matrix/space pairs on
> Qwen2.5-0.5B (0.19–2.33%); the whitening of the output projection in the final layer drifts by
> 7.0% …"

and, two sentences earlier, "for every measured matrix and input space, the whitened-SVD
reconstruction residual at the deepest rung must change by less than 3%".

**What the probe stores.** `probe_19_cov_stability_256.json` measures 3 layers × 4 input spaces =
12 spaces, but the SVD residual is computed for **9** of them. For all three `mlp_input` spaces
(the covariance that whitens `gate_proj`/`up_proj`, the largest matrices in the model) the
`svd_resid` column of `probe_19_run.log` is `nan`: `probe_19_cov_stability_256.py:222–224` sets
`f = None` for `space == "mlp_input"`, so no rank and no residual are computed. Those three spaces
appear only with the Frobenius diagnostic (1.81 %, 3.72 %, 5.97 % at 128→256).

Of the **nine** spaces that do have a residual, **eight pass** (0.19–2.33 %) and **one fails**
(`L23.o_input`, 7.03 %). So:

| Chapter | Stored probe |
|---|---|
| 11 of 12 spaces pass | **8 of 9 measured** spaces pass |
| implied: 12 spaces covered by the criterion | **9 covered; 3 (gate/up whitening) never measured** |

Table 3.1 row 2 inherits the same overstatement ("the covariance split passes the error-stability
criterion"), which is the acceptance gate for the whole build.

**Why it matters.** A panel that asks "which matrices does your stability criterion actually
cover?" now has an answer that contradicts the sentence. It also means the whitening of gate/up —
the matrices with the most parameters — has no stability evidence at all.

**Fix (choose one).**
1. *Cheap and honest:* "the residual was measured for the nine matrix/space pairs in scope
   (q, o and down at three depths); eight pass at 0.19–2.33 % and the layer-23 output projection
   drifts 7.03 %; the three MLP-input spaces are reported through the Frobenius drift only
   (1.81–5.97 %), because the probe does not compute an SVD residual for gate/up." Then amend
   Table 3.1 row 2.
2. *Better:* extend probe 19 to compute the gate/up residual at the shared rank (~10 min of GPU),
   then quote whatever it returns — do not pre-commit to 11.

Either way, remove "for every measured matrix and input space".

### C2 — HIGH — the prefix-rejection sentence's second clause is contradicted by its own probe (§3.3.2)

> "A prefix of the stream was considered and rejected after it was measured: a small prefix
> understates perplexity for every configuration and shrinks the measured differences between
> conditions, **while its bias on KL changes sign with the allocation**, making a general
> correction unreliable (pilot measurement of this study)."

`probe_25_test_protocol.json` compares a 40×512 prefix against the 146×2,048 stream:

| Arm | KL bias of the prefix (`current_vs_proposed_kl`) | PPL bias |
|---|---|---|
| dense | **0.0000** | −3.45 |
| fixed rule, 20 % | **+0.01448** | −4.04 |
| hybrid, staged | **+0.00865** | −3.89 |
| hybrid, flat | **+0.01271** | −3.83 |

The KL bias is zero for the dense arm and **positive for all three compressed arms** — same sign
throughout, varying in size by 1.7×. "Changes sign with the allocation" is not supported. The
perplexity half of the sentence is supported (the prefix understates PPL for every configuration).

**Fix.** "…its bias on KL differs across allocations (0 to +0.014), so no single correction
transfers." That is the defensible reason to use the whole stream, and it is one clause shorter.
Also replace "(pilot measurement of this study)" with the window count, or state the numbers.

### C3 — HIGH — the run record does not contain peak memory, though the chapter says it does (§3.5.4, Tables 3.8 and 3.9)

> §3.5.4: "Every run writes one structured record containing … wall-clock times, **peak memory**,
> and the test metrics."
> Table 3.8: "Resource use | Wall-clock time and **peak GPU and host memory** for building,
> searching, and evaluating."
> Table 3.9: "**peak memory is reported per phase**."

The actual record (`outputs/results/smoke_v4/hybrid_t0.20_s0.json`) has
`timings: {search_s, eval_median_s}` — **no memory field**. `versions` and `provenance` are present,
so the traceability claim is fine; only the memory claim is false. A single profile file
(`outputs/runtime/profile_10gen.json`) holds a peak-VRAM figure, but that is not "every run" and
not "per phase".

**Fix.** Either add two lines to `experiments.py`
(`torch.cuda.max_memory_allocated()` and `torch.cuda.max_memory_reserved()` around search and
evaluation), which makes the claim true for the grid, or delete "peak memory" from §3.5.4, Table 3.8
and Table 3.9. Adding it is cheaper than arguing it.

### C4 — MEDIUM — the runtime estimate rests on a measurement taken under a superseded configuration (§3.6.2)

> "Based on the measured runtime of a 200-generation staged search on Qwen2.5-0.5B (3.08 hours),
> the 36 planned searching runs are estimated to require approximately 111 hours."

The arithmetic is right (36 × 3.08 = 110.9 h). The problem is the measurement: 3.08 h was recorded
before the current `search_hash` (E11 cross-type mutation, the adopted 16/4/1 staged sizes, strict
elitism with the 1e-12 margin, and gene-vector dedup). The register's own remediation list still
carries "timed 200-generation staged run" as owed, and `remediation_report.md` §7 records F3 as
**pending**.

**Fix.** Re-measure (~3.1 h on an idle machine) and re-quote; or qualify: "measured on the
pre-E11 configuration; the current configuration adds dedup and a cross-type mutation, so the
estimate is an upper bound until it is re-timed." Do not leave an exact figure that the current
code cannot reproduce.

Also missing from the paragraph: the 1.5B arms are outside the 111 h (three searching runs at
~9 h ≈ 27 h). State the total (~138 h) or say explicitly that 111 h covers the 0.5B grid only.

### C5 — MEDIUM — two citation defects (reference list, §3.6.5)

| Defect | Detail |
|---|---|
| **Cited, not listed** | "…a circular paired moving-block bootstrap over test windows (Efron & Tibshirani, 1993; **Künsch, 1989**)" — there is no Künsch entry in the reference list |
| **Listed, not cited** | **Friedman (1937)** is in the list; the word "Friedman" appears nowhere in the chapter (the rank-test sentence was removed from §3.6.5 by the parallel statistical rewrite) |

**Fix.** Add the Künsch entry (Künsch, H. R. (1989). The jackknife and the bootstrap for general
stationary observations. *Annals of Statistics*, 17(3), 1217–1241) and delete Friedman unless the
rank test returns. This is a reference-list fix, not a §3.6.5 argument change, so it does not touch
the statistical design.

### C6 — MEDIUM — the matching margin is quoted for one geometry only (§3.6.3)

> "Every compared arm must lie within 0.05 percentage points of that anchor (Equation 3.10), which
> is **2.15 single-block query-head steps on this ladder**, so the margin is representable."

2.15 is the 0.5B figure (246,981 MACs ÷ 114,688). At 1.5B the same 0.05 pp is 771,785 MACs, i.e.
**1.96** head steps (393,216 each). The v4 draft stated both; this rewrite dropped the second while
the scale check applies the same margin at 1.5B.

**Fix.** "(2.15 single-block query-head steps at 0.5B, 1.96 at 1.5B)".

---

## B. Structure, template, and cross-document conflicts

### C7 — LOW — equations are plain text, not equation objects (consistent with v2/v4, so a style choice)

The docx contains **0 `m:oMath` elements**, exactly like `CSC198_Methodology_v2.docx` and
`CSC198_Methodology_v4.docx`. All thirteen equations (3.1–3.13) are Unicode strings with a tab and a
number, e.g. `Mlin = din · dout	(3.1)` and `minŴ ‖ W X − Ŵ X ‖F2	(3.4)`. So this is the house
style, not a regression — but it means Word will wrap them, they copy as text, and the notation
`‖…‖F2` is not a norm subscript, while `Ŵ` relies on font support.

**Fix (optional, formatting only).** Either rebuild the thirteen equation paragraphs as Word
equations, or keep the plain text and fix the two places where plain text is genuinely ambiguous:
`‖·‖_F^2` instead of `‖·‖F2`, and the hat over `Ŵ` set as a combining character or replaced
with `W̃`. Low priority; do not let it delay the substantive fixes.

### C8 — MEDIUM — the objective→section order does not follow the template

The template wants 3.2 = specific objective 1, 3.3 = objective 2, 3.4 = objective 3, 3.5 =
evaluation. This chapter runs 3.2 models/MAC → 3.3 data → 3.4 database → 3.5 search → 3.6
evaluation, and Table 3.1 maps objectives 1→3.4, 2→3.3, 3→3.5, 4→3.6, i.e. **objective 1 appears
after objective 2** and section 3.2 carries no objective.

The current order is pedagogically better (you cannot define a budget before the model), and
Table 3.1 makes the mapping auditable, so this is defensible — but it is a deviation a template
follower will notice.

**Fix.** Either retitle 3.2 to "Models, Blocks, and the Counted-MAC Budget" and add one clause in
Table 3.1's intro explaining the order ("the model and its accounting metric precede the objective
sections because every split and candidate is defined against them"), or renumber to the template.
Decide with the adviser; do not leave it implicit.

### C9 — MEDIUM — a dangling reference to a falsification condition (§3.6.5)

> "The confirmatory comparisons are EvoHybrid against the fixed attention-SVD/MLP-OBS assignment
> and EvoHybrid against the OBS-only search, **the two comparisons named by the falsification
> condition**."

No falsification condition exists in this chapter or in the Chapter 1 sandbox
(`CSC198_Chapter1_Research_Description_sandbox.pdf` has RQ1–RQ3 and objectives, no falsification
clause). Register R05 defines one, but its status is **Proposed** and it is not written into the
text. The chapter's decision rule states the success side; it never says what a negative result is.

**Fix (statistics owner, not this audit).** Either add the negative sentence — "the research
question is answered negatively if no budget yields a win against both confirmatory comparators" —
or drop "named by the falsification condition" and cite §1.2.2. Until R05 is signed off, the
phrase promises a document section that does not exist.

### C10 — MEDIUM — AGENTS.md contradicts the chapter on the initial parent

`AGENTS.md:107` says "(1+lambda) evolutionary search, **uniform initial parent**, elitism."
`CONTRACT.md:770` says "starts from a uniformly random feasible allocation, drawn three times and
keeping the lowest-fitness draw", register E10 records the same, and §3.5.4 of this chapter states
it correctly. The chapter follows CONTRACT/register; AGENTS is stale.

**Why it matters.** AGENTS is authority level 1 in the project's own hierarchy. A reader auditing
"does the chapter match the contract" hits a contradiction between two top-level documents before
reaching the register.

**Fix.** One-word correction in AGENTS.md ("random initial parent, three draws") — or, if the
adviser's 2026-12-13 acceptance of E10 is to be re-opened, say so explicitly.

### C11 — MEDIUM — Chapter 1 (sandbox) has not been carried forward

Two mismatches a panel reads across chapters:

| Chapter 1 (sandbox) | Chapter 3 (final) |
|---|---|
| "R ∈ 20 %, 30 %, 40 %, or 10 %, 20 %, 30 %" (RQ1, objective 3, scope §1.5.1) | 10 %, 20 %, 30 %; 40 % withdrawn (C69/M07) |
| Objective 4 promises four evaluation dimensions incl. zero-shot QA and measured inference latency | zero-shot deferred to after the matrix; latency deferred, "no speed-up claimed" |

Both chapter-3 choices are the sanctioned ones. The mismatch is Chapter 1's.

**Fix.** Port the amendments into Chapter 1 (§1.2.2, §1.3.2 objective 3 and 4, §1.5.1) before the
package goes to the panel, and say in §3.6.4 that latency and zero-shot are deferred scope, which
Table 3.9 already does.

### C12 — LOW — register B09 expects a sentence the chapter no longer contains

`11_BASELINES_AND_STATISTICS.md` B09 (withdrawn DP allocator) says "**The chapter states the arm was
considered and not run**; the comparator set stays at six." The final chapter does not mention it.

This is in direct tension with the "no rejected-option narration" rule, so the two rules collide.

**Fix — recommend amending the register, not the chapter.** The comparator table (Table 3.7) is
already explicit about what is compared, and a withdrawn arm needs no in-text defence. Change B09's
closing clause to "the chapter's comparator table is exhaustive; no in-text defence of the
withdrawn arm is required."

### C13 — LOW — the one-rung KL step is rounded up (§3.5.3)

> "A one-rung change typically moves the KL by about 0.0015 nats per token…"

`probe_18_near_tied.json` gives `mean_abs_delta_true = 0.001448`. Write "about 0.0014 nats" or
"1.4 × 10⁻³". (The sign accuracies in the same sentence are exact: 0.7975 / 0.9308 / 1.000 →
80 / 93 / 100 %.)

### C14 — LOW — three rejected-option sentences survived the rewrite

By the user's own rule (methodology states the design, not the decision history):

| § | Sentence | Note |
|---|---|---|
| 3.2.3 | "A deeper target **was considered and is not adopted**: …" | The M07 reason must survive, but as design: "Budgets stop at 30 % because a deeper target would consume most of the MLP ladder's depth and pin the attention blocks at their floor, leaving no allocation freedom." |
| 3.3.2 | "A prefix of the stream **was considered and rejected** after it was measured: …" | Delete with C2; the positive form ("the whole stream is used because a prefix's KL bias varies with the allocation") carries the same justification. |
| 3.4.4 | "**This is not a weakened variant**: with identity output curvature the whitened basis already diagonalizes the objective, so the correction is identically zero here." | Keep the mechanism, drop the defence. |

Also worth trimming (meta, no design content): "The convention is defined by this study, which is
why it is stated in full." (§3.2.2) and "Sampling the initial allocation at random follows
Sieberling et al. (2024), and the restart count is this study's." (the table already says it).

### C15 — MEDIUM — the 1.5B config is not pinned, and the record claim does not cover it

`configs/qwen05_probe.json` pins `"revision": "060db6499f32faf8b98477b0a26969ef7d8b9987"`.
`configs/qwen15_probe.json` has **no `revision` key**, so the scale-check model is whatever `main`
resolved to when `qwen15_probe_v4` was built. §3.2.1 pins only the primary model, so the chapter is
not false — but Table 3.9 claims every result is traceable to "the code revision that produced it",
not to the *checkpoint* revision.

**Fix.** Pin the revision in the 1.5B config. If `revision` enters `build_hash`, that invalidates
the 13.47 GB build (27 min to rebuild) — check `config.py` before deciding; otherwise add
"the scale-check checkpoint is pinned to the same family release" to Table 3.9 and pin it for the
actual run.

### C16 — LOW — gate/up rows are removed without compensation, and the chapter does not say so (§3.4.3)

> "After a group is removed, the remaining **columns** are corrected in closed form by Equation 3.6,
> which is the exact least-squares refit of the retained columns."

That is accurate for `down_proj` (and for `o_proj`). The matching `gate`/`up` **rows** are simply
deleted — `obs_group_snapshots`' docstring says exactly that ("gate/up rows (MLP) or q rows
(attention) are removed by the caller"). This is DarwinLM's construction too, so it is defensible,
but an examiner who knows OBS will ask "what compensates the group's input side, then?" and the
chapter has no sentence.

**Fix.** One clause after Eq. 3.6: "the gate and up rows of the group are removed without
compensation; only the output-side matrix is refitted, as in the source method."

---

## C. What is verified correct (do not re-litigate these)

Every number below was recomputed from the accounting arithmetic, the build log, or the stored
probe — not read from the chapter.

| Claim | Check |
|---|---|
| Table 3.2 geometry and MACs | q/k/v/o and gate/up/down recomputed at 896/4864/24/14/2/64 and 1536/8960/28/12/2/128; block, layer, head and whole-model totals exact; head share 27.56 % / 15.12 % ✓ |
| Table 3.3 conversions | 13.80 / 27.61 / 41.41 % and 11.78 / 23.56 / 35.34 % — reproduced by the v4 build logs (`budget_whole / budget_blocks / required R_block`) ✓ |
| Table 3.4 split sizes | 256×512 = 131,072; 32×256 = 8,192; 64×512 = 32,768; 128×512 = 65,536; 146×2,048 − 146 = 298,862 ✓ |
| Table 3.5 ladder | 480 ch = 1,290,240 MACs = 9.87 %; 896 ch = 4,128,768 = 10.00 %; 1,504/4,864 = 30.9 %; 2,688/8,960 = 30.0 %; 1 head = 114,688 = 6.25 %; 393,216 = 7.14 %; 12 / 10 rungs; envelopes 50.57 / 59.56 % ✓ |
| Pairing claim: "exact for attention, within 0.05 % of a block for the MLP" | attention delta 0 at all rungs; MLP worst 6,528/13,074,432 = **0.0499 %** — at the bound, not over it; 1.5B worst 15,360/41,287,680 = 0.0372 % ✓ |
| Eq. 3.7 `A = UΣ`, `B = VᵀS⁻¹` | matches `database.py:154–159` (`return U * S, B`), so the "storage convention" paragraph is now true and **C52 is closed in the code's direction** ✓ |
| Dense test PPL 13.08 at 2,048 | 13.0764 on the rebuilt split (146 × 2,048) — `probe_25` dense `stream_2048` ✓ |
| One-rung sign accuracy 80/93/100 % | `probe_18`: 0.7975 / 0.9308 / 1.000 ✓ |
| 0.5 pp band = 5 % of the 10 % target | ✓ |
| 45 + 4 = 49 configurations; 36 searching runs; 36 × 3.08 = 111 h | arithmetic ✓ (measurement caveat = C4) |
| Random ×3 initial parent | CONTRACT:770, E10, `init_restarts: 3` ✓ |
| Strict elitism, `1e-12` margin; patience 40 as a cost cap, never convergence | E16, E06; `algorithm.py` `kid_fits < parent − 1e-12` ✓ |
| Poisson(2) clipped 1–3; p(cross-type) = p(op switch) = 0.3; λ = 16; survivors 4, 1 | config and Algorithm 2 ✓ |
| Repair preserves the declared operator (E13); cross-type move must change the type's MAC total (E11) | `_repair(ch, operator_rule, per_type_fixed)`; smoke static arm kept prune 47 / dense 1 / SVD 0 after 3 repairs ✓ |
| Greedy OBS, "optimal" never applied to a mask, K/V never pruned, group saliency not a channel sum | C45, C44; `obs_group_snapshots` ✓ |
| `G = I` for both operators; SVD-Surgeon correction identically zero | `SVD_SURGEON_G_EQUALS_I_DERIVATION.md` ✓ |
| Local error is in-sample, diagnostic only, not read by any rule; prune-vs-SVD inversion | H1; and the new 912-candidate measurement supports the inversion: attention 0.0628 (prune) vs 0.0963 (SVD) at rung 1, MLP 0.1349 vs 0.2246 ✓ |
| MAC reduction = parameter reduction inside blocks | exact per group and per rank (r(m+n) both) ✓ |
| Scope honesty | no speed-up claimed, one family, negative result accepted, no state-of-the-art claim ✓ |

---

## D. Action list

| # | Action | Who | Cost |
|---|---|---|---|
| 1 | Fix C1 — recount as 8 of 9 measured spaces, name the 3 uncovered gate/up spaces; amend Table 3.1 row 2 | student | 15 min (or ~10 min probe + 15 min) |
| 2 | Fix C2 — replace "changes sign with the allocation" with the measured 0-to-+0.014 range | student | 5 min |
| 3 | Fix C3 — add peak-memory fields to the run record, or delete the claim in 3 places | student | 20 min code, or 5 min text |
| 4 | Fix C5 — add Künsch, remove Friedman | student | 5 min |
| 5 | Fix C6 — add "1.96 at 1.5B" | student | 2 min |
| 6 | C4 — re-time one 200-generation staged run, or qualify the estimate | student | 3.1 h |
| 7 | C7 — optional: fix `‖·‖_F^2` and the hat, or leave the house style | student | 15 min |
| 8 | C8 — decide section order with the adviser; one clause if keeping it | adviser | 10 min |
| 9 | C9 — falsification sentence (statistics owner) | statistics audit | 10 min |
| 10 | C10 — AGENTS.md "random initial parent, three draws" | student | 1 min |
| 11 | C11 — carry 10/20/30 and the deferrals into Chapter 1 | student | 30 min |
| 12 | C12 — amend B09's closing clause | student | 2 min |
| 13 | C13 — 0.0014 nats | student | 1 min |
| 14 | C14 — three narration trims | student | 10 min |
| 15 | C15 — pin the 1.5B revision (rebuild if it enters the hash) | student | 5 min / 27 min |
| 16 | C16 — one clause on gate/up rows | student | 2 min |

**Not reopened by this audit:** §3.6.5's statistical machinery (bootstrap, block length, decision
rule, Holm) — that is the parallel statistical audit's; the three seeds; the deferred zero-shot,
latency, LoRA recovery; the 1.5B scope.
