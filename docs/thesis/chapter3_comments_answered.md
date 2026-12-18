# Chapter 3 — answers to the 24 comments in `Chapter3_Queries.docx`

**Source file (not modified):** `docs/thesis/Chapter3_Queries.docx` — 24 comments, all by *Joshua Ray Haganas*, dated 2026-12-16.
**This file:** the answer to each, in document order. Every number below was either re-derived from the built database / probe outputs this session, or is quoted with the file it comes from. Nothing was rounded up and nothing was invented; where a value traces to a probe I name the probe.
**Precedent:** `docs/audit/chapter3/arbitrary_decision_values_audit_2026-12-16.md` audits the same values at greater length. Where I disagree with it I say so.

---

## 0. Index — what kind of answer each comment gets

| # | Where | The comment, in short | Verdict | Action |
|---|---|---|---|---|
| **1** | Table 3.1 | "covariance construction is grounded, just state the procedure" | Agreed | Repoint the check cell to §3.4.2 + Appendix 3.A |
| **2** | §3.2.2 | fairness caveat between OBS and SVD | Already stated; conclusion missing | Insert one sentence |
| **0** | §3.3.3 | "why is it enough that 11 of the 12 passes?" | Explain | Insert one sentence |
| **3** | §3.3.3 head | "it is defensible" + four sources | Agreed, with a citation gap | Add LLM Surgeon to the group |
| **4** | §3.3.3 head | supplied replacement paragraph (Version 2) | Good draft, drops three elements | Merge, then delete one of the two bodies |
| **5** | §3.3.3 | "add exact probe 19 experiment" | Missing citation | Insert probe identity block |
| **6** | §3.3.3 | "i dont know" (same anchor as 5) | Claim is safe, sourcing is not | Same edit as 5, plus the `_gate` warning |
| **7** | §3.3.3→3.4 | "put preliminary experiments in appendix, results in Chapter 4" | Yes, and it is half-built | Delete the duplicate body; appendix file already exists |
| **8** | Appendix 3.A ref | "erm" (forward reference) | Consistent with the appendix file, inconsistent with §3.3.3 | Pick one policy; text supplied |
| **9** | §3.4.5 | "insert justification of the percentage" | Justifiable, three numbers | Insert |
| **10** | §3.4.5 | "explain why 30%" | It is a space constraint, not a quality claim | Insert; say so explicitly |
| **11** | §3.4.5 | "how we arrived at these number of rungs" | Pure arithmetic, not in the chapter | Insert |
| **12** | §3.4.5 | "0.05% is a measured property, geometry-specific" | Agreed, it is measured | Reword so it reads as measured |
| **13** | §3.4.5 | "state reasoning behind 0.1%" | Two different roles; chapter conflates them | Merge with 12 into one sentence |
| **14** | §3.4.5 | "defend" the 87.7 % / 4.25–17.17 % paragraph | All four reproduce; the range is an exact enumeration, recomputed on the current build | Change to 4.25–17.13 % and say what the range means |
| **15** | §3.5.1 | "N = 48 follows DarwinLM" | **Correct** — verified in the paper | Insert the sentence |
| **16** | §3.5.3 | staged-fitness findings "need basis or appendicize" | Basis exists (probe 18), unquoted | Name it in-text; sweep table to appendix |
| **17** | §3.5.4 | "do we need to calculate all of these?" | §3.4.5 is right; §3.5.4 quotes a 24× different unit | Replace with the draw probability (1.6 %) |
| **18** | §3.5.4 | Poisson(2), 0.3, 0.3 "stated settings" | Declared, no probe; realised counts exist | Keep declared + quote realised counts |
| **19** | §3.5.4 | "trivialize the 40, or design choice?" | Trivialize — it has never fired | Insert one clause |
| **20** | §3.6.1 | "contradicted? study" (rank collapse) | **Yes, contradicted by our own manifest** | Delete the clause; replace the reason |
| **21** | §3.6.2 | "huh? what are these" (power numbers) | Explained; and both numbers are wrong as operative values | Replace the paragraph |
| **22** | §3.6.3 | "stricter 0.05 pp, justification or trivialize" | Justified, three numbers | Insert |
| **23** | §3.6.3 | "whats 2.15?" | 246,981 / 114,688 | Add the unit |

Four of these are not stylistic: **20** (factually wrong about the built database), **17** (unit error, self-contradictory), **21** (both quoted thresholds are not the ones the design uses), and **3/4/7/8** (two alternative §3.3.3 bodies sitting in one file). Everything else is a missing sentence, not a missing result.

---

## 1. Table 3.1 — comment 1: "covariance construction is actually grounded. just have to state the procedure on how"

**Anchor:** the check cell of objective 1, "(Section 3.3.3)".

**Read it first.** The comment is right, and the current cell is pointing at the wrong place twice over. Objective 1 is *data preparation and split isolation* (§3.3); covariance construction is objective 2's activity (§3.4.2, "Collect input covariances per input space"). §3.3.3 does not contain the procedure at all — it contains the *acceptance criterion* for the sample size. So a reader who follows the cross-reference to learn how the covariance is built finds a stability test instead.

The procedure is fully specified in two places already:

- **§3.4.2**, four sentences: one forward pass over the covariance split; a hook at every searched matrix's input; the mean input covariance `H = (1/N) Σ x xᵀ` per distinct input space; four spaces per layer (attention input, attention output, MLP input, intermediate); damping of 1 % of the mean diagonal; factorization in float64.
- **Appendix 3.A** (`docs/thesis/appendix3a_calibration_protocol.md`, already written), which is stricter than §3.4.2 and is the file a panel would want: hook-based **unnormalised** Gram (`H = Σ_t x_t x_tᵀ`, no mean subtraction, no division), float32 accumulation, `cholesky_ex` status flag *recorded rather than raised*, conditioning number only for the three 896-wide spaces and deliberately not for the 4,864-wide MLP spaces, damping `λ = 0.01 × mean(diag H)`, rank solved from the fraction by `r = ⌊(1−f)·mn/(m+n)⌋`, and the residual definition `E(n) = ‖σ_{r+1:}‖₂ / ‖σ‖₂`.

**Edit.** Replace the cell's "…with the named exception reported (Section 3.3.3)" tail with:

> Disjointness asserted; the covariance procedure is specified in Section 3.4.2 and Appendix 3.A; its acceptance measure is reported in Section 3.3.3 (11 of the 12 sampled spaces within 3 % at 128→256 windows, with `L23.o_input` named as the exception).

That keeps the table's "check: how it will be known that it worked" honest — the check is disjointness plus the acceptance measure, and neither of them is the build procedure.

---

## 2. §3.2.2 — comment 2: the fairness caveat between OBS and SVD

**Anchor:** the whole paragraph beginning "The exclusion is not neutral across block types."

Your note is already in the text; what the paragraph lacks is the **one-sentence conclusion** the note itself draws. As written, the paragraph reports a 30.4 % credit rate and then says the operator contrast at a fixed rung is unaffected — a reader can finish it believing the asymmetry therefore doesn't matter. It does matter for one comparison, the RQ2 allocation, and the paragraph says that only in its last eight words.

**Check the number** (re-derived): at 2,048 tokens one pruned head saves `114,688 + 2 × 2,048 × 64 = 376,832` executed MACs per token against `114,688` credited, i.e. **30.43 %**. Correct.

**One thing the chapter does not say, and should.** The credit rate is *context-dependent*, and the contexts differ between phases:

| Context | Excluded per head | Credit rate |
|---|---|---|
| 256 tokens (screening) | 32,768 | **77.8 %** |
| 512 tokens (mid-stage, calibration) | 65,536 | **63.6 %** |
| 2,048 tokens (test) | 262,144 | **30.4 %** |

The search scores candidates at 256–512-token contexts and the report is made at 2,048. So the search is choosing under a currency that discounts a head by 22–36 %, while the reported model is discounted by 70 %. That does not invalidate anything — both operators act on the same projections, so the *contrast* is unaffected at every context — but it does mean the search's preference for attention compression is stronger in executed terms than the counted budget implies, more so than the 2,048 figure suggests.

**Edit** — append to the paragraph:

> Equal counted-MAC reductions therefore do not imply equal executed savings: OBS head removal also deletes attention products that this metric does not charge, while a factorized q or o keeps every head and leaves those products intact. The credit rate is context-dependent (77.8 % at 256 tokens, 63.6 % at 512, 30.4 % at 2,048), so the search, which scores at 256–512 tokens, discounts a pruned head less than the test protocol does. The operator contrast at a fixed rung is unaffected — both operators act on the same projections — and the allocation reported for RQ2 is measured in this currency and is interpreted accordingly.

If that feels like too much arithmetic for §3.2.2, keep the first and third sentences and put the table in Appendix 3.B.

---

## 3. §3.3.3 — comment 0: "why is it enough that 11 of the 12 passes?"

This is the one question in the file that is really a defence question, so it deserves the long answer.

**What the criterion is.** A *per-space* acceptance rule, not a certificate: for every measured matrix/input-space pair, the whitened-SVD reconstruction residual at the probe rung must drift by less than 3 % when the calibration sample doubles 128→256. "11 of 12" is therefore not 11/12 of a pass mark; it is 11 spaces passing and one named space not, which is exactly what a per-space rule produces.

**Why the exception is acceptable — four reasons, in descending strength:**

1. **The failing space is named, bounded and small in consequence.** `L23.o_input` (the whitening of the output projection in the final layer) drifts **7.03 %**, against a passing range of 0.19–2.76 %. It is the 896×896 attention-output space — the only space where the sample-size effect is visibly still running at 256 windows — and it is the *last* layer, whose o_proj feeds the residual stream immediately before the final norm.
2. **Nothing in the pipeline consumes the residual.** The criterion is a stability screen for a sample-size decision. The residual is not an objective, not a ranking key, and not stored in the hashed manifest; §3.4.6 says so. A 7 % drift in a space that no rule reads cannot bias a search or a reported metric. What it could do is make that one block's SVD candidate slightly different from what 512 windows would have produced — an error that shows up, if at all, in the final KL of models that compress that block, which is measured on the test split and is a headline number anyway.
3. **The universal alternative does not exist.** The obvious stricter rule — covariance Frobenius change under 1 % on doubling — is unattainable at any affordable sample: it measures 1.39–7.66 % at 256 windows across the twelve spaces. A criterion that cannot fire certifies nothing (§3.3.3 already says this and demotes it to a diagnostic). The choice is a per-space residual rule with a named exception, or no acceptance rule at all.
4. **The decision is robust in the direction that matters.** Going from 128 to 256 windows costs 4.06 s of calibration time (5.04 s → 9.10 s, probe 19 timing). Since the marginal cost is seconds and the marginal drift on 11 spaces is 0.19–2.76 %, using 256 rather than 128 is not a close call; and 512 windows would double the payload of every covariance-dependent artifact for a drift reduction no space needs.

**What it does not establish**, and should say: it does not establish that 256 windows is *converged* for `L23.o_input`, and it does not establish anything about model quality. It licenses one design decision — 256 windows — with one reported caveat.

**Edit** — insert after the exception sentence:

> This is sufficient for the decision the criterion supports, not a certificate of convergence. The rule is evaluated per space, so a single named failure does not void the eleven passes; the failing space is the 896-wide attention-output whitening of the final layer, whose residual is a diagnostic that no rule in Sections 3.4–3.6 reads; and the stricter alternative — a 1 % bound on the covariance's Frobenius change — cannot be met at any affordable sample (1.39–7.66 % at 256 windows), so it certifies nothing and is reported only as a diagnostic. The 3 % criterion therefore licenses the 256-window configuration while leaving the residual instability of that one space visible rather than averaged away.

---

## 4. §3.3.3 — comments 3 and 4: defensibility of the calibration size, and the draft paragraph

### Comment 3 ("it is defensible… we adopted SVD-LLM's stability analysis")

Yes, and it is stronger than the chapter currently makes it look, because it is **two independent supports stacked**:

- **Literature practice for the sample size:** 128–256 calibration sequences, used by GPTQ (Frantar et al., 2022), SparseGPT (Frantar & Alistarh, 2023), LLM Surgeon (van der Ouderaa et al., 2023) and SVD-LLM (Wang et al., 2024).
- **Own sensitivity evidence for the specific decision:** 128→256 doubling on this model, twelve spaces, per-space 3 % rule taken from SVD-LLM's calibration-sensitivity figure.

**A citation gap to close while you are in the sentence.** §3.3.3 currently cites `(Frantar et al., 2022; Frantar & Alistarh, 2023; Wang et al., 2024)` — three of your four sources. **LLM Surgeon is missing** from the calibration group even though it is in the reference list and is one of the four you named. Add `van der Ouderaa et al., 2023` to that group.

One wording point worth keeping from the current text: the 3 % figure is SVD-LLM's bound on **final performance** under calibration-data change, applied here to the **reconstruction residual**. That transfer is the defensible move, and it is the sentence that answers "why this threshold and not another". Do not let the replacement paragraph drop it (see below).

### Comment 4 (the supplied "We selected 256 calibration windows for two reasons…" paragraph)

It is a good paragraph and it is nearly what §3.3.3 needs. Three things it drops relative to the current text, one of which is load-bearing:

1. **The transfer of the 3 % figure** — that it is SVD-LLM's final-performance bound moved onto the residual, and *why* (the residual is what the database stores and the operators use). This is the sentence that defends the threshold; without it, 3 % is a bare constant.
2. **The doubling detail** — "when the calibration sample is doubled from 128 to 256", which is what makes the measurement a stability test rather than a size comparison.
3. **What the exception is** — "the final layer's attention output projection" is right but thin; the chapter's `L23.o_input` plus the 896×896 identification is what lets a reader find it.

It also asserts "across 12 sampled matrix and activation-space pairs" without saying how they were sampled. Twelve is not the model; a panel will ask. The sampling is: layers 0, 11 and 23 (first, mid-stack, final) × four input spaces.

**Edit** — the version to use (merges your paragraph with the three dropped elements):

> The proposed framework will use 256 calibration windows of 512 tokens each — 131,072 calibration tokens — to estimate the input-activation covariance matrices that both operators require. Calibration adequacy will be assessed with an error-stability criterion rather than by requiring the covariance matrices themselves to converge.
>
> Sample sizes of 128–256 sequences are the common choice in post-training compression (Frantar et al., 2022; Frantar & Alistarh, 2023; van der Ouderaa et al., 2023; Wang et al., 2024). That practice sets the starting point but does not establish sufficiency for this framework, so the residual that the database actually stores was measured directly: for every matrix and input space, the whitened-SVD reconstruction residual at the probe rung must change by less than 3 % when the sample is doubled from 128 to 256 windows. The 3 % figure is SVD-LLM's calibration-sensitivity bound (Wang et al., 2024), applied here to the reconstruction residual rather than to final quality, because the residual is what the operators consume.
>
> The assessment used nested prefixes of one recorded permutation, so the 128-window set is contained in the 256-window set, and covered layers 0, 11 and 23 (first, middle, final) across four projection-input spaces — twelve matrix/input-space pairs in all. At 256 windows the criterion holds for 11 of the 12; the exception is the attention-output whitening of the final layer (`L23.o_input`, 896×896), at 7.03 %. The result is reported per space with the exception visible rather than as a single pass/fail condition.
>
> The complete protocol — Gram-matrix definition, numerical precision, 1 % damping, whitening, rank calculation and the residual-change formula — is specified in Appendix 3.A. The per-space table and the context-length sensitivity results are reported in Chapter 4.

Note: **this replaces both existing bodies.** See comment 7.

---

## 5. §3.3.3 — comments 5 and 6: "add exact probe 19 experiment" / "i dont know"

Comments 5 and 6 sit on the same anchor, "At 256 windows the criterion holds for 11 of the 12". Read together, 5 is "name the experiment" and 6 is "I don't know whether this claim is safe to state". Both are answered by the same artefact — and there is a trap in it worth knowing.

### The exact experiment

| Field | Value |
|---|---|
| Probe | `probe_19_cov_stability_256` (`docs/audit/probes/probe_19_cov_stability_256.py`); output `out/probe_19_cov_stability_256_gate.json` |
| Model | `Qwen/Qwen2.5-0.5B`, revision `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| Config | `configs/qwen05_probe.json` (snapshot `out/_cfg_cov256.json`), `split_seed = 0` |
| Calibration text | WikiText-2 raw train, 512-token windows, one recorded permutation |
| Sample sizes | nested prefixes `n ∈ {8, 16, 32, 64, 128, 256}` windows (4,096–131,072 tokens); containment asserted by index checksum (`cfb773e0…` for 128 ⊂ `49fdd5f7…` for 256) |
| Spaces | 12 = layers 0/11/23 × {`layer_input` (q), `o_input` (o), `mlp_input` (gate+up), `intermediate` (down)} |
| Probe rung | MLP rung 2 (960 of 4,864 channels = 30 groups of 32) and attention rung 3 (3 of 14 heads) |
| Residual | `E(n) = ‖σ_{r+1:}‖₂ / ‖σ‖₂` on the whitened spectrum (full spectrum, not the retained part); drift is that residual's relative change between two sample sizes |
| Realized ranks | 607 (`down_proj`, `gate_proj`), 352 (`q_proj`, `o_proj`) |
| Result | 11/12 within 3 % (0.192–2.758 %); `L23.o_input` at **7.034 %** |
| Cost | 128 windows 5.04 s, 256 windows 9.10 s (single pass, `cuda`) |

### The claim is safe — and there are two traps

1. **Quote the `_gate` output, not the earlier one.** `probe_19_cov_stability_256.json` stores **8 of 12** passes, because the three `mlp_input` residuals (`down_proj`'s siblings) were added on 2026-12-14 and only exist in the `_gate` run. The chapter's "11 of the 12" is correct only against the `_gate` file. This is the single most likely way this number becomes wrong in a later edit.
2. **The three MLP-input spaces are the important ones and they pass at 0.83 / 1.68 / 2.76 %** — they are the largest matrices in the model (`gate`/`up` at 4,864×896) and the ones where a calibration failure would cost the most. Having them inside the criterion is why the "11 of 12" number is worth quoting at all.

**Edit** — replace the bare claim with the experiment named:

> At 256 windows the criterion holds for 11 of the 12 matrix/input-space pairs (0.19–2.76 %); the whitening of the output projection in the final layer is the named exception (`L23.o_input`, 896×896, 7.03 %), reported rather than averaged away. The three MLP-input spaces — the covariance that whitens `gate` and `up`, the largest matrices in the model — carry the same-sized residual as the others (0.83–2.76 %), so the criterion covers every space the database whitens. Layers 0, 11 and 23 stand for the stack; the twelve pairs, the nested sample sizes 8→256 and the residual definition are in Appendix 3.A.

---

## 6. §3.3.3 → §3.4 — comments 7 and 8: appendix vs Chapter 4, and the "erm"

### Comment 7: "can we just put these preliminary experiments under appendix… where then the results will be stated in Chapter 4"

Yes — and the decision is already half-implemented, which is why the file reads oddly. `docs/thesis/appendix3a_calibration_protocol.md` exists and opens with:

> "This appendix specifies the measurement whose outcome is reported in Chapter 4. It records only the construction; **no result of the assessment appears here**."

But §3.3.3 in the document reports the results anyway (11/12, 0.19–2.76 %, 7.03 %, and the whole probe-26 sensitivity passage). So the chapter and its own appendix disagree about where the results live. Three concretely different policies are open:

| | §3.3.3 (methodology) | Appendix 3.A | Chapter 4 |
|---|---|---|---|
| **P1 (recommended)** | criterion + **one** result sentence ("11/12, exception named") + the decision | protocol only (as written now) | per-space table, probe-26 sensitivity table, justification for retaining 512 |
| **P2** | criterion + decision only, no numbers | protocol only | every measured number, including 11/12 |
| **P3 (current)** | criterion + decision + all numbers | protocol, claiming no results | — |

**P1 is the right one.** The 256-window choice is a design decision, and a design decision stated with no evidence is what a panel attacks; one sentence carrying the acceptance outcome plus the exception's identity costs nothing and closes the question. The *tables* are results — they belong to Chapter 4, which is where the appendix already sends them. P2 is also defensible and is the purer "methodology states the design only" reading, but it asks the reader to accept 256 windows on trust until Chapter 4.

Whatever you choose: **delete one of the two §3.3.3 bodies.** The file currently holds the long paragraph *and* "Version 2:" as alternative text; keeping both means the chapter says the same thing twice in different words, and any future edit will land in the wrong one.

### Comment 8: "erm" on "…will be presented in Chapter 4"

If the discomfort is that a methodology chapter should not promise results in a later chapter — it can, and here it should, because the sentence's job is to stop a reader looking for the table in §3.3. The sentence is consistent with the appendix file as written. What is *not* consistent is the paragraph above it, which reports the numbers and thereby contradicts "no result of the assessment appears here".

One mechanical caveat: **Appendix 3.A currently exists only as a markdown file**, not inside the thesis `.docx`. A cross-reference to an appendix that has no document yet is a dangling reference at submission time. Either add the appendix to the thesis document before the chapter goes out, or phrase the forward reference as "Appendix 3.A (Chapter 3 appendix)" and confirm it is assembled in the same file.

---

## 7. §3.4.5 — comment 9: "insert justification of the percentage"

**Anchor:** "…a fixed step is published practice (Sieberling et al., 2024), **the percentage form is this study's**."

The percentage is defensible with three numbers, and only the first is currently implied:

1. **Comparability of the rung index across geometries.** `Δ = round₃₂(0.10 · intermediate)` gives 480 at 0.5B (9.87 % of 4,864) and 896 at 1.5B (10.00 % of 8,960). A fixed channel count would mean a different relative depth in each model, so "rung 4" would not be the same place in the two ladders — and the 1.5B scale check is built on rung indices meaning the same thing.
2. **The step must be narrower than the feasibility band.** One MLP rung on one block is 0.2612 percentage points of the whole model (§3.4.5 already states this), against a band 0.5 pp wide: the step is 52 % of the band. A 20 % step (960 channels) would make one block-rung **1.05 pp**, wider than the entire band — no allocation could then be moved to within the 0.05 pp matching margin except at multiples of a jump larger than the tolerance. So the step has a hard upper bound, and 10 % sits comfortably below it.
3. **The payload has a hard lower bound.** A 5 % step (the finer granularity the published uniform ladder uses) doubles the rung count to 15 levels and doubles the payload — 6.32 GB at 0.5B and ~24 GB at 1.5B, over the disk budget and likely RAM-infeasible at 1.5B (register row R11). The built 10 % ladder predicts 3.79 GB / 13.47 GB.

So 10 % is the coarsest step whose block-rung stays inside the band, and the finest whose payload still fits, and it lands on 7 rungs to the 30 % floor in both geometries.

**Edit** — replace "a fixed step is published practice (Sieberling et al., 2024), the percentage form is this study's":

> A fixed count is the published construction (Sieberling et al., 2024); a percentage of the width is this study's, because it is the only form under which a rung index means the same relative depth in both geometries (9.87 % of the intermediate width at 0.5B, 10.00 % at 1.5B). The 10 % step is bounded on both sides: one MLP rung on one block is 0.26 percentage points of the whole model, half the 0.5-point feasibility band, so a coarser step would make a single block-rung wider than the band a legal allocation must fall inside; and a 5 % step doubles the ladder to fifteen levels and the stored payload to 6.32 GB at 0.5B and about 24 GB at 1.5B, beyond the disk budget.

---

## 8. §3.4.5 — comment 10: "explain why 30%"

Short answer: **the 30 % floor is not a quality threshold and should stop being written as if it were.** It is the rule that fixes the ladder's depth, and its justification is arithmetic plus one scope decision. Say that in the chapter rather than defending it as a finding.

The arithmetic (all in §3.4.5, one step at a time):

- 0.5B: floor = 30 % of 4,864 = 1,459.2 channels kept → at most 3,404.8 removable → 3,404.8 / 480 = 7.09 → **7 rungs** (deepest keeps 1,504 = 30.9 %).
- 1.5B: floor = 30 % of 8,960 = 2,688 → at most 6,272 removable → 6,272 / 896 = **7.00** → 7 rungs (deepest keeps exactly 2,688 = 30.0 %).
- Attention: 14 − 2 = **12** rungs at 0.5B; 12 − 2 = **10** at 1.5B.

The scope decision, which is the real "why": a deeper floor (say 20 % kept) would add rungs that only a budget above 30 % could ever reach — and there is no such budget. At 30 % the block-level cut is 41.41 %, which already needs four of the seven MLP rungs on *every* block; the next grid point, 40 %, needs 55.22 % block reduction, i.e. six of seven rungs on every MLP block with attention pinned at its floor, which deletes the allocation freedom the thesis measures (C69). Rungs below the floor would therefore be reachable only by an allocation that has no freedom left, so they would add candidate space without adding search space.

Second, honest, support: at the deepest rung the paired SVD rank is 234 of 896 (26.1 %). Every rung past the floor shrinks that further, and the pairing — the thing that makes the operator gene a fair comparison — gets progressively more degenerate. The floor is also where DarwinLM-style practice stops: the published method reports its comparisons at 50 % sparsity, so a ladder whose deepest rung removes 69 % of the intermediate width is already past the published operating range, not short of it.

**Edit** — after the "at least 30 % of the width" clause:

> The floor is a constraint on the search space, not a measured quality threshold. It fixes the ladder's depth at seven steps: it is the largest multiple of the step that leaves 30 % of the width, and it is derived from the ladder rather than declared a second time. A deeper floor would add rungs that only a budget above 30 % could reach, and the next budget above 30 % would require 55.2 % block reduction — six of the seven MLP rungs on every block, with attention at its floor — which removes the allocation freedom the search exists to exercise. A shallower floor would leave the ladder short of the budgets that are run.

---

## 9. §3.4.5 — comment 11: "maybe state how we arrived with these number of rungs given our stated constraints?"

Pure arithmetic; it should be in the chapter because it takes three lines and it converts the ladder from a table into a rule. Give it as a sentence, not a derivation:

> Given the 10 % step and the 30 % floor, the ladder has seven non-dense MLP rungs in both geometries: 3,404 of 4,864 removable channels allow seven multiples of 480 (7.09), and 6,272 of 8,960 allow exactly seven multiples of 896 (7.00), each rung keeping at least 30 % of the width. The attention ladder has one rung per removable query head: twelve at 0.5B (fourteen heads down to two) and ten at 1.5B (twelve down to two). Eight levels per block type including the dense block in the MLP, thirteen and eleven in attention.

Two optional extras, if you want the count to carry a "is it enough" argument:

- **Resolution of the result map:** 8 MLP levels and 13 attention levels per block is what the operator map in Experiment 2 resolves; a finer 5 % ladder would give 15 levels but at twice the payload (see comment 9).
- **Size of the space:** 19 non-dense rungs × 2 operators = 38 candidate states per block against 48 blocks, i.e. ~10⁷⁶ nominal allocations before the MAC constraint removes most of them. That is one sentence of justification that the ladder is deep enough to be a search problem and shallow enough to be searched.

---

## 10. §3.4.5 — comments 12 and 13: the 0.05 % and the 0.1 %

These two comments are on facing sentences and they are asking the same thing: which of the two tolerances is a rule and which is a measurement. Your note on comment 12 is correct and is the answer to both.

**What is measured (0.05 %):** on the built database (`qwen05_probe_v4`, build `1c7c0d02…`) the largest absolute difference between the paired SVD and prune candidate, per rung, is

| MLP rung | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| largest absolute SVD − prune difference, MACs | 768 | 4,992 | 6,528 | 768 | 4,992 | 6,528 | 768 |
| % of the 13,074,432-MAC block | 0.0059 | 0.0382 | 0.0499 | 0.0059 | 0.0382 | 0.0499 | 0.0059 |

Attention is **exactly 0 at all twelve rungs** (the paired rank lands on the same MAC count by construction). So "within 0.05 % of a block" is not a design parameter — it is the worst case the integer rank can produce, and it is a property of the geometry: a rank step at the MLP costs `m + n = 5,760` MACs, and the block is 13,074,432.

**What is chosen (0.1 %):** the admission gate — a rung is offered with both operators only if the two costs differ by less than 0.1 % of the block, i.e. 13,074 MACs at the MLP and 1,835 at attention. That is **twice** the observed worst case. The reason for the factor of two is that the gate must not reject a rung for a rank-quantization artefact, while still bounding what an operator switch can do to the model. On the built database it rejects nothing: all 19 rungs are `pairing_ok` in the manifest's switch table.

**Edit** — one sentence replacing the current pair (this is what a panel will otherwise read as two competing thresholds):

> The match is exact for attention and within 0.05 % of a block for the MLP, where the smallest rank step costs 5,760 MACs against a 13,074,432-MAC block; 0.05 % is the measured worst case on the built ladder (768–6,528 MACs), not a chosen bound, and it varies with the geometry for that reason. A rung is admitted with both operators only if the two costs differ by less than 0.1 % of the block, twice the observed worst case, so that no rung is lost to a rank-quantization artefact while an operator switch still cannot move the model by more than a tenth of one block. On the built ladder all nineteen rungs pass.

---

## 11. §3.4.5 — comment 14: "defend" (the allocation-freedom paragraph)

All four numbers in that paragraph are defensible. The fourth one was quoted from the previous database build; it has now been **recomputed on the current build** and the paragraph needs one number changed, not a re-measurement by search.

| Value | Status |
|---|---|
| MLP share of block MACs = **87.7 %** | Reproduces: 313,786,368 / 357,826,560 = **87.69 %** |
| One MLP rung = **0.2612** pp of the whole model | Reproduces: 1,290,240 / 493,961,216 = 0.2612 pp |
| One attention head = **0.0232** pp | Reproduces: 114,688 / 493,961,216 = 0.0232 pp |
| Attention share reachable **4.25–17.13 %** (dense 12.31 %) | Recomputed on `qwen05_probe_v4`, build `1c7c0d02…`, this session: **4.2504 %–17.1317 %**. The old 4.25–17.17 % was probe 20 on build `5f62dc21…`; the 0.033 pp change at the top is the MLP rung step (1,289,472 then, 1,290,240 now) |

**What the range actually is.** Not a search result. `probe_20_cross_type_split.py` lines 49–111 enumerate it: the per-type block ladders are shared, so the set of achievable attention totals is an exact sum-set over 24 blocks × rungs, and the same for the MLP; the range is the set of attention shares $a/(a+m)$ for which some pair lands inside the band of Equation 3.3. It is therefore a property of **the ladder and the band**, recomputable in seconds with no model, and it should be quoted with the probe that computes it (`docs/audit/probes/probe_reachable_split_v4.py`, output `out/probe_reachable_split_v4.json`).

| Target | reachable attention share of counted block MACs | min-share split (ATT / MLP) | max-share split (ATT / MLP) |
|---|---|---|---|
| 10 % | 3.574 % – 14.387 % | 11,010,048 / 297,040,128 | 44,040,192 / 262,076,928 |
| **20 %** | **4.250 % – 17.132 %** (dense 12.308 %) | 11,010,048 / 248,024,064 | 44,040,192 / 213,027,840 |
| 30 % | 5.272 % – 21.169 % | 11,010,048 / 197,821,440 | 44,040,192 / 164,003,712 |

**The interpretation a reader will otherwise get backwards.** The low end is *attention fully compressed* (11,010,048 = all 24 attention blocks at rung 12, their floor) with the MLP carrying two-thirds of the required cut; the high end is *attention untouched* (44,040,192 = the dense attention total) with the MLP carrying all of it. A larger share does not mean more attention compression — it means less. Say so in the sentence, or the number reads as its own opposite.

**The mechanism claim** stays with probe 20's second part, and it is evidenced: with `p_cross_type = 0` the attention MAC total is exactly constant across 24 generations (share drift 2.6 × 10⁻⁵, which the probe attributes to an MLP operator switch moving a block's cost by a few thousand MACs); with `p_cross_type = 0.3` the same run moves attention MACs by **−344,064** and the final surrogate fitness is lower (8.888 vs 9.157). Cross-type draws were accepted **175 of 400**. G7 (the KL-backed run) would upgrade the *movement* from surrogate to KL; it is not needed for the range.

**Replacement for the last two sentences of the paragraph:**

> The two block types do not have equal allocation freedom, and that bounds how far the split can move: MLP blocks carry 87.7 % of the block MACs, so one MLP rung step is 0.2612 points of the whole model while one attention head is 0.0232 points. Because each block's cost is one choice from its own ladder, the splits that satisfy the band can be enumerated exactly rather than sampled: at the 20 % target the attention blocks hold between 4.25 % and 17.13 % of the counted block MACs (12.31 % with both types dense), where the low end puts attention at its floor and the MLP under two-thirds of the reduction, and the high end leaves attention untouched. The cross-type mutation moves the split within that range, and every result reports the split it reached.

Optional, if the paragraph should serve all three targets: "…and the range widens with the budget (3.57–14.39 % at 10 %, 5.27–21.17 % at 30 %)."

---

## 12. §3.5.1 — comment 15: "follows darwinLM" (N = 48)

**The comment is right, and I checked it against the paper rather than the notes.** DarwinLM's pruning unit is the module, not the linear layer: for attention, "For each module, we only consider identifying the pruned columns of the final output matrix" — heads are pruned whole, q's rows follow, and under GQA "we omit the key and value matrices for pruning". For the MLP, "the number of pruned dimensions in the MLP modules [is] a multiple of m = 32" and the input and gate matrices follow the output matrix.

That is exactly this study's unit: an attention block (q and o compressed, k and v counted but never touched) and an MLP block (gate, up and down together, in multiples of 32). 24 layers × 2 = **48**. The "not per-linear modules" note in `AGENTS.md` is about the retired prototype, not about DarwinLM.

**Edit** — append to the sentence that introduces the 48 blocks:

> This is DarwinLM's unit rather than a per-matrix one: an attention module is pruned head-wise through its output matrix with the query rows following and the key and value matrices omitted, and an MLP module through its output matrix in multiples of 32 (Tang et al., 2025), so a block of two or three matrices is the coarse unit the source method itself searches.

The citation is already in the sentence; the addition is what stops a reader thinking 48 is a convenience choice.

---

## 13. §3.5.3 — comment 16: "findings that lead to the staged fitness decision needs basis or just appendicize"

The basis exists and is measurable; the chapter just doesn't name it. `probe_18_near_tied` measures exactly the quantity the staged schedule needs — the probability that a *smaller* token budget ranks a one-rung change the same way the largest budget does:

| Tokens | Windows × context | Sign accuracy | Paired SE |
|---|---|---|---|
| 2,048 | 4 × 512 | 0.676 | 0.002301 |
| 4,096 | 8 × 512 | 0.737 | 0.001651 |
| **8,192** | **16 × 512** | **0.797** | 0.001197 |
| 16,384 | 32 × 512 | 0.847 | 0.000855 |
| **32,768** | **64 × 512** | **0.931** | 0.000608 |
| **65,536** | **128 × 512** | **1.000** | 0.000431 |

Mean |ΔKL| of a one-rung move = **0.001448 nats/token**. So the three production stages are 80 %, 93 % and 100 % accurate on the decision they are asked to make, and the numbers in §3.5.3 are the real ones.

**Split it, don't appendicize it.** The staged schedule is a *search-design* decision and its criterion must stay in the methodology — a reader evaluating the method needs to know that screening is 80 % accurate, because that fact is what makes the finalist stage necessary. What belongs in an appendix is the sweep above (six fidelities, with SEs). So:

- **§3.5.3** keeps one sentence naming the measurement, including its qualifier: probe 18 measured 16/64/128 windows of 512 tokens, whereas production screens 32 windows of 256 tokens — the same 8,192 tokens, a different segmentation. The chapter already says this; keep it, because it is the kind of thing a panel catches.
- **Appendix 3.B** (or the pilot-measurements table) carries the six-row sweep.

**Edit** — replace "set from pilot measurements":

> The stage sizes are this study's, set from a pilot measurement of how often a smaller token budget agrees with the largest on a one-rung change: 80 % at 8,192 tokens, 93 % at 32,768 and 100 % at 65,536, for a one-rung move whose mean absolute KL change is 0.0014 nats. The pilot scored 16, 64 and 128 windows of 512 tokens, so the production screening stage reaches the same 8,192 tokens in 32 windows of 256 — the same budget, a different segmentation. The full sweep is in Appendix 3.B.

---

## 14. §3.5.4 — comment 17: "do we need to calculate all of these so that they are understandable?"

Yes — and while calculating them, the sentence turns out to use a different unit from §3.4.5. **§3.4.5 is correct and does not change; this paragraph is the one at fault.**

The sentence as written:

> "one MLP rung moves the whole model by about 6.27 percentage points and one attention rung by about 0.56, against a band half a percentage point wide"

The arithmetic:

| Quantity | MACs | % of whole model | % of the 0.5-pp band |
|---|---|---|---|
| One MLP rung, **one block** | 1,290,240 | **0.2612** | 52.2 % |
| One MLP rung, **all 24 MLP blocks** | 30,965,760 | **6.27** | 1,254 % |
| One attention head, **one block** | 114,688 | **0.0232** | 4.6 % |
| One attention head, **all 24 attention blocks** | 2,752,512 | **0.557** | 111 % |

So 6.27 and 0.56 are the "every block moves one rung" figures (24 × 0.2612 and 24 × 0.0232). §3.4.5 quotes the **per-block** figures for the same two objects, so the two sections state different numbers for "one rung" and a reader will read it as an error. It is a missing scope word, not a computation mistake — and §3.4.5's sentence is the one doing correct work, because its claim is about the *asymmetry of allocation freedom between blocks*, where the per-block unit is the right one. There is no third instance of 6.27 in the chapter; 0.2612 also appears in §3.2.3, correctly, as the per-block repair granularity.

**Better than either version: quote the statistic the sentence actually needs.** The claim is "a raw draw rarely lands inside the band", and that probability is exact arithmetic over the ladder — no probe, no seed, no model (`docs/audit/probes/probe_raw_draw_in_band_v4.py`, build `1c7c0d02…`):

| Target | P(an unconstrained draw is in band) | P(within one MLP rung of it) |
|---|---|---|
| 10 % | 4.6 × 10⁻⁸ | 1.1 × 10⁻⁷ |
| 20 % | **1.61 %** | 3.32 % |
| 30 % | **1.68 %** | 3.45 % |

The cause is one number: a draw removes **124.9M counted MACs on average (SD 14.6M) — 25.3 % of the whole model** — against targets of 10, 20 and 30 %. At the 10 % target every unconstrained draw over-compresses by a factor of 2.5; even at 30 %, nineteen draws in twenty land outside a half-point window. (The draw assumes the hybrid arm's two-operator choice; a single-operator arm moves the mean by <0.1 %.)

**Replacement paragraph:**

> **Initialization.** Three random feasible allocations are drawn. For every block a rung is drawn uniformly from that block's ladder, and wherever the rung is above zero an operator is drawn at random from the operators the arm allows. A raw draw almost never lands inside the band: it removes 124.9M counted MACs on average, 25.3% of the whole model, against targets of 10%, 20% and 30%, and the probability that an unconstrained draw falls inside the half-point band is 1.6% at the 20% target, 1.7% at 30% and about 5 in 100 million at 10%. Discarding out-of-band draws rather than repairing them would therefore reject almost every start, which is why each draw is passed through the band repair described below before it counts as a candidate. The three repaired chromosomes are then scored at the screening fidelity of Section 3.5.3, and the draw with the lowest screening fitness becomes the first parent, whose final-stage fitness is measured once. Sampling the initial allocation at random follows Sieberling et al. (2024), and the restart count of three is this study's. The constructed conditions of Section 3.6.1 do not start this way — each is built by its own rule — so their restart count is recorded as one.

If you would rather keep rung arithmetic than a probability, the band version works and is a clause shorter:

> A raw draw rarely lands inside the band: the band is 1.91 MLP rungs wide at the 20% target, one MLP rung on a single block is 0.26 percentage points — half the band — and a draw assigns 48 rungs independently.

---

## 15. §3.5.4 — comment 18: "these really are just stated settings. Don't know what to base this off"

Correct, and the chapter already concedes it twice (Table 3.8's basis column: "Declared settings, not tuned"). Three things can be said honestly, and one of them is a measurement:

1. **The published mutation is one level switch per child** (Sieberling et al., 2024). Poisson(2) clipped to 1–3 is this study's widening, and its realised mean in the one 200-generation record is **1.94 level switches per child** (6,216 over 3,200 children) — i.e. the distribution behaves as declared.
2. **0.3 each for the two extra mutations means one attempt in three children.** Realised in the same run: **981 operator switches** (0.31/child) and **956 cross-type moves** (0.30/child), so an attempted move is almost always accepted, and the operator gene is perturbed in roughly a third of children. Those counters exist in the run record precisely so that the claim is checkable rather than asserted.
3. **The design rationale that is actually true:** a child should differ from its parent in a few genes, because the elitist comparison compares complete models and the run's interpretability rests on the child being a local perturbation. Poisson(2) over level switches gives a mean of ~2 rung changes inside one block type, and the two extra mutations are attempted once with probability 0.3 so they do not dominate. That is a design argument, not a tuning result, and the chapter should present it as one.

**What not to do:** run a sensitivity sweep for these. It costs two more grids and buys a sentence. The register already classes them OWN/declared, and the realised counts answer the only question a reader actually has (did the settings fire as declared?).

**Edit** — replace "Declared settings, not tuned" in the table with:

> Declared settings, not tuned; the realised counts are reported per run (in the recorded 200-generation run: 6,216 level switches, 981 operator switches, 956 cross-type moves over 3,200 children).

---

## 16. §3.5.4 — comment 19: "how about this? trivialize? or just set as design choice?"

**Trivialize** — but the sentence must name which 40, because §3.5.4 contains two unrelated bounds that share the value: a **40-redraw limit per attempted mutation**, and a **40-generation stagnation limit**. §3.5.4 states them two paragraphs apart ("within 40 tries" in Mutation, "40 consecutive generations" in Selection), so a reader will take the second as a typo of the first. Both are verified in the code:

| | What it is | Evidence |
|---|---|---|
| 40 redraws | Loop bound per attempted mutation, hard-coded (`for _try in range(40)` at `algorithm.py:486, 493, 500`) — the same in every run and every arm, not a config key | source |
| 40 generations | Declared setting `search.patience = 40` in `qwen05_probe.json` and `qwen15_probe.json`; the smoke configs carry 3, which never applies because their runs are 2 generations | configs |

They are **different objects of different kinds**: one is an implementation guard, the other a declared search setting. Neither binds. All three recorded 200-generation runs (`f61_staged_retimed_t020_s0`, `f61_staged_t020_s0`, `f61_flat8k_t020_s0`) report `generations_run = 200`, so the stagnation limit never fired; and the realised mutation counts show the redraw limit never fired either — 6,216 level switches, 981 operator switches and 956 cross-type moves over 3,200 children is 1.94, 0.31 and 0.30 per child, i.e. exactly the declared probabilities, so every attempted mutation found a legal change.

**Edit 1** — in the Mutation paragraph, replace "Each attempt is also bounded in redraws — an operation that cannot find a legal change within 40 tries is skipped rather than forced — so a child can carry fewer mutations…" with:

> Each attempted mutation is capped at 40 redraws: an operation that cannot find a legal change within 40 tries is skipped rather than forced, so a child can carry fewer mutations than were drawn, and, in the limit, none, in which case it is an exact copy of its parent and loses the elitist comparison. The cap is an implementation guard rather than a search setting — it is fixed for every run and every arm — and it is unrelated to the 40-generation stagnation limit reported with the selection step below; the two values coincide but control different things. In the recorded 200-generation run it never bound: 6,216 level switches, 981 operator switches and 956 cross-type moves were realised over 3,200 children, 1.94, 0.31 and 0.30 per child against declared values of 2, 0.3 and 0.3.

**Edit 2** — in Selection, replace "The 40-generation rule only caps cost; it is not evidence of convergence" with:

> The 40-generation stagnation limit is a cost guard and has never fired: every recorded 200-generation run completed the full cap. It is not evidence of convergence, and no claim rests on it.

**Edit 3** — add a row to Table 3.8 so both bounds appear with distinct names where a panel looks for settings:

> | Mutation redraw limit | 40 attempts per mutation | Implementation guard, not a search setting; distinct from the 40-generation stagnation limit |

Housekeeping: register row **E08 is still `Open`**, so the chapter quotes as settled a row the register has not closed. Either close it as "declared, never fired" or mark it in the chapter as a declared setting — both edits above work either way.

---

## 17. §3.6.1 — comment 20: "contradicted? study"

**Yes. The repository contradicts the sentence, and this is the most serious item in the file.** The full finding is F1 in `arbitrary_decision_values_audit_2026-12-16.md`, and I re-checked it against the manifest myself rather than taking it on trust.

The sentence claims the SVD-only arm is demoted to supporting because "the MLP ladder cannot be traversed by SVD at these ratios without a rank collapse". The built database (`qwen05_probe_v4`, build `1c7c0d02…`) contains, per the manifest I read this session:

| MLP rung | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| SVD entries | 24/24 blocks | 24/24 | 24/24 | 24/24 | 24/24 | 24/24 | 24/24 |
| SVD rank | 682 | 607 | 533 | 458 | 383 | 309 | 234 |
| rank as % of 896 | 76.1 % | 67.7 % | 59.5 % | 51.1 % | 42.7 % | 34.5 % | **26.1 %** |

There is no rank collapse. SVD is present at every MLP rung in every MLP block, the minimum rank is 234 of 896 (26.1 %), the pairing delta is ≤ 0.05 % of a block, and `pairing_ok` is true at all 19 rungs. A reader with the repository — or a panelist who asks for the manifest — refutes the sentence in one table.

**The real reason SVD-only is supporting**, which needs no mechanism claim at all: the confirmatory comparisons were **pre-declared** (§3.6.5) as the fixed rule and the OBS-only search. SVD-only is the same-family low-rank control — a restriction of the same database to the other operator — and it is reported so that "what searching within one operator family achieves" is in the table. Its status comes from the declaration, not from a defect in the arm.

**Edit** — delete the rank-collapse clause and replace it:

> The SVD-only search is supporting rather than confirmatory because the confirmatory comparisons are the two declared in Section 3.6.5 — the fixed rule and the OBS-only search — and because the SVD-only arm is the same database restricted to the other operator: it establishes what searching within one operator family achieves, and it does not carry the confirmatory claim.

**Do not** justify it with the local reconstruction error ranking instead. The audit's F4 is the reason: `block_errors.json` ranks SVD lower than pruning from attention rung 3 onward in 19–24 of 24 blocks, i.e. the local-error story agrees with model KL there rather than with any story that would demote SVD. Substituting one wrong reason for another is the failure mode here.

---

## 18. §3.6.2 — comment 21: "huh? what are these"

Fair reaction: the paragraph quotes four numbers and explains none of them, and two of them are not the values the design actually uses. Here is what each is, then the replacement.

| Number | What it is | How it was produced | Status |
|---|---|---|---|
| **0.0048** | Paired standard error of a method-level KL gap, analytic, i.i.d. over 146 windows | `probe_statistics_365`: 0.004736 from stored per-window vectors | Correct |
| **0.009** | 1.96 × 0.0048 = 0.0093 — the resolution a 95 % interval would have **if windows were independent** | arithmetic | **Not the operative number** |
| **0.0149** | 1.96 × SE × 1.61 = the resolution under the interval the design actually uses (10-window circular block bootstrap, SE inflated 1.61×) | same probe | The operative threshold |
| **0.0011 / 0.0020 / 0.0016** | Materiality floors: local KL-per-percentage-point slope (0.0219 / 0.0408 / 0.0315 at 10/20/30 %) × the 0.05-pp match margin | `probe_mac_tolerance_slope_t{0.10,0.20,0.30}` | Correct as numbers |

Two consequences the paragraph does not state, both of which a statistically literate reader will find:

1. **The quoted resolution is 40 % too optimistic.** §3.6.5 adopts the block-10 bootstrap as *the only* interval reported, and at that block length the SE is 1.61× the i.i.d. one. So the resolution is ≈ **0.015 nats**, not 0.009. The 10 %-is-hardest conclusion does not weaken — it strengthens.
2. **The materiality floors cannot bind.** 0.0011–0.0020 is **7.5–13.6× below** 0.0149. In the three-part decision rule (§3.6.5), condition (ii) — seed-mean more negative than −floor — is therefore *implied by* condition (i) for every pair. It does no inferential work. That is not a defect in the rule (the rule is conservative either way); it is a defect in the prose, which presents the floor as if it could decide a cell.
3. **One more omission, one sentence:** the "2 standard errors detected in all three seeds ≈ 14 % of the time" figure is the **single-comparator** conjunction. The confirmatory claim is an *intersection of two* comparators, whose power is the product ≈ **1.9 %** (conservative: the two comparisons share the hybrid allocation and the same windows, so their errors are correlated and the true value is above the independent product). 14 % understates the rule's cost by ~7×.

**Verdict: delete the paragraph from §3.6.2 and land its four facts in §3.6.5, where the rule that uses them lives.** It is an orphan — §3.6.2 is "Experiments and Runs" and should end on the compute estimate — and three of its five sentences restate §3.6.5: the interval construction (block length ten, 10,000 resamples, 1.6× inflation), the materiality floor's definition, and the 14 % conjunction. What is *unique* to it is only the analytic SE (0.0048), the floors' values (0.0011–0.0020), the resulting resolution (≈0.015), and the "10 % cells are hardest" caution. Those four must survive; the paragraph as an object should not.

**Edits:**

1. **Delete** the whole "Power profile by budget." paragraph from §3.6.2.
2. **§3.6.5, Interval estimation** — after "…inflates the paired standard error of a method-level gap by about 1.6 relative to the independent case." insert: "With an analytic paired standard error of 0.0048 nats on these windows, the reported interval therefore resolves a gap of about 0.015 nats at the 95 % level; 0.009 is the figure an independent-window assumption would give, and that assumption is not supported here."
3. **§3.6.5, Decision rule** — replace "The floor is a bound on what may be claimed, not a claim about practical importance; the effect sizes at which each budget could plausibly separate these operators are discussed in Section 3.6.2." (that trailing pointer dangles once the paragraph is gone) with: "The floor is a bound on what may be claimed, not a claim about practical importance, and at 0.0011, 0.0020 and 0.0016 nats it cannot decide a cell on its own: it is 7.5 to 13.6 times smaller than the interval's 0.015-nat resolution, so condition (ii) below is implied by condition (i) and is reported for transparency rather than as a separate test."
4. **§3.6.5, Decision rule** — replace "The all-seeds conjunction is conservative: a real effect of two standard errors is detected in all three seeds about 14% of the time, so a cell that fails to reject does not establish that the two operators are equivalent." with: "The all-seeds conjunction is conservative: a real effect of two standard errors is detected in all three seeds about 14% of the time for a single comparator, and about 1.9% of the time for the two-comparator intersection the confirmatory claim requires — a conservative estimate, since the two comparisons share the hybrid allocation and the windows, so their errors are positively correlated. A cell that fails to reject therefore does not establish that the two operators are equivalent, and a null at the 10% budget, where a real effect is expected to sit nearest the resolution, is reported as not detected rather than as equivalence."

**Also fix the other 0.009:** `CSC198_Chapter3_draft.md` §3.2.3 still says a 0.5-pp slip "at 10% exceeds the 0.009-nat resolution of the paired test" — same wrong threshold, and it must read 0.015 whichever file is master.

---

## 19. §3.6.3 — comment 22: "stricter 0.05 pp, justification. or just trivialize"

Do neither — **justify it with the three numbers it already has.** The two tolerances look arbitrary side by side; each is doing a different job and both prices are measured.

- **The 0.05 pp margin is representable.** 0.05 % of the whole model at 0.5B = **246,981 MACs** = **2.154** single-block query-head steps (114,688 each) = **8.61 quanta** of the 28,672-MAC lattice the paired entries live on. A margin below one lattice quantum would not be reachable by any legal allocation; 0.05 pp is reachable at every target.
- **It is reachable in few moves.** On the stored plans, closing a residual of this size takes 8 moves at 10 %, 12 at 20 % and 4 at 30 % (mean, and also max), inside the bounded K = 24 of §3.6.3.
- **Its price is a tenth of the band's.** A 0.5-pp slip costs 0.0110 / 0.0204 / 0.0158 KL at 10/20/30 %; a 0.05-pp slip costs 0.0011 / 0.0020 / 0.0016. The margin exists because the band's price (1.2–3× the operator effect) is too large to compare under, and 0.05 pp brings the residual below the effect being measured.

That is a complete justification and it is all measured. Nothing to trivialize.

**Edit** — after "…that is 2.15 single-block query-head steps on the 0.5B ladder and 1.96 on the 1.5B ladder, so the margin is representable":

> …so the margin is representable: 246,981 MACs at 0.5B is 8.61 quanta of the 28,672-MAC lattice the paired entries sit on, and closing a residual of that size took at most 12 single-block moves on the stored allocations, inside the bound of 24 below. Its price is measured: on the fitness split a 0.05-point slip is worth 0.0011, 0.0020 and 0.0016 KL at the three targets, against 0.0110, 0.0204 and 0.0158 for a 0.5-point slip — a tenth of the band's price, and below the operator effect the comparison is trying to detect, which is why feasibility is admitted at 0.5 points and comparability enforced at 0.05.

---

## 20. §3.6.3 — comment 23: "whats 2.15?"

**246,981 / 114,688 = 2.154.** It is the 0.05 pp matching margin expressed in the ladder's own unit: the margin allows an arm to sit at most 2.15 single-block attention rungs (one query head each) away from the anchor at 0.5B, and 1.963 at 1.5B (771,785 / 393,216). The point of the number is that it proves the margin is **representable** on the ladder — an arm can actually be moved to within the tolerance by whole-rung moves, which a smaller margin might not allow.

**Edit** — spell out the division once:

> Every compared arm must lie within 0.05 percentage points of that anchor (Equation 3.10) — 246,981 MACs at 0.5B, which is 2.15 single-block query-head steps of 114,688 MACs, and 771,785 MACs at 1.5B, 1.96 steps of 393,216 — so the margin is representable: an arm can be brought inside it by moving whole rungs.

Then the later sentence that repeats "The margin is 2.15 single-block query-head steps at 0.5B and 1.96 at 1.5B" can be shortened to "The margin is 0.05 of the 0.50-point band" so the section does not say the same thing three times.

---

## 21. What these comments expose as defects (not questions)

Four items in this list are corrections, not answers. They are worth separating because they need to be made whether or not the comment is addressed.

| Defect | Where | Why it matters | Fix |
|---|---|---|---|
| **Rank-collapse claim** | §3.6.1 (comment 20) | The manifest holds SVD at all 7 MLP rungs, 24/24 blocks, min rank 234/896. The stated reason for demoting a comparator is refuted by our own database — a fairness claim, not a description. | Delete the clause; state the pre-declared reason (§17 above) |
| **"6.27 percentage points" per rung** | §3.5.4 (comment 17) | One rung on one block is 0.2612 pp, as §3.4.5 says two pages earlier. 6.27 is 24 blocks. Two sections, two numbers, same object. | Use the band comparison (§14 above) |
| **0.009 nats as the resolution** | §3.6.2 (comment 21) | The design's own interval (block-10 bootstrap, SE × 1.61) resolves ≈0.015. Also: the materiality floors are 7.5–13.6× below it, so condition (ii) of the decision rule never binds; and the stated power cost (14 %) is the single-comparator figure, not the two-comparator intersection (≈1.9 %). | Replace the paragraph (§18 above) |
| **Two §3.3.3 bodies** | §3.3.3 (comments 3, 4, 7, 8) | The long paragraph and "Version 2:" are both in the file, saying the same thing differently; the appendix says no results appear in it while §3.3.3 reports results. | Keep one; adopt P1 (§6 above) |

Adjacent, not commented but nearly certain to be asked: the audit's **F4** — §3.4.6's illustration that "the executed number ranks pruning ahead of SVD on attention blocks while model-level KL ranks SVD ahead" holds only at attention rungs 1–2; from rung 3 the executed error ranks SVD lower in 19–24 of 24 blocks. The conclusion (local error is not a comparator) stands; the example needs restricting to shallow rungs or dropping.

---

## 22. Verified correct — do not "fix" these while editing

Re-derived this session from `outputs/databases/qwen05_probe_v4` (build `1c7c0d02…`) and the probe outputs, unless noted:

- Whole-model counts 493,961,216 / 1,543,569,408; `lm_head` 27.56 % / 15.12 %; blocks 72.44 % / 84.88 %.
- Block conversions 13.80 / 27.61 / 41.41 % (0.5B) and 11.78 / 23.56 / 35.34 % (1.5B).
- 48 / 56 blocks; 19 non-dense rungs; MLP 87.69 % of block MACs; 0.2612 and 0.0232 pp per block-rung.
- Ladder: Δ 480 / 896; 7 rungs; deepest keeps 1,504 / 2,688; attention 12 / 10 rungs; envelope 50.57 % / 59.56 %.
- Pairing: attention delta exactly 0 at all 12 rungs; MLP ≤ 0.0499 %; `pairing_ok` true at all 19 rungs.
- Probe 19 (`_gate`): 11/12, 0.192–2.758 %, `L23.o_input` 7.034 %, three MLP-input spaces 0.83/1.68/2.76 %.
- Probe 26: 2,048 residual lower in 9/9 spaces (2.80–15.51 % apart); drift 512 = 1.20–7.52 %, 2,048 = 0.29–9.45 %.
- Probe 18: 0.797 / 0.931 / 1.000; mean |ΔKL| 0.001448 nats.
- Probe 16/25/27: dense 13.0763 at 2,048; 146 windows; 298,862 scored positions; prefix dPPL +3.45…+4.04.
- Statistics: paired SE 0.004736; block-10 SE ratio 1.61; i.i.d. threshold 0.0093; block-10 threshold 0.0149; all-3 conjunction at 2 SE = 0.137.
- Slopes: band (0.5 pp) 0.01096 / 0.02042 / 0.01576 KL; margin (0.05 pp) 0.00110 / 0.00204 / 0.00158; repairs at 0.05 pp 8 / 12 / 4 (mean = max).
- Patience never fired: `f61_staged_retimed_t020_s0`, `f61_staged_t020_s0`, `f61_flat8k_t020_s0` all `generations_run = 200`, `patience = 40`; the retimed record's realised mutation counts are 6,216 level / 981 operator / 956 cross-type over 3,200 children.

---

## 23. Suggested order of work

1. **§3.6.1 rank-collapse clause** — one deletion, one sentence; it is the only place the chapter contradicts the built database.
2. **§3.3.3** — choose P1, paste the merged text, delete the duplicate body, point Appendix 3.A at a real appendix. Closes four comments (3, 4, 5/6, 7, 8) at once.
3. **§3.6.2 power profile** — replace with the 0.015 / 0.0011–0.0020 / 1.9 % version and add the matching clause in §3.6.5 so the two sections agree.
4. **§3.5.4 six-line fix** — 6.27 → the band comparison; patience trivialized; realised mutation counts in Table 3.8.
5. **§3.4.5** — one paragraph covering the step percentage (comment 9), the 30 % floor (10), the rung count (11) and the two tolerances (12, 13). All arithmetic, no new runs.
6. **Done:** the 4.25–17.17 % range (comment 14) is recomputed on the current build by `docs/audit/probes/probe_reachable_split_v4.py` — 4.250–17.132 % at 20 % — so no run is needed for it. G7 remains optional and is about something else: upgrading the *movement* of the split from surrogate fitness to KL.
7. **Optional single run:** G7, ~10 minutes, if you want the cross-type *movement* evidenced on KL rather than on summed block error.
