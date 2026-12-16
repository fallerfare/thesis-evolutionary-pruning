# Chapter 3 audit after the F7 decision — two objects, two states

**Date:** 2026-12-13 (23:0x) · **Supersedes:** `chapter3_reaudit_2026-12-13.md` (status columns only)
**Commits in scope:** `c6146c8` (adviser pack accepted), `250942e` (housekeeping code), `d9e99d2` (F7 frozen),
`73b052c`/`8c96167` (audit updates).
**Note on objects.** There are now two Chapter 3 files:
- the **master**, `docs/misc/CSC198_Methodology_v2.docx` — unchanged since 13:20, **contains none of F7**;
- the **working draft**, `docs/misc/chapter3_draft/CSC198_Chapter3_draft_v2.md` — rewritten into a new
  seven-section structure, last touched 22:41, **contains the F7 wording**.

They are not a sentence apart. The draft's §3.2 is the database and ladder; the master's §3.2 is models and
the MAC budget. Rebuilding the master from the draft is a chapter replacement, not a patch — and the F7
commit says exactly that ("still has to be carried into the .docx master by hand").

---

## I. Verdict

**F7 is decided correctly and the draft implements it faithfully in the body text; the master implements
none of it.** The five F7 numbers that a panel would check were recomputed here and are all right:

| Quantity | Decision | Recomputed |
|---|---|---|
| One rung on all 24 MLP blocks | 6.2689 pp | 30,965,760 / 493,961,216 = **6.2689 %** ✓ |
| One head on all 24 attention blocks | 0.5572 pp | 2,752,512 / 493,961,216 = **0.5572 %** ✓ |
| Band, δ = 0.005 | 0.50 pp = 2,469,806 MACs | ✓ |
| Margin, ±0.05 pp | 246,981 MACs = 2.15 head steps = 8.6 quanta | 246,981/114,688 = **2.15**; /28,672 = **8.61** ✓ |
| Cost-lattice GCD | 28,672 MACs = 0.0058 pp | gcd(1,290,240, 114,688) = **28,672** ✓ |

So F7's central claim — *a shared fraction has no in-band point, therefore repair is forced* — is
arithmetically true, not a preference. The draft's §3.5 argument is a faithful and well-argued rendering of it.

**What is not true is one number in the draft**: it says the 40 % target is "outside the ladder's envelope".
It is not. 40 % is below the 50.57 % whole-model envelope and needs a 55.22 % block reduction against a
69.81 % maximum. C69 dropped it because it consumes ~86 % of the MLP ladder depth, and the register
explicitly forbids the envelope comparison ("Do not compare `max_whole_reduction` with
`target_block_reduction`"). The draft states the wrong reason in two places (§3.2 and §3.7's M07 row).

**Three old defects are now resolved in code** and the master's text is consequently true: strict elitism at
1e-12 (`algorithm.py:612,711`), KL divided by the count it sums over (`evaluate.py` now uses `[:, :-1]` and
`n_kl`), `min_rank` wired (`config.svd_min_rank`), and `n_cov: 256` in both configs. The master's Eq. 3.7
(√Σ split vs the code's `UΣ`) is **not** resolved — C52 remains open.

---

## II. What F7 decided (for the record, in the terms a reader of the chapter needs)

| Element | Decision |
|---|---|
| Uniform comparator | *Shared-level uniform initialization with budget repair*: one nominal fraction, each block floor-snapped, deterministic single-block repair into the band, declared operator rule preserved (a block raised out of dense takes that rule) |
| Why repair | No in-band point exists at any target (2.62 / 1.04 / 1.58 pp outside); the coarse MLP move is 6.2689 pp against a 0.5 pp band |
| Static trio | Fixed rule, all-OBS, all-SVD at **one nominal allocation**; realised costs **not** claimed identical (MLP residual ≤ 0.0317 pp); each declares its operator rule (E13) |
| Not run | Uniform-within-type (a remainder rule: 7 → 2 → 9 heads), recorded as withdrawn |
| Matching | ±0.05 pp around a **common anchor = the target midpoint** (10.00 / 20.00 / 30.00 %), not "within ±0.05 pp of each other" |
| Mechanism | Prefer a compliant config; else one deterministic, fitness-blind single-block adjustment (lowest index first, by cost distance); never by KL; no second search; re-evaluate; if nothing lands, **report unmatched** |
| Interpolation | Supplementary only: ≥2 measured configs from the same arm, final protocol, same context, bracketing; search-history KL may locate but never serve as a test observation |
| Operator claims | No budget is pre-declared descriptive/claimable; per pair, `slope(target) × residual` vs the observed gap (0.0247 / 0.0428 / 0.0433 KL per pp) |
| Recorded | 10 fields per uniform arm; 7 fields per compared pair |
| Status | Decided, **implementation pending** (F7a/F7b on the board); the §8 checks must be repeated on the post-F6 database |

---

## III. F7 compliance, object by object

| F7 element | Master (.docx) | Draft (v3) | Status |
|---|---|---|---|
| Shared nominal fraction + floor-snap | Absent — "One common level, repaired into the band" | §3.5 ¶3: "one shared nominal compression fraction… snap every block to the largest candidate level not exceeding that fraction" | Draft COMPLIANT; master MISSING |
| Deterministic repair, operator rule preserved | Absent | §3.5 ¶3: "repaired into the band by deterministic single-block moves that preserve the row's declared operator rule; a block raised out of the dense state takes that rule" | Draft COMPLIANT |
| The name | Absent | §3.5 ¶3: "named shared-level uniform initialization with budget repair" | Draft COMPLIANT — but Table 3.8's fixed-rule row still says "Uniform, repaired" (see IV.1) |
| Repair arithmetic (6.2689 / 0.5572) | Absent | §3.5 ¶3: "6.27 points … 0.56" | Draft COMPLIANT |
| A **trio** at one nominal allocation | Master has the all-OBS/all-SVD pair + fixed rule, but not the "same nominal allocation" claim | Table 3.8: fixed rule, all-OBS, all-SVD rows with "One shared fraction, budget repair" | Draft COMPLIANT |
| Realised costs not claimed identical (≤0.0317 pp) | Absent | Absent | **GAP (both)** — IV.2 |
| Recorded fields (10) | "resulting rung histogram is reported with each" | 8 of the 10 listed ("realised reduction"; target-block figure missing) | PARTIAL — IV.3 |
| Matching anchor at the target midpoint | "within ±0.05 percentage points **of each other**" — the superseded rule | §3.5 ¶4: "against a common anchor: the target budget midpoint of 10.00, 20.00 or 30.00 percent" | Draft COMPLIANT; **master CONTRADICTORY** (order-dependent rule) |
| Margin in ladder units (2.15 steps / 8.6 quanta) | Absent | §3.5 ¶4 | Draft COMPLIANT |
| Adjustment hierarchy, never by KL, no second search, re-evaluate | Absent | §3.5 ¶4: "single deterministic, fitness-blind adjustment … chosen by distance in cost and never by quality, and the adjusted configuration is re-evaluated" | Draft COMPLIANT |
| Unmatched reported | Absent | §3.5 ¶5: "reported as unmatched and no comparative claim is drawn from it" | Draft COMPLIANT |
| Interpolation conditions | "compared by interpolating test KL against realized MACs" — no conditions | §3.5 ¶5: ≥2 configs, final protocol, same context, bracketing, curve shown, labelled estimate | Draft COMPLIANT except the search-history exclusion (IV.4) |
| Operator diagnostic per target | Absent | §3.5 ¶5: "local KL-versus-realized-MAC slope measured at that budget, multiplied by the pair's residual MAC mismatch" | Draft COMPLIANT |
| Accepted limitations recorded | Absent | §3.5 prose states the repair limitation; the **limitations table does not** | PARTIAL — IV.5 |
| F7a/F7b implementation | — | Not implemented in `baselines.py`/`experiments.py` (board: In progress) | PENDING, as decided |

**Net:** the draft is a faithful implementation of F7 in prose. The master would, if submitted today, state a
matching rule that F7 replaced and describe a uniform arm without its definition, its name, its repair
protocol or its recorded fields.

---

## IV. Residual defects in the working draft

1. **MEDIUM — Table 3.8 still names the fixed-rule level choice "Uniform, repaired."** The prose forbids the
   name ("never 'uniform allocation' alone"); the row should read "shared fraction + budget repair", as the
   two uniform rows do. One cell.
2. **MEDIUM — the static trio's realised costs are not disclaimed.** F7 §2 requires the chapter to say the
   three arms share a nominal allocation but may differ in realised cost (≤0.0317 pp from the MLP pairing
   residual) and that "0.00 pp by construction" is not asserted. The draft prints each arm's realised
   reduction (good) but never says they may differ. Without it, a reader assumes the trio is cost-identical.
3. **LOW — recorded-field list is 8 of 10.** Add *realised target-block reduction*; the decision lists both
   whole-model and target-block figures next to the repair counts.
4. **LOW — interpolation lacks the search-history exclusion.** F7 §4: "search-history KL may locate candidate
   configurations but cannot serve as test observations." One clause; it is what stops a reviewer asking why
   the fitness-split curve was not used.
5. **MEDIUM — the limitations table omits the F7 limitations.** Add rows for: repair breaks strict uniformity;
   the trio is not necessarily cost-identical; some pairs stay unmatched; interpolated points are estimates.
   §3.7's B03/B08 rows also still describe the *old* rules (see V.4).

---

## V. What else landed since the last audit, and its effect on the chapter

1. **The adviser pack was accepted (c6146c8).** All nine items: R07/R08, S02, V05/V06, M07 + C61–C66, E10,
   C44, D11/D12, V13/D07, D02. **S02 is the consequential one: Qwen2.5-1.5B stays out of the thesis
   matrix** — registered and buildable, no matrix runs, any scaling claim limited to one budget and one seed
   with the block-conversion caveat.
   - The **master contradicts this**: §3.6.2 commits to 21 configurations at 1.5B and §3.2.1 runs it as the
     scale check. That is now a scope contradiction, not a pending approval.
   - The **draft is compliant**: §3.2 keeps 1.5B's geometry column for the conversion argument, §3.5's run
     matrix is 45 configurations at 0.5B, §3.7 records S02 as "not in the run matrix".
2. **`n_cov: 256` is now in both configs (D02).** The master's Table 3.4 ("256 windows × 512") is now true
   of the configuration; the database still needs the v4 rebuild for the hash.
3. **Housekeeping code landed (250942e).** Strict `<` at 1e-12, KL over `T−1` divided by `n_kl`,
   `min_rank` wired, `dense_roundoff`. Three master defects close: E16, V12, C57. `tests/test_housekeeping.py`
   now covers them.
4. **C80 still not reflected in the draft's headings.** §3.3's title is "the Isolation of **Four** Splits" and
   its closing "Output" promises "**four** disjoint, seeded, recorded splits", while the body of the same
   section correctly says three and puts the local diagnostic in-sample on `cov[:16]`. Two strings; they are
   the last survivors of the retired fourth split. (The master has the full four-split table — a bigger fix.)
5. **The 40 % justification is wrong in the draft** (§3.2: "outside the ladder's envelope"; §3.7's M07 row:
   "would exceed the 0.5B ladder envelope (50.57 %)"). 40 % < 50.57 %, and the required 55.22 % block
   reduction is below the 69.81 % block maximum. The correct sentence is C69's: reachable, but it consumes
   ~86 % of the MLP ladder depth. This is the exact comparison C69 tells the chapter not to make.
6. **The grid cost in the draft matches neither measurement nor register.** §3.5 says "about 66 hours" for the
   36 searching runs (1.83 h/run). Exp. 6.1 measured **3.08 h** for one 200-generation staged run (⇒ 110.9 h);
   the register's current line is 56.7 h (1.58 h/run); the working report §8.5 already flagged the conflict
   and quoted ~110 h. The "212 hours" for the flat schedule is likewise the old 42-run figure (45 runs ⇒
   226.7 h). Pick the measured one before Chapter 4's calendar.
7. **Zero-shot is now approved but absent from the draft.** CONTRACT §III.D.2 (V05/V06, approved 2026-12-13)
   names ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande and defers execution. The draft names no
   benchmark and Table 3.10 says "Downstream benchmarks are not part of this phase" — which reads as a scope
   exclusion rather than the approved-and-deferred position. §3.7 has no V05 row.
8. **§3.7 "Decisions Carried by Default" is stale in four rows** even though its premise survives (it is an
   internal record, to be removed before submission): B08/M09 still says "equalisation to 0.05 percentage
   points **between compared arms**" (F7's anchor replaced this); B03 says "plus an all-OBS control" (it is a
   trio); the D02/D10 row still carries the retired D10 id; the M07 row carries the false 40 % reason.
9. **C52 remains unresolved in both objects.** The draft's §3.7 says the chapter assumes the √Σ split; the
   code stores `UΣ`. Either the rebuild changes the code or §3.4's equation changes to `UΣ / VᵀS⁻¹`.

---

## VI. Corrections, ordered

> **Applied 2026-12-13 (evening)** to the working draft, `docs/misc/chapter3_draft/CSC198_Chapter3_draft_v2.md`
> (413 lines). Items 1–9 below are done; item 10 (C52) is deliberately left open because it is a
> code-versus-equation choice, not a wording fix. The draft is under the gitignored `docs/misc/` path, so
> these edits are not in the repository history, and the `.docx` master is still the 13:20 file. No
> `build.js`/`methodology_v2_src/` exists in the tree, so the docx cannot be rebuilt from this machine as it
> stands — the markdown is the source of truth until that pipeline is restored or the master is hand-patched.

**F7 (the question asked)**
1. Table 3.8 fixed-rule cell: "Uniform, repaired" → "shared fraction + budget repair" (IV.1).
2. Add the trio's realised-cost disclaimer (IV.2) — one sentence after the same-scope paragraph.
3. Add *realised target-block reduction* to the recorded fields (IV.3).
4. Add the search-history exclusion to the interpolation sentence (IV.4).
5. Add the four F7 limitations rows to Table 3.10 and rewrite §3.7's B03/B08 rows to the frozen text (IV.5).

**Before the master is rebuilt from the draft**
6. §3.3 title and Output: "Four Splits" → "Three Splits"; "four disjoint… splits" → "three" (V.4).
7. §3.2 and §3.7/M07: replace the 40 % envelope claim with C69's depth-consumption reason (V.5). **Also fixed
   the same reason in Table 3.3's 40 % row ("exceeds the 0.5B envelope" → "consumes about 86 % of the MLP
   ladder depth").**
8. §3.5: replace 66 h / 212 h with one reconciled number derived from 6.1's 3.08 h per staged run (~111 h
   for 36 searching runs) and 45-run flat figures; do not quote the 42-run 212 h (V.6).
9. Add the V05/V06 position: five named tasks, approved, execution deferred; adjust the Table 3.10 row so it
   does not read as a scope exclusion (V.7).
10. Resolve C52 in one direction before the rebuild (V.9).

**Master-specific, if the .docx is being hand-patched rather than replaced**
11. Everything in §III where the master column says MISSING or CONTRADICTORY, plus S02 (drop the 1.5B runs),
    C80 (three splits), and the F7 matching rule. At that point the patch is larger than the replacement:
    rebuild from the draft.

---

## VII. Readiness

1. **Is Chapter 3 aligned with F7?** The draft is, in substance and in naming, with five small gaps above.
   The master is not aligned at all — it predates F7 by nine hours and states the superseded matching rule.
2. **Is it ready for the adviser?** The draft nearly is, once items 1–5 and 6–9 land. The master is not: it
   commits to a model the adviser removed from the matrix and to a matching rule that was replaced.
3. **What remains outside the chapter:** F7a/F7b implementation (the prose describes a procedure the runner
   does not yet perform — the same standing as §3.6.3 had before), the v4 rebuild, C52, and the T-1/rounding
   items already closed in code.
4. **The one sentence to fix first** is the 40 % reason. It is the only claim in either document that is
   arithmetically false, it appears twice, and C69 already tells the chapter not to make it.
