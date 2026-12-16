# Audit — defensibility of the OBS–SVD cost-matching numbers (Chapter 3 §3.2.3, §3.4.5, §3.6.3)

**Date.** 2026-12-16. **Scope.** The four thresholds that make the hybrid ladder and the
matched-budget comparison work: the *pairing residual* (0.05 % of a block), the *pairing
tolerance* (0.1 % of a block), the *feasibility band* (0.5 pp of the whole model) and the
*comparison margin* (±0.05 pp of the whole model).

**Artefacts audited.** `docs/thesis/CSC198_Chapter3_external.docx` (¶29, ¶68–69, ¶102–104,
¶131–136, Table 5 row 20) and its markdown source `docs/thesis/CSC198_Chapter3_draft.md`
(same sentences at L59–79, L155–178, L212, L250–254, L340–354); `src/evohybrid/{contract,config,
database,algorithm,matching}.py`; `configs/qwen05_probe.json`, `configs/qwen15_probe.json`;
`outputs/databases/qwen05_probe_v4` (`1c7c0d02…`) and `qwen15_probe_v4` (`a7e8ad76…`);
`outputs/runtime/probe_mac_tolerance_slope_t{0.10,0.20,0.30}.json`; `outputs/runtime/
probe_band_width_operational.json`; every run record under `outputs/results/`; the decision
register (`docs/vault/decisions/decision_matrix/`, rows M09, M11, C67, C68, C76, E04, B08, R09).

**Independence.** Every number below was recomputed in this session from the contract functions
and the stored manifests by `docs/audit/probes/probe_ch3_cost_matching_audit.py` (output pasted in
§8). No existing file was modified; this report and that probe are the only new files.

---

## 1. Verdict

| # | Quantity | What kind of number it is | Recomputes? | Chapter description | Severity |
|---|---|---|---|---|---|
| 1 | **0.05 % pairing residual** (MLP, per block) | *achieved* value on this seven-rung ladder at 0.5B; a genuine bound at 1.5B | **Yes**: 6,528 MACs = 0.04993 % (0.5B); 15,360 = 0.03720 % (1.5B); attention exactly 0 | True as stated, but at 0.5B it clears its own threshold by **9 MACs** and the derivable bound is 0.0661 % (0.0381 % at 1.5B) | **MEDIUM** |
| 2 | **0.1 % pairing tolerance** (per block, per rung) | *study constant whose value is set by a rounding bound*; **cannot fire** | **Yes**: 0 of 19 (0.5B) and 0 of 17 (1.5B) rungs would be rejected; gate = 1.51× (MLP) and 1.02× (attention) the worst possible residual | **Misdescribed**: Algorithm 1 row 20 and §3.4.5 describe a build-time filter that suppresses an SVD entry; the code applies it **search-time** to the operator switch and it never triggers | **MEDIUM** |
| 3 | **0.5 pp feasibility band** (δ = 0.005) | *study-defined assumption*, weakly literature-bracketed, operationally bounded **below** by the δ-sweep | **Yes**: 2,469,807 MACs at every target; 21.54 head steps = 1.91 MLP rungs | Stated as "a design choice" with no price and no necessity argument; §3.6.3's "can exceed the effect" holds against the expected prize but **not** against the protocol's own resolution | **MEDIUM** |
| 4 | **±0.05 pp comparison margin** (0.0005·M) | *study-defined, structurally justified, empirically priced* | **Yes**: 246,981 MACs = 2.153 head steps = 8.61 quanta; 1.96 steps at 1.5B | Numbers reproduce; the **argument** ("2.15 head steps, so representable") is wrong — representability follows from *margin > one per-unit step*, and K = 24 is derivable from the band, not arbitrary | **LOW–MEDIUM** |
| 5 | **Consistency of the four** | — | Denominators all correct and matched to code | One algorithmic step misdescribed, one numeral collision (0.05 % vs 0.05 pp), one register superscript off by 10×, one "target midpoint" that is not a midpoint | **MEDIUM** |

Nothing here is fatal: the ladder and the matching protocol are reproducible and the two
"achieved" numbers are honest. What does not survive an examiner's recomputation is the *reasoning*
attached to three of the four numbers, and one algorithmic claim (Q2) that the code does not
implement at build time.

---

## 2. Q1 — the 0.05 % pairing residual

The rank is solved from the prune rung's actual block MACs and rounded to an integer
(`contract.rank_for_macs`, `src/evohybrid/contract.py:369-379`, applied by
`Config.svd_ranks`, `config.py:176-189`). Recomputed for every rung of both registered ladders:

| Model | MLP rank per rung | signed Δ (SVD − prune), MACs | max abs Δ | of dense block | theoretical bound (½ rank step) |
|---|---|---|---|---|---|
| 0.5B | 682, 607, 533, 458, 383, 309, 234 | +768, −4,992, **+6,528**, +768, −4,992, **+6,528**, +768 | 6,528 | **0.04993 %** | 8,640 MACs = **0.0661 %** |
| 1.5B | 1180, 1049, 918, 787, 656, 524, 393 | −3,072, +768, +4,608, +8,448, +12,288, **−15,360**, −11,520 | 15,360 | **0.03720 %** | 15,744 MACs = **0.0381 %** |

The stored manifests agree exactly (0.5B: worst per-rung `max_pair_delta` 6,528; 1.5B: 15,360;
19/19 and 17/17 rungs carry both operators). Attention is **exactly** 0 MACs at every rung of
both models, and that is a mathematical consequence, not luck: with `q_heads·head_dim = hidden`
(896 = 14·64, 1,536 = 12·128) the solved rank is `(q − h)·head_dim/2`, an integer at every rung
(the condition `contract.require_exact_attention_pairing` now refuses anything else,
`contract.py:382-405`).

**Is 0.05 % "mathematically correct"?** As an *achieved* bound, yes, on both models. As a
*derived* bound, no:

- the worst case over any integer rank at 0.5B is half one MLP rank step = 8,640 MACs =
  **0.0661 % of the block**, which is above 0.05 %;
- the 0.05 % threshold is 0.05 % × 13,074,432 = **6,537.2 MACs**, and the ladder's maximum is
  6,528 MACs — the claim holds by **9 MACs** (0.14 % relative headroom) on rungs 3 and 6;
- the 1.5B value is 0.0372 % and its bound 0.0381 %, both under 0.05 % — so at 1.5B the chapter's
  number *is* a valid bound (5,284 MACs of slack); only the 0.5B case is a coincidence.

A reviewer who recomputes rather than reads will produce 0.066 %, ask why the chapter says 0.05 %,
and be right. The fix is one clause, not a new number (see R1 in §9).

## 3. Q2 — the 0.1 % pairing tolerance

**Where it is implemented.** Nowhere in the build. `build_mlp_block` and `build_attention_block`
append an SVD entry at **every** rung unconditionally (`database.py:256-258`, `317-319`); the
used rung appears only afterwards, when the manifest is assembled, as a descriptive flag:
`"pairing_ok": delta / block_macs <= 0.001` against the **dense** block
(`database._switch_table`, `database.py:508-528`). The only consumer is the operator-switch
mutation, which skips a `(block_type, rung)` pair when that flag is false
(`algorithm._op_swap`, `algorithm.py:458-472`, gate at 468-470). `db.allowed()` does not read it
(`database.py:741-743`), so a rung never loses an operator.

**Does it ever fire?** No, and it cannot, for any integer rank:

| | worst residual | 0.1 % gate | gate / bound |
|---|---|---|---|
| 0.5B MLP | 8,640 MACs (0.0661 %) | 13,074 MACs | **1.51×** |
| 0.5B attention (hypothetical, non-square) | 1,792 MACs (0.0977 %) | 1,835 MACs | **1.02×** |
| 1.5B MLP | 15,744 (0.0381 %) | 41,288 | 2.62× |
| 1.5B attention (hypothetical) | 3,072 (0.0558 %) | 5,505 | 1.79× |

**Origin.** Not stated in the chapter or the register. The value is the smallest round number above
the largest round-to-nearest residual any block type can produce — and the binding case is the
0.5B **attention** bound (0.0977 %), which is now moot because `require_exact_attention_pairing`
refuses a geometry where it would apply. So 0.1 % is *derived* (a rounding bound with ≥1.5×
headroom on the shipped ladders), not *observed* (it is not "2× the 0.0499 % residual" as the
2026-12-16 value audit states — that ratio is a coincidence of this ladder).

**Severity is about the description, not the number.** Algorithm 1 row 20 reads
*"if |MACs_SVD − MACs_OBS| < 0.1 % of block then add SVD entry at rung k"* — the code has no such
conditional, and every rung does carry both operators. A panel member checking Algorithm 1 against
`build_mlp_block` finds a step the build never executes.

## 4. Q3 — the 0.5 pp feasibility band

**Arithmetic.** δ = 0.005 of the dense whole-model count (`contract.budget_band`, `contract.py:268-278`;
validated `0 < δ < 0.02`, `config.py:357-360`), i.e. 2,469,807 MACs at 0.5B / 7,717,848 at 1.5B at
every target — 21.54 / 19.63 single-block head steps, 1.91 / 1.87 MLP rungs, and 5 % of the 10 %
target reduction (as §3.6.3 says).

**Is it *necessary* against the discrete ladder?** No. Nothing in the lattice requires 0.5 pp:

- the move lattice (gcd of the per-unit steps) is 28,672 MACs = 0.00580 pp at 0.5B
  (196,608 = 0.01274 pp at 1.5B), so any δ down to one quantum still contains a reachable
  allocation at every target — the anchor is off-lattice by only 0.0012–0.0035 pp;
- the recorded δ-sweep (`outputs/runtime/probe_band_width_operational.json`) runs at
  δ = 0.5, 0.25, 0.10, 0.05 pp; at 0.05 pp the search still repairs every mutation (8 / 12 / 4
  moves at the three targets — 4× the 20 % cost of 0.5 pp — with `unchanged_fraction` 0.00 at
  every δ). The file stores no rejection count, so "no mutation is rejected" is not evidence it
  carries.

So 0.5 pp is an **efficiency and robustness choice**, and the chapter currently defends it with
nothing at all ("a design choice of this study"). Two measured facts are available and absent:

- **δ ≥ one per-unit MLP step (0.2612 pp) is what keeps a single-block rung move admissible from
  mid-band.** Any δ in roughly (0.261, 0.522) pp preserves that regime, so 0.5 pp is the round
  value inside a quantisation window rather than a tuned number.
- **The band's price is measured**: 0.0110 / 0.0204 / 0.0158 nats at 10 / 20 / 30 %
  (`probe_mac_tolerance_slope_t*.json`, slopes 0.0219 / 0.0408 / 0.0315 KL per pp). That is what
  makes it "a feasibility envelope only" rather than a match — but it is the *prize* it must be
  compared with, not the resolution (below).

**The uncomfortable half of Q3 — the band is exploitable in the direction the ceiling does not
cover.** The ceiling forbids under-compression; the floor *permits over-compression* by up to δ.
At 0.5 pp that free compression is worth 0.0110–0.0204 nats, i.e. **1.6–2.9× the ≈0.007-nat
operator prize** the 10 % budget is meant to resolve. The stored records show the search does take
it: the 20 % hybrid runs sit at −0.4608 and −0.4990 pp, i.e. at or near the floor of the
0.50-point band (`outputs/results/smoke_v4/hybrid_t0.20_s0.json`, `probe20_20gen_hybrid.json`),
while the constructed arms sit at −0.2519 pp. §3.2.3's "every arm is evaluated at the counted cost its label
claims" is therefore only true to within δ, and the KL that δ can manufacture is unstated. The
matching step is what repairs this, and it is load-bearing rather than a refinement — which the
chapter does say ("a separate and tighter requirement"), but it never quantifies either side.

**One wording hazard in §3.6.3.** "a 5 % relative difference can exceed the operator effect" is
true against the expected prize (0.007) but **not** against the protocol's own resolution: at the
adopted b = 10 moving-block interval the smallest detectable gap is ≈0.015 nats
(1.96 × 0.0048 × 1.61; F2 in `arbitrary_decision_values_audit_2026-12-16.md`), and the band's
price at 10 % is 0.0110 — *below* it. Phrase the band's insufficiency against the prize, never
against a "resolution" the section does not quote.

## 5. Q4 — the ±0.05 pp comparison margin

**Arithmetic** (`matching.py:51`, `62-63`, `holds` at 70-72). 0.0005 × M = 246,981 MACs (0.5B) /
771,785 (1.5B) = 2.153 / 1.963 single-block head steps = 8.61 / 3.93 lattice quanta; anchor =
`floor((1 − R)·M)`, i.e. the band's ceiling (`anchor_macs`, `matching.py:57-59`; the same number as
`SearchProblem.budget_hi`, `algorithm.py:123`). The chapter's 2.15 / 1.96, "0.05 of the 0.50-point
band" and "one time in ten" all reproduce.

**The "so the margin is representable" argument is wrong, though the conclusion holds.** Two head
steps are not what makes a landing exist. What guarantees one is:

1. **margin > one per-unit step** (0.0500 > 0.0232 pp; 0.0500 > 0.0255 pp). Walking down in
   head steps from any residual `r` leaves a remainder `< 0.0232 < margin`, and every intermediate
   state stays inside the band because overshooting the anchor is filtered out
   (`enumerate_moves`, `matching.py:113`). So *any* residual the band can hold is closable.
2. **K = 24 is derived, not chosen**: the worst case is the band edge, `0.5 / 0.02322 = 21.54`
   steps → `ceil = 22` at 0.5B (`20` at 1.5B). K = 24 is that bound plus two spare moves
   (`matching.py:52`).
3. "8.61 quanta" is **not** an integer multiple of the lattice quantum, so a strict "multiple of
   the quantum" reading of representability would fail; the true statement is "wider than one
   quantum and one per-unit step".

**Empirical basis and attainability.** 4 of 24 stored run records already sit inside the margin
unadjusted (−0.0023 to −0.0302 pp); the other 20 need the equaliser, including every 20 % arm at
−0.2519 to −0.4997 pp. Only two of those 20 have a stored plan
(`docs/audit/chapter3/chapter3_remediation_2026-12-14/matching_replanned_smoke_v4.json`), and both
match — 8 and 9 moves, all intermediate states in band. **No adjusted configuration has yet been
re-evaluated** (no `re_*.json` anywhere), so §3.6.3's "Every adjusted configuration is re-evaluated
under the full protocol before it enters a table" is a promise the repository has not exercised.
"About one time in ten" is also an assumption of uniformity across the band; the realised residuals
cluster at the quantisation points (≈ −0.25, −0.46, −0.50), so 4/24 is not evidence for the 10 %.

**Price.** 0.0011 / 0.0020 / 0.0016 nats = **16 / 29 / 23 % of the prize** and **7 / 13 / 10 % of
the adopted 0.015-nat resolution** — a defensible equivalence-style margin (it is far inside what
the test can resolve) *provided* it is stated against one denominator (see R8).

## 6. Q5 — consistency

**What is consistent.** All four denominators match the code exactly: 0.05 % and 0.1 % are taken
over the **dense block** (`database.py:527`, where `block_macs` is `dims.mlp_block` or
`dims.attention_block` — against the prune candidate's own cost the same residual would read
0.071 % at rung 3, so the denominator matters); 0.5 pp and 0.05 pp are taken over the **dense whole
model** (`contract.py:277`, `matching.py:63`), the same denominator the budgets use. Equation 3.3's
`M_max − δM ≤ L + Σ M_i ≤ M_max` and Equation 3.10's `|M_c − M_anchor|/M_dense ≤ 0.0005` both match.

**What is not.**

- **Numeral collision.** "0.05 %" (per block) and "0.05 pp" (whole model) are the same digits four
  pages apart with different denominators. The per-block residual is 0.0013 pp — 2.6 % of the
  margin — but aggregated over all MLP blocks it is 0.0317 pp (0.5B) / 0.0279 pp (1.5B),
  **63 % / 56 % of the margin**, worth 0.0007–0.0013 nats. So "switching operator at the same rung
  leaves the budget essentially unchanged" (§3.4.5) and "every rung, and therefore the budget, is
  preserved" (§3.5.4) are both too strong: the rung is preserved, the counted cost is not.
- **Algorithm 1 row 20** (build-time conditional; see Q2) contradicts §3.5.4's own bullet, which
  describes the search-time gate correctly. Two sections, two mechanisms.
- **"less than 0.1 %"** vs the code's `<= 0.001` — a rung at exactly 0.1 % would pass.
- **"0.05 pp = 2.15 head steps … so the margin is representable"**: right number, wrong
  entailment (Q4).
- **Register drift (not the chapter):** R09 writes the residual as "≤6,528 MACs (≤5×10⁻⁵ of a
  block)" — it is 5×10⁻⁴, a factor of ten; M09/B08 say the anchor is the "target midpoint", while
  the code and the chapter (correctly) anchor at `budget_whole(target)`, the ceiling; and the band's
  price is quoted as "1.2–3× the claimable effect", a ratio whose two ends use two different
  denominators (1.22 × the 0.009 i.i.d. resolution at one end, 2.9 × the 0.007 prize at the other;
  against one denominator it is 1.6–2.9× the prize or 1.2–2.3× the i.i.d. resolution).

---

## 7. Issue register (severity-ranked)

| ID | Sev. | Finding | Evidence | Why it matters | Action | Verify |
|---|---|---|---|---|---|---|
| **R1** | MED | §3.4.5 states 0.05 % as if it were a bound; it is an achieved value on this ladder, clearing it by 9 of 6,537 MACs, while the derivable bound is 0.0661 % / 0.0381 % | probe §8; `contract.py:369-379`; manifest `switch_table` | A recomputation gives 0.066 %, which looks like a contradiction | R1 (§9) | re-run probe |
| **R2** | MED | Algorithm 1 row 20 describes a build-time `if |Δ| < 0.1 %` gate; the build adds every SVD rung and the gate is a search-time switch filter that can never fire | `database.py:256-258`, `508-528`; `algorithm.py:468-470` | Algorithm 1 is checkable line-by-line; this line is not what runs | delete/rewrite the row; say the gate is a *check* with a rounding-bound justification | `db.switch_table` (0 rejections) |
| **R3** | MED | §3.2.3 defends δ with "a design choice" only; the band's price (0.011–0.020 nats, 1.6–2.9× the prize) and the fact the search spends it (stored 20 % arms at the band floor) are unstated | `probe_mac_tolerance_slope_t*.json`; `smoke_v4/hybrid_t0.20_s0.json` (−0.4608 pp) | This is the reason matching exists; unquantified, the band reads arbitrary | R3 (§9) | slope probe |
| **R4** | MED-LOW | "2.15 head steps … so representable" is the wrong entailment; 8.61 quanta is not integral; K = 24 is underivable from the text | `matching.py:51-72`, `113`, `143-162` | The one structural guarantee the margin has is not the one the chapter names | R4 (§9) | probe §8 (`cap_needed`, `margin>head step`) |
| **R5** | MED | §3.6.3's re-evaluation promise has no instance (0 adjusted arms re-evaluated); only 2 of 20 arms that need adjustment have stored plans | `docs/audit/chapter3/chapter3_remediation_2026-12-14/matching_replanned_smoke_v4.json`; no `re_*.json` | The comparison claim depends entirely on a path never run on a real arm | run `matching.py --reevaluate` on the stored 20 % pair before the grid | presence of `re_*.json` |
| **R6** | LOW | "one time in ten" assumes uniform residuals; realised residuals cluster (4/24 inside, at −0.25 / −0.46 / −0.50 pp) | probe §8 census | A reviewer with the result files can falsify the exact phrase | hedge with "if the residual is uniform across the band" | census |
| **R7** | LOW | "0.05 %" vs "0.05 pp" numeral collision; the aggregate operator-switch cost (0.0317 pp = 63 % of the margin) is unstated | probe §8 | Two different quantities look like one | R1/R6 (§9) | probe |
| **R8** | LOW | Register R09 superscript off by 10× (5×10⁻⁵ vs 5×10⁻⁴); "target midpoint" vs the ceiling anchor; "1.2–3×" mixes denominators | `01_RESEARCH_FORMULATION.md` R09; `03_MAC_ACCOUNTING.md` M09/M11 | Register is what a later session trusts | fix the three cells (wording only) | — |
| **R9** | LOW | The only δ-sweep evidence is on `dd101fe7…` (db v3, no longer on disk); the 2026-12-16 value audit calls it "sound" while B08 says "must be re-measured after the rebuild" | `outputs/runtime/probe_band_width_operational.json` header | Citation hygiene: the conclusion transfers (ladder identical, reproduced here), but not from that file | re-run the sweep on `1c7c0d02…` or cite it as a stale-hash measurement | probe header |

## 8. Classification of the four numbers

| Quantity | Literature-supported | Mathematical consequence | Empirically validated | Study-defined |
|---|---|---|---|---|
| 0.05 % pairing residual | — (C67 is own construction) | attention **= 0** exactly, from `q_heads·head_dim = hidden`; MLP bounded by ½ rank step (0.0661 % / 0.0381 %) | the **achieved** 0.0499 % / 0.0372 % on both ladders | the choice to *report* 0.05 % rather than the bound |
| 0.1 % pairing tolerance | EvoPress's level-switch keeps cost invariant *by construction* (register #38) — form, not value | any threshold above the rounding bound is non-binding; 0.1 % is the round value above 0.0977 % | 0/19 and 0/17 rejections | the safety factor (1.5× / 1.0×) |
| 0.5 pp band | weak bracket: EvoPress Table 18 flags sparsity "more than 0.5 % below the target" — **verified verbatim**, but one-sided, in sparsity not counted MACs, and the table's own flagged values sit 0.21–0.30 pp off 50 % | band ≥ one MLP rung (0.2612 pp) keeps a single-block move admissible; window (0.261, 0.522) pp | δ-sweep: search survives down to 0.05 pp at 4× repair; band price 0.011–0.020 nats | **yes** — the value itself |
| 0.05 pp margin | Lakens (2017) supplies the *form* (prespecified equivalence bounds from the smallest effect of interest) — not the value | margin > one per-unit step ⇒ landing always exists; K ≥ band/step = 22 | price 0.0011–0.0020 nats = 16–29 % of prize; 4/24 arms already inside | **yes** |

## 9. Recommended wording corrections

**R1 — §3.4.5, SVD-pairing bullet** (replace "The match is exact for attention and within 0.05 % of
a block for the MLP, where ranks are integers."):

> The match is exact for attention — with `q_heads·head_dim = hidden` the solved rank
> `(q − h)·head_dim/2` is an integer at every rung — and for the MLP it is exact to the nearest
> integer rank: at most 6,528 of a block's 13,074,432 counted MACs (0.05 % of the block) at 0.5B and
> 15,360 of 41,287,680 (0.04 %) at 1.5B. Half of one MLP rank step is the general bound
> (0.07 % / 0.04 % of a block); the seven-rung ladder lands inside it.

**R2 — Algorithm 1 row 20 and the sentence after it** (replace `if |MACsSVD − MACsOBS| < 0.1 % of
block then add SVD entry at rung k`, and "A rung is offered with both operators only if the two
costs differ by less than 0.1 % of the block."):

> every rung stores one entry per operator; the largest cost difference between the two operators at
> a rung is recorded for the search, which offers an operator switch at that rung only when the
> difference is at most 0.1 % of the block. That bound exceeds half a rank step in every block type
> (0.07 % of an MLP block and 0.10 % of an attention block at 0.5B, less at 1.5B), so no rung of
> either registered model is withheld.

**R3 — §3.2.3, after "The band is a design choice of this study and a feasibility envelope only":**

> The width is set by the ladder, not by a quality threshold: one MLP rung is 0.2612 points of the
> whole model, so a band narrower than one rung admits no single-block move, while any width in
> 0.26–0.52 points preserves that behaviour. It also cannot act as a match — on the search-fitness
> split half a point is worth 0.011–0.020 nats, 1.6–2.9 times the operator effect the study
> expects — but it is not free: because the floor sits below the ceiling, a condition may compress
> up to δ more than its target, which is exactly the difference Section 3.6.3 removes.

**R4 — §3.6.3** (replace "which is 2.15 single-block query-head steps … so the margin is
representable"):

> which is 2.15 single-block query-head steps — wider than one step, which is what guarantees that
> some landing exists within the margin from any residual the band can hold, and at most 22 such
> moves from the band floor, which is why the bounded sequence is capped at K = 24.

**R5 — §3.6.3, last paragraph** (after "the comparison is reported as unmatched and no comparative
claim is drawn from it"):

> In the records so far, four of twenty-four arms already sit inside the margin without adjustment,
> and the two arms that have been through the deterministic equaliser needed eight and nine moves;
> the adjusted arm is a new model and is re-evaluated before it enters a table, so the adjustment
> can in principle change an arm's rank.

**R6 — §3.5.4, operator-switch bullet** (replace "every rung, and therefore the budget, is
preserved"): "the rung is preserved; the counted cost of the block moves by at most 0.05 % of the
block (6,528 MACs at 0.5B), which is 2.6 % of the matching margin for one block and 63 % of it if
every MLP block switched at the same rung."

**R7 — register cells** (wording only): R09 `5×10⁻⁵` → `5×10⁻⁴`; M09/B08 "target midpoint" →
"the target's MAC ceiling"; M09/M11/B08 "1.2–3× the claimable effect" → state one denominator.

## 10. Defence questions this audit would generate

1. *"Your MLP residual is 0.066 % by derivation but 0.05 % in the text — which is the bound?"* →
   Answer with R1's sentence; the achieved value and the bound are now both stated.
2. *"Algorithm 1 says a rung is added only if the costs agree to 0.1 %. Show me that branch."* →
   It does not exist; the gate is search-time and never fires. R2 removes the exposure.
3. *"Why 0.5 points and not 0.05?"* → The sweep answers it (0.05 pp works at 4× the in-loop repair)
   **and** the honest reason is that the band must be wide enough to be an admission rule rather
   than a match; the price of δ is the sentence the chapter currently lacks (R3).
4. *"Your search is allowed to compress half a point more than the target. Isn't that the effect
   you are measuring?"* → At 20 % that is 0.0204 nats = 2.9× the prize; the stored 20 % hybrid does
   sit near the band floor. The answer is §3.6.3's post-hoc matching **plus** the re-evaluation that
   has not yet been run (R5). This is the weakest joint in the chain.
5. *"Is 0.05 pp an equivalence bound derived from your smallest effect of interest (Lakens) or a
   round number?"* → It is a round number whose price is 16–29 % of the prize; calling it
   "derived from the smallest effect" (register B08) overstates it. Say "a pre-specified margin
   whose measured price is well inside the effect".
6. *"What does the operator switch cost?"* → ≤6,528 MACs per switched block, 0.0317 points of the
   model across all 24, not zero. R6 replaces "preserved".
7. *"Two tolerance numbers four pages apart look identical."* → Different denominators, and the
   per-block residual is 2.6 % of the margin; R1/R6 make that explicit.

## 11. Reproducing the numbers

```
$ ./.venv/Scripts/python.exe docs/audit/probes/probe_ch3_cost_matching_audit.py
wrote docs\audit\probes\out\probe_ch3_cost_matching_audit.json

================ 0.5B ================
max |pair delta|: attention 0 MACs (0.0000% of block), mlp 6,528 MACs (0.0499% of block)
  in whole-model pp: mlp 0.00132 pp per block
  rounding bound (any rank): attention 1792 MACs (0.0977%), mlp 8640 MACs (0.0661%)
  gate 0.1% would reject: 0 of 19 rungs; gate/rounding-bound headroom 1.51x (mlp), 1.02x (attention bound)
  per-rung deltas (mlp): [(1, 682, 768), (2, 607, -4992), (3, 533, 6528), (4, 458, 768), (5, 383, -4992), (6, 309, 6528), (7, 234, 768)]
  per-rung deltas (att): [0]
  target 0.10: block cut 13.80%  band 2,469,807 MACs = 0.5000 pp  margin 246,981 = 0.0500 pp  anchor off-lattice 5,734
  target 0.20: block cut 27.61%  band 2,469,807 MACs = 0.5000 pp  margin 246,981 = 0.0500 pp  anchor off-lattice 11,468
  target 0.30: block cut 41.41%  band 2,469,807 MACs = 0.5000 pp  margin 246,981 = 0.0500 pp  anchor off-lattice 17,203
  step sizes: head 0.02322 pp, mlp rung 0.26120 pp, quantum 0.00580 pp
  margin = 2.15 head steps = 8.61 quanta; band = 21.54 head steps = 1.91 mlp rungs
  cap needed for band edge = 22, K = 24; margin>head step: True; band>=mlp rung: True
  stored db 1c7c0d02: worst delta {'attention': 0, 'mlp': 6528}, of block {'attention': 0.0, 'mlp': 0.0004992951127819549}; manifest switch-table max 6528; 19/19 rungs paired

================ 1.5B ================
max |pair delta|: attention 0 MACs (0.0000% of block), mlp 15,360 MACs (0.0372% of block)
  in whole-model pp: mlp 0.00100 pp per block
  rounding bound (any rank): attention 3072 MACs (0.0558%), mlp 15744 MACs (0.0381%)
  gate 0.1% would reject: 0 of 17 rungs; gate/rounding-bound headroom 2.62x (mlp), 1.79x (attention bound)
  per-rung deltas (mlp): [(1, 1180, -3072), (2, 1049, 768), (3, 918, 4608), (4, 787, 8448), (5, 656, 12288), (6, 524, -15360), (7, 393, -11520)]
  per-rung deltas (att): [0]
  target 0.10: block cut 11.78%  band 7,717,848 MACs = 0.5000 pp  margin 771,785 = 0.0500 pp  anchor off-lattice 176,947
  target 0.20: block cut 23.56%  band 7,717,848 MACs = 0.5000 pp  margin 771,785 = 0.0500 pp  anchor off-lattice 157,286
  target 0.30: block cut 35.34%  band 7,717,848 MACs = 0.5000 pp  margin 771,785 = 0.0500 pp  anchor off-lattice 137,625
  step sizes: head 0.02547 pp, mlp rung 0.26748 pp, quantum 0.01274 pp
  margin = 1.96 head steps = 3.93 quanta; band = 19.63 head steps = 1.87 mlp rungs
  cap needed for band edge = 20, K = 24; margin>head step: True; band>=mlp rung: True
  stored db a7e8ad76: worst delta {'attention': 0, 'mlp': 15360}, of block {'attention': 0.0, 'mlp': 0.0003720238095238095}; manifest switch-table max 15360; 17/17 rungs paired

stored arms vs anchor:
  hybrid_t010_s0.json  t=0.10 hash=9a4d0c9e residual -149094 MACs (-0.0302 pp) inside margin: True
  hybrid_t030_s0.json  t=0.30 hash=9a4d0c9e residual -103219 MACs (-0.0209 pp) inside margin: True
  hybrid15_t020_s0.json t=0.20 hash=a9d975b8 residual -181094 MACs (-0.0117 pp) inside margin: True

consequences in nats (prize 0.007, adopted resolution 0.0151):
  0.5B: pairing residual 6,528 MACs/block = 0.00132 pp; 24 blocks = 0.0317 pp; headroom to 0.05% = 9 MACs; bound = 0.0661%
    t=0.10: band 0.0110 nats (1.57x prize, 0.73x resolution) | margin 0.0011 (0.16x prize, 0.07x resolution) | pairing agg 0.00070 | delta making band<prize 0.319 pp
    t=0.20: band 0.0204 nats (2.92x prize, 1.35x resolution) | margin 0.0020 (0.29x prize, 0.14x resolution) | pairing agg 0.00130 | delta making band<prize 0.171 pp
    t=0.30: band 0.0158 nats (2.25x prize, 1.04x resolution) | margin 0.0016 (0.23x prize, 0.10x resolution) | pairing agg 0.00100 | delta making band<prize 0.222 pp
  1.5B: pairing residual 15,360 MACs/block = 0.00100 pp; 28 blocks = 0.0279 pp; headroom to 0.05% = 5,284 MACs; bound = 0.0381%
    (same slopes; pairing agg 0.00061 / 0.00114 / 0.00088)

margin census over stored records: 4/24 inside the margin unadjusted
  random_t0.20_s0.json (audit_random_probe)      t=0.20 -0.4598 pp out (1c7c0d02)
  f61_flat8k_t020_s0.json                        t=0.20 -0.2274 pp out (5f62dc21)
  f61_staged_retimed_t020_s0.json                t=0.20 -0.0023 pp IN (1c7c0d02)
  f61_staged_t020_s0.json                        t=0.20 -0.2287 pp out (5f62dc21)
  hybrid15_t020_s0.json                          t=0.20 -0.0117 pp IN (a9d975b8)
  hybrid_t010_s0.json                            t=0.10 -0.0302 pp IN (9a4d0c9e)
  hybrid_t030_s0.json                            t=0.30 -0.0209 pp IN (9a4d0c9e)
  init_random_smoke.json                         t=0.10 -0.2518 pp out (5f62dc21)
  probe20_1gen_hybrid.json                       t=0.20 -0.4861 pp out (9a4d0c9e)
  probe20_20gen_fixedstart.json                  t=0.20 -0.2519 pp out (9a4d0c9e)
  probe20_20gen_hybrid.json                      t=0.20 -0.4990 pp out (9a4d0c9e)
  probe20_8gen_hybrid.json                       t=0.20 -0.4997 pp out (9a4d0c9e)
  probe20_fixedrule.json                         t=0.20 -0.2519 pp out (9a4d0c9e)
  qwen15_smoke_hybrid.json                       t=0.07 -0.2059 pp out (f05515fe)
  hybrid_t0.20_s0.json (runtime_qwen15_v4_g10)   t=0.20 -0.2246 pp out (a7e8ad76)
  fixed_rule_t0.07_s0.json (smoke_grid)          t=0.07 -0.3833 pp out (f5b4be1a)
  hybrid_t0.07_s0.json (smoke_grid)              t=0.07 -0.3822 pp out (f5b4be1a)
  prune_t0.07_s0.json (smoke_grid)               t=0.07 -0.3833 pp out (f5b4be1a)
  random_t0.07_s0.json (smoke_grid)              t=0.07 -0.3822 pp out (f5b4be1a)
  svd_t0.07_s0.json (smoke_grid)                 t=0.07 -0.3822 pp out (f5b4be1a)
  uniform_t0.07_s0.json (smoke_grid)             t=0.07 -0.3796 pp out (f5b4be1a)
  smoke_search.json                              t=0.07 -0.3849 pp out (f5b4be1a)
  hybrid_t0.20_s0.json (smoke_v4)                t=0.20 -0.4608 pp out (1c7c0d02)
  uniform_prune_t0.20_s0.json (smoke_v4)         t=0.20 -0.2519 pp out (1c7c0d02)
```

Files: probe `docs/audit/probes/probe_ch3_cost_matching_audit.py`; JSON
`docs/audit/probes/out/probe_ch3_cost_matching_audit.json`; stdout
`docs/audit/probes/out/probe_ch3_cost_matching_audit.txt`.

Two inputs of the argument above are **cited, not re-measured** here and are labelled as such: the
KL-per-pp slopes (measured 2026-12-13 on `1c7c0d02…`, `probe_mac_tolerance_slope_t*.json`) and the
≈0.007-nat operator prize at 10 % (register R04). The ≈0.015-nat operative resolution is F2 of
`arbitrary_decision_values_audit_2026-12-16.md`; only its consequences for the band and the margin
are new here.
