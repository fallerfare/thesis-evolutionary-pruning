# Chapter 3 — methodological defensibility audit

**Date:** 2026-12-14 · **Auditor:** Hermes · **Mode:** audit only — no code and no chapter edit applied.
**Object:** `docs/misc/CSC198_Chapter3_Working_Final.docx` (519 paragraphs of extracted text: 3.1–3.7,
Tables 3.1–3.9, Algorithms 1–2, Equations 3.1–3.14, 24 references).
**Authority order used (as briefed):** `AGENTS.md` / `docs/vault/CONTRACT.md` → decision register
(`docs/vault/decisions/decision_matrix/`, 16 files) → implementation (`src/evohybrid/`) and
experiment records (`outputs/`) → this chapter → literature (`docs/misc/sources/`, 40 PDFs).

**Claim tags used throughout:** **[code]** read from `src/evohybrid/` · **[artefact]** a stored file
· **[measured]** a number this session's probe printed · **[paper]** verified in a local PDF with
line number · **[deduced]** derivation shown inline · **[unverified]** needs an experiment.

**What was executed this session.**
`docs/audit/probes/probe_ch3_defensibility.py` (new, offline, no GPU, no model load) recomputes the
MAC arithmetic, the step/band/margin lattice, the calibration recount, the stage-fidelity mapping,
the excluded-attention arithmetic, the random-arm evaluation budget, the recorded-field check and the
workload. Its output is pasted in §"Reproducing the numbers" and archived as
`docs/audit/probes/out/probe_ch3_defensibility.{json,txt}`. Nine local PDFs were re-extracted and
grepped for the quoted claims (table at the end of this document).

**What this audit adds to `docs/audit/chapter3/chapter3_final_audit_2026-12-14.md` (commit `b695041`).** That
audit was a chapter-vs-register consistency pass (C1–C16). This one is a *justification* audit: it
accepts the design as written and asks whether each decision can survive scrutiny, then recomputes
the load-bearing numbers. Six findings here are new and would not have been found by re-reading the
register: **W1** (the matching margin is unreachable by the equaliser that is supposed to enforce
it), **W2** (the per-window data the decision rule needs is never recorded), **W3** (the smallest
effect of interest is defined twice, five-fold apart, and the chapter's definition makes the
equivalence bound circular), **W4** (the random control does not get the evaluation schedule the
chapter says it does), **W5** (the conjunction × intersection decision rule has ~2 % power against a
2-SE effect), **W6** (excluding `QKᵀ`/AV prices attention compression at 30 % of its real saving —
a metric asymmetry across block types, not just a "not latency" caveat). Where W1–W6 overlap C1–C16
this document says so and does not re-open them.

---

# Part A — Overall assessment

## Classification: **requires substantial methodological correction** (bounded: three fixes, none touches the research question)

The design is sound and unusually well documented. The research question is comparative and
operationalised (§3.1, §3.6.5); the operator pair is defensible; the counted-MAC convention is
locked and applied consistently (recomputed in §A of the probe); the ladder is rule-derived and validated in
`config.py`; the operators' mathematics matches the code and the unit tests; the comparator set is a
restriction of one database; the scope limits (1.5B as a direction check, zero-shot deferred,
no speed-up claimed) are all sanctioned and all stated. **What fails scrutiny is not the design but
three of the procedures wrapped around it**, and each of the three is currently described in the
chapter as working when it is not:

1. **The matched-budget comparison cannot be executed by its own rule (W1).** §3.6.3 promises that
   every compared arm lies within 0.05 pp of the anchor or is brought there by *one* deterministic
   single-block move. On the project's own stored plan, the arms sit 0.25–0.46 pp away and need
   **8–9** single-block moves; one move either leaves the residual at 4–5× the margin or crosses the
   budget ceiling and is infeasible. Table 3.9 does anticipate the *possibility* of an unmatched pair
   ("when nothing lands inside the margin the pair is reported unmatched"), but presents it as an
   exception; on this lattice the margin occupies 10 % of the feasible band, so a searched arm lands
   inside it by chance roughly one time in ten. The on-disk records are 3 of 5, and both cells the
   F7 planner was actually run on came back **`unmatched: true`**. For the confirmatory pair, an
   unmatched cell means the thesis's answer disappears.
2. **The statistical procedure has no data to run on (W2).** §3.6.5 says the analysis is computed
   "directly from the run records: per-window KL and negative log-likelihood for both models".
   `evaluate_test` returns six aggregates (`kl, ppl, dense_ppl, n_tokens, context_len, n_windows`)
   and no per-window vector **[code]**; no run record on disk carries one **[measured]**. Every
   interval, block length, sensitivity and sign check in §3.6.5 therefore depends on instrumentation
   that does not exist yet.
3. **The practical-significance threshold is defined in a circle (W3).** The chapter defines the
   smallest effect of interest *as* the KL the 0.05 pp margin can manufacture (0.0012–0.0022 nats).
   The register and the tolerance memo define the smallest effect as 0.007–0.01 nats and derive the
   margin as *12–31 % of it*. Both cannot be true: if the SEI is the margin's price, the margin is
   100 % of the SEI and the equivalence-testing justification for the margin evaporates.

Two further weaknesses are severe but cheaper to fix: the **confirmatory rule's power** (W5: an
all-three-seeds conjunction times a two-comparator intersection has ≈2 % power at 2 SE and ≈38 % at
3 SE, so "no detected difference" will be the modal outcome for a real but moderate effect), and the
**calibration acceptance count** (C1: 11 of 12 is really 8 of 9 measured, with the gate/up whitening
— the largest matrices — never measured at all).

**What would change the verdict.** Fixing W1–W3 and re-wording W4–W6 needs one code change
(`matching.plan`: allow a bounded deterministic multi-move equaliser), one instrumentation change
(`evaluate_test`: persist per-window KL and NLL), two chapter paragraphs and two adviser signatures
(B08/F7 and R05). No new experiment, no change to the research question, the operators, the search,
the ladder or the accounting. The 140-hour grid can then be run against a rule that will actually
admit its cells.

## The five weaknesses that would be attacked first

| # | Weakness | Severity | Evidence |
|---|---|---|---|
| 1 | Matching rule (one single-block move) cannot close the residuals it meets; cells return `unmatched` and the confirmatory claim becomes unevaluable | **Critical** | §B.1 matching row, probe §B |
| 2 | Per-window KL/NLL never recorded; §3.6.5's estimator is not computable from any artefact | **Critical** | §D.3, probe §G |
| 3 | SEI defined as the margin's own price (circular); contradicts the register's 0.007–0.01 | **Critical** | §D.4 |
| 4 | Calibration criterion covers 9 of 12 sampled spaces, not 11 of 12; gate/up whitening unmeasured | **High** | §E.1, probe §C |
| 5 | Decision rule's power: all-seeds ∧ both-comparators ≈2 % at 2 SE | **High** | §D.6, `probe_statistics_365` §F |

---

# Part B — Comprehensive audit matrix

Assessment vocabulary: **strongly justified / justified but needs clearer explanation / partially
justified / weakly justified / unsupported / technically inconsistent / requires adviser approval.**
Priority: P0 = fix before the proposal defence; P1 = before the grid; P2 = before submission;
P3 = optional.

## B.1 Research design and the comparison set (§3.1, §3.6.1)

| Area | Current decision | Assessment | Evidence available | Remaining weakness | Recommended action | Prio |
|---|---|---|---|---|---|---|
| RQ operationalisation | RQ1 = does moving the operator choice from a fixed rule into the searched space lower divergence at equal counted-MAC cost; answer committed in advance (§3.1, §3.6.5) | Strongly justified | `CONTRACT` §I–II; §3.1; R05 text | The failure condition is asserted as existing ("the two comparisons named by the falsification condition") but R05 is **Proposed** and no falsification clause exists in Ch. 1 | Name it as this study's declared rule; get R05 signed; E11 | P0 |
| Confirmatory family | hybrid vs fixed rule **and** hybrid vs OBS-only; SVD-only demoted to "supporting" | Partially justified | R05 (Proposed) names exactly these two; §3.6.5 repeats it | RQ1 as written is "better than single-operator **and** fixed-rule approaches"; demoting SVD-only is a narrowing that must be argued, not assumed. The argument is available (SVD-only cannot compress the MLP at these ratios without collapsing) but is nowhere in the chapter | One sentence: why the binding single-operator comparator is OBS-only, plus SVD-only reported in full as supporting | P1 |
| Same database / same scope | All conditions restrict one database; no arm gets a wider scope (§3.6.1) | Strongly justified | `algorithm.build_problem`: `operator_filter`, `fixed_operators`; `db.allowed()` | — (B02's mechanical subset check is proposed, not implemented) | Add the `allowed[]` subset assertion as a test, not prose | P2 |
| Fixed-rule baseline | attention-SVD / MLP-OBS, shared fraction + repair, no search | Justified but needs clearer explanation | SPQ abstract: "pruning removes redundant neurons in MLP layers, ii) SVD reduces attention projections" **[paper `SPQ…2602_18420.txt:13-14`]**; LoRAP: MHA SVD / FFN channel pruning **[paper `LoRAP…2404_09695.txt:17-33`]** | The comparison confounds operator identity with **allocation**: the fixed arm's level placement, attention/MLP MAC split, realised reduction and repair count all differ from a searched arm. §3.6.1/§3.7 say this ("they share one nominal allocation but report their own realized reductions") but the chapter never states *what the pair therefore cannot isolate* | Add the explicit limit: this pair answers "does search beat the published hand rule at a matched budget", not "does operator identity alone help"; the operator-only contrast is hybrid vs OBS-only (same search, one gene) | P1 |
| Uniform baselines | Three instances at one nominal allocation (all-OBS, all-SVD, fixed rule) with deterministic repair | Justified but needs clearer explanation | B03; `algorithm._repair(ch, operator_rule, per_type_fixed)`; `uniform_initial`/`allocation_repairs` in the record | Not strictly uniform after repair (stated); the chapter names it "shared-level initialization with budget repair", which is honest but long — a panel will still read Table 3.7's row labels as "uniform" | Keep; add the repair count and rung histogram to the results table, not only the JSON | P2 |
| Random control | Same space, initialisation, band; every child screened, best screening draw escalated once | **Technically inconsistent** | `algorithm.py:790-853`; probe §F: evolutionary 3,195/796/200 evals per stage vs random 3,195/1/1; scored tokens 65.4 M vs 26.3 M (ratio 0.40) | §3.6.1 claims "the same candidate space, initialization, fitness-evaluation budget, and evaluation schedule". The random arm's *selection* uses only the screening fidelity, so its answer is systematically noisier than the arms it judges — a bias that flatters the evolutionary arms | Say what it is: a screening-only control whose final number is measured at full protocol; or escalate the top-k screening draws once (cheap, k×2 evals) | P0 |
| Dense reference | untouched model, same windows; 13.08 PPL at 2,048 must reproduce | Strongly justified | `probe_16_test_coverage`: dense 2048 PPL 13.0763 **[measured]**; `probe_25` same | — | — | — |

## B.2 Counted-MAC accounting and budgets (§3.2)

| Area | Current decision | Assessment | Evidence available | Remaining weakness | Recommended action | Prio |
|---|---|---|---|---|---|---|
| Metric definition | counted linear-projection MACs/token; q,k,v,o,gate,up,down,`lm_head` in; embedding, `QKᵀ`, AV, norms, softmax, RoPE, residuals out | Strongly justified **as an accounting metric** | `contract.py:1-16`; §3.2.2; CONTRACT §IV.D locked | — | — | — |
| Why the exclusions are admissible | "neither operator edits them, and the two attention products depend on sequence length" | Justified but needs clearer explanation | §3.2.2 | The second clause is the real reason and it has a consequence the chapter omits: at 2,048 context a pruned head also stops 262,144 MACs/token of `QKᵀ`+AV work, so the budget credits **30.4 %** of that head's saving while crediting 100 % of an MLP rung's (probe §E). Attention compression is therefore *underpriced relative to MLP compression* — harmless for the operator contrast at a fixed rung, material for the attention/MLP allocation result (RQ2) | One sentence in §3.2.2 and one row in Table 3.9 | P1 |
| `lm_head` included, never compressed | 27.56 % / 15.12 % of the whole model; target implies a larger block cut | Strongly justified | recomputed: 136,134,656 / 493,961,216 = 27.5598 %; 233,373,696 / 1,543,569,408 = 15.1191 % **[measured §A]** | — | — | — |
| Budget conversions | Eq. 3.2; Table 3.3 13.80/27.61/41.41 and 11.78/23.56/35.34 | Strongly justified | recomputed to 13.8045 / 27.6090 / 41.4135 and 11.7812 / 23.5624 / 35.3436 **[measured §A]** | — | — | — |
| Feasibility band | two-sided, δ = 0.5 pp below the ceiling; never on nominal levels | Justified but needs clearer explanation | `contract.budget_band`; `budget_band_delta: 0.005`; EvoPress's 0.5 % off-target flag **[paper]**; `probe_band_width_operational` (repair cost 8/3/4 moves at δ=0.5 vs 8/12/4 at δ=0.05) | Presented as "±0.5 pp"? No — §3.2.3 says "inside a band below the ceiling", which is right; but Table 3.9's row "the band is 0.5 points wide" reads as symmetric | Say "one-sided: more compression by at most δ, never less" once | P2 |
| MAC ≠ latency | no speed-up claimed | Strongly justified | §3.2.2, §3.7, Table 3.9 | — | — | — |
| Parameter-reduction identity | "the reduction in counted MACs inside the blocks equals the reduction in their weight parameters exactly" | Strongly justified | per head 2·64·896 = 114,688 = the credited MAC drop; per MLP rung 3·896·480 = 1,290,240 = rows+columns removed **[deduced]** | — | — | — |

## B.3 The ladder (§3.4.5)

| Area | Current decision | Assessment | Evidence available | Remaining weakness | Recommended action | Prio |
|---|---|---|---|---|---|---|
| MLP step | Δ = round32(0.10·I) = 480 / 896, seven rungs, deepest keeps ≥30 % | Strongly justified | `config.validate_config` enforces one step, 32-divisibility and the 30 % floor; recomputed 9.87 % / 10.00 % of block **[measured §A]** | — | — | — |
| Attention step | one query head per rung to `min_kept_heads = kv_heads` | Strongly justified | `config.py:311-333`; 12 / 10 rungs; 6.25 % / 7.14 % of block **[measured]** | — | — | — |
| Cost-matched pairing | SVD rank solved from the prune rung's MACs; gate at 0.1 % of block | Strongly justified | `contract.rank_for_macs`; exact for attention when `q·d = hidden` (enforced by `require_exact_attention_pairing`); MLP worst 0.0499 % / 0.0372 % | — | — | — |
| Is the ladder biased? | rules applied identically to both geometries | Partially justified | envelope 50.57 % / 59.56 % **[measured §A]**; `probe_20`: reachable attention share 4.25–17.17 % at 20 % | The ladder is **not** symmetric in allocation freedom: MLP carries 87.7 % of block MACs, so one MLP rung = 0.2612 pp and one head = 0.0232 pp (11× finer). Attention can therefore express a finer allocation but a much smaller share of the budget. §3.4.5/§3.6.5 never say this, and the RQ2 reading depends on it | One paragraph in §3.4.5 using the measured reachable share range; report `per_type` next to every operator map | P1 |
| Budget set 10/20/30 | coverage choice inside published ranges | Justified but needs clearer explanation | `mac_tolerance_defense` §F.2; CONTRACT C69; chapter §3.2.3 | 10 % is the marginal budget (claimable effect ≈0.007 KL, `11_BASELINES…:68-70`); the chapter does not say that one budget carries the thesis and the others are context | State the power profile by budget in §3.6.5 or §3.7 | P1 |
| 40 % dropped | reasoned, in design terms | Justified but needs clearer explanation | CONTRACT C69; §3.2.3 says "a deeper target was considered and is not adopted" | Rejected-option narration (C14) in an otherwise design-only chapter | Recast as design ("budgets stop at 30 % because …"), E3 | P2 |

## B.4 Operators (§3.4.1–§3.4.4)

| Area | Current decision | Assessment | Evidence available | Remaining weakness | Recommended action | Prio |
|---|---|---|---|---|---|---|
| Shared local objective | ‖WX − ŴX‖²_F, input Gram H, output curvature G = I | Strongly justified | §3.4.1; CONTRACT §IV.B; `SVD_SURGEON_G_EQUALS_I_DERIVATION.md` | "The approximation is shared by both operators, so it does not favour either" is asserted; the fair statement is that it gives both the *same* objective, and the SVD side attains its optimum while the OBS side is greedy | Split into "same objective" + "OBS greedy" (already said twice elsewhere) | P2 |
| OBS saliency | group saliency tr(W_G (H⁻¹_GG)⁻¹ W_Gᵀ), not a channel sum | Strongly justified | `database.obs_group_snapshots:111-136`; `test_obs_group_equals_least_squares_compensation`; §3.4.3 | — | — | — |
| OBS compensation | closed-form on the output matrix; gate/up and q rows removed without compensation | Justified but needs clearer explanation | `obs_group_snapshots` docstring: "gate/up rows (MLP) or q rows (attention) are removed by the caller" | C16 of the prior audit is not yet fixed in the chapter | One clause after Eq. 3.6 | P0 |
| "optimal" not overclaimed | "locally optimal removals, not the best of all subsets" | Strongly justified | §3.4.3; Table 3.9 | — | — | — |
| Whitened SVD | H = SSᵀ, SVD of WS, rank-r factors, error = discarded singular values | Strongly justified | `whitened_svd_factors:153-159`; `test_whitened_svd_discarded_singular_values` | — | — | — |
| Factor split | A = U_rΣ_r, B = V_rᵀS⁻¹, stated as a storage convention | Justified but needs clearer explanation | code returns `U*S, B` **[code `database.py:159`]**; chapter §3.4.4 | The *source* uses the balanced split — SVD-LLM Algorithm 1 stores `UΣ^{1/2}` and `Σ^{1/2}VᵀS⁻¹` **[paper `SVD-LLM…2403_07378.txt:245-249,1002`]** — and so does `AGENTS.md:56-58`. The chapter is right about its own build but disagrees with both the paper and the project's own contract file | State the balanced form as the source's and the build's one as a bf16 storage choice, or switch the build to the balanced split (numerically better in bf16, no hash-relevant maths change) | P2 |
| "strongest training-free form" | both operators, no LoRA, SVD-Surgeon correction identically zero under G = I | Partially justified | own derivation `SVD_SURGEON_G_EQUALS_I_DERIVATION.md`; SVD-Surgeon abstract: "second-order (Fisher) model of the loss in singular-value coordinates" **[paper `SVD-Surgeon…2606_23568.txt:1-30`]** | Holds for SVD; for OBS "strongest" means "greedy, which is the strongest practical form", not optimal. One word overstates | Replace with "each in its source method's strongest training-free form under this objective; the truncation is optimal for it, the mask is greedy" | P2 |

## B.5 Data and evaluation protocol (§3.3, §3.6.4)

| Area | Current decision | Assessment | Evidence available | Remaining weakness | Recommended action | Prio |
|---|---|---|---|---|---|---|
| Three disjoint splits | cov from one recorded permutation of the train stream; fitness from the same permutation; test from the held-out stream | Strongly justified | `qwen.load_splits:101-118`; `splits.json` window indices; disjointness asserted in `stages.fitness_blocks:50-54` | — | — | — |
| Test protocol | whole test stream, 146 × 2,048, 298,862 scored positions, KL and PPL on the same tokens | Strongly justified | `probe_16`: 299,078 tokens in the stream → 146 full windows (99.98 %) **[measured]**; `evaluate.evaluate_test` asserts `n_kl == n_ppl` | — | — | — |
| Prefix rejection reason | "a prefix … understates perplexity for every configuration … while its bias on KL changes sign with the allocation" | **Technically inconsistent** | `probe_25`: KL bias 0.0 / +0.0145 / +0.0087 / +0.0127 — **same sign, zero for dense** **[artefact]**; PPL bias −3.45…−4.04 ✓ | "changes sign" is contradicted by its own probe; the defensible reason is that the bias *varies* 0→+0.014 nats so no single correction transfers | Replace the clause (C2); also delete the narration ("was considered and rejected after it was measured") | P0 |
| Calibration size and criterion | 256 × 512 = 131,072 tokens; residual must move <3 % at 128→256 | Justified but needs clearer explanation | 256 sequences: SVD-LLM "randomly select 256 samples from WikiText-2" **[paper `SVD-LLM…:450`]**; 128 sequences × 2,048 in GPTQ **[paper `GPTQ…2210_17323.txt:377`]**; SVD-LLM reports ≤3 % sensitivity to calibration data **[paper `…2403_07378.txt:664-669`]** | (a) 131,072 tokens is half of GPTQ's 262,144, which the "128–256 sequences" phrasing hides; (b) the 3 % threshold is presented as "this study's, set from pilot measurements" while SVD-LLM reports the same 3 % as its own sensitivity bound — a strengthening citation is being left on the table | Quote tokens as well as sequences; cite SVD-LLM's 3 % as the bracket, not as derivation | P2 |
| Calibration acceptance count | "eleven of the twelve measured matrix/space pairs (0.19–2.33 %); … 7.0 %" | **Unsupported** | recount: 12 spaces sampled, **9** with an SVD residual, **8** pass, range 0.19–2.33 %, exception 7.03 % **[measured §C]**; the three `mlp_input` spaces carry only the Frobenius drift (1.81 / 3.72 / 5.97 %) | The count is wrong and the uncovered spaces are the gate/up whitening — the largest matrices in the model. Table 3.1 row 2 ("the covariance split passes the error-stability criterion") inherits it | Restate as 8 of 9 measured, name the three uncovered spaces, amend Table 3.1 (C1) | P0 |
| Staged fitness | 16 @ 8,192 → 4 @ 32,768 → 1 @ 65,536 on a disjoint finalist block | Justified but needs clearer explanation | `stages.py:60-89`; EvoPress Table 8 schedule (8@2,048 → 2@16,384 → 1@65,536) **[paper `EvoPress…:1401-1409`]**; 3.77× cost vs flat 64 K (`f61_comparison`) | The quoted fidelity (80/93/100 %) was measured at **16×512, 64×512, 128×512** — the screen stage is **32×256**, same token count, different decomposition **[measured §D]**. The 80 % number is therefore adjacent, not identical, to the production screen | Say "8,192 tokens as 16×512 in the probe; the production screen is 32×256" | P1 |
| Finalist disjointness | parent-vs-finalist decided on data screening never saw | Strongly justified | `stages.fitness_blocks:43-54` verifies block A against the database and block B against cov | — | — | — |
| Metrics | test KL primary, PPL secondary on the same positions; search fitness diagnostic only | Strongly justified | Table 3.8; `evaluate.py`; §3.6.5 | — | — | — |
| Zero-shot / latency deferral | approved, deferred, explicitly out of the claim | Strongly justified | CONTRACT S02/V05–V06; Table 3.9 | — | — | — |

## B.6 Search (§3.5)

| Area | Current decision | Assessment | Evidence available | Remaining weakness | Recommended action | Prio |
|---|---|---|---|---|---|---|
| (1+λ) elitist, three mutations | parent survives; level switch / cross-type move / operator switch; band repair | Strongly justified | `algorithm.py` + `tests/test_search_budget.py` (10,000-mutation fuzz) | — | — | — |
| Cross-type move makes the split searched | `_cross_type_swap`, accepted only if the type's MAC total changed | Strongly justified | `probe_20`; `per_type`/`init_per_type`/`attention_share_shift` in every record | The reachable attention share is bounded (4.25–17.17 % at 20 %), so "jointly allocates" has a hard ceiling the chapter does not quote | Quote the reachable range beside the split column | P1 |
| Local error cannot steer anything | no rule, objective or ranking reads `block_error` | Strongly justified | `_operator_for`/`_choose_op_after_raise` docstrings; `probe_22_operator_local_errors`; H1 | — | — | — |
| Convergence claims | theorem not invoked; patience is a cost cap | Strongly justified | §3.5 preamble; E06/E08 | The chapter does not say the 200-generation cap **binds** (best fitness still falling, last-50-generation gain 0.085–1.51 %, `08_SEARCH.md:16`). An unconverged search is a real limitation for "the search finds" | Add one row to Table 3.9: "the search is run to a cost cap, not to convergence; every curve is reported" | P1 |
| Initial parent fairness | random ×3, best-of-3 by screening fitness; the same start is given to the random arm | Strongly justified | `start_chromosome:544-563`; `algorithm.run:1076`; E10 adviser-accepted | `AGENTS.md:107` still says "uniform initial parent" — authority-level-1 contradiction | Fix AGENTS.md (C10) | P0 |
| λ = 16 | inherited practice, declared untuned | Partially justified | `08_SEARCH.md:17` (E07: "no sweep commissioned"); EvoPress uses **64** offspring in its main configuration and **16** in the lightweight one, and ablates the count in Table 6 **[paper `EvoPress…:97,1249,1254`]** | Table 3.6 cites Sieberling/Tang for 16 without saying it is the lightweight setting and untuned here; the register already worded it as untuned, the chapter did not inherit that caution | Table 3.6 basis: "EvoPress's lightweight setting (main configuration 64; they ablate it in Table 6); fixed here, not tuned" | P1 |
| Mutation intensity | Poisson(2) clipped 1–3, p_cross = p_op = 0.3 | Weakly justified | E12: "Nothing tunes it … a different exploration/exploitation balance and is unvalidated" | §3.5.4/Table 3.6 present the probabilities as "declared settings, reported per run" — honest, but the only claimable statement is that the values are a choice | Call it a declared, untuned setting in one clause, and report the realised mutation counts per run (already recorded) | P2 |
| Determinism / reproducibility | seed, config and database version reproduce a run | Justified but needs clearer explanation | `provenance.git_state()`; `search_hash`/`build_hash` in every record | A behaviour change with no hash change moves every result (E18 note; `matching.py`/`repair` are not in any hash). The commit id is in `provenance`, which covers it — but the chapter does not say so | Say: comparability across arms is within one commit, which every record carries | P2 |

## B.7 Statistics (§3.6.5)

| Area | Current decision | Assessment | Evidence available | Remaining weakness | Recommended action | Prio |
|---|---|---|---|---|---|---|
| Paired, window-level estimand | d_i = KL_i(hybrid) − KL_i(comp); Δ = mean d_i | Strongly justified | §3.6.5; `probe_statistics_365` §B′ (paired SE 0.0048 for a method-level gap, 0.00092 for a near tie) | The pairing gain is 3.7–4× only for similar allocations (arm correlation 0.97); for the confirmatory pair (correlation 0.72) the paired SE 0.0048 lies between the marginal SEs 0.0034/0.0067 | Report the paired SE *and* the arm correlation; do not claim a uniform 10–40× pairing gain | P1 |
| Serial dependence, moving-block bootstrap, b = 10 | circular paired moving-block, 10,000 resamples, sensitivity at 5 and 20 | Justified but needs clearer explanation | `probe_statistics_365` §C: diff acf₁ 0.47–0.49; inflation 1.00/1.78/2.19/2.59 at b=1/3/5/10; SE ratio 1.63 at b=10 | (a) "the dependence is exhausted within three windows" is false (ρ₃ = 0.09–0.17, inflation still rising at b=10); (b) the dependence was measured on the **test** windows, not "the calibration data" as the chapter says; (c) b=20 on 146 windows leaves ~7 blocks, so that sensitivity row is uninformative rather than reassuring | Reword (a) and (b); keep b=10 and the b=5–10 range, drop or annotate b=20 | P1 |
| Practical significance | SEI = the KL the 0.05 pp margin can manufacture (0.0012–0.0022) | **Unsupported** (circular) | chapter §3.6.5 vs `11_BASELINES…:68-70` (smallest claimable effect ≈0.007 at 10 %) and `mac_tolerance_defense:48-52` ("0.05 pp is 12–31 % of the smallest claimable effect") | The two definitions differ by ~5×, and the chapter's version makes the margin 100 % of the SEI, which is exactly what an equivalence bound may not be. Also the comparison is never specified (per-seed? seed-mean? abs(Δ) > SEI?) — R05 has the three-part form, the chapter has two parts | Adopt one definition (recommend: SEI = the smallest effect the *decision* would act on, from the register's 0.007 at 10 %), or keep 0.002 and rename it "materiality floor from budget mismatch", stating that it is a lower bound, not an equivalence bound | P0 |
| Decision rule | interval entirely below zero for **each** of three seeds; intersection within a budget; Holm across budgets | Justified but needs clearer explanation | R05 (Proposed) has the three-part ladder: interval, seed-mean abs(Δ) > SEI, sign agreement; chapter omits the middle part | (a) chapter and R05 disagree in form; (b) power: 0.516 per seed at 2 SE → 0.137 for all three → ×2 comparators ≈0.019 (§D.6) | Write the three-part ladder into §3.6.5 and state its power cost in one sentence; keep the conjunction, claim only "no detected difference" on failure | P0 |
| Multiplicity | no correction within a budget; Holm across budgets for a union sentence | Strongly justified | intersection-union logic (the level of an IU test is the max of its component levels); §3.6.5 states it correctly | — (this is the one statistical argument in the chapter that needs no change) | — | — |
| Three seeds | spread, not significance; per-seed intervals | Strongly justified | §3.6.5; `seeds_and_reproducibility_audit`; `probe_statistics_365` §F | No interval across seeds — correctly stated. E09 is still **Proposed** in the register | Get the seed count signed (it is a `search_hash` event) | P1 |
| Per-window data | "computed … from the run records: per-window KL and negative log-likelihood" | **Technically inconsistent** | `evaluate.py` returns 6 aggregates **[code]**; 0 per-window fields in three stored records **[measured §G]**; freeze board card 6.4 says the persistence is still needed | Nothing in §3.6.5 can be computed from the artefacts that exist | Persist per-window KL and NLL in `evaluate_test` (a handful of lines, no hash change since only `raw["evaluation"]` is hashed) and say so | P0 |
| Omnibus | Friedman withdrawn | Strongly justified | B10 decision log 2026-12-14; `probe_statistics_365` §G kept as descriptive only | Friedman (1937) still appears in the reference list though uncited | Delete the entry (C5) | P2 |

## B.8 Scope, workload, writing (§3.6.2, §3.7)

| Area | Current decision | Assessment | Evidence available | Remaining weakness | Recommended action | Prio |
|---|---|---|---|---|---|---|
| 45 runs / 49 configurations | 4 searching × 3 targets × 3 seeds + 3 constructed × 3 × 1; + 4 at 1.5B | Strongly justified | `experiments.py:24-25,94-97,133`; arithmetic recomputed ✓ | — | — | — |
| Runtime | 3.08 h per 200-generation staged run → 111 h for 36 runs | Partially justified | `f61_staged_t020_s0.timings.search_s` = 11,083 s = 3.079 h **[artefact]** | Measured pre-E11 (`search_hash 1060c0e1`) on a now-stale build (`5f62dc21`), before strict elitism and dedup; and the 1.5B searching runs (~29 h) are outside the 111 h. Total searching compute ≈ **140 h** | Qualify the measurement's provenance and state the 1.5B addition; the chapter already says the 1.5B figure is an estimate | P1 |
| 1.5B scope | one budget, one seed, 4 configurations, descriptive | Strongly justified | CONTRACT S02; §3.2.1; `hybrid15_t020_s0` exists | Adviser instructions elsewhere in `AGENTS.md` are ambiguous ("registered and buildable, no matrix runs" vs "a scaling claim only at one budget and one seed") — the chapter takes the second reading, which costs 4 runs | Confirm the reading with the adviser (C11-class) | P2 |
| Limitations table | 16 rows, honest | Justified but needs clearer explanation | Table 3.9 | Missing rows: search not converged; attention compression underpriced by the MAC convention; the random control's fidelity; per-window data; the matching rule's *rate* of unmatched cells (the possibility is already row 10) | Add 5 rows (see §H13) | P1 |
| Writing: rejected-option narration | three surviving sentences (§3.2.3, §3.3.2, §3.4.4) | Weakly justified | user's own rule (methodology states the design); C14 | — | Recast as design statements | P1 |
| Writing: reference hygiene | Künsch cited but unlisted; Friedman listed but uncited | **Technically inconsistent** | §3.6.5 text vs the reference list | A panel that checks the list finds both | Add Künsch (1989, *Ann. Statist.* 17(3):1217–1241); delete Friedman | P0 |
| Writing: AGENTS vs chapter | initial parent; SVD factor split | **Technically inconsistent** | `AGENTS.md:56-58,107` vs §3.4.4/§3.5.4 | AGENTS is authority level 1 in this project; two of its statements are stale | Fix both AGENTS lines | P0 |

---

# Part C — Hyperparameter justification matrix

Evidence categories: **LIT** literature-supported · **DER** mathematically derived ·
**PILOT** pilot-supported · **COMP** computationally constrained · **ENG** engineering choice ·
**UNSUP** currently unsupported.

| Hyperparameter | Value | Role | Evidence source | Category | Justification quality | Sensitivity experiment? |
|---|---|---|---|---|---|---|
| Offspring λ | 16 / generation | Exploration breadth vs cost; sets selection optimism | EvoPress Alg. 1 headline uses 64; its lightweight variant 16; it ablates the count (Table 6) **[paper `EvoPress…:97,1249,1254,1271`]**; DarwinLM uses a λ-family search | LIT (practice) + ENG | **Declared untuned** in the register, **not** in the chapter | No sweep (E07 decided). Cheapest honest option: report the fitness curve at λ=16 and state that λ is untuned. A one-cell λ=32 pilot is *optional* and would only show the direction |
| Generations | 200 (cap) | Cost cap; the search stops when the cap binds or after patience | five 200-generation curves still improving at the cap (last-50 gain 0.085–1.51 %) **[artefact, `08_SEARCH.md:16`]** | COMP + ENG | Honest as a cap; **the chapter does not say the cap binds** | No. But the binding must be stated, and the convergence claim dropped |
| Stagnation patience | 40 | Cost guard | never fired in five 200-generation runs; "not evidence of convergence" **[artefact]** | ENG | Honest | No |
| Initial parent | random ×3, best screening fitness | Avoid initialisation dominance | 20-generation probe: proxy start KL 2.865 vs random×3 0.626 vs fixed-rule 0.567 (`E10`) | PILOT | **Strong** — the only hyperparameter in the search with a measured ablation | No |
| Level switches per child | Poisson(2), clipped 1–3, within one type | Exploration step size | EvoPress applies one swap per child; ours applies 1–3 | ENG | Weak: a different exploration/exploitation balance, unvalidated (E12) | Optional. A 1-vs-2-vs-3 comparison is cheap but is a second research question; recommend reporting the realised counts and declaring it untuned |
| p(cross-type) | 0.3 | Enables the attention/MLP split to move | `probe_20`: 0.0 → attention total exactly constant; 0.3 → moved 344,064 MACs in 24 generations **[artefact]** | PILOT | **Adequate** as a directional check; the *rate* is untuned | No; the rate is not a claim. Report `mutation_counts` per run |
| p(operator switch) | 0.3 | Lets a block change operator at a fixed cost | no ablation of the rate; `pairing_ok` gate tested | ENG | Weak as a *value*; strong as a *mechanism* | No |
| Band δ | 0.005 (0.5 pp) | Admission region | EvoPress's own 0.5 % off-target flag; `probe_band_width_operational` repair cost 3–8 moves **[artefact]** | LIT (bracket) + ENG | **Strong as an admission rule**, provided it is never used as a match | No |
| Matching margin | 0.0005 (0.05 pp) | Equivalence bound for cross-arm claims | 2.15 head steps, 12–31 % of the smallest claimable effect (`mac_tolerance_defense` §3) | DER + PILOT | **The bound is right; the enforcement is wrong** (W1) | It needs a *reachability* check, not a sensitivity sweep: 8–9 moves from the measured residuals |
| Fitness stages | 8,192 / 32,768 / 65,536 tokens; survivors 4, 1 | Multi-fidelity selection | EvoPress Table 8 schedule; sign accuracy 0.80/0.93/1.00 **[artefact `probe_18`]**; 3.77× cheaper than flat 64 K (`f61_comparison`) | LIT (schedule) + PILOT (sizes) | **Strong**, with one mapping caveat (the 80 % was measured at 16×512, not 32×256) | No. The sizes are pilot-supported for the token counts measured |
| Acceptance margin | strict `<`, 1e-12 | Stops drift along a plateau | E16; `test_housekeeping` | DER | Strong | No |
| Seeds | 0, 1, 2 | Spread across allocations | `probe_statistics_365` §F (power), §B′ (per-seed intervals) | ENG + PILOT | Adequate for spread, **inadequate for power** (see §D.6); status still *Proposed* | No extra seeds recommended before the grid; the fix is to state the power, not to add seeds |
| Test context / windows | 2,048 × 146 | Reporting protocol | `probe_16` coverage 99.98 %; PPL 13.08 sanity check | LIT + PILOT | Strong | No |
| Calibration sample | 256 × 512 | Covariance estimate | SVD-LLM 256 samples; GPTQ 128 × 2,048; own 128→256 stability recount | LIT + PILOT | **Strong but mis-stated** (see E.1) | No; the doubling test *is* the sensitivity experiment |

**Summary.** Of 14 search/protocol settings, 4 are pilot-supported (initial parent, cross-type rate,
stage sizes, calibration size), 3 are literature-anchored (λ, the schedule shape, the band), 2 are
derived (the margin, the acceptance rule), and 5 are declared engineering choices (generations,
patience, mutation intensity, the operator-switch probability, the seed count). No setting is
presented as tuned. **The chapter must carry that sentence**: nothing in this search was tuned, and
no sensitivity claim is made.

---

# Part D — Statistical defensibility report

## D.1 What the procedure claims

Three claims are run together in §3.6.5 and they have different strengths:

1. **Detected** — the paired 95 % moving-block interval lies entirely below zero for each of the
   three seeds. This is a *sign and interval* claim, per allocation.
2. **Material** — the effect exceeds the smallest effect of interest. As written, the comparison is
   unspecified (per-seed? seed mean? must the interval exclude the SEI or the point estimate exceed
   it?). R05 specifies it: the **seed-mean Δ** must be more negative than −SEI.
3. **Robust** — the same sign in all three seeds and in the seed mean.

Only (1) is fully specified in the chapter. (2) is defined circularly and its comparison is missing.
(3) is folded into (1) by the "for each seed" clause.

## D.2 The estimand and the unit of inference

**Valid.** The unit is the 2,048-token test window; d_i is a paired difference; every window carries
the same 2,047 scored positions so the mean of per-window differences equals the token-weighted
difference (§3.6.5 states this and it is exact). The *size* of the pairing gain depends on how similar
the two arms are, and this matters for power: on the stored vectors, the correlation between the two
arms' per-window KL is 0.97 for a near-tied pair and 0.72 for a method-level gap. So
pairing collapses the SE for a near-tied pair (0.00092 vs marginal 0.0034–0.0037, 3.7–4×) but only
partly for the confirmatory comparison, where the paired SE (0.0048) sits *between* the two marginal
SEs (0.0067 for the fixed arm, 0.0034 for the searched arm) **[artefact `probe_statistics_365` §B, §B′]**.
The design's asset is therefore real but smaller than the register's "40×" headline, which holds only
for near-identical allocations.

**The interval means one thing.** "These two allocations differ on this stream by this much ± this
much" — not "this method is better", which is a claim about the search distribution and would need
the seed spread. §3.6.5 says this in the "Search variability" paragraph; it should also be said
wherever the decision rule is stated, because the rule reads as a method claim.

**Windows, not tokens, are the power mechanism.** 146 windows give SE 0.0048; reaching SE 0.001 on
marginal (unpaired) estimates would need 6,412 windows (`probe_16`). This is worth one sentence: it
is the reason the pairing, not the token count, is the design's asset.

## D.3 What is missing before any of this can run

`evaluate_test` returns `kl, ppl, dense_ppl, n_tokens, context_len, n_windows` **[code
`evaluate.py:72-79`]**. No per-window KL, no per-window NLL, no per-window token counts. No stored
record carries a per-window field in any of the three records examined **[measured §G]**. The freeze
board already names this (card 6.4, "needs per-window KL/NLL persisted in `evaluate_test`"). §3.6.5
asserts the opposite. Until the two lines exist, the chapter's own decision rule is unimplementable,
and every number in `probe_statistics_365` had to be recomputed by a probe that re-implements the
evaluator — which the audit convention requires be checked against the production function on one
protocol before its numbers are trusted.

## D.4 The smallest effect of interest is defined twice, and the chapter's version is circular

| Source | Definition | Value (nats/token) |
|---|---|---|
| Chapter §3.6.5 | "the KL difference that the 0.05-point matching margin can itself manufacture" | **0.0012–0.0022** (`probe_mac_tolerance_slope`: 0.05 pp × 0.0247/0.0428/0.0433 KL/pp) |
| Register `11_BASELINES…:68-70` | "the detection floor … the claimable effect at 10 % whole-model (≈0.007)" | **≈0.007 at 10 %**, larger at deeper budgets |
| `mac_tolerance_defense:48-52` | margin derived *from* the smallest claimable effect: "0.05 pp is 12–31 % of the smallest claimable effect" | margin 0.0012–0.0022 ⇒ SEI **0.007–0.01** |

The equivalence-testing logic the register relies on (Lakens 2017, cited there) is: *set the margin
from the smallest effect size of interest*. The chapter reverses it: *set the SEI from the margin*.
When SEI = margin price, the margin is 100 % of the SEI, so a difference the margin can manufacture
is by construction "material" — the test cannot fail for the reason it exists to catch.

**Smallest defensible correction.** Keep 0.002 as a *materiality floor* ("an effect no larger than a
budget mismatch cannot be attributed to the operator") and say so; do **not** call it the smallest
effect of interest. If an SEI is to be claimed, take the register's 0.007 at 10 % and say how it was
derived. Either way the chapter must state the comparison (recommend: seed-mean Δ more negative than
−SEI, as R05 has it).

## D.5 Dependence, block length, and the two mislabelled datasets

- Lag-1 autocorrelation of the per-window KL is 0.465–0.499; of the *paired difference* 0.134 (near
  tie) to 0.490 (method-level gap). Common shocks partly cancel, which is why the near-tied pair has
  a much smaller variance inflation (1.19 at b=10) than a method-level gap (1.63).
- Inflation at b = 1/3/5/10 = 1.00/1.78/2.19/2.59 for a method-level gap; b=10 captures 1.63 of the
  ~1.76 asymptotic SE ratio. **b=10 is defensible** and is close to the plateau; the honest
  sensitivity range is b = 5–10.
- b=20 on 146 windows leaves ≈7 circular blocks, so its narrower SE (0.000904 vs 0.001079 at b=10) is
  a small-block-count artefact, not evidence that less blocking is needed. Report b=5–10 and either
  drop b=20 or annotate it.
- "the dependence is exhausted within three windows" is false (ρ₃ = 0.090–0.169); say "most of it".
- **Both dependence and SEI are attributed to "the calibration data".** The dependence was measured
  on the **test** stream (`probe_statistics_365` §A: dense PPL 13.0764 = the test protocol) and the
  KL slope on the **fitness** split (`mac_tolerance_defense` §7). Two one-word fixes.

## D.6 Power — the number the design has to live with

`probe_statistics_365` §F tabulates the all-three-seeds conjunction. Reading it against the
two-comparator intersection:

| Effect (Δ/SE) | per-seed power | all three (≥, since seeds share windows) | confirmatory claim (∧ both comparators, independent) |
|---|---|---|---|
| 1.0 | 0.170 | 0.005 | ≈0.000 |
| 1.5 | 0.323 | 0.034 | ≈0.001 |
| 2.0 | 0.516 | 0.137 | **≈0.019** |
| 2.5 | 0.705 | 0.351 | ≈0.12 |
| 3.0 | 0.851 | 0.616 | **≈0.38** |
| 4.0 | 0.979 | 0.939 | ≈0.88 |

The design needs Δ/SE ≳ 3.5 for a confirmatory claim to be likely. Where does the actual gap sit?
For a large, method-level gap (fixed rule vs searched, Δ = 0.122 nats, block-bootstrapped SE 0.0078)
Δ/SE ≈ 15 and power is effectively 1 — the design is fine there. For the comparison RQ1 actually
adjudicates (**hybrid vs OBS-only search**), the two arms differ by one gene per block and the
expected gap is far smaller; if it is 2 SE, the modal outcome is "no detected difference" *even if
the effect is real*. That is a **power** problem, not an error, and it must be stated: a null for the
confirmatory pair will not establish equivalence, and the all-seeds rule buys robustness at roughly
a 3–9× power cost.

**Smallest fix:** keep the conjunction (it guards against a lucky run), add one sentence to §3.6.5
stating its power cost and that failure to reject does not establish no difference, and report the
seed-mean alongside the per-seed intervals so a reader can see how much of the effect is seed noise.
No additional seeds are needed for that; if the adviser wants more power the lever is seeds (n=3→5),
which is a `search_hash` event and +12 runs (+37 h).

## D.7 Multiplicity — the one argument that survives untouched

The within-budget claim is an **intersection** ("better than both"), and an intersection-union test's
size is the maximum of its component sizes, not their sum; the all-seeds conjunction only reduces it
further. So "no further multiplicity correction within a budget" is correct **as stated for the
intersection**. It would be wrong for a union claim ("better at ≥1 budget"), which is why the Holm
adjustment across 10/20/30 % is also correct. The chapter's two sentences on this are the strongest
statistical writing in it; do not change them.

## D.8 Claims the procedure does and does not support

| Claim | Supported? | Why |
|---|---|---|
| "These two evaluated allocations differ by ΔKL ± CI on this test stream" | **Yes**, once per-window data exists | paired window bootstrap |
| "The hybrid is better than X at this budget" | **Only** if both confirmatory comparators pass for all seeds and the effect is material | conjunction + intersection |
| "The search is robust across seeds" | Partially — spread, not significance; 3 values cannot give an interval | §3.6.5 already says this |
| "The method generalises to other data" | **No** | one corpus, one 146-window stream |
| "The method generalises to other models" | **No** | 1.5B is one budget, one seed, descriptive by contract |
| "No difference" on a failed cell | **No** | power 2–38 % at moderate effects; say "not detected" |

---

# Part E — Technical consistency audit

Every row names the file and line (or section) on both sides. Rows marked ✱ are also in
`chapter3_final_audit_2026-12-14.md` (C-numbers given); they are repeated here because they are
unfixed in the chapter as of this audit.

| # | Object A | Object B | Discrepancy | Consequence | Fix |
|---|---|---|---|---|---|
| E.1 ✱C1 | §3.3.3 "eleven of the twelve measured matrix/space pairs" | `probe_19_cov_stability_256.json` + probe §C | 12 spaces sampled, **9** with an SVD residual, **8** pass | Overstates coverage; the gate/up whitening has no stability evidence | Restate; amend Table 3.1 row 2 |
| E.2 ✱C2 | §3.3.2 "its bias on KL changes sign with the allocation" | `probe_25_test_protocol.json` `current_vs_proposed_kl` = 0.0 / +0.0145 / +0.0087 / +0.0127 | Same sign (zero for dense, positive for all compressed) | A false statement of the study's own pilot result | "differs across allocations (0 to +0.014)" |
| E.3 ✱C3 | §3.5.4, Table 3.8, Table 3.9 "peak memory … every run" | `experiments.py:164-166` writes `timings={search_s, eval_median_s}`; `staged_run.py` **does** record `peak_memory` (f61 record) | Claim true for the experiment-6.1 driver, false for the grid runner | A promise the grid will not keep | Port the three lines from `staged_run.py` into `experiments.py` |
| E.4 ✱C4 | §3.6.2 "measured runtime of a 200-generation staged search (3.08 hours)" | `f61_staged_t020_s0`: `search_hash 1060c0e1` (pre-E11), `build_hash 5f62dc21` (stale) | Measurement predates two mutations and the rebuild | An exact figure the current code cannot reproduce | Qualify; add the 1.5B hour count (≈29 h; total ≈140 h) |
| E.5 ✱C5 | §3.6.5 "Künsch, 1989"; reference list | list has Friedman (1937), not Künsch; "Friedman" appears nowhere in the body | Cited-not-listed, listed-not-cited | Reference-list defect a panel sees in 10 seconds | Add Künsch; delete Friedman |
| E.6 ✱C6 | §3.6.3 "2.15 single-block query-head steps on this ladder" | probe §B: 1.5B margin = 1.96 head steps | Second geometry dropped in the rewrite | Scale check uses the same margin | "(2.15 at 0.5B, 1.96 at 1.5B)" |
| E.7 ✱C10 | `AGENTS.md:107` "uniform initial parent" | `CONTRACT.md:770`, E10, §3.5.4: random ×3 | Authority-level-1 contradiction | A reader auditing chapter-vs-contract stops here | Fix AGENTS.md |
| E.8 (new) | `AGENTS.md:56-58` A = UΣ^{1/2}, B = Σ^{1/2}VᵀS⁻¹ | `database.py:159` `return U * S, B`; §3.4.4 Eq. 3.7 | Same matrix, different split; the source paper uses AGENTS' balanced form | Contract file describes code that does not exist | Either state the balanced form as the source's and the build's one as storage, or switch the build (no maths change) |
| E.9 (new) | §3.6.1 random "same … fitness-evaluation budget, and evaluation schedule" | `algorithm.py:790-853`; probe §F | Random: 3,195 screen + 1 + 1 evals; evolutionary: 3,195 + 796 + 200; scored tokens ratio 0.40 | Control is under-powered in a way that flatters the hybrid | Reword, or escalate top-k screening draws |
| E.10 (new) | §3.6.5 "computed … from the run records: per-window KL and negative log-likelihood" | `evaluate.py:72-79`; probe §G | No per-window output exists | 3.6.5 unimplementable | Persist per-window arrays |
| E.11 (new) | §3.6.3 "one deterministic … single-block rung move" is the equaliser | `matching.py:140-157` (`choose_move` over single moves only); `smoke_v4/matching.json` `unmatched: true`; probe §B | Residuals 0.25–0.46 pp need **8–9** moves; one MLP move crosses the ceiling | Confirmatory cells can return `unmatched` and the claim disappears | Bounded deterministic multi-move equaliser (≤K, pre-registered) |
| E.12 (new) | §3.6.5 SEI = margin's KL price (0.0012–0.0022) | `11_BASELINES…:68-70` SEI ≈0.007; `mac_tolerance_defense:48-52` margin = 12–31 % of SEI | 5× apart, and the chapter's version is circular | The materiality test cannot fail for its intended reason | One definition; state the comparison |
| E.13 (new) | §3.6.5 "in the calibration data examined … lag-1 ≈ 0.5" | `probe_statistics_365` §C (test stream) | Wrong dataset named | Invites "how do you know the test windows are dependent?" | "on the test stream" |
| E.14 (new) | §3.6.5 "the dependence is exhausted within three windows" | §C: ρ₃ = 0.090–0.169; inflation still rising at b=10 | Overstated | Understates the interval for method-level gaps | "most of the dependence is captured within three windows" |
| E.15 (new) | §3.5.3 "these three fidelities rank a one-rung change correctly 80 %, 93 %, 100 %" | `probe_18`: 16×512, 64×512, 128×512 | The production screen is 32×256, same tokens, different decomposition | Small; but the number is quoted as if measured on the stage | Name the decomposition |
| E.16 (new) | §3.5.3 "about 0.0015 nats" | `probe_18` `mean_abs_delta_true` = 0.0014476 | Rounded up | Immaterial; fix while editing | "about 0.0014" |
| E.17 (new) | Table 3.6 λ basis "Sieberling et al. (2024); Tang et al. (2025)" | EvoPress main λ = 64, lightweight 16, Table 6 ablates it | The chapter's number is the lightweight variant, presented as the paper's | A panel member who knows EvoPress asks why 16 | Name it as the lightweight setting and untuned |
| E.18 (new) | §3.6.5 "the two comparisons named by the falsification condition" | no falsification clause in Ch. 1 or Ch. 3; R05 status **Proposed** | Refers to a document section that does not exist and a decision not signed | A dangling promise on the thesis's testability claim | Declare the rule in §3.6.5 as this study's; get R05 signed |
| E.19 ✱C8 | §3.2–3.6 order vs the CSC198 template (3.2 = objective 1 …) | Table 3.1 maps objectives 1→3.4, 2→3.3 | Objectives out of order | Template-follower notices | One clause in Table 3.1's intro, or renumber |
| E.20 (new) | §3.4.4 "Both operators are therefore used in their strongest training-free form" | `obs_group_snapshots` is greedy (§3.4.3 says so) | "Strongest" is true for SVD, approximate for OBS | An OBS-literate examiner presses the word | Split the sentence |

---

# Part F — Defence question bank

Ordered by how much damage the question does. **A** = answerable today with evidence in this repo ·
**N** = answerable with the correction this audit proposes · **X** = not answerable today.

| # | Question | Why they ask it | Can the chapter answer? | Evidence / what is needed | Change or documentation? |
|---|---|---|---|---|---|
| F1 | "Your matching rule requires every arm within 0.05 pp. Your own planner says two arms are unmatched and one needs nine moves. How do you produce a matched comparison?" | It is the comparison the thesis rests on | **X** | `smoke_v4/matching.json`, probe §B | **Change**: bounded multi-move equaliser + pre-registered K. Adviser (B08/F7) |
| F2 | "Where are the per-window KLs your bootstrap runs on?" | §3.6.5 says they are in the record | **X** | `evaluate.py:72-79` | **Change**: persist them. No hash change |
| F3 | "You define the smallest effect of interest as the confounding your own tolerance creates. Why is that not circular?" | It is circular | **X** | chapter vs `11_BASELINES…:68-70` | **Change**: one definition + the comparison |
| F4 | "Your calibration criterion covers how many of the model's matrices?" | The gate/up whitening is the largest matrix in the model | **X** (as written) | probe §C: 9 of 12 sampled spaces measured | **Documentation**: restate; or measure gate/up (~10 min GPU) |
| F5 | "With three seeds and a two-comparator intersection, what is your power against a 2-SE effect?" | 2 % | **X** | probe §F table | **Documentation**: state it; keep the rule |
| F6 | "Does the fixed-rule baseline isolate operator identity, or does it also change allocation?" | Operator v. allocation is the thesis's own distinction | **A** (with one added sentence) | §3.6.1, Table 3.9; fixed arm differs in split, level placement and repair count | **Documentation**: state what the pair can and cannot isolate |
| F7 | "Why is SVD-only a supporting arm when the research question says 'single-operator'?" | RQ1's wording | **N** | R05 names the confirmatory pair; SVD-only reported in full | **Documentation**: one sentence of justification |
| F8 | "Your search is run to a cap it never reaches convergence at. Is 'the search finds' a defensible phrase?" | Five curves still improving at generation 200 | **N** | `08_SEARCH.md:16`, `history` in five records | **Documentation**: Table 3.9 row + drop "finds" where it is causal |
| F9 | "Your random control is evaluated on 40 % of the tokens the hybrid gets. Is that a fair budget?" | Fairness of the RQ3 control | **X** | probe §F | **Change** (small) or documentation of the schedule difference |
| F10 | "Excluding `QKᵀ` and AV means a pruned attention head is credited 30 % of its real saving at 2,048 tokens. Does that bias the attention/MLP split?" | It does — asymmetrically | **N** | probe §E | **Documentation**: §3.2.2 sentence + Table 3.9 row |
| F11 | "Is 'no detected difference' the same as 'no difference'?" | Power | **N** | D.6 | **Documentation**: one sentence |
| F12 | "Why 0.5 pp for the band and 0.05 pp for the margin?" | Two tolerances, two roles | **A** | `mac_tolerance_defense` §2.5, §3; probe §B | — |
| F13 | "Why λ = 16 and 200 generations?" | The obvious tuning question | **A** (after E.17) | E06/E07 decisions; EvoPress Alg. 1 / Table 6 | **Documentation**: name them as caps/lightweight/untuned |
| F14 | "Why a Poisson(2) mutation intensity?" | It is unvalidated | **A** (declared) | E12 | **Documentation**: declared, untuned, counts reported |
| F15 | "How do we know the OBS mask is not just greedy?" | It is greedy | **A** | §3.4.3, Table 3.9 | — |
| F16 | "Is your SVD in its strongest training-free form, or an ablation of SVD-Surgeon?" | The commonest hybrid-paper defect | **A** (with one clause) | `SVD_SURGEON_G_EQUALS_I_DERIVATION.md`; SVD-Surgeon abstract | **Documentation**: E.20 |
| F17 | "Why does your Eq. 3.7 differ from SVD-LLM's factors?" | It does | **A** | §3.4.4's storage-convention sentence; `database.py:159` | **Documentation** (and fix AGENTS.md) |
| F18 | "Why does calibration use 131 k tokens when GPTQ uses 262 k?" | Half the tokens of the field's standard | **N** | `GPTQ…:377`, SVD-LLM 256 samples | **Documentation**: state tokens as well as sequences |
| F19 | "Is 3 % a defensible stability threshold?" | Arbitrary-looking | **A** | SVD-LLM's own ≤3 % calibration-sensitivity statement **[paper]**; own doubling recount | **Documentation**: cite the bracket |
| F20 | "Why 10/20/30 % and not, say, 15 %?" | Coverage choice | **A** | §3.2.3; CONTRACT C69 | — |
| F21 | "Is the attention/MLP split really searched, or bounded by geometry?" | Reachable share 4.25–17.17 % | **A** (after quoting the range) | `probe_20` | **Documentation**: quote the range |
| F22 | "You claim 45 runs and 49 configurations — recount." | Easy arithmetic check | **A** | recomputed ✓ | — |
| F23 | "How long will the grid take?" | Feasibility | **A** (with E.4) | 3.079 h measured; 140 h total | **Documentation**: honest total |
| F24 | "Do the two models get the same token windows?" | Cross-model comparability | **A** | identical split checksums in both `splits.json` **[artefact]** | — |
| F25 | "You compare 0.5B and 1.5B at 'the same 20 %'?" | Different block-level cuts | **A** | Table 3.3; §3.2.3 | — |

---

# Part G — Prioritised remediation plan

**Nothing here requires a new experiment.** The three changes are one code edit (matching), one
instrumentation edit (per-window), and two sign-offs.

## G.1 Critical — before the proposal defence

| # | Item | Kind | Cost | Blocks what |
|---|---|---|---|---|
| G1.1 | Bounded deterministic multi-move equaliser in `matching.plan`: iterate `choose_move` ≤ K (pre-register K = 24) with the same cost-only ordering until inside 0.0005·M or no legal move; record every move; re-evaluate adjusted arms (`--reevaluate`) | **Code + adviser approval** (B08/F7) | 1–2 h + sign-off | Every confirmatory comparison |
| G1.2 | Persist per-window KL and NLL in `evaluate_test` (and in the result record) | **Code** | 1 h; no hash change (only `raw["evaluation"]` is hashed) | §3.6.5 in its entirety |
| G1.3 | One SEI definition, and the comparison written into the rule (recommend R05's three-part ladder with the seed-mean form) | **Chapter + adviser approval** (R05 Proposed) | 30 min + sign-off | The materiality half of the decision rule |
| G1.4 | Calibration count: 8 of 9 measured, three gate/up spaces uncovered, Table 3.1 row 2 amended (or extend probe 19 to gate/up) | **Chapter** (+ optional 10 min probe) | 15–40 min | The build's acceptance gate |
| G1.5 | Prefix-rejection clause: "differs across allocations (0 to +0.014)" | **Chapter** | 5 min | A pilot statement contradicted by its own probe |
| G1.6 | Reference list: add Künsch, delete Friedman | **Chapter** | 5 min | Reference hygiene |
| G1.7 | `AGENTS.md` lines 107 (initial parent) and 56–58 (factor split) to match the chapter and code | **Documentation** | 5 min | Authority-level-1 consistency |

## G.2 High — before the grid runs

| # | Item | Kind | Cost |
|---|---|---|---|
| G2.1 | State the decision rule's power cost and that "not detected" ≠ "no difference" (§D.6) | **Chapter** | 20 min |
| G2.2 | Say the search is run to a cost cap and that the cap binds (Table 3.9 row) | **Chapter** | 10 min |
| G2.3 | Reword the random control's schedule claim (§3.6.1) — or escalate the top-k screening draws | **Chapter** (+ small code if escalating) | 15 min / 1 h |
| G2.4 | Fix the two dataset mislabels ("test stream", "fitness split") and "exhausted within three windows" | **Chapter** | 10 min |
| G2.5 | §3.2.2 + Table 3.9: the excluded-`QKᵀ`/AV asymmetry (30.4 % credited at 2,048) | **Chapter** | 20 min |
| G2.6 | Runtime provenance: pre-E11/stale-build caveat; add the 1.5B ≈29 h; state ≈140 h total | **Chapter** | 10 min |
| G2.7 | Table 3.6 λ basis: EvoPress's lightweight setting, untuned; mutation intensity declared untuned | **Chapter** | 10 min |
| G2.8 | Name the falsification rule as this study's declared rule; R05 sign-off | **Chapter + adviser** | 15 min |
| G2.9 | Quote the reachable attention-share range (4.25–17.17 %) beside the split result | **Chapter** | 10 min |
| G2.10 | Say what the fixed-rule pair can and cannot isolate; justify SVD-only as supporting | **Chapter** | 20 min |
| G2.11 | Re-run one 200-generation staged search on the rebuilt database to re-time (or keep the qualifier) | **Compute** | 3.1 h |
| G2.12 | Re-measure the KL-vs-MAC slope on the post-rebuild database at each budget (the SEI input is pre-rebuild) | **Compute** | ~1 min each |

## G.3 Moderate

| # | Item | Kind |
|---|---|---|
| G3.1 | §3.5.3: name the probe's 16×512 decomposition; 0.0014 nats | Chapter |
| G3.2 | OBS gate/up compensation clause (C16) | Chapter |
| G3.3 | "strongest training-free form" split into SVD-optimal / OBS-greedy | Chapter |
| G3.4 | Table 3.1 order clause, or renumber to the template (C8) | Chapter / adviser |
| G3.5 | `band_spread_ok` vs the F7 margin: say in the table that they are different rules (already renamed in code) | Chapter |
| G3.6 | Amendment of register B09 (the withdrawn DP arm needs no in-text defence) | Register |

## G.4 Presentation and cleanup

Eq. 3.1–3.14 are plain-text Unicode (0 `m:oMath` elements, house style): fix only `‖·‖_F²` and the
hat. Three rejected-option sentences (C14) recast as design. Register E08's status cell (patience)
and the freeze board's F7a/F7b lanes are stale relative to the code — align them so the board and the
register do not describe different objects.

## G.5 Acknowledged limitations (no work)

Latency and throughput deferred; zero-shot deferred; one model family; 1.5B one budget/one seed;
training-free regime only; local error in-sample and non-comparable across operators; 3 seeds. Each of
these already has a Table 3.9 row. The five rows proposed in §H13 cover the items raised by G.2.2,
G.2.3, G.2.5 and the two instrumentation findings (W1, W2); they are wording, not work.

---

# Part H — Proposed Chapter 3 revisions

Numbered, minimal, and confined to text whose *claim* changes. Wording is a suggestion; the reasoning
column is the part that must survive editing.

### H1 — §3.3.3, calibration acceptance (replaces the "eleven of the twelve" sentence)

> **Problem.** The count is wrong (8 of 9 measured, 12 sampled) and the three uncovered spaces are
> the gate/up whitening — the largest matrices in the model. Table 3.1 row 2 inherits it.
>
> **Reasoning.** The criterion is per matrix/input-space pair, so it can only be reported over the
> pairs the probe computes. The Frobenius drift is the only evidence for the MLP-input spaces and it
> does not meet any threshold, so it must be named as a coverage gap rather than averaged in.
>
> **Text.** "At 256 windows the criterion holds for eight of the nine matrix/input-space pairs for
> which the probe computes an SVD residual (0.19–2.33 %); the whitening of the output projection in
> the final layer drifts by 7.03 % and is reported as a named exception. The three MLP-input spaces —
> the covariance that whitens the gate and up projections — are reported through the relative change
> of the covariance in Frobenius norm instead (1.81–5.97 %), because the stability probe computes no
> truncated-SVD residual for them; that coverage gap is stated in Table 3.1."
>
> **Table 3.1, row 2 check cell.** "Disjointness asserted; the covariance split passes the
> error-stability criterion for 8 of the 9 pairs on which the criterion is defined (three MLP-input
> spaces carry the Frobenius diagnostic only)."

### H2 — §3.3.2, prefix (replaces the second clause)

> **Problem.** "changes sign with the allocation" is contradicted by `probe_25` (0.0 / +0.0145 /
> +0.0087 / +0.0127).
>
> **Text.** "The whole stream is used because the bias of a prefix is not a constant that can be
> corrected: on this model it moves perplexity by −3.5 to −4.0 for every configuration, and moves KL
> by 0 to +0.014 nats depending on the allocation, so no single correction transfers."
> (Deletes the "was considered and rejected after it was measured" narration.)

### H3 — §3.5.3, stage fidelity (two clauses)

> **Text.** "…these three token counts rank a one-rung change correctly 80 %, 93 % and 100 % of the
> time (measured as 16, 64 and 128 windows of 512 tokens; the production screening stage uses the
> same 8,192 tokens as 32 windows of 256). A one-rung change typically moves the KL by about
> 0.0014 nats per token…"

### H4 — §3.5.4 / Table 3.8 / Table 3.9, peak memory

> **Problem.** The grid runner does not record it (`experiments.py:164-166`); the experiment-6.1
> driver does (`staged_run.py`).
>
> **Fix (preferred).** Port the three lines and keep the sentence. **If not:** delete "peak memory"
> from all three places, since a claim that the record contains a field it does not is worse than a
> missing field.

### H5 — §3.6.1, random control (replaces "…same fitness-evaluation budget, and evaluation schedule")

> **Text.** "Random search draws from the same candidate space, starts from the same allocation, and
> is screened on the same tokens per generation as the evolutionary conditions, but no selection
> steers it: every child is scored at the screening fidelity and the single best screening draw is
> escalated once through the higher fidelities after the last generation, so its final number is
> measured under the same protocol as the arms it is compared with. Its selection therefore uses the
> screening fidelity only (Section 3.6.1, Table 3.7)."

### H6 — §3.6.3, the equaliser (after Eq. 3.10)

> **Problem.** One single-block move cannot close the residuals the arms actually have; the stored
> plan returns `unmatched` for both arms it was run on, and 8–9 moves are needed.
>
> **Text.** "An arm outside the margin is brought toward it by a bounded sequence of at most K = 24
> deterministic, legal, fitness-blind single-block rung moves, each chosen by cost distance to the
> anchor (lowest block index first, then the smaller move), never leaving the arm's operator
> restriction and never leaving the feasibility band. No move is chosen by KL, no second search is
> run, and any adjusted configuration is re-evaluated under the full protocol. If no sequence of at
> most K moves lands inside the margin, the pair is reported unmatched and no comparative claim is
> drawn from it. The margin is 2.15 single-block query-head steps at 0.5B and 1.96 at 1.5B, and it
> occupies 0.05 of the 0.50-point band, so an unadjusted arm lands inside it by chance about one time
> in ten; the adjustment is the rule that makes the comparison systematic rather than lucky."

### H7 — §3.6.5, dependence paragraph (three fixes in one sentence)

> **Text.** "Consecutive windows are segments of one continuous stream and are not independent
> observations: on the held-out stream the lag-1 autocorrelation of per-window KL is about 0.5, most
> of the dependence is captured within three windows, and a block length of ten windows inflates the
> paired standard error of a method-level gap by about 1.6. A block length of ten is adopted with
> 10,000 resamples … Intervals at block lengths of five and ten are reported as a sensitivity check
> (twenty leaves only seven blocks on 146 windows)…"

### H8 — §3.6.5, practical significance and the decision rule

> **Problem.** The SEI is defined as the margin's own price (circular, and 5× below the register's
> value); the comparison is unspecified; R05's three-part ladder is only partially stated.
>
> **Text.** "A difference is *material* when it exceeds the smallest effect this design can
> attribute to the operator rather than to a budget difference: an effect no larger than the KL the
> matching margin can manufacture (measured at each budget before the grid: 0.0012–0.0022 nats) is
> reported as *detected but not attributable*. This is a floor on what may be claimed, not a claim
> about what matters practically; the effect sizes at which each budget could plausibly separate
> these operators are discussed in Section 3.6.2. The three-part ladder is: (i) the paired interval
> excludes zero for every seed; (ii) the seed-mean difference is more negative than −0.0012/−0.0022
> nats, the materiality floor at that budget; (iii) the sign agrees in all three seeds and in the
> mean. A cell failing (i) is reported as *not detected*; failing (ii), as *detected but not
> attributable*; a disagreeing cell, as *allocation-dependent*. The all-seeds conjunction is
> conservative: a real effect of two standard errors is detected in all three seeds about 14 % of
> the time, so a cell that fails to reject does not establish that the two operators are equivalent."

### H9 — §3.6.5, falsification

> **Text.** "This study declares its negative outcome in advance: the research question is answered
> negatively if no budget yields a win against both confirmatory comparators under the rule above."

### H10 — §3.2.2 and Table 3.9, the excluded-attention asymmetry

> **§3.2.2 append.** "The exclusion is not neutral across block types. Removing one query head also
> removes that head's share of the attention score and value products, which at a 2,048-token
> context is 262,144 MACs per token against the 114,688 the budget credits, so attention compression
> is cheaper in counted MACs than in executed MACs. The operator contrast at a fixed rung is
> unaffected, because both operators act on the same projections; the attention/MLP allocation
> reported for RQ2 is measured in this currency and is interpreted accordingly."
>
> **Table 3.9 append.** "Counted MACs price attention compression below its real cost | Phrased in
> §3.2.2; no speed-up is claimed, and the allocation result is read in the counted currency."

### H11 — Table 3.6, λ and mutation intensity

> **λ basis.** "EvoPress's lightweight setting (its main configuration uses 64 offspring and ablates
> the count, Table 6); fixed here, not tuned."
> **Cross-type / operator switch basis.** "Declared settings, not tuned; the realised counts are
> reported per run."

### H12 — §3.6.2, runtime

> **Text.** "…Based on the measured runtime of a 200-generation staged search on Qwen2.5-0.5B
> (3.08 hours, recorded before the cross-type mutation and the strict-elitism change), the 36
> planned searching runs are estimated at approximately 111 hours. The 1.5B scale check adds three
> searching runs at roughly nine hours each, so the total searching compute is about 140 hours."

### H13 — Table 3.9 rows to add

| Limitation | How it will be handled |
|---|---|
| The search is run to a cost cap, not to convergence | 200 generations is a cost cap; every curve is reported, and no claim is made that the search converged |
| The random control selects at the screening fidelity only | Stated in §3.6.1; its final number is measured at full protocol |
| The budget margin can leave some pairs unmatched | Reported per pair; an unmatched pair carries no comparative claim, and unmatched cells are listed with the grid |
| Three seeds bound spread, not power | The conjunction's power cost is stated; a null is reported as "not detected" |
| Attention compression is priced below its executed cost | Stated in §3.2.2; the allocation result is interpreted in the counted currency |

### H14 — §3.4.4, factors and "strongest form"

> **Text.** "The split of Σ between the two stored factors is a storage convention rather than part
> of the method: the source method stores the symmetric form U_rΣ_r^{1/2} and Σ_r^{1/2}V_rᵀS⁻¹, and
> this build stores A = U_rΣ_r and B = V_rᵀS⁻¹, which reconstructs the same matrix at every rank.
> … Each operator is used in its source method's strongest training-free form under this objective:
> the truncated WHITENED decomposition is optimal for the shared layer-wise loss, while the OBS mask
> is greedy (Section 3.4.3), which Section 3.7 records as a limitation."

---

# Reproducing the numbers

```
$ ./.venv/Scripts/python.exe docs/audit/probes/probe_ch3_defensibility.py \
      --out docs/audit/probes/out/probe_ch3_defensibility.json
```

```
==============================================================================
A  counted-MAC arithmetic (Table 3.2 / 3.3 / 3.5)
==============================================================================
0.5B: whole 493,961,216 | blocks 357,826,560 (72.4402%) | lm_head 136,134,656 (27.5598%)
   R=10%  ceiling   444,565,094  blocks   308,430,438  block reduction 13.8045%
   R=20%  ceiling   395,168,972  blocks   259,034,316  block reduction 27.6090%
   R=30%  ceiling   345,772,851  blocks   209,638,195  block reduction 41.4135%
   envelope (all blocks at the deepest rung) 50.5688%; deepest MLP rung keeps 30.9211%
1.5B: whole 1,543,569,408 | blocks 1,310,195,712 (84.8809%) | lm_head 233,373,696 (15.1191%)
   R=10%  ceiling 1,389,212,467  blocks 1,155,838,771  block reduction 11.7812%
   R=20%  ceiling 1,234,855,526  blocks 1,001,481,830  block reduction 23.5624%
   R=30%  ceiling 1,080,498,585  blocks   847,124,889  block reduction 35.3436%
   envelope (all blocks at the deepest rung) 59.5593%; deepest MLP rung keeps 30.0000%

==============================================================================
B  step sizes, band, margin, and reachability of the margin
==============================================================================
0.5B: one head 114,688 (0.0232 pp) | one MLP rung 1,290,240 (0.2612 pp) | lattice gcd 28,672 (0.0058 pp)
   band 2,469,806 MACs = 21.5 head steps = 1.91 MLP rungs; margin 246,981 = 2.15 head steps
   one uniform attention move 0.5572 pp; one uniform MLP move 6.2689 pp (band = 0.50 pp)
1.5B: one head 393,216 (0.0255 pp) | one MLP rung 4,128,768 (0.2675 pp) | lattice gcd 196,608 (0.0127 pp)
   band 7,717,847 MACs = 19.6 head steps = 1.87 MLP rungs; margin 771,785 = 1.96 head steps
   one uniform attention move 0.7133 pp; one uniform MLP move 7.4895 pp (band = 0.50 pp)

  stored F7 plans (outputs/results/smoke_v4/matching.json):
   hybrid        residual -0.4608 pp  matched=False  unmatched=True  min single-block moves to reach the margin = 8
   uniform_prune residual -0.2519 pp  matched=False  unmatched=True  min single-block moves to reach the margin = 9

==============================================================================
C  calibration-stability recount (probe 19)
==============================================================================
  spaces measured: 12   with an SVD residual: 9   pass: 8
   L00.intermediate   0.16512 -> 0.16736    1.34% (vs 256) /  1.36% (vs 128)   pass=True
   L00.mlp_input      SVD residual NOT computed; Frobenius drift 1.81%
   L00.layer_input    0.00513 -> 0.00514    0.31% (vs 256) /  0.31% (vs 128)   pass=True
   L00.o_input        0.02135 -> 0.02153    0.83% (vs 256) /  0.84% (vs 128)   pass=True
   L11.intermediate   0.20269 -> 0.20378    0.54% (vs 256) /  0.54% (vs 128)   pass=True
   L11.mlp_input      SVD residual NOT computed; Frobenius drift 3.72%
   L11.layer_input    0.05164 -> 0.05174    0.19% (vs 256) /  0.19% (vs 128)   pass=True
   L11.o_input        0.08403 -> 0.08496    1.10% (vs 256) /  1.12% (vs 128)   pass=True
   L23.intermediate   0.08224 -> 0.08420    2.33% (vs 256) /  2.38% (vs 128)   pass=True
   L23.mlp_input      SVD residual NOT computed; Frobenius drift 5.97%
   L23.layer_input    0.07493 -> 0.07575    1.09% (vs 256) /  1.10% (vs 128)   pass=True
   L23.o_input        0.06439 -> 0.06927    7.03% (vs 256) /  7.57% (vs 128)   pass=False
  passing range under the probe's own denominator: 0.19%-2.33%
  failing: [('L23.o_input', '7.03%')]

==============================================================================
D  probe 18 stage fidelity vs the schedule the production search uses
==============================================================================
  probe 18 measures 512-token windows; the screen stage is 32 x 256:
   screen     8,192 tokens measured as  16 x 512  sign 0.7975  p(pick worse) 0.8125
   mid       32,768 tokens measured as  64 x 512  sign 0.9308  p(pick worse) 0.4975
   finalist  65,536 tokens measured as 128 x 512  sign 1.0000  p(pick worse) None

==============================================================================
E  excluded attention work per pruned query head, by context length
==============================================================================
  T=  512: pruned head credits 114,688 MACs/token; the head also stops 65,536 MACs/token of QK^T+AV work -> the metric credits 63.6% of the saving
  T= 1024: pruned head credits 114,688 MACs/token; the head also stops 131,072 MACs/token of QK^T+AV work -> the metric credits 46.7% of the saving
  T= 2048: pruned head credits 114,688 MACs/token; the head also stops 262,144 MACs/token of QK^T+AV work -> the metric credits 30.4% of the saving
  T=  512: excluded attention work 917,504/token/layer vs counted layer 14,909,440 (6.2% of the counted layer)
  T= 2048: excluded attention work 3,670,016/token/layer vs counted layer 14,909,440 (24.6% of the counted layer)

==============================================================================
F  evaluation budget: random arm vs evolutionary arm (staged schedule)
==============================================================================
  stored staged evolutionary run f61_staged_t020_s0: n_evals_per_stage = [3195, 796, 200]
  random_search_staged (algorithm.py:790-853): every child screened, the single
  best screening draw escalated once -> {'screen': 3195, 'mid': 1, 'finalist': 1} (selection uses the screen fidelity only)
  evolutionary arm: {'screen': 3195, 'mid': 796, 'finalist': 200}
  scored tokens: evolutionary 65,363,968  random 26,271,744  ratio 0.402

==============================================================================
G  recorded fields: per-window arrays and peak memory
==============================================================================
  outputs/results/smoke_v4/hybrid_t0.20_s0.json
    per-window fields: NONE
    peak memory: ABSENT
  outputs/results/f61_staged_t020_s0.json
    per-window fields: NONE
    peak memory: present
  outputs/results/hybrid_t010_s0.json
    per-window fields: NONE
    peak memory: ABSENT
    evaluate_test returns: kl, ppl, dense_ppl, n_tokens, context_len, n_windows

==============================================================================
H  workload arithmetic
==============================================================================
  measured 200-generation staged run (f61_staged_t020_s0): 3.079 h
  0.5B searching runs 36 x 3.079 h = 110.8 h
  1.5B scale check: 3 searching runs, estimated 9.62 h each (ratio of counted MACs 3.125) = 28.9 h
  total searching compute = 140 h (the chapter quotes 111 h for the 0.5B grid only)
```

---

# Literature provenance (what was actually checked)

Extracted with `pdftotext -layout` into
`C:/Users/joshua/AppData/Local/hermes/cache/scratch/pdftxt/`; quotes verified as exact substrings of
the cited line. Anything not found is marked as such rather than assumed.

| Chapter claim | Source | Line | What the source says | Verdict |
|---|---|---|---|---|
| "The target enters as a constraint, not an equality" | DarwinLM (2502.07780) | 226–231 | "Given a compression target … DarwinLM aims to find the model with the best sparsity allocation adhering to this constraint … M^ = arg max f(M) s.t. s(M) ≤ T" | **supported** |
| "a search scored on the evaluation metric overfits it" | DarwinLM | 255–258 | "Although models are typically evaluated based on their performance on downstream tasks, this approach is impractical … due to the lengthy evaluation times and the risk of overfitting" | **partially** — the source says *downstream-task* fitness overfits, not "the evaluation metric" generally |
| Staged schedule shape (8 @ 2,048 → 2 @ 16,384 → 1 @ 65,536) | EvoPress (2410.14649) Table 8 | 1401–1409 | "Unstr. Sparsity 400 64 8 2048 2 16384 1 65536" | **supported exactly** |
| "λ = 16 … Sieberling et al. (2024)" | EvoPress | 97, 1249, 1254, 1271 | main run "parent and λ = 64 offspring"; lightweight "generates 16 offspring"; "Table 6 ablates the number of offspring" | **partially** — 16 is the lightweight setting, and the paper does ablate λ |
| "convergence guarantee assumes linear fitness and uniform steps" | EvoPress | 241–243 | "Theorem 3.1 … any linear fitness function f" | **supported** |
| "0.5 pp is the field's off-target flag" (register) | EvoPress Table 18 note | (cited in `mac_tolerance_defense` §2.5) | "Sparsity values in red are more than 0.5 % below the target" | **supported** (quoted from the register's own verified extract; not re-extracted this session) |
| "damped by 1 % of the mean diagonal, the value used by Frantar and Alistarh (2023)" | SparseGPT (2301.00774) | 718–721 | "We choose 1 % (i.e. 0.01) dampening to be on the safe side with respect to inverse …" | **supported** |
| "128–256 calibration sequences is the common choice" | GPTQ (2210.17323) | 377 | "Our entire GPTQ calibration data consists of 128 random 2048 token …" | **supported**; SVD-LLM line 450 "randomly select 256 samples from WikiText-2" | 
| "the 3 % stability threshold is this study's" | SVD-LLM (2403.07378) | 664–669 | "the changes of the three key characteristics on calibration data incur no more than 3 % to the final performance" | **the same 3 % exists in the literature** — cite it as the bracket, do not claim novelty |
| Balanced SVD factors (contract/AGENTS) | SVD-LLM | 245–249, 1002 | "W = U Σ^{1/2}, W = Σ^{1/2} V^T S^{-1}" | **the source uses the balanced split** — see E.8 |
| Fixed rule = attention SVD + MLP pruning | SPQ (2602.18420) | 13–14 | "i) pruning removes redundant neurons in MLP layers, ii) SVD reduces attention projections into compact low-rank factors" | **supported exactly** |
| Same rule | LoRAP (2404.09695) | 17–33 | MHA sub-layer factorized; FFN sub-layer "gradient-free structured channel pruning" | **supported** |
| "the training-free singular-value correction of Safari and Hutter (2026)" | SVD-Surgeon (2606.23568) | 1–30 | "a training-free method that brings OBS to the singular-value basis … closed-form update of the retained singular values that compensates, to second order in the model loss" | **supported** |

**Not verified this session** (state as such, do not quote as checked): Friedman (1937) — deleted
anyway; Efron & Tibshirani (1993) and Künsch (1989), both standard and uncontested; Yuan et al.
(2023) ASVD (2312.05821) and Wang et al. (2024) for the "10–30 %" budget range — the range is quoted
from the register's rounded summary and was **not** re-derived from the papers' tables in this pass;
van der Ouderaa et al. (2023) and Li et al. (2026) for "loss-aware curvature is outside scope" — the
mechanism is described in their abstracts, the specific claim that it would change the ranking of
these two operators at matched cost is **unverified** and should stay a "named as future work"
sentence, not a claim.

---

# What this audit did not do

- No code, chapter or register file was modified. The only new files are this document and
  `docs/audit/probes/probe_ch3_defensibility.py` (+ its output).
- The test suite was not run (the GPU tests need the rebuilt database; the offline contract and
  math tests are unaffected by anything proposed here).
- No new measurement on the model: every number above is arithmetic on stored artefacts.
  The two places that would need the GPU are named as such (extending probe 19 to gate/up ≈10 min;
  re-timing one 200-generation staged run ≈3.1 h).
- The 1.5B geometry was exercised arithmetically only; no 1.5B claim is made here beyond the
  per-geometry step sizes and the margin in head steps.
