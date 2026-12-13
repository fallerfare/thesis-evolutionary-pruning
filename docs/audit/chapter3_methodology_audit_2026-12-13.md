# Chapter 3 (CSC198_Methodology_v2.docx) audit against the decision register

**Date:** 2026-12-13 · **Scope:** `docs/misc/CSC198_Methodology_v2.docx` (533 lines extracted) against
`AGENTS.md`, `docs/vault/CONTRACT.md`, and `docs/vault/decisions/` (revision 3 + `FREEZE_BOARD.md`).
**Method:** every register row was read; every quantitative claim in Chapter 3 was recomputed from the
geometry in `contract.KNOWN_DIMS` (counted-MAC arithmetic, ladder envelopes, run counts). Chapter 3 was
not modified.

> **Amended 2026-12-13 (evening).** Written before the day's later commits and before
> `docs/misc/methodology_v2_working_report.md` was read. Three findings below are superseded:
> (a) the ladder/calibration/`diag` items were applied by F6 and then partly reversed by C80 — see
> `chapter3_reaudit_2026-12-13.md`; (b) **ablations were excluded from Chapter 3 by the author's
> instruction** ("skip ablations and extensions"), so "MISSING" rows for A01/A06/A06b record a scope
> decision, not a defect; (c) **latency was excluded deliberately** under V18 ("defer, promise nothing"),
> so the V09 row's "CONTRADICTORY" is a register-vocabulary problem, not a chapter error. Do not act on the
> ablation or latency recommendations; the re-audit carries the corrected position.

**Verdict in one line:** methodologically sound in its *design*, but it describes a *state of the pipeline
that does not exist yet* (post-F6 ladder, 256-window calibration, 32-window `diag`, strict elitism, √Σ
factors) and it silently resolves four items that are adviser-gated or still open (1.5B scope, latency,
40 % budget, ablations). None of the problems is a design error; all of them are either stale builds,
unflagged approvals, or missing text.

---

## I. Executive summary

**Partially aligned.** The core methodology — counted-MAC accounting, the two operators, the block-level
chromosome, the (1+λ) search with a cross-type budget move, four-way data separation, offline MAC-matched
database, KL objective, paired evaluation — is transcribed faithfully and in several places more precisely
than the register requires (e.g. the decision rule in §3.6.5, the honesty about greedy OBS, the "no
speed-up" guard).

Four classes of defect block a freeze:

1. **The chapter is ahead of the artefacts — partly fixed.** The ladder is now consistent: as of
   2026-12-13 both probe configs carry §3.4.5's numbers (480/896 steps, 7 rungs, no 3648 rung,
   `min_kept_heads = kv_heads`, envelopes 50.57/59.56 %), enforced by validation (F6). What remains
   ahead of the code: the calibration split is 128 windows, not 256; `n_diag` is 16, not 32; the
   elitism comparison in `algorithm.py:609,707` is `<=`, not `<`; the stored SVD factors are
   `A = UΣ`, not `A = UΣ^{½}`. A reader who runs the repository still cannot reproduce those four.
2. **Adviser-gated decisions are stated as settled.** 1.5B enters the plan as 21 committed
   configurations; the random ×3 initial parent, the adapted attention forward path, the calibration
   criterion and the 2,048-token test protocol are written as facts, not as proposals awaiting signature.
3. ~~**Two scope reductions are silent — one is now recorded.**~~ **Amended:** 40 % is no longer silent
   (C69 and `CONTRACT` §III.A give the reason — reachable, but it consumes ~86 % of the 0.5B MLP ladder
   depth with attention at its floor). Latency was **excluded deliberately** under V18 ("defer, promise
   nothing"; working report §7), so the chapter is doing what it was told — the defect is that
   `10_EVALUATION` still classes V09 as adviser-gated.
4. ~~**The ablation programme is missing entirely.**~~ **Amended:** it is **missing by instruction** —
   `methodology_v2_working_report.md` §1 records "Skip ablations and extensions". A01 (the 4.1× measurement)
   remains available for Chapter 4–5 or a supplementary table; the register now records the exclusion
   (`12_ABLATIONS` §"Chapter 3 scope note").

**Ready for adviser review?** Not yet. Ready for *internal* review after the database rebuild and the
textual corrections in §VI. Three items need the adviser (1.5B scope, the budget string's signature, the
test-protocol/calibration signatures) and two need an experiment (λ/generations, uniform-arm equalisation).
The ladder itself is no longer one of the blockers: it was applied and validated on 2026-12-13 (F6).

---

## II. Decision-matrix compliance

Status vocabulary as required. "Ch. 3" cites section numbers; the docx has no stable page numbers.

### 01 · Research formulation

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| R01 | Discrete choice between two structurally different MAC-reducing operators per block | §3.1 "moving the operator choice from a fixed rule into the searched decision space"; both operators named as structural/MAC-reducing | COMPLIANT | — |
| R02 | Comparison set: prune-only, SVD-only, fixed rule, uniform, random | §3.6.1 Table 3.7, all six + dense | COMPLIANT | DP arm (B09) **withdrawn 2026-12-13**; Table 3.8 now names seven arms and §3.5 says it is not run |
| R03 | RQ1/RQ2/RQ3 each bound to an artefact | §3.6.2 Experiments 1–3 map to RQ1–RQ3 | COMPLIANT | — |
| R04 | State the effect size; the operator prize is ≈0 at 10 % and large at 30–40 % | §3.6.5 states a 0.01-nat detection floor; no per-budget effect size; no headline budget chosen | PARTIALLY COMPLIANT | One sentence in §3.6.4 or Table 3.9: 10 % is a low-signal regime; 30 % is where the operator prize exists |
| R05 | Falsification condition in writing | §3.6.5: negative if the hybrid fails the fixed rule *and* OBS-only at any budget | COMPLIANT | — |
| R06 | A prune-dominant result is a result | §3.1 "Answerable outcome"; Table 3.9 | COMPLIANT | — |
| R07/R08 | Gap wording, LS-PRISM citation | Not a Chapter 3 item | n/a (Ch. 2) | — |
| R09 | Operator switch is cost-neutral to 0 (attention) / ≤6,528 MACs (MLP, "5×10⁻⁵ of a block") | §3.4.5: "exact for attention and within 0.05 % of a block for the MLP" | COMPLIANT (Ch. 3 is right; **R09's figure is a typo**) | Fix R09: 6,528/13,074,432 = 4.99×10⁻⁴ = 0.05 %, not 5×10⁻⁵ |
| R10 | "Jointly selects … across attention and MLP", split reported per run | §3.6.2 Exp. 2; Table 3.8 split row | COMPLIANT | — |
| R11 | Map resolves 8 classes per block type, not 15 | 7 non-dense MLP rungs stated; the class-count claim is not made | PARTIALLY COMPLIANT | Optional: state "8 levels per block type" once, in §3.6.2 Exp. 2 |
| R12 | Does the search rediscover the hand rule | §3.6.2 Exp. 2 compares block by block with the fixed rule | COMPLIANT | — |
| R13 | "Second-order in the layer-wise reconstruction objective" | §3.4.1 says exactly this, and rules out "in the model loss" | COMPLIANT | — |
| R14 | `G = I` as a shared approximation and shared limitation | §3.4.1; Table 3.9 row 2 | COMPLIANT | — |
| R15 | Withdraw "≈30 % SVD limit" | §3.2.3 quotes 10–30 % as a *demonstrated range* | COMPLIANT | — |

### 02 · Model scope and geometry

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| S01 | 0.5B, pinned revision, bf16 | §3.2.1 pinned revision, bf16 | COMPLIANT | — |
| S02 | 1.5B **adviser-gated**; if run, state the differing block cut | §3.2.1 and §3.6.2 run 21 configurations; Table 3.3 states both cuts | **INCORRECTLY FINALIZED** | Reword §3.2.1/§3.6.2 as "subject to approval", or get the approval before freeze |
| S03 | SmolLM-1.7B out of scope, adviser-gated | Absent; Table 3.9 restricts claims to Qwen2-style but never says the extension is out of scope | MISSING | One sentence in §3.2.1: cross-architecture generalization is out of scope for this thesis |
| S04 | Geometry is an input; no defaults | §3.2.1 last sentence | COMPLIANT | — |
| S07 | bf16 forwards, fp32 factors, float64 covariance | bf16 load and float64 covariance stated; fp32 factor storage not stated | PARTIALLY COMPLIANT | Add "factors stored in bf16 after a float32 factorization" or whatever C58 fixes |
| S09 | 48 searchable units (attention q+o, MLP gate+up+down) | §3.2.1: 48 / 56 blocks | COMPLIANT | — |
| S10 | ΔMACs = Δparams exactly, with its limit | §3.2.2 states the identity | PARTIALLY COMPLIANT | Add the limit clause: holds because biases and embeddings are excluded |
| S11 | Never imply 1.5B in a chapter that does not run it | The chapter does run it | PARTIALLY COMPLIANT | Becomes compliant only if S02 is approved |

### 03 · MAC accounting

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| M01 | Counted linear-projection MACs per token | §3.2.2, Eq. 3.1 | COMPLIANT | — |
| M02 | `lm_head` included: 27.56 % / 15.12 % | Table 3.2 prints both shares | COMPLIANT | — |
| M03 | Embedding lookup excluded, with a reason | §3.2.2 "indexed read, not a matrix multiplication" | COMPLIANT | — |
| M04 | `QK^T` and the value product excluded, with a reason | §3.2.2 gives the length-dependence reason | COMPLIANT | — |
| M05/M06 | Per token; never "computational cost" or "speed-up" | §3.2.2 "accounting metric … no speed-up will be claimed" | COMPLIANT | — |
| M07 | One budget string: 10/20/30 (40 % dropped) | 10 %, 20 %, 30 %; 40 % not mentioned | **COMPLIANT after 2026-12-13** (CONTRACT §III.A amended to 10/20/30; C69 records the reason) | — |
| M08 | Target-block reduction table per geometry | Eq. 3.2, Table 3.3 (13.80/27.61/41.41; 11.78/23.56/35.34 — recomputed, exact) | COMPLIANT | — |
| M09 | Realised-MAC equalisation, not a 0.5 pp band | §3.6.3 writes ±0.05 pp, an interpolation fallback and a post-hoc regression | PARTIALLY COMPLIANT | Protocol is right; implementation is F7. Keep M09 Open until the equaliser exists |
| M10 | Target→block conversion reported side by side | Table 3.3 | COMPLIANT | — |
| M11 | Two-sided band δ = 0.5 pp | Eq. 3.3, §3.2.3 | COMPLIANT | — |
| M12 | Enforce on actual MACs, not nominal levels | §3.2.3 last sentence | COMPLIANT | — |
| M13 | Envelope: 50.57 % / 59.56 % (whole-model) | Table 3.5 last row (recomputed: exact) | **COMPLIANT after 2026-12-13** (configs now report 0.5057 / 0.5956) | — |
| M14 | ΔMACs = Δparams stated once with its limit | §3.2.2 | COMPLIANT (limit clause partial, see S10) | — |
| M15 | Report target and realised, both levels | Table 3.8 | COMPLIANT | — |

### 04 · OBS operator

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| C01 | Layer-wise objective, `H = XXᵀ` | Eq. 3.4, §3.4.1 | COMPLIANT | — |
| C02 | Closed-form compensation | Eq. 3.6 | COMPLIANT | — |
| C03 | Compensated vs uncompensated vs random is a **high-priority** ablation | Absent — **excluded by the author's instruction** (working report §1) | MISSING (intentional; see amendment) | None in Ch. 3. The measurement stands and can be reported in Ch. 4–5 |
| C06 | Input covariance per input space | §3.4.2, four spaces | COMPLIANT | — |
| C07/C13 | `G = I`; 1 % damping; float64 | §3.4.1, §3.4.2 | COMPLIANT | — |
| C41 | 32-channel MLP group, gate/up/down jointly credited | §3.4.3 | COMPLIANT | — |
| C42 | Whole query head; K/V never pruned | §3.4.3 | COMPLIANT | — |
| C43 | True group saliency, not a channel sum | Eq. 3.5 and the explicit rejection sentence | COMPLIANT | — |
| C44 | Adapted attention forward path is **adviser-gated** | §3.4.6 states the adapted module, bit-identical when dense | PARTIALLY COMPLIANT | Flag as pending approval (or note it is unchanged in behaviour) |
| C45 | Greedy, never "optimal" for the mask | §3.4.3 and Table 3.9 | COMPLIANT | — |
| C46/C48 | Snapshot = updated matrix + indices; biases dense | §3.4.3 | COMPLIANT | — |
| C49 | Dense path bit-identical; bf16 noise acknowledged | §3.4.6; dense round trip in §3.4.6 checks | COMPLIANT | — |

### 05 · Whitened SVD

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| C04/C05 | Cholesky whitening, truncated SVD, `AB` | §3.4.4, Eq. 3.7 | COMPLIANT | — |
| C51 | Scope q/o + gate/up/down; K/V dense | §3.4.4 | COMPLIANT | — |
| C52 | Code returns `A = UΣ`; documents say `UΣ^{½}` — **restore the √Σ split or declare the code canonical** | Eq. 3.7 documents the √Σ split | **CONTRADICTORY** (chapter vs `database.whitened_svd_factors`) | Either apply C52 (rebuild) or change Eq. 3.7 to the stored split. One of the two, before freeze |
| C53 | No training-free repair exists under `G = I` | §3.4.4: "identically zero here" | COMPLIANT | — |
| C54 | No LoRA, no backprop in the loop | §3.4.4 | COMPLIANT | — |
| C55 | Own input space per matrix, unit-tested | §3.4.2 | COMPLIANT | — |
| C57 | `min_rank` is a dead field | Not mentioned | MISSING (trivial) | Wire or delete; then a one-line note is unnecessary |
| C58 | bf16 factors, bf16 payload | Not stated | MISSING (trivial) | Fold into the S07 correction |
| C59 | Local errors are diagnostics only | §3.4.6: "neither is used by the search" | COMPLIANT | — |

### 06 · Candidate ladder

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| C11 | Architecture-aware ladder = a shared percentage rule realised per geometry | §3.4.5 states the rule form | COMPLIANT | — |
| C12 | Every entry stores realised MACs | §3.4.6 | COMPLIANT | — |
| C61 | Δ = `round32(0.10·I)` = 480 / 896 | §3.4.5, Table 3.5 | **COMPLIANT after 2026-12-13** (applied and validated in both configs) | — |
| C62 | Cap = largest multiple of Δ keeping ≥30 % — seven steps, no 8th | §3.4.5 "a rule of this study that keeps every budget well inside the ladder" | **COMPLIANT after 2026-12-13** (C69 closed: 7 steps) | — |
| C63 | Delete the 3648 remainder rung | Deleted in §3.4.5 | **COMPLIANT after 2026-12-13** (removed; uniform-step rule now validated) | — |
| C65 | One query head per rung | §3.4.5 | COMPLIANT | — |
| C66 | `min_kept_heads = kv_heads` | §3.4.5 (2 kept at both models) | **COMPLIANT after 2026-12-13** (1.5B now 10 removable heads; validated) | — |
| C67 | Paired SVD ranks primary | §3.4.5 | COMPLIANT | — |
| C68 | 0.1 % pairing gate; assert `q_heads·head_dim == hidden` | §3.4.5 gate stated; Algorithm 3.3 step 2 asserts it | **COMPLIANT after 2026-12-13** | — (`contract.require_exact_attention_pairing`, called at build start; no rebuild or hash change) |
| C69 | 40 % dropped (C69) | 40 % absent; chapter says "the largest reachable reduction exceeds the 30 % budget" | **COMPLIANT, reason now recorded** | The sentence to write is *not* "arithmetically infeasible": the seven-step ceiling is 50.57 % whole-model and 40 % needs 55.22 % *block* reduction, which the maxed ladder does reach (43.88 % whole-model with attention untouched). Write: "40 % was considered and not adopted; reaching it consumes ~86 % of the MLP ladder depth at 0.5B and pins attention at its floor, leaving no allocation freedom." |

### 07 · Database and proxy

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| C09/C10 | Offline, training-free; metadata incl. executed error | §3.4.6, Algorithm 1 | COMPLIANT | — |
| C71 | Four covariance spaces, different scales | §3.4.2 (with the width-collision argument) | COMPLIANT | — |
| C72 | Two labelled local errors, never called a block error | §3.4.6 "analytic residual" vs "executed block-output error" | COMPLIANT | — |
| C73 | Default init is random, so the prior no longer steers | §3.5.4 random ×3 | COMPLIANT | Adviser gate on E10 still applies |
| C74/C75 | Atomic per-block files; build hash covers geometry/ladder/calibration/operators | §3.4.6 | COMPLIANT | — |
| C77 | `diag` = 16 × 512 | Table 3.4 says 32 × 512 | CONTRADICTORY (chapter vs `n_diag: 16`) | Either raise `n_diag` to 32 (D10) or print 16 |
| C78 | Level 0 is dense by absence | §3.4.5 last line | COMPLIANT | — |
| C79 | Additivity is never assumed | §3.4.6 | COMPLIANT | — |

### 08 · Evolutionary search

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| E01 | Elitist (1+λ); no convergence theorem invoked | §3.5 purpose paragraph explicitly refuses the guarantee | COMPLIANT | — |
| E02/E03/E04/E05 | One `(operator, rung)` gene; within-type swap; operator flip; feasibility | §3.5.1, §3.5.4, Algorithm 2 | COMPLIANT | — |
| E06 | 200 generations — **Needs experiment**; publish a convergence curve | 200 + "convergence is judged from the fitness curve each run records" | UNRESOLVED (correctly preserved) | G2 must run before the grid |
| E07 | λ = 16 — **Needs experiment** | §3.6 Table 3.6 basis is "Sieberling; Tang" only | UNRESOLVED (correctly preserved) | Say "inherited practice, unvalidated here" — one clause |
| E08 | `patience=40` is a cost guard — **Open** | §3.5.4 "only caps cost; it is not evidence of convergence" | COMPLIANT (this *is* the resolution wording) | Close E08 on this sentence |
| E09 | 3 seeds for searching arms, 1 for static | §3.6.2 (36 + 9 = 45 runs; 1.5B 12 + 9 = 21) | PARTIALLY COMPLIANT | **Recount:** 3 static arms ⇒ 45, not 42. Update B10 and the register |
| E10 | Random initial parent ×3 — **Adviser-gated** | §3.5.4 and Algorithm 2 (`n₀ = 3`) | PARTIALLY COMPLIANT | Flag as pending signature |
| E11 | Cross-type move; split reported | §3.5.4; §3.6.2 Exp. 2 | COMPLIANT | — |
| E12 | Declare mutation intensity — Proposed | Poisson(2) clipped 1–3, p = 0.3 / 0.3, all in Table 3.6 | COMPLIANT (declaration is the resolution) | Close E12 as declared |
| E13 | `uniform_operator_rule` default `proxy` is harmful — Proposed | Ch. 3 avoids the issue: uniform is an all-OBS / all-SVD pair | COMPLIANT in Ch. 3 | Register and config are stale (`alternate`); update the row to point at B03 |
| E14 | Staged 16/8,192 → 4/32,768 → 1/65,536 — **Needs experiment (6.1)** | §3.5.3, Table 3.6 | PARTIALLY COMPLIANT | 6.1 closed F3 on 2026-12-13; update E14/D05 status to Supported (single-seed caveat) |
| E15 | Repair only to enter the band | §3.5.4 | COMPLIANT | — |
| E16 | Strict `<` — Proposed | §3.5.4 "strictly lower; equal does not replace" | **CONTRADICTORY** with `algorithm.py:609,707` (`<=`) | Fix the code, not the chapter |
| E17/E18 | Streamed finalist stage; deterministic seeds | §3.5.2, run-record paragraph | COMPLIANT | — |

### 09 · Data splits and sampling

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| D01/D03 | Dedicated calibration block; documented construction | §3.3.1 | COMPLIANT | — |
| D02 | 256 × 512 = 131,072 tokens (Supported) | Table 3.4: 256 × 512 | CONTRADICTORY with `n_cov: 128` | Apply the config change |
| D04/D05 | Block A + disjoint block B; staged fitness | Table 3.4; §3.5.3 | COMPLIANT | Register status stale (E14/D05) |
| D06/D07 | Whole test stream at 2,048 | Table 3.4 (146 × 2,048 = 298,862 scored positions — recomputed, exact); §3.3.2 | COMPLIANT | Adviser signature pending; `qwen15_probe.json` has no `test_seq_len` and `n_test: 40` |
| D08 | `cov`/`diag`/`fitness`/`test` disjoint, tested | §3.3.1; Table 3.1 check column | COMPLIANT | — |
| D09/V12 | KL and PPL on the same positions | §3.3.2, Eq. 3.8 divides by \|T\| | PARTIALLY COMPLIANT | Code still sums over `T` and divides by `n_tok = T−1` (`evaluate.py:48–58`). Fix the code (V12) |
| D10 | `diag` is the fourth split — **Adviser-gated** | Table 3.4 documents it | CONTRADICTORY with `CONTRACT` §III.D ("three separate datasets") — *Ch. 3 implements the recommendation* | Amend `CONTRACT` §III.D to four; note the approval |
| D11 | Error-drift rule replaces 1 % Frobenius — **Adviser-gated** | §3.3.3 error-stability | PARTIALLY COMPLIANT (wording is the drafted resolution) | Signature (F4) |
| D12 | < 3 % per space with the `L23.o_input` exception — **Open** | §3.3.3: 11/12 at 0.19–2.33 %, exception at 7.0 % named | PARTIALLY COMPLIANT | Close as "per-space reported, one named exception"; do **not** add an absolute companion invented after the failure |
| D13 | Keep 512 calibration; report the 2,048 arm as sensitivity | §3.3.3 last sentence | COMPLIANT | G6 closed; update the register row from "Needs experiment" |
| D14 | 256 screen → 512 finalist | §3.5.3 | COMPLIANT | — |
| D15 | Decouple the three contexts | Implicit in the table (512 / 512 / 2,048) | PARTIALLY COMPLIANT | 1.5B config not decoupled |
| D16 | Leakage guard in the production runner | Table 3.1 check column asserts disjointness | PARTIALLY COMPLIANT | Production grid has no guard; one code change |

### 10 · Evaluation

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| V01/V02/V03 | Test KL primary, PPL secondary with context, KL as fitness | Table 3.8; §3.3.2 | COMPLIANT | — |
| V04 | Zero-shot never the objective | §3.6.4 | COMPLIANT | — |
| V05 | Five benchmarks — **Adviser-gated** | §3.6.4 names exactly the five, "may be reported" | PARTIALLY COMPLIANT | "May" under-commits the contract's "retain"; say "will be reported, pending approval of the subset" |
| V06 | Subset approval is a gate, not a task | Not flagged | PARTIALLY COMPLIANT | Flag |
| V07/V08 | Parameters and checkpoint size | Table 3.8 | COMPLIANT | — |
| V09/V10/V11 | Latency, throughput, peak VRAM/RAM; workload fixed — **Adviser-gated** | Peak VRAM/RAM present; **latency explicitly not measured**; workload fixing absent — **deliberate, per V18 and working report §7** | CONTRADICTORY in the *register* only (V09 is classed adviser-gated while the pack says it is not asked); the chapter follows its instruction | Pick one V09 status. No chapter change, no latency table |
| V12 | KL divided by the count it sums over | Eq. 3.8 is correct | PARTIALLY COMPLIANT (code is not) | Fix code; assert `n_kl_tokens == n_ppl_tokens` |
| V13 | Whole stream at 2,048 | §3.3.2 and Table 3.4 | COMPLIANT | Signature pending |
| V14 | Paired bootstrap is the only interval | §3.6.5 | COMPLIANT | — |
| V15 | State the detection floor | §3.6.5 "smaller than about 0.01 nats … near the limit" | COMPLIANT | — |
| V16 | PPL protocol statement | §3.3.2 states windows, context, no cross-window carry | PARTIALLY COMPLIANT | Add the warning that published numbers may use strided windows at maximum context |
| V17/V18 | MACs ≠ speed; latency deferred, promise nothing | §3.2.2, Table 3.9 | COMPLIANT with V17/V18 — **but this is exactly what conflicts with V09** | Resolve V09 vs V18 explicitly; they cannot both stand unqualified |
| V19 | Rename `noise_floor` → `dense_roundoff`; report a separate SE | Not mentioned | MISSING (trivial) | One clause in §3.6.5 or a footnote |

### 11 · Baselines and statistics

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| B01 | Six arms + DP + fixed-operator search | Table 3.7: six + dense; OBS-only/SVD-only identified as the fixed-operator search | COMPLIANT **after 2026-12-13** | DP withdrawn (B09); Ch. 3 now states it was considered and not run |
| B02 | Same scope; mechanical subset check | §3.6.1 "the SVD-only search uses exactly the hybrid's SVD candidates" | COMPLIANT | — |
| B03 | "Uniform" is currently all-SVD and repaired — **Open** | Uniform is an operator-neutral pair (all-OBS, all-SVD), each repaired | PARTIALLY COMPLIANT | Ch. 3's definition differs from the register's proposal (which adds a fixed-rule-operator uniform arm). **Decide which one**; then close B03 and update the row |
| B04 | Fixed rule = attention SVD / MLP OBS, static | Table 3.7 | COMPLIANT | — |
| B05 | Name the fixed-operator search | §3.6.2 Exp. 3: "differ from it only by the operator gene" | COMPLIANT | — |
| B06 | Random feasible allocation, sampled uniformly; report the distribution | §3.6.1: "each child is a mutation of the starting allocation, and the best is kept" | PARTIALLY COMPLIANT | This is mutation-without-selection, not uniform sampling. Either rename it ("random walk, no selection") or sample uniformly per child. Three seeds cover the distribution only partly |
| B07 | Dense reference | Table 3.7; 13.08 PPL check | COMPLIANT | — |
| B08 | Realised-MAC equalisation — **Open** | §3.6.3 | PARTIALLY COMPLIANT | Protocol written; implementation is F7 |
| B09 | DP-over-local-errors baseline | **Withdrawn 2026-12-13** (outside the research question; would need its own 8 K local-error ranking validation) | CLOSED | Applied: decision matrix B09 + C79, Freeze gate G1, run count 45, Ch. 3 Table 3.8 row removed |
| B10 | 42 runs, not 55 — Proposed | 45 + 21 = 66 configurations | **CONTRADICTORY** | Recount: 4 searching × 3 seeds × 3 budgets = 36, 3 static × 3 = 9 ⇒ 45. **Applied 2026-12-13** in `733f66c`: B10, `0_DECISION_MATRIX`, `FREEZE_BOARD`, 09/13/14 and the Ch. 3 run-count item now say 45 |

### 12 · Ablations and extensions

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| A01 / C03 | Compensation ablation — **High priority** per C03, *Low* per `CONTRACT` §III.B (a live conflict) | Absent — **excluded by the author's instruction** | MISSING (intentional; see amendment) | None in Ch. 3. Report the 4.1× in Ch. 4–5 or a supplementary table |
| A02 | Independent operator mutation | Covered by Exp. 3 (hybrid vs OBS-only/SVD-only) | COMPLIANT | — |
| A03 | Fixed vs searchable assignment | §3.6.2 Exp. 2 | COMPLIANT | — |
| A04 | Local vs global KL diagnostic | Absent | MISSING (optional, contract Low) | Name as deferred, or one paragraph using the stored errors |
| A05 | Hyperparameter sensitivity (λ, gens, patience) | Only the convergence curve | MISSING (optional) | G2 covers the curve; state that λ is not swept |
| A06/A06b | Granularity and independent-rank ablations (Proposed) | Absent | MISSING (non-blocking) | Name as deferred |
| A08/A09/A10 | Sequential prune-then-SVD, two-sided whitening, LoRA recovery | Correctly excluded; loss-aware curvature named as future work in Table 3.9 | COMPLIANT (correctly out) | — |

### 13 · Engineering and reproducibility

| ID | Contract position | Chapter 3 position | Status | Required action |
|---|---|---|---|---|
| I01/I02 | 8 GB envelope; streaming and chunking | Table 3.9; §3.5.2 | COMPLIANT | — |
| I06/I10 | Per-run JSON; three hashes | Run-record paragraph | COMPLIANT | — |
| I08 | Slow suite mandatory before the grid | Not stated | MISSING (low) | One clause in §3.6.2 |
| I13 | Orphaned-process pitfall | Not stated | n/a for the chapter (ops note) | — |
| I14 | No CI/container; reproduction = these commands | §3.5.4 says "reproducible from the seed, the configuration, and the database hash" without the environment caveat | PARTIALLY COMPLIANT | Add "on the recorded software/hardware stack" |

---

## III. Core methodology audit

**Research design.** The comparative logic is right and is stated better than in the contract: one
database, one budget, one protocol, only the allocation rule varies. The RQ is answered negatively by a
written rule (§3.6.5), which is what R05 demands. Two weaknesses: the chapter commits to 45 + 21
configurations without a cost statement, and the measured grid cost (3.08 h/run staged, exp. 6.1) makes
the 45-run 0.5B grid ≈111 h of searching alone; the register still carries "42 runs, 24.7–66.1 h"
(≈1.6–1.8 h/run), which no measurement supports any more. Recompute before Chapter 4's calendar is written.

**OBS.** Faithful. Group saliency, coupled gate/up/down removal, head-only attention pruning with K/V
untouched, greedy schedule disclosed, biases dense, mask never called optimal. Two gaps: the compensation
ablation is missing, and Table 3.9 says the approximation is shared without noting that the OBS mask is
greedy *because* a joint choice was not implemented (it does say greedy; it does not say the source method
uses a joint choice — §3.4.3 does say it, in parentheses. Fine.)

**Whitened SVD.** The derivation is right and C53 is used correctly. The equation does not match the code:
Eq. 3.7 stores `A = U_r Σ_r^{1/2}`, `B = Σ_r^{1/2} V_r^T S^{-1}`; `database.whitened_svd_factors` returns
`A = UΣ`, `B = VᵀS⁻¹` (C52, still Proposed). Mathematically equivalent, numerically not; the chapter must
either change the equation or the build, and a rebuild follows either way.

**Candidate database.** Compliant and well specified. It correctly refuses to use local errors as a
comparator, and correctly states that the DB is the control. Missing: the fact that the calibration split
and ladder the chapter describes have not been built yet.

**Evolutionary search.** The strongest section. The three mutations, the "kept only if the type's MAC total
actually changed" clause, the repair-only-to-enter-the-band rule, strict elitism, caching, and the refusal
to invoke EvoPress's convergence theorem are all exactly as the register requires. Defects: (i) the prose
says band violations are repaired, Algorithm 2 line 12 says "discard and redraw" — the two disagree;
(ii) "up to three mutations" describes 1–3 level switches *plus* two probabilistic moves; (iii) §3.5.1's
"the head count plus the stored actual MACs" should read "the `lm_head` count" — it currently reads as if
attention heads were part of the budget.

**MAC accounting.** The arithmetic is exact everywhere it can be checked: block totals, whole-model
totals, the four target conversions, the 50.57/59.56 % envelopes, the ladder steps and kept widths, the
pairing percentages. This is the part of the chapter a panel cannot break.

**Dataset separation.** Four splits, documented, with the right roles and the right assertion in Table 3.1.
Two textual defects: the 8,192-token stage is "32 windows × 256" but the stored windows are 512 tokens
(say "the first 256 tokens of 32 windows"); and the chapter does not state that KL and PPL are normalised
over the same token count, which is the one place the code (V12) still disagrees with Eq. 3.8.

**Baselines.** All six are present with the right scope rule. The two live problems are B06 (the random arm
is a mutation walk, not uniform sampling) and B03 (the uniform arm is a pair, not the register's
fixed-rule-plus-all-OBS construction). Both are defensible choices; neither is *stated* as a choice.

**Evaluation.** Primary/secondary metrics, paired bootstrap, the detection floor and the decision rule are
all correct. The chapter's evaluation section is where the only true scope conflict sits: latency is
dropped outright, while `CONTRACT` §III.D.4 rates it *High* and §VII lists it as adviser-gated, and V18
says defer it. Ch. 3 chose "defer" and wrote it as "not measured"; that needs a signature or a table.

**Reproducibility.** Three hashes, per-run JSON, CLI not notebook, seeds 0/1/2, static-arm exception
stated. Missing the environment caveat (I14) and the slow-suite gate (I08).

---

## IV. Critical issues

**CRITICAL**

1. **The chapter described an unbuilt artefact (F6) — the ladder half is now built.** Ladder values,
   the 3648 rung, `min_kept_heads` and the envelopes now match `configs/*.json` (applied and validated
   2026-12-13). Calibration size (128 vs 256), `n_diag` (16 vs 32) and the `diag` documentation still
   differ, and the databases must be rebuilt before any of the ladder's numbers can be *measured* rather
   than predicted.
2. **Latency is silently deleted (V09/V10/V11 vs §III.D.4, §VII).** A *High*-priority contract metric
   cannot be dropped by a chapter sentence. Either add a controlled prefill/decode table or record the
   adviser's approval to drop it, and say so in Table 3.9.
3. **1.5B is presented as committed (S02).** 21 configurations, a phase plan and a limitations row all
   assume approval that §VII says has not been given.
4. **No ablation section (A01, A02, A03, §III.B).** The contract marks two ablations *High*; the chapter
   has none as a named experiment, and the strongest measured result in the project (C03/A01) is absent.

**HIGH**

5. **Eq. 3.7 vs the stored factors (C52).** A stated equation that the build does not implement.
6. **Strict elitism stated, `<=` implemented (E16).** Capter says the rule; `algorithm.py:609,707`
   does the opposite.
7. **KL normalisation (D09/V12).** Eq. 3.8 divides by |T|; `evaluate.py` sums over T and divides by T−1.
8. **Run count (B10).** 45 + 21, not 42; the register's cost estimate (66.1 h) also contradicts the
   measured 3.08 h/run (≈111 h just for the 0.5B searching arms).
9. **40 % is dropped without a reason (M07/C69/C62).** Say the arithmetic — and it resolves three rows.
10. **The uniform/random arms are not the register's arms (B03, B06).** Both are reasonable; neither is
    declared a deviation.
11. **1.5B config has no `test_seq_len` and `n_test: 40`** — the F5 protocol is implemented for 0.5B only.

**MEDIUM**

12. Adviser-gated wording (E10, C44, D10, D11, D12, V05/V06) written as settled.
13. `CONTRACT` §III.D still says three datasets; Ch. 3 correctly uses four (D10).
14. `CONTRACT` §III.A still says 20/30/40; Ch. 3 correctly uses 10/20/30 (M07).
15. Register rows are stale: E14/D05/D13 still "Needs experiment" although F3/G6 closed; F1/F2 closed but
    the open-row table still lists C53/C62 style items inconsistently; R09's "5×10⁻⁵" is a 10× typo.
16. A01 priority conflict: `CONTRACT` §III.B says *Low*, C03 says *high*. Must be resolved in one
    direction, and the measurement argues for high.
17. §3.6.5's "for each of the three seeds" cannot apply to the 1.5B arm (one seed).
18. Algorithm 2 vs §3.5.4 on repair-then-discard.
19. §3.5.1 "the head count plus the stored actual MACs" — ambiguous, should be `lm_head`.
20. Table 3.1 objective 4 says "10 %, 20 %, and 30 % budgets" — fine, but nothing states that 40 % is
    excluded and why.

**LOW**

21. V16's strided-window warning absent; V19's `dense_roundoff` absent; S10's caveat partial; I08/I14
    absent; C57 dead field; "32 × 256" wording; R11's 8-class statement.

---

## V. Unresolved decisions Chapter 3 cannot close

| Item | Why it stays open | Where it lives |
|---|---|---|
| E06 λ / 200 generations | Needs G2 convergence curves per arm | §3.5.4, Table 3.6 |
| E07 λ = 16 | Needs evidence, not inheritance | Table 3.6 |
| E10 random ×3 initial parent | Adviser signature (changes `search_hash`) | §3.5.4 |
| C44 adapted attention forward | Adviser reading of `AGENTS.md` rule 2 | §3.4.6 |
| D11/D12 calibration criterion | Adviser wording (F4) | §3.3.3 |
| D07/V13 test protocol | Adviser signature (F5) | §3.3.2 |
| D10 fourth split | Adviser (contract says three) | Table 3.4 |
| V05/V06 zero-shot subset | Adviser | §3.6.4 |
| V09 latency status | Adviser, and currently contradicts the contract | Table 3.9 |
| S02 1.5B | Adviser | §3.2.1, §3.6.2 |
| S03 SmolLM | Adviser / explicitly out of scope | absent |
| M07 budget string, C69 40 % | Adviser, but the *arithmetic* can be supplied now | §3.2.3 |
| M09/B08 equalisation | Open until F7 implements it | §3.6.3 |
| B03 uniform arm definition | Open: two defensible definitions | §3.6.1 |
| A06/A06b ablations | Proposed, non-blocking | absent |

---

## VI. Recommended corrections

Each item is a edit, not a rewrite.

1. **§3.2.3, ¶1** — add: "A 40 % whole-model target is not evaluated. It would require a 55.22 % block
   reduction at 0.5B against a 50.57 % maximum on the seven-step ladder, so it is not reachable without
   an eight-step ladder; the budget set is therefore 10 %, 20 % and 30 %." *Supports M07, C69, C62.*
2. **§3.2.1, ¶1 and §3.6.2, ¶1** — add "subject to adviser approval" to the 1.5B sentences, or move the
   1.5B paragraph behind "if approved". *Supports S02.*
3. **§3.2.1, ¶1 (new sentence)** — "Cross-architecture generalization (for example a Llama-style block
   layout) is outside the scope of this thesis." *Supports S03.*
4. **Table 3.9, "Counted MACs are not latency" row** — replace "latency is not measured in this study"
   with either (a) the measured prefill/decode protocol, or (b) "latency and throughput are deferred and
   named as future work; this requires the adviser's approval as a reduction of the supporting evaluation."
   *Supports V09/V10/V11/V18.*
5. **New §3.6.6 "Ablations"** — three rows: (i) OBS compensated vs uncompensated vs random channels
   (A01/C03, with the measured 4.1× as the basis); (ii) hybrid vs fixed-operator search (already Exp. 3);
   (iii) local reconstruction error vs model KL (A04, diagnostic only). State that ladder granularity
   (A06) and independent ranks (A06b) are deferred. *Supports A01–A06b; resolves the §III.B/C03 conflict
   by promoting A01.*
6. **§3.4.4, Eq. 3.7** — either change to `A = U_r Σ_r`, `B = V_r^T S^{-1}` (declare the code canonical,
   C52's second branch) or mark "the build will store the √Σ split (C52); the databases in this thesis are
   rebuilt after that change". Do not leave the equation describing neither. *Supports C52.*
7. **§3.5.4 / Table 3.6** — change the random arm's description to the chosen definition: "seeded random
   feasible allocations, resampled uniformly each evaluation" (B06) or "mutations of the starting
   allocation with no selection, reported as a random-walk control". *Supports B06.*
8. **§3.6.1, uniform row** — state the definitional choice explicitly: "the uniform arm is run twice, with
   OBS everywhere and with SVD everywhere, each repaired, so it isolates level search from operator
   choice"; note that an alternative uniform-level arm with the fixed-rule operators is available. *Supports
   B03.*
9. **§3.6.2, run count** — replace "45 … plus 21" with the reconciled numbers and add one sentence of cost:
   "at the measured 3.08 h per staged search run, the 36 searching runs at 0.5B are ≈111 h before the 1.5B
   arm." *Supports B10, and the Chapter 4 calendar.*
10. **Algorithm 2, line 12** — replace "discard and redraw" with "repair into the band if possible, else
    discard and redraw" so the algorithm matches §3.5.4. *Supports E05/E15.*
11. **§3.5.1** — "the cost of an allocation is the `lm_head` count plus …". *Wording.*
12. **§3.6.5** — add "for the 1.5B scale check the decision rule is reported descriptively; with one seed it
    cannot be applied." *Supports E09/S02.*
13. **Table 3.4, block A row** — "8,192 (the first 256 tokens of 32 windows)". *Supports D05.*
14. **§3.3.2** — add the V16 warning: "published perplexities are often computed on strided windows at the
    model's maximum context; the absolute numbers here are comparable only under this protocol."
15. **§3.6.4** — add "zero-shot results are reported with a bootstrap interval on the same final
    allocations; the dense model's own scores are the reference."
16. **Register housekeeping (not Chapter 3)** — update statuses closed since revision 3 (F1/F2/F3/F5/G6),
    fix R09's 5×10⁻⁵ → 5×10⁻⁴, fix B10's 42 → 45 (66 with the 1.5B arm), close E08/E12 on their Ch. 3
    wording, and move E14/D05/D13 to Supported. Twelve rows; no new decisions.

---

## VII. Readiness assessment

1. **Consistent with the contract?** Yes in methodology; no in three places: the budget string (M07), the
   dataset count (D10), and latency (V09). All three are *contract* staleness rather than Chapter 3 error,
   except latency, where Chapter 3 chose the reduction.
2. **Ready for adviser review?** Not as written. After corrections 1–3, 5 and 9 it is ready for review
   with the adviser pack; corrections 6, 10 and 16 are needed before the methodology can be called frozen.
3. **Before freeze:** both databases must be rebuilt to the new `build_hash` (F6's configs are applied,
   so the ladder is consistent, but the stored candidates are not); F7's equaliser must exist (otherwise
   §3.6.3 describes a procedure the runner does not perform); C52 and E16 must be resolved in one
   direction each; and the ablation subsection must exist.
4. **Still needs experiment:** G2 (λ, generations, patience), G1 (DP baseline), G7 (KL-backed split
   confirmation), the multi-seed re-run of 6.1, and the re-measured grid cost.
5. **Still needs the adviser:** the ten items in `14_FREEZE_GATE.md` §3, minus those already signed — plus,
   newly surfaced here, the explicit decision to drop latency and the explicit statement that 40 % is not
   run.

**What can be resolved today, without an experiment and without the adviser:** the 40 % exclusion (it is
a design decision with an arithmetic cost, not a measurement) — **closed 2026-12-13**; the run count
(45 + 21, recounted); the eight stale register statuses; the
A01 priority conflict (the measurement decides it); the Algorithm-2/prose mismatch; and the four trivial
housekeeping rows. Everything else in this audit is either a rebuild, a signature, or a measurement.
