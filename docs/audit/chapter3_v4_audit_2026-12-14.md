# Chapter 3 draft v4 audited against the decision register

**Object:** `docs/misc/CSC198_Methodology_v4.docx` (25 pages, 11 tables, 1 inline figure, 9,509 words
including table cells) and `docs/misc/CSC198_Methodology_v4.pdf`; text source
`docs/misc/chapter3_draft/CSC198_Chapter3_draft_v4.md` (439 lines); build report
`docs/misc/methodology_v4_working_report.md`.
**Register:** decision matrix revision 3 as of 2026-12-14 — F1–F7 closed, E06/E07 closed 2026-12-14,
C57/V12/V19/E16 applied, adviser pack accepted 2026-12-13.
**Method:** every row of `01`–`15` was read; every number in the chapter was recomputed from
`contract.KNOWN_DIMS`, `budget_band`, `target_block_reduction`, the two configs and the result JSONs;
every claim about the apparatus was checked against `src/evohybrid/` (`algorithm.py`, `baselines.py`,
`experiments.py`, `staged_run.py`, `database.py`, `config.py`); the `.docx` body was extracted and compared
with its markdown source (all 99 prose paragraphs and all 280 table cells located — three paragraphs match
only after subscript rendering is normalised and were then checked by eye — plus 10/10 equations, with no
leftover `TBL`/`REF`/`FIG`/`EQ`/`ALG` markers, no hashes, file names, config keys, probe IDs or function
names). No register file and no chapter file was modified. The figure was re-read; the PDF's page tree holds
25 pages.
**Not checked:** Chapter 1/2 consistency (the four-splits sentence in §1.3.2, R07/R08 wording in Ch. 2),
citation-versus-PDF verification beyond `15_SOURCE_REGISTER`, and Word rendering (the working report's
render checks stand). **Nothing was executed on a model:** every database on disk is format 2 and is
refused at load (C80), so the code findings below are read from the source and reproduced on a synthetic
0.5B-geometry table, not measured on the probe database.

---

## I. Verdict

**The design is aligned; three things the chapter states as apparatus are not what the code does, and one
justification quotes a number the freeze gate has withdrawn.** Every decided row of the register is present
in the chapter in the frozen wording — the MAC convention, the two-sided band, the F7 comparator and its
anchor, the three splits, the S02 scope, the 10/20/30 string with C69's reason, the seven-step ladder, the
staged search, the 45 + 4 configuration count, zero-shot approved and deferred. Every quantitative claim in
§II recomputes exactly; no arithmetic error was found anywhere in the chapter.

What does not hold:

1. **The grid does not run the staged schedule the chapter specifies.** `experiments.py` calls
   `algorithm.run`, which calls `evolve` with one 8,192-token fitness; `evolve_staged` is called only by
   `staged_run.py` (experiment 6.1). §3.5.3, Algorithm 2 lines 14–18, Table 3.6's "Fitness stages" row and
   the 111-hour cost all describe a path the production runner does not take.
2. **The uniform arms' repair does not preserve the arm's operator rule**, which §3.6.1 says it does and
   which F7 §1 step 5 requires. `_repair` gives a raised-out-of-dense block the *problem-level* rule, and the
   shipped problem-level rule is `alternate`, not the arm's.
3. **§3.5.4's initialisation justification quotes a withdrawn number.** `2.865` was measured on
   `build_hash 9a4d0c9e` (pre-C1, wrong `gate`/`up` covariance) at the 20 % target; `0.626` on
   `5f62dc21` at 10 %. `14_FREEZE_GATE` §5 lists the `2.865` run under "never quote these".

The F7 matching rule (§3.6.3) is also entirely unimplemented — `grep anchor src/` returns nothing, and the
grid's own `matched` flag is the rule F7 replaced. That is already recorded as F7b-pending in the working
report; it is repeated here because the chapter reads as a description, and because the runner prints a
flag a reader would take for the chapter's rule.

| # | Severity | Finding | Locator |
|---|---|---|---|
| A1 | **HIGH** | The grid runs the flat 8 K schedule; the chapter specifies the staged one | §3.5.3 "the fitness is staged"; Algorithm 2 l. 14–15 |
| A2 | **HIGH** | The uniform comparator's repair can assign a different operator than the arm declares | §3.6.1 "preserving the condition's operator assignment" |
| A3 | **HIGH** | A withdrawn, pre-C1 number justifies the random start | §3.5.4 "began at KL 2.865" |
| A4 | MEDIUM | Matching is unimplemented and the grid's `matched` flag is the superseded rule | §3.6.3 entire section |
| A5 | MEDIUM | The marginal-SE sentence compares 20 K tokens with 64 K, neither being the test's size | §3.6.5 "roughly 20,000 tokens" |
| A6 | MEDIUM | 1.5B is promised "identical token windows"; its config still tests a 40 × 512 prefix | §3.2.1 "tested on identical token windows" |
| A7 | LOW | The uniform arms' recorded fields are 6 of 8; *initial allocation* is not named | §3.6.1 "the number of blocks the repair moved" |
| A8 | LOW | B09's required clause (DP arm considered, not run) is absent | §3.7 / §3.6.1 — no sentence |
| A9 | LOW | λ = 16 is cited but never declared inherited/untuned (E07's decision) | Table 3.6 "Offspring per generation λ" |
| A10 | LOW | The matching margin is quoted in 0.5B units only, in a section governing both models | §3.6.3 "2.15 single-block query-head steps" |
| A11 | LOW | "no stability gain from the longer window" understates what G6 measured | §3.3.3 "showed no stability gain" |
| A12 | LOW | I09 (build determinism) and I14 (no environment reproduction) still absent | §3.4.6 / §3.5.4 |

---

## II. Arithmetic re-derived (all correct — do not "fix" these)

| Claim in v4 | Recomputed |
|---|---|
| Attention block 1,835,008 / 5,505,024; MLP 13,074,432 / 41,287,680 | exact (q+k+v+o; 3·H·I) |
| All layers 357,826,560 / 1,310,195,712; head 136,134,656 / 233,373,696; whole 493,961,216 / 1,543,569,408 | exact |
| Head share 27.56 % / 15.12 % | 0.275598 / 0.151191 |
| Block reductions 13.80 / 27.61 / 41.41 % and 11.78 / 23.56 / 35.34 % | exact from `M_max = ⌊(1−R)M⌋` (code run) |
| MLP step 480 = 1,290,240 MACs (9.87 %); 896 = 4,128,768 (10.00 %) | 0.09868 / 0.10000 |
| Deepest rung keeps 1,504 of 4,864 (30.9 %); 2,688 of 8,960 (30.0 %) | 0.30921 / 0.30000 |
| One head = 114,688 (6.25 %) / 393,216 (7.14 %); 12 and 10 rungs | 0.0625 / 0.071429 |
| Largest reachable whole-model reduction 50.57 % / 59.56 % | `Config.max_whole_reduction()` = 0.505688 / 0.595593 |
| Splits 131,072 / 8,192 / 32,768 / 65,536; test 298,862 scored positions | exact; 146 × 2,047 = 298,862 |
| 45 compressed configurations (36 searching + 9 constructed); 49 with the scale check | 4×3×3 + 3×3×1 = 45; +4 = 49 |
| 36 × 3.08 h ≈ 111 h; MAC ratio 3.1 ⇒ ~9 h per 1.5B run | 110.88 h; 3.08 × 3.125 = 9.63 h (labelled estimate) |
| 0.05 pp margin = 2.15 single-block query-head steps | 246,981 / 114,688 = 2.1535 |
| Band = 0.5 pp; "5 % of a 10 % target" | 2,469,806 MACs; 0.5/10 = 5 % |
| One-rung KL ≈ 0.0015 nats; 8 K resolves 80 %; stages 80 / 93 / 100 % | D05's measured values |
| Dense test PPL 13.08 at 2,048 | probe 16 / 6.3 (13.076) |
| F7 name, trio, ten-field promise reduced to named fields | wording matches the frozen text |

Structural checks: 25 rungs of text carry no `hash`, `JSON`, config-key, probe-ID or function-name leak;
the `.docx` and the `.md` are the same document (every table cell matched); Figure 3.1 shows three splits,
the staged fitness, `(1+λ)` and the stored factor split, and no `diag` split or `(1+1)`.

---

## III. Decision compliance

Legend: **C** compliant, **P** partial, **G** gap (finding number in brackets).

### Research formulation (01)

| ID | v4 | |
|---|---|---|
| R01 | Operator identity as a per-block discrete variable between two structural, MAC-reducing operators (§3.1) | C |
| R02 | Six comparators named, at matched realised MACs (§3.6.1, Table 3.7) | C |
| R03 | Experiments 1–3 bound to RQ1–RQ3 (§3.6.2) | C |
| R04 | Detection floor stated (§3.6.5); no effect-size preview | P — inherited; belongs in Ch. 4 |
| R05 | Decision rule: every seed's paired interval must exclude zero; negative if the hybrid beats neither the fixed rule nor OBS-only (§3.6.5) | C |
| R06 | Prune-dominant outcome declared a valid result (§3.1) | C |
| R07/R08 | Ch. 2 items | n/a |
| R09 | Operator switch cost-neutral; MLP residual stated without the number (§3.4.5) | C |
| R10 | Split reported as a searched quantity (§3.6.2, Table 3.8) | C |
| R11 | "seven non-dense rungs, eight levels including the dense block" (§3.4.5) | C — the 8-level claim is now explicit |
| R12 | Fixed rule compared block by block (§3.6.2) | C |
| R13 | "second-order in this layer-wise objective, not in the model loss" (§3.4.1) | C |
| R14 | `G = I` as a shared approximation and limitation (§3.4.1, Table 3.9) | C |
| R15 | 10–30 % as a coverage choice, not a limit (§3.2.3) | C |

### Model scope and geometry (02)

| ID | v4 | |
|---|---|---|
| S01 | 0.5B primary, pinned, bf16 (§3.2.1) | C |
| S02 | 1.5B is one budget at one seed, four configurations, a direction check; "same 20 %" caveated (§3.2.1, Table 3.3, Table 3.9) | C, but A6 |
| S03 | SmolLM out of scope | C (absent by design) |
| S04/S05 | Geometry declared and checked against the checkpoint, refused on disagreement (§3.2.1) | C |
| S07 | bf16 forwards, float64 covariance, bf16 factors | C |
| S09/S10 | 48 blocks; ΔMACs = Δparams with the exclusion caveat (§3.2.2) | C |
| S11 | No 1.5B result implied | C |

### MAC accounting (03)

| ID | v4 | |
|---|---|---|
| M01–M06 | Convention, `lm_head` in, exclusions with reasons, per token, no speed-up claim (§3.2.2) | C |
| M07 | 10/20/30 only; the deeper target named once with C69's allocation-freedom reason (§3.2.3) | C |
| M08/M10 | Eq. 3.2 and Table 3.3 | C |
| M09 | Band is feasibility only; matching anchored at the target; margin in ladder units (§3.2.3, §3.6.3) | C in text / A4, A10 in apparatus |
| M11 | Two-sided band, δ = 0.005, feasibility only (§3.2.3) | C |
| M12 | Enforced on actual MACs (§3.2.3) | C |
| M13 | Envelope quoted as a whole-model fraction; no envelope-versus-block comparison | C |
| M15 | Target and realised reported together (Table 3.8) | C |

### OBS operator (04)

| ID | v4 | |
|---|---|---|
| C01/C02/C06/C07/C13 | Objective, compensation, four spaces, `G = I`, 1 % damping, float64 (§3.4.1–3.4.3) | C |
| C03 | Compensation ablation absent by instruction | C (absent) |
| C41–C43 | 32-channel group, joint credit, whole head, true group saliency (§3.4.3) | C |
| C44 | Adapted forward path, bit-identical when dense, tested per block in bf16 (§3.4.6) | C |
| C45/C48/C49 | Greedy stated as this study's schedule; biases dense; dense path tested (§3.4.3, §3.4.6) | C |

### SVD operator (05)

| ID | v4 | |
|---|---|---|
| C04/C05 | Cholesky whitening, truncated SVD, `AB`, error = discarded singular values (§3.4.4) | C |
| C51 | q/o + gate/up/down; K/V dense (§3.4.4) | C |
| C52 | States the stored split `A = U_rΣ_r`, `B = V_rᵀS⁻¹` and calls it a storage convention (§3.4.4) | C in the chapter; register still *Proposed* (V-1) |
| C53/C54 | No training-free step is missing; no LoRA, no backprop (§3.4.4) | C |
| C55/C56 | Own input space per matrix, tested; residual identity in the check list (§3.4.2, §3.4.6) | C |
| C57 | `min_rank` wired, not exposed | C |
| C59 | Local errors are diagnostics only, in-sample (§3.4.6) | C |

### Candidate ladder (06)

| ID | v4 | |
|---|---|---|
| C11 | Architecture-aware by rule, one ladder, equal steps per type (§3.4.5) | C |
| C61–C64 | 10 % step rounded to 32, seven rungs, 30 % floor, derived kept floor (§3.4.5, Table 3.5) | C |
| C65/C66 | One head per rung, floor = one per KV group, 12 / 10 rungs (§3.4.5) | C |
| C67/C68 | Paired ranks, exact for attention, <0.05 % MLP, 0.1 % switch gate, exactness asserted in Algorithm 1 l. 1 (§3.4.5) | C |
| C69 | 40 % not adopted, with the depth/freedom reason and no envelope arithmetic (§3.2.3) | C |

### Database (07)

| ID | v4 | |
|---|---|---|
| C09/C10 | Offline build; entry fields; the executed error is a derived diagnostic, not an entry field (§3.4.6) | C |
| C71/C72 | Four spaces with the width-collision argument; one executed diagnostic, in-sample, with the 16-window set (§3.4.2, §3.4.6) | C |
| C73 | No rule reads a local error (§3.4.6) | C |
| C74/C75 | Atomic write, version covering geometry/ladder/split/operators, refused on mismatch (§3.4.6) | C |
| C77 | First 16 covariance windows, 8 K tokens, bf16, one block at a time (§3.4.6) | C |
| C78/C79 | Level 0 by absence; additivity never assumed | C |
| C80 | Three splits, no diagnostic split, in-sample diagnostic, no analytic proxy (§3.3.1) | C |

### Search (08)

| ID | v4 | |
|---|---|---|
| E01–E05 | Elitist (1+λ); 48 genes; level switch within a type; operator flip; feasibility (§3.5.1, §3.5.4) | C |
| E06 | 200 generations as a configured cap, curve reported, not convergence (§3.5.4, Table 3.6) | C |
| E07 | λ = 16 cited to practice | P — A9 (not declared untuned) |
| E08 | Patience 40 as a cost guard (§3.5.4) | C |
| E09 | 3 seeds searching, 1 constructed, stated (§3.6.2, Table 3.6) | C |
| E10 | Random ×3, lowest-fitness draw (§3.5.4) | C in design; A3 in justification |
| E11 | Cross-type move with band repair, kept only if the split changes; split reported (§3.5.4, §3.6.2) | C |
| E12 | Poisson(2) clipped 1–3, p = 0.3/0.3 declared (§3.5.4) | C |
| E13 | Every unsearched row declares its operator rule (Table 3.7, §3.6.1) | P — A2 (the rule is not preserved by repair) |
| E14 | Staged 16 @ 8,192 → 4 @ 32,768 → 1 @ 65,536, disjoint finalist (§3.5.3, Algorithm 2) | **G — A1** (not the grid's path) |
| E15 | Repair to enter the band, operator preserved (§3.5.4) | P — A2 |
| E16 | Strictly lower with a 10⁻¹² margin (§3.5.4, Algorithm 2 l. 16) | C |
| E18 | Reproducible from seed, configuration and database version (§3.4.6, §3.5.4) | C / A12 |

### Data splits (09)

| ID | v4 | |
|---|---|---|
| D01–D04 | Dedicated covariance block; construction documented; disjoint fitness and finalist blocks (§3.3.1, Table 3.4) | C |
| D05 | Staged sizes, arithmetic correct in Table 3.4 and §3.5.3 | C (text) / A1 (runner) |
| D06/D07 | Whole test stream, 2,048, 298,862 scored positions (§3.3.2) | C; A6 for 1.5B |
| D08 | Three-way separation (§3.3.1) | C |
| D09 | KL and PPL on the same positions, one streamed pass, common divisor (§3.3.2, Table 3.8) | C |
| D10 | Retired split absent | C |
| D11/D12 | 1 % Frobenius withdrawn; per-space <3 % with the `L23` 7.0 % exception (§3.3.3) | C |
| D13 | 512-token calibration kept, 2,048 arm as the sensitivity check (§3.3.3) | C, A11 |
| D14/D15 | Staged contexts; contexts independent settings | P — D15 only partly applied → A6 |
| D16 | Disjointness asserted | C (split builder + `staged_run`; the grid does not assert — inherited) |

### Evaluation (10)

| ID | v4 | |
|---|---|---|
| V01–V04 | Test KL primary, PPL secondary with context, KL as fitness, zero-shot never the objective (§3.6.4) | C |
| V05/V06 | Five named tasks, approved, execution deferred (§3.6.4, Table 3.9) | C |
| V07/V08 | Parameter reduction and checkpoint size (Table 3.8) | C |
| V09/V10/V18 | Latency and throughput deferred, named as future work, nothing promised (§3.7) | C |
| V12 | KL divided by the count it sums over (Table 3.8, §3.6.4) | C |
| V13 | Whole stream at 2,048, 146 windows, no cross-window context (§3.3.2) | C; A6 for 1.5B |
| V14 | Paired bootstrap the only arm interval (§3.6.5) | C, A5 in the rationale |
| V15 | Detection floor stated (§3.6.5) | C |
| V16 | PPL protocol stated, with the windowing caveat (§3.3.2) | C |
| V17 | No speed-up claim (§3.2.2) | C |
| V19 | `dense_roundoff` not quoted as a noise floor | C (not exposed) |

### Baselines and statistics (11)

| ID | v4 | |
|---|---|---|
| B01/B02 | Six comparators; same-scope rule in one sentence (§3.6.1, Table 3.7) | C |
| B03 | Shared-level uniform initialization with budget repair, named; trio at one nominal allocation; non-strict uniformity stated; realised costs not claimed identical (§3.6.1, Table 3.9) | P — A2 (operator rule), A7 (fields) |
| B04/B05/B07 | Fixed rule as the published hand assignment; fixed-operator searches named; dense reference | C |
| B06 | Random arm described as it runs | C in the chapter (register lags → V-4) |
| B08 | Anchor at the target, hierarchy, never by KL, no second search, re-evaluate, unmatched reported, interpolation conditional with the search-history exclusion (§3.6.3) | C in text / **A4** in apparatus |
| B09 | DP arm absent | P — A8 (the "considered and not run" clause) |
| B10 | 45 + 4 = 49 configurations; measured 3.08 h ⇒ ~111 h; 1.5B ~9 h labelled an estimate (§3.6.2) | C (register lags → V-3) |

### Ablations (12), engineering (13)

| ID | v4 | |
|---|---|---|
| A01–A06 | No ablation section; none promised | C by instruction |
| A08–A10 | Out of scope; loss-aware curvature named as future work (§3.4.1) | C |
| I01/I02 | 8 GB envelope, chunked logits, cached/streamed teacher, staged fitness, peak memory per phase (Table 3.9) | C |
| I05/I06/I10 | CLI not notebook; one structured record; database version | C |
| I09 | Build determinism | P — A12 |
| I14 | No environment-reproduction caveat | G — A12 |

---

## IV. Findings

### A1 — HIGH · the grid does not run the staged schedule the chapter specifies

`docs/misc/chapter3_draft/CSC198_Chapter3_draft_v4.md` §3.5.3 ("the fitness is staged … all λ children are
screened on 8,192 tokens … the best four are re-scored on 32,768 … 65,536 tokens of a disjoint finalist
block"), Algorithm 2 lines 14–18, Table 3.6 ("Fitness stages | 16 at 8,192 → 4 at 32,768 → 1 at 65,536"),
Table 3.8 ("Search fitness | Final-stage fitness on the finalist block") and §3.6.2's cost all describe a
multi-fidelity search.

The grid does not do it. `experiments.py:81` calls `algorithm.run`; `algorithm.run` builds one
`qm.KLFitness(...)` on 32 × 256 windows and calls `evolve` (`algorithm.py:980`). `evolve_staged` exists
(`algorithm.py:632`) and is called from exactly one place, `staged_run.py:247` — experiment 6.1's runner,
which also owns the `--schedule 8192,32768,65536` and `--survivors 4,1` flags (`staged_run.py:53–55`).
The register already says so in E14 ("not yet the production path") while D05 says "implementation landed"
and the freeze gate freezes the staged schedule. The chapter converts an implementation gap into a
description.

Consequences if the grid runs as it is: the search resolves a one-rung move at 80 %, not 93/100 %; the
acceptance test is on the 8 K screen, not on a disjoint finalist block, so "the parent-versus-finalist
decision is therefore made on data the screening stage never saw" is false; and the cost table flips —
`f61_flat8k_t020_s0.json` is 0.82 h against `f61_staged_t020_s0.json`'s 3.08 h for the same 200
generations on the same database, i.e. 36 × 0.82 ≈ 30 h, not 111 h. §3.6.1's promise that the random arm
shares the evolutionary conditions' "evaluation schedule" also cannot hold under staging as coded:
`random_search` takes a single `fitness_fn` (`algorithm.py:743`) and has no staged form.

*Fix, either direction:* wire `evolve_staged` into `algorithm.run` (it returns a dict where `run` returns a
`SearchResult`, so an adapter is needed) and give the random arm an equal-fidelity schedule; or restate
§3.5.3, Table 3.6, Table 3.8, Algorithm 2 l. 14–18 and §3.6.2 as a flat 8,192-token schedule at ≈30 h.
The second is a methodology change against E14/D05, so the first is the one that keeps the chapter true.

### A2 — HIGH · the uniform comparator's repair can assign an operator its arm does not declare

§3.6.1 says the constructed allocation "is then adjusted by a deterministic budget-repair procedure …,
**preserving the condition's operator assignment; a block raised out of the dense state takes that
assignment**." F7 §1 step 5 is the same sentence ("A block raised out of the dense state takes the arm's own
rule"), and E13 makes it a decision.

`SearchProblem._repair` sets `cand.ops[i] = self._operator_for(i)` when a block is raised out of dense
(`algorithm.py:298–299`) with **no rule argument**, so `_operator_for` falls back to `self.operator_rule`
(`algorithm.py:235`), and `build_problem` sets that from `cfg.search.uniform_operator_rule`
(`algorithm.py:894`) — `"alternate"` in both shipped configs (`configs/qwen05_probe.json`,
`configs/qwen15_probe.json`). `uniform_allocation(operator_rule="prune")` passes the rule to `_snap` only.

Reproduced on a synthetic 0.5B-geometry table built from `contract.block_macs` (no database on disk loads —
all are format 2): `_repair` from an all-dense chromosome at the 30 % target yields 12 `svd` blocks in a
problem whose rule is `prune`; at 20 %, 1. The same call with `operator_rule="prune"` on the problem
returns a clean all-prune allocation, which isolates the cause. The 10 % target is the case that *needs*
this path: F7 §1 records the nearest shared-fraction staircase there as 7.38 %, which leaves every MLP
block dense (its first rung is 9.87 %), so the repair must raise MLP blocks out of dense — and those blocks
take `alternate`, not the arm's rule. Whether SVD actually appears depends on which blocks the repair
reaches, which the chapter's sentence says it does not.

Also: `meta["uniform_operator_rule"]` is filled from the strategy name (`algorithm.py:939`), so a mixed
allocation would be recorded as `"prune"`. E13 is likewise only half applied — the arms pass their rules
explicitly, but the config default is still `alternate`, which is the value that leaks.

*Fix:* pass the arm's rule into `_repair` (one parameter, one call site) and re-derive the three uniform
rows; then the sentence is true. If the code is not changed, the sentence has to go — and with it F7's
step 5, which is a methodology change.

### A3 — HIGH · the random-start justification quotes a withdrawal

§3.5.4: "a start steered by a local-error prior was measured and withdrawn, because it began at KL 2.865
against 0.626 for a random start and so dominated the outcome."

- `2.8650365…` is `outputs/results/probe20_20gen_hybrid.json` `history[0]`, `build_hash 9a4d0c9e`, target
  **0.20**.
- `0.6256791…` is `outputs/results/init_random_smoke.json` `init_fitness`, `build_hash 5f62dc21`, target
  **0.10**.
- `14_FREEZE_GATE.md` §5 lists "20-generation probe: proxy start 2.865 → 1.327; fixed-rule start 0.567 →
  0.493" under **"Withdrawn claims and numbers (never quote these)"**, with the note "Measured on database
  `build_hash 9a4d0c9e…` (pre-C1) … Re-measure on `5f62dc21…`; the direction (init dominates) survives, the
  numbers do not."

So the sentence compares two databases *and* two budgets, and one of its two numbers is a pre-C1
measurement — that database whitened `gate`/`up` with the attention-input covariance (C1/C55), so part of
the 2.865 is the bug, not the prior. E10's own evidence line pairs `2.865` with `0.567` (both 9a4d0c9e,
both 20 %) and `0.62568` with the *rebuilt* database at 10 %, which is where the two halves of the
chapter's sentence came from.

*Fix:* either re-measure the prior start and the random start under one `build_hash` at one target
(`probe20` re-run plus `init_random_smoke` at 20 %), or keep the direction and drop both numbers — the
register already licenses exactly that ("the direction survives, the numbers do not").

### A4 — MEDIUM · matching is a specification, and the grid's `matched` flag is the rule F7 replaced

§3.6.3 is the F7 matching rule: common anchor at the target, 0.05 pp, one deterministic fitness-blind
single-block adjustment, lowest index first, re-evaluate, unmatched reported, per-pair record. None of it
exists: `grep -n anchor src/evohybrid/*.py` returns nothing; no code reads `0.0005`.

What the grid does print is the old rule: `experiments.py:148` sets
`"matched": np.ptp(whole) <= budget_band_delta`, i.e. "the arms are within 0.5 pp of each other" — the
superseded B08 wording, at the band width rather than the margin, and with no anchor. A `summary.json`
carrying `matched: true` would be read against §3.6.3 and mean something else. The working report records
F7a/F7b as pending, so this is a known gap; the finding is that the chapter reads as a description and that
the runner prints a same-named flag. Until F7b lands, no arm table may be printed (the v3 audit said the
same) and the grid's `matched` field should be renamed or dropped.

### A5 — MEDIUM · the pairing rationale compares two different token counts

§3.6.5: "the marginal standard error on roughly 20,000 tokens is about 0.013 KL, while the paired standard
error for near-identical allocations is about 4×10⁻⁴ at 65,536 tokens."

The marginal figure is the register's 20,440-token measurement (V14, `0.0127`); the paired figure is the
64 K one. At the chapter's own test size — 298,862 scored positions, §3.3.2 and Table 3.4 — the marginal SE
is ≈0.0033, and at 65,536 tokens it is ≈0.0071. The sentence therefore inflates the pairing advantage
(≈32× quoted; ≈16× at equal 64 K; ≈20× at equal 298,862) and neither number belongs to the protocol the
chapter defines. The paragraph exists to justify the paired design, so the mismatch is in the argument, not
a decoration.

*Fix:* quote both at one token count — "at 65,536 tokens the marginal standard error is about 0.007 and the
paired one about 0.0004" — or both at the test's size.

### A6 — MEDIUM · 1.5B is promised "identical token windows" and its config still tests a 40 × 512 prefix

§3.2.1: "Both models use the same tokenizer, so they will be calibrated, searched, and tested on identical
token windows." `configs/qwen15_probe.json` still has `"n_test": 40` and
`evaluation.test.context_len: 512`, and no `test_seq_len` (D15 is "partly applied" in the register for
exactly this row). Table 3.4 states one test split (146 × 2,048, 298,862 scored positions), which is the
0.5B file's.

If the scale check runs as configured, its test KL and PPL come from the retired 6.8 % prefix at 512 — the
protocol V13/F5 replaced — and the direction check would be comparing a whole-stream 2,048 number with a
prefix 512 number. *Fix:* bring the 1.5B config to `n_test: 146`, `test_seq_len: 2048`, or delete the
"identical token windows" promise and scope it.

### A7 — LOW · the uniform rows promise six of the eight fields

F7 §1 records eight per arm: initial shared fraction, initial allocation, final allocation, repaired-block
count, final rung histogram, operator rule, realised whole-model reduction, realised target-block
reduction. §3.6.1 names four (realised reductions, blocks moved, operator rule, allocations) and Table 3.9
adds the initial fraction and the rung histogram; *initial allocation* is never named, and the realised
target-block reduction appears only as a Table 3.8 metric. Table 3.7's labels also read "Uniform, all-OBS" /
"Uniform, all-SVD" without the frozen name, which the paragraph below supplies. The grid does emit
`allocation_repairs` and `uniform_rho` (`algorithm.py:841–842`); `baselines.py`'s own table emits neither.

### A8 — LOW · the withdrawn DP arm is not mentioned

B09's "if this changes" column expects the chapter to say the additive/DP allocator "was considered and not
run". v4 has no such sentence (v3 had none either; the v3 audit's COMPLIANT was generous). One clause in
§3.6.1 closes it, and it also guards the "why not a smarter allocator" question.

### A9 — LOW · λ = 16 is cited but not declared untuned

E07 (closed 2026-12-14) requires "16 as inherited practice, **declared untuned in Ch. 3** — not as a tuned
value". Table 3.6 gives the value and the two papers, and §3.5.4 says the *restart count* is this study's,
but no sentence says λ was not tuned and that no sensitivity claim is made. One clause at Table 3.6.

### A10 — LOW · the margin's ladder units are 0.5B-only

§3.6.3 says the 0.05 pp margin "is 2.15 single-block query-head steps on this ladder". It is 2.15 at 0.5B
(246,981 / 114,688); at 1.5B it is 1.96 (771,785 / 393,216). §3.6.3 governs the scale check's four
configurations too, so name the model or give both.

### A11 — LOW · "no stability gain" understates G6

§3.3.3: "A matched-token comparison of 512-token and 2,048-token windows, at 65,536 tokens each, showed no
stability gain from the longer window." `14_FREEZE_GATE` §1.1 (G6) records residuals **2.8–15.5 % apart and
always lower at 2,048**, with the doubling-drift criterion mixed and worse for the failing space. What did
not improve is the acceptance criterion, not the fit. A panellist with that table can contest the sentence
as written; add "on the drift criterion" and keep the cost reason.

### A12 — LOW · I09 and I14 still absent

The register's I09 (build determinism as a property to state) and I14 (no CI/container; reproduction is
"these commands on this machine") have no home in the chapter. §3.5.4's "reproducible from the seed, the
configuration, and the database version" covers results, not the environment. Inherited from v3; one
limitation row each would close both.

---

## V. Register rows that lag the chapter (do not "fix" the chapter)

| # | Register | Chapter | Action |
|---|---|---|---|
| V-1 | C52 is *Proposed*: "restore the √Σ split … or declare the code canonical" | Declares the stored `A = U_rΣ_r`, `B = V_rᵀS⁻¹` canonical and calls the split a storage convention (§3.4.4) | Move the row to the chapter's branch, or change the code |
| V-2 | M09/B08 call the anchor the "target **midpoint**" | "the target budget itself", and explains that the anchor is the band's upper bound (§3.6.3) | The chapter is right (`budget_band` returns `[⌊(1−R)M⌋ − δM, ⌊(1−R)M⌋]`); fix the register's word |
| V-3 | B10's closing block still says the 1.5B scale check is "4×3 + 3×3 = 21 … 66 configurations", and I12/I-cost still carry the 56.7 h staged grid | S02's four configurations, 49 in total, and the measured 3.08 h ⇒ ~111 h (§3.6.2) | Update B10/I-cost to the accepted S02 scope and the measured run |
| V-4 | B06: "Sampled uniformly in the band, repaired" | Mutations of the start, best kept, no selection (§3.6.1) | Update B06 to the arm that runs (it was already flagged in the v3 audit) |
| V-5 | `_repair`'s docstring and the module docstring say one rung on all MLP blocks moves "0.42 pp" | — (the chapter quotes no figure) | 0.42 pp is the withdrawn 32-channel increment (F7 §6: 0.4179 pp); the 480-channel rung is 6.2689 pp. Fix the comments |

---

## VI. Corrections, ordered

**Before the chapter is circulated (chapter text)**

1. **A3** — delete or re-measure `2.865 / 0.626` (§3.5.4). The 2.865 is on the never-quote list; the
   cheapest honest sentence keeps the direction and drops both numbers.
2. **A5** — quote the marginal and paired standard errors at one token count (§3.6.5); 0.007 vs 0.0004 at
   65,536, or the test's own 0.0033.
3. **A6** — either fix `configs/qwen15_probe.json` (`n_test: 146`, `test_seq_len: 2048`) or scope the
   "identical token windows" sentence (§3.2.1).
4. **A7/A8/A9/A10/A11** — one clause each: initial allocation in the recorded fields; the DP arm
   considered and not run; λ inherited and untuned; the margin's model, or both models' values; "on the
   drift criterion" in §3.3.3; and a Table 3.9 row for the environment (A12).

**Before any arm table is printed (code, not prose)**

5. **A2** — pass the arm's rule into `_repair` and re-derive the three uniform rows; until then §3.6.1's
   "preserving the condition's operator assignment" is false of the comparator the whole F7 decision
   exists to protect.
6. **A1** — wire `evolve_staged` into `algorithm.run` (or restate the schedule and recost at ≈30 h). The
   chapter's §3.5.3, Algorithm 2, Table 3.6 and the 111-hour estimate all depend on it.
7. **A4** — implement B08 (anchor, margin, one adjustment, unmatched, per-pair record) and rename or drop
   the grid's `matched` flag, which currently reports the withdrawn rule.

**With the register, not the chapter**

8. V-1 … V-5 above.

---

## VII. Readiness

1. **Aligned with the register?** On every decided row, in the frozen wording — with one exception of
   substance (A2, a sentence the code does not implement), one of fact (A3, a withdrawn number), and one
   of scope (A6, a promise the 1.5B config does not keep).
2. **Ready for the adviser?** As a *design* chapter, once A3 and A5 are fixed: both are single sentences and
   both are the kind a reader with the artefacts can check. A1/A2/A4 are apparatus gaps the chapter
   currently presents as descriptions; if the meeting is about the design, name them as pending (the v3
   chapter's internal record did that; v4 removed it by instruction).
3. **Ready to freeze?** No — F7b is unimplemented and now covers more than the anchor: the comparator's
   repair, the staged schedule and the matching rule are three separate code paths the chapter assumes.
   The databases still need the v4 rebuild before any number can be traced to the chapter.
4. **The first thing to fix** is A2: it is the only finding where a decision the chapter states (F7 §1 step
   5, E13) is contradicted by the code that produces the comparator, and it is one parameter away from
   true. The second is A1, because the cost estimate, the finalist-stage claim and three table rows move
   with it.
