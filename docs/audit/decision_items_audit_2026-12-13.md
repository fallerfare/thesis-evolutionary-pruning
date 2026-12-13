# Decision-items audit — what must be decided, specified, or deferred

**Date:** 2026-12-13 · **Scope:** the decision items only — `AGENTS.md`,
`docs/vault/CONTRACT.md` §III/§IV/§VII, `docs/vault/decisions/` (revision 3, 16 files),
`docs/vault/decisions/FREEZE_BOARD.md`, and the *current* code/config state where a row's
"as built" column could be checked.
**Out of scope:** Chapter 3 and every other methodology draft (audited separately in
`chapter3_methodology_audit_2026-12-13.md`). No project document was modified.
**Method:** every register row was read; every row marked anything other than Locked / Decided /
Supported was classified; every contract §VII row was mapped to a decision ID; the "as built" column
was spot-checked against `configs/*.json` and `src/evohybrid/*.py` where a status depends on it.

**Verdict in one line:** the project does **not** have too many unresolved methodological decisions —
it has about **nine** — but its *summaries* are badly out of date: four index/status pages still
describe the state before F1, F2, F3, F5 and G6 closed, and those stale pages are what make the
register look un-freezable.

---

## I. Executive summary

**What the item set actually looks like.** The register carries 178 rows (15 R + 11 S + 15 M + 49 C
+ 18 E + 16 D + 19 V + 10 B + 11 A + 14 I, counting V19 which the ID map omits). 109 are Locked,
Decided or Supported and need no further work (Table II.b enumerates every ID so none is dropped).
Of the 69 that are not closed:

| Bucket | Rows | What it really is |
|---|---|---|
| **A · Must resolve now** | **15 rows → 9 decisions** | Design/claim-level: five need an adviser signature (A1–A3, A6, A9), two need a definition/protocol decision (A4 equalisation, A5 uniform arm), two are pre-commitments written into Ch. 3 (A7 effect size + falsification, A8 what "200 generations" claims). §III groups the 15 rows into these 9 items |
| **B · Establish, stay provisional** | **11** | Parameters whose values are set by preliminary experiments (generations, λ, ladder cap, staged fitness, mutation intensity, 40 % envelope) |
| **C · Abstract or defer to implementation** | **20** | Config edits, prose rules, numeric hygiene, documentation fixes. None changes the design |
| **D · Optional / scope extension** | **15** | Ablations, zero-shot, latency, 1.5B, SmolLM, DP baseline |
| **E · Settled, row or labelling stale** | **8** | Already decided (signature or one-line text update); listed only so they are not lost |

**Is the project over-specified?** No — but it is over-*registered*. Rows such as C57 (`min_rank`
is a dead config field), E16 (`<=` vs `<` in the elitism test) and V12 (KL divided by `T−1`) are
implementation details. They deserve one line each in Ch. 3 or none at all; they do not deserve the
same treatment as M07 or B08. The register's own convention ("a row is a commitment someone could
disagree with") is being applied too generously, and the cost is that real blockers are hard to see.

**Is the item set under-specified?** In one place, yes: the thesis has no written **effect-size
expectation** and no written **falsification condition** (R04/R05), which are exactly the two
commitments that make a null result interpretable. Everything else that could invalidate the
comparison is already registered and measured.

**Where attention is genuinely needed.**

1. **Four validity decisions** — target string (M07), test protocol (V13/D07), calibration criterion
   (D11/D12), realised-MAC equalisation (M09/B08) and the uniform-arm definition (B03). These decide
   what the numbers *mean*, and three of the five are one-sentence changes with measurements already
   done.
2. **One novelty decision** — the gap wording (R07/R08). The current sentence is contradicted by
   LS-PRISM.
3. **One scope decision** — 1.5B, zero-shot and latency are silently dropped in the draft chapter
   while the contract rates two of them required/High. One adviser paragraph settles all three.
4. **Documentation hygiene** — the register's own index, the front-door matrix, the freeze board and
   five row texts describe a pipeline state that no longer exists (details in §II.d). This is a
   *correctness* problem, not a formatting one: a panel reading `0_DECISION_MATRIX.md` would conclude
   the thesis cannot be frozen.

**What is not a decision and should stop consuming attention.** Nine of the ten "adviser approval"
items in the freeze gate §3 have drafted wording and completed measurements (F3, F4, F5, G6); they
need a signature meeting, not analysis. The compensation ablation (A01), the calibration arm (G6) and
the DP baseline (B09) each cost under two hours and are already measured or trivially implementable —
they belong in "run it", not "decide it".

---

## II. Complete decision audit

**Convention.** Every non-closed row appears individually in Table II.a. Table II.b lists the settled
rows by ID or ID range with the shared reason; the two tables account for all 178 register IDs (checked
by expansion, not by eye). A row whose *register status* is Proposed / Adviser-gated / Open but whose
decision has in fact landed is classified **E** with the reason in its action cell (C44, E10, E13,
B05, D10, D13, A01, A03) — the class records the state of the decision, which is what this audit is
about, and the action cell keeps the discrepancy visible. Table II.c maps each `CONTRACT` §VII
row (and each inline contract TODO) onto the ID that now owns it, so the contract's own list is
covered item for item. §II.d lists the contradictions found between documents.

Class letters: **A** must resolve now · **B** establish, value provisional · **C** abstract/defer to
implementation · **D** optional or scope extension · **E** already settled.

### II.a — Every row that is not closed

#### Research formulation (01)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| R04 | Effect-size expectation stated before the grid | Proposed | **A** | Decides which budget can carry the headline. The measured operator prize is ≈0.0002 KL at attention rung 1, ≈0.0067 at rung 2, ≈0.384 at rung 4; a 10 % primary budget is a null-result regime | Pre-commit in Ch. 3: 10 % is low-signal, 30 % is where the prize exists. No adviser needed |
| R05 | Falsification condition | Proposed | **A** | A thesis that cannot fail is not testable; and the fixed rule is already strong, so the risk of a null result is real | Write the condition into Ch. 3 before the grid: hybrid not better than fixed rule **and** prune-only at matched realised MACs, ≥3 seeds, non-overlapping paired intervals |
| R07 | Gap wording must exclude LS-PRISM and the per-matrix family | Proposed (adviser) | **A** | The contract's current sentence is contradicted by a 2025 paper that selects operators per matrix; this is the one claim a knowledgeable panelist can defeat from memory | Adopt the narrowed qualifier string already drafted in the row; adviser approves the Ch. 2 sentence |
| R08 | Prior-art table (LS-PRISM, SPQ, LoRAP, LPAF, LoSparse, OATS, ARMOR, EvoPress, DarwinLM, ZipLM, OPTISHEAR) | Proposed | **A** | An uncited nearest neighbour is the commonest proposal-defence failure | Add the table with the axis each differs on; same adviser conversation as R07 |
| R11 | Allocation-map resolution: 8 classes per block type, not 15 | Proposed | **B** | Contribution 4's strength is set by the ladder granularity, which C62 still fixes | State "8 levels per block type" once C62 lands; never claim 15 |
| R13 | "Second-order **in the layer-wise reconstruction objective**" | Proposed | **C** | The unqualified phrase is false and trivially attackable | One wording rule for Ch. 3–4; no decision left |
| R14 | `G = I` stated as a shared approximation **and** shared limitation | Proposed | **C** | Without it the KFAC attack lands on OBS alone and breaks the symmetry argument | Add the qualification paragraph (OBD-LLM's 20–40 %) |
| R15 | "≈30 % is the practical SVD limit" | **Withdraw** | **C** | A citation misuse checkable in a minute: ASVD reports a demonstrated 10–30 % range, not a ceiling | Delete from Ch. 2; replace with the coverage-choice sentence |

#### Model scope and geometry (02)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| S02 | Qwen2.5-1.5B in or out of the thesis matrix | Adviser-gated | **A** | Changes the run count, the table set, and whether every budget needs a second, differently-converting number (20 % = 27.61 % blocks at 0.5B, 23.56 % at 1.5B) | Recommend **out** for the matrix: one scale check (dense + fixed rule + hybrid at one budget) or nothing. Adviser decision in the scope paragraph |
| S03 | SmolLM-1.7B cross-architecture extension | Adviser-gated | **D** | Needs a new adapter *plus* an accounting audit; the methodology does not change, only the risk | Keep out of scope; say so once in Ch. 1/3 rather than leaving it implied |

#### MAC accounting (03)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| M07 | One target string everywhere: 10/20/30 (+40 conditional) vs 20/30/40 | Proposed (adviser) | **A** | Direct contract conflict (`CONTRACT` §III.A and §VII say 20/30/40; `AGENTS.md`, Ch. 3, M07 and both configs say 10/20/30 + 40 conditional). Every table, the ladder cap and the grid cost depend on it | Adopt 10/20/30 with 40 conditional; correct `CONTRACT` §III.A and §VII in the same edit that the adviser signs. Resolves C69's necessity at the same time |
| M09 | Budget matching on realised MACs, not the 0.5 pp band | **Open** | **A** | The band is ±2.5 % relative compression at 10 %, which is larger than the operator effect; without equalisation no arm claim is safe even after C1–C3 | Adopt B08's protocol (±0.05 pp of each other, or KL-vs-realised-MAC interpolation). Equalisation is small code; it must precede the grid, not the freeze |
| M13 | Maximum achievable reduction after the ladder rule lands | Needs experiment | **B** | It is what makes 40 % a decision instead of an assertion (50.57 % with 7 steps, 56.84 % with 8) | Recompute after F6; run the 40 % envelope check only if M07 keeps 40 % |
| M14 | ΔMACs = Δparams stated once, with its limit | Proposed | **C** | Without it, comparison to ASVD/SVD-LLM *parameter* ratios is unjustified; it holds only because biases and embeddings are excluded | One sentence in Ch. 3 |

#### OBS operator (04)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| C44 | Adapted attention forward path (explicit query→KV map, not stock `Qwen2Attention.forward`) | **Adviser-gated** | **E** + signature | If the adviser reads `AGENTS.md` rule 2 strictly, results must be *labelled* "adapted forward"; nothing numeric changes (dense round trip bitwise, uneven-head equivalence ≤8.8e-16 fp64) | One line in the adviser pack: approve the label, not the implementation |
| C48 | Biases not pruned, not compensated | Proposed | **C** | A small unmodelled error term, identical for both operators; hiding it would be worse than stating it | State as a limitation; no decision left |

#### SVD operator (05)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| C52 | Store `A = UΣ^{½}`, `B = Σ^{½}VᵀS⁻¹` (docs) vs code's `A = UΣ` | Proposed (low risk) | **C** | Equivalent in exact arithmetic, not in bf16: `A` carries `σ_max/σ_min`, `B` carries `√cond(H)` with `cond(H_o) ≈ 3.1e7`. Harmless at 20–30 %, a real risk at 40 % | Fix in the same rebuild as F6 (or drop 40 % and record it as a known deviation). Do not spend a chapter on it |
| C57 | `ladder.svd.min_rank: 8` is a dead field (validated, never read) | Open (trivial) | **C** | A dead field a panel can read is a small, free credibility cost | Wire it or delete it; 5-minute change |
| C58 | bf16 factors | Proposed | **B** | Same conditioning argument as C52; disk is the binding resource | Keep bf16 at the recommended rungs; revisit only if 40 % is adopted |

#### Candidate ladder (06)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| C61 | MLP step = `round₃₂(0.10·I)` = 480 / 896 channels | Proposed | **C** | The rule is decided; the 1.5B config (640 = 7.14 %) still contradicts `AGENTS.md`'s "roughly 10 %". This is a config edit, not an open question | Apply at the F6 rebuild; 1.5B payload falls 17.76 → 13.36 GB |
| C62 | Cap = largest multiple of Δ keeping ≥ 30 % (7 steps; 8 if 40 % is primary) | Needs experiment | **B** | Sets the envelope, the 40 % feasibility and the map's resolution. 7 vs 8 steps is +0.14/+0.46 GB and 79.9 % vs 69.9 % of ladder depth consumed at 40 % | Decide 7 or 8 with M07: if 40 % is dropped, take 7 steps and close C62 without an experiment |
| C63 | Delete the 3648 remainder rung | Proposed | **C** | It is the only non-uniform step in either ladder and it makes one class of level swap cost 0.105 pp instead of 0 — i.e. the mutation stops being budget-neutral for those moves | Delete at the F6 rebuild; envelope 54.33 → 50.57 % |
| C64 | Express the cap as a kept fraction, derive `min_kept_channels` | Proposed | **C** | Removes the 2048-vs-2560 self-contradiction in the 1.5B config by construction | Config edit with C62 |
| C66 | `min_kept_heads = kv_heads` at both geometries | Proposed | **C** | The 2-vs-4 pair is not forced by geometry; "rung 8 of 8" currently means 85.7 % vs 66.7 % of heads | Apply at the rebuild (12 removable at 0.5B, 10 at 1.5B) |
| C68 | Assert `q_heads·head_dim == hidden` for exact attention pairing | Proposed | **C** | Exactness holds *by coincidence* of both registered geometries; a future model would silently degrade to approximate pairing and lose operator switches | Add the assertion to `ModelDims.validate_structural`; 3-line change |
| C69 | Envelope after F6; 40 % go/no-go | Needs experiment | **B** | One whole budget row of every table | Decide jointly with M07: if 40 % is conditional and not run, close it as "not adopted" and delete the row from the grid |

#### Evolutionary search (08)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| E06 | 200 generations | Needs experiment | **B** | The single biggest cost lever (0.9 h vs 3.4 h per run); no convergence analysis exists for this setting | Cheapest sufficient answer: publish the convergence curve from the runs you already pay for (G2) and state that 200 is inherited practice, not a converged value. Do not commission a study |
| E07 | λ = 16 | Needs experiment | **B** | Same as E06, plus it interacts with fitness noise | Same curve; report λ as inherited (EvoPress/DarwinLM) and add the curve as the evidence |
| E08 | `patience = 40` described as a cost guard, not a convergence criterion | **Open** | **A** | It is what "200 generations" will mean in Ch. 3–4. Describing a plateau as convergence is an unsupported methodological claim — and probe 18 shows the plateau is partly in the *metric*, not the search | One sentence in Ch. 3 ("cost guard; the convergence curve is reported") + the G2 curve. No experiment needed |
| E10 | Random initial parent ×3 restarts | Adviser-gated | **E** + signature | Already in code and configs; changes `search_hash`, so every arm's start depends on the sign-off | Add to the adviser pack (wording + `search_hash` note) |
| E12 | Mutation intensity: Poisson(2) level swaps, `p_cross_type` 0.3, `p_op_switch` 0.3 | Proposed | **B** | Nothing tunes it, and it is a different exploration/exploitation balance from EvoPress's one swap | Declare the values in Ch. 3 as our parameterisation; tune only if A05 is ever run. Do not treat tuning as required |
| E13 | Operator rule for the uniform/prior arms | Proposed | **E** (row text stale) | The register says `{proxy, fixed_rule}` with default `proxy`; the code has `{prune, svd, fixed_rule, alternate}` with default `alternate` and both configs set `alternate`. The decision has moved and the row has not | Update the row to the code's option set; one sentence in Ch. 3 saying the uniform arm is operator-alternating (50/50 within each type) |
| E14 | Staged fitness 8,192 → 32,768 → 65,536 | Needs experiment (6.1) | **B** | F3 closed on **one seed**, and the gate itself records that the decision rule was written *after* the measurement. That is provisional by definition | Re-run the pair at seeds 0–2 on post-E11 code (already on the board) and *write the rule down first*; then it is a pre-registered confirmation, not a post-hoc rationalisation |
| E16 | Strict `<` in the elitism comparison (code still `<=`, `algorithm.py:609`) | Proposed | **C** | Tie drift on a plateau; visible in convergence curves, cosmetic in results | Change 2 lines when the convergence curve is produced |

#### Data splits and sampling (09)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| D05 | Staged fitness replaces flat 8,192 (probe 18: 0.68/0.74/0.80/0.85/0.93/1.00 sign accuracy at 2 K…64 K) | Supported | **B** | Selection quality and grid cost; flat 64 K is 211.6 h and unaffordable | Ship the schedule; the only outstanding evidence is the multi-seed re-run in E14 |
| D07 | Test context 512 → 2,048 | Supported (adviser) | **A** | Moves every PPL in the thesis by ~31 % and is the only context comparable to published Qwen2.5-0.5B numbers | Signature on the drafted protocol sentence (same meeting as V13) |
| D09 | KL and PPL aligned on the same token count | Proposed | **C** | KL is currently overstated by `T/(T−1)` (0.2 % at 512) while the docstring claims exact equality | Fix with V12; free |
| D10 | `diag` is a fourth split, undocumented | Adviser-gated | **E** + signature | `CONTRACT` §III says "three separate datasets"; four exist and one of them steers the executed-error table | Document as the fourth split; contract wording edit. The measurement question (16 → 32 windows, ~5 s) is C-level, not advisory |
| D11 | Calibration stopping rule: replace the 1 % Frobenius criterion | Adviser-gated (current rule **UNSUPPORTED**) | **A** | The rule written into Ch. 3 can never fire (1.4–7.7 % at 256 windows; the 1 % point is 0.17–4.0 M tokens). An unsatisfiable criterion certifies nothing | Adopt the error-drift criterion with the measured drift table; dontfit the tolerance to the one failing space — see D12 |
| D12 | "< 3 %" per-space with the `L23.o_input` exception visible | **Open** | **A** | 11/12 spaces pass (0.19–2.33 %), `L23.o_input` fails at 7.03 %. A universal gate cannot be written; a per-space table can. Silently averaging the exception away is what a reviewer hunts for | One sentence + one table: per-space reported, exception named. Do **not** invent a second criterion after seeing the failure (the gate already records that the "3 % or 5e-3" variant was invented post hoc) |
| D13 | Calibration context 512 vs a 2,048 arm | Needs experiment (6.5) | **E** (closed by G6) | G6 measured at matched tokens: residuals 2.8–15.5 % apart, always lower at 2,048; not more stable | Keep 512, report G6 as the sensitivity check, update the row |
| D14 | Finalist fitness context 256 → 512 | Proposed | **B** | The search never sees long-context degradation while the claim is about 512/2,048-token behaviour | Implement with the staging schedule (E14); one config key |
| D15 | Decouple calibration / fitness / test contexts | Proposed | **C** | It is *why* a 2,048 test could not be configured; landed for 0.5B (`test_seq_len`), **not** for 1.5B (still 40 × 512) | Finish the decoupling in both configs when F6 is applied |
| D16 | Leakage guard in the production runner, not only in experiment 6.1 | Proposed | **C** | One silent-overlap class of error, in the path that will actually produce the grid | Copy `staged_run.py`'s assertion into `experiments.py` |

#### Evaluation (10)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| V05 | Zero-shot subset (ARC-E/C, PIQA, HellaSwag, WinoGrande; MMLU optional) | Adviser-gated | **D** | Contract rates it *supporting*; the draft chapter drops it. Dropping a contract item silently is a scope reduction | Either declare it out of scope in the adviser pack, or commit ~1 day to `lm-eval`. Do not leave it in limbo |
| V06 | Benchmark approval | Adviser-gated | **D** | Same item as V05 | Same decision |
| V09 | Latency/throughput as supporting metrics | Adviser-gated | **D** | `CONTRACT` rates inference latency *High*; the draft chapter says latency is not measured | Declare it deferred, with the one-sentence reason (MACs are an accounting metric, V17). Do not promise a timing table |
| V12 | KL divided by the count it sums over; assert token equality | Proposed | **C** | A stated property the code does not implement | 3-line fix with D09 |
| V13 | Test coverage: 6.8 % prefix → whole stream | Adviser-gated | **A** | Measured bias: −0.67 PPL / −0.03 KL; arm gap understated 17–27 %; the prefix is 20,440 of 299,078 tokens | Adopt whole-stream 2,048 (drafted); ~1 min/config. Same signature as D07 |
| V15 | Detection floor stated (≈0.01 KL invisible to marginal CIs) | Proposed | **A** | It is the sentence that keeps the 10 % budget honest and is the quantitative half of R05 | Include with R04/R05 in Ch. 3 §3.6.5 |
| V16 | PPL protocol statement (context, non-overlapping windows, no cross-window context) | Proposed | **C** | Published numbers use strided windows at maximum context; without the statement the comparison is not legitimate | Two sentences in the tables' caption |
| V18 | Latency deferred | Deferred | **D** | Same as V09 | Promise nothing in Ch. 3 |
| V19 | Rename `noise_floor` → `dense_roundoff`; report bootstrap SE separately | Proposed | **C** | It is 6.5e-6 of float round-off, not sampling error; the real SE is 700× larger. Publishing it as a "noise floor" invites a false statistical claim | Rename in code and Ch. 3 |

#### Baselines and statistics (11)

| ID | Decision | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| B03 | "Uniform" arm definition | **Open** | **A** | The register describes an all-SVD arm with 8 of 24 MLP blocks a full rung up — neither uniform nor neutral. **The code has already moved**: default arms now include `uniform_prune` and `uniform_svd` as the operator-neutral pair, and `alternate` (50/50 within type) is the uniform rule. What remains is the definition the thesis states | Fix the definition in one sentence: "uniform level (repaired) × {fixed-rule, all-OBS}", report `allocation_repairs` and the rung histogram. Update the row — it is stale |
| B05 | Fixed-operator search as a named arm | Proposed | **E** | It already exists (`operator_filter`; `prune`/`svd` arms; `fixed_operator`); the only gap is naming it as RQ3's artefact | Name it in the arm table; no work |
| B08 | Realised-MAC equalisation across arms | **Open** | **A** | With the 0.5 pp band, two arms can differ by 2.5 % relative compression — larger than the operator effect. This is the same decision as M09 | Implement ±0.05 pp matching (or KL-vs-MAC interpolation) and the post-hoc regression check; minutes of code |
| B09 | DP-over-local-errors baseline | Proposed | **D** | EvoPress's central point is that error is not additive; a DP allocator is the theoretically matched baseline and its failure is informative. Cheap: no model in the loop | Run it (~1 h). It converts a weakness into a row of the table |
| B10 | 42 runs, not 55; static arms 1 seed | Proposed | **C** | The chapter's run count is a documentation defect — **and the number has moved again**: the default runner now executes 7 arms, 3 targets, 36 searching + 9 static = **45**, not 42 | Recount from `experiments.py` at freeze time and state one number everywhere (chapter, cost table, gate) |

#### Ablations and extensions (12)

| ID | Ablation | Current status | Class | Why it matters | Recommended action |
|---|---|---|---|---|---|
| A01 | Compensation vs uncompensated vs random channels | High priority (measured: 0.157 / 0.327 / 0.641 KL) | **E** | It is the strongest measured result in the project (each factor ≈2×, jointly 4.1×) — and `CONTRACT` §III.B rates it **Low** priority. The two documents disagree | Report it as a contribution-grade ablation. Correct the contract's priority in the same edit as M07; no new experiment |
| A02 | Independent operator mutation on/off | High priority | **D** | The comparator (fixed-operator search) exists, so this is one arm at one budget | Run it if the grid has slack; otherwise it is already implicit in hybrid vs prune/SVD-only |
| A03 | Fixed vs searchable operator assignment | High priority | **E** | It *is* the fixed-rule arm in the grid; no separate experiment exists to run | Analysis, not a decision |
| A04 | Global KL vs local reconstruction error | Optional diagnostic | **D** | Now cheap (all 960 candidates carry `proxy_error_block`) and it explains the operator map | Include as a diagnostic figure, cost already paid |
| A05 | Search hyperparameter sensitivity | Optional | **D** | One panel question (λ/generations) demands at least a convergence curve, which G2 supplies | Do the curve (free); skip a sensitivity study |
| A06 | 5 % vs 10 % MLP step | Proposed | **D** | The only evidence that could overturn the rung rule; ≈2 h | Run if the rebuild is happening anyway; otherwise state the rule as chosen |
| A06b | Independent SVD ranks | Proposed | **D** | Quantifies what pairing costs SVD (hypothesis: nothing — one rank step ≈9e-5 nats vs SE 4.3e-3) | One SVD-only arm, one budget, one seed; optional |
| A07 | Additional ablations | Open | **D** | Open-ended by construction | Close it: the list is A01–A06b; anything else is future work |
| A08 | Sequential prune-then-SVD | Deferred | **D** | Contract's secondary extension; needs the one-day spectrum-decay test first | Keep deferred; one sentence in future work |
| A09 | `G = I` vs two-sided whitening | Deferred | **D** | Answers "why not loss-aware curvature" with data | Future work only; the symmetry argument (R14) is sufficient for the primary claim |
| A10 | LoRA recovery before/after | Deferred (adviser-gated) | **D** | Bounds how much of any gap is recoverable; excluded from the loop by C54 | Report only if already run; else future work. Note `CONTRACT` §V excludes post-compression fine-tuning while `AGENTS.md` asks for "optional LoRA recovery" — one sentence reconciles them |

### II.b — Rows that are already settled (no action)

Listed by ID with the shared reason; these are Locked / Decided / Supported and no open item changes
them.

| IDs | Decision area | Why settled |
|---|---|---|
| R01, R02, R03, R06, R09, R10, R12 | Problem framing, objectives bound to artefacts, comparison set, negative-result stance, MAC-matched database, cross-type allocation, hand-rule test | Decided against sources and measurements; R09 carries a figure typo (see §II.d #9) — a text fix, not a decision |
| S01, S04–S11 | Primary model, geometry-as-input, unknown-geometry refusal, layer-subset refusal, numeric policy, adapter interface, searchable-unit definition, parameter/size reporting, model-scope wording | Decided; the geometry refactor is tested (`test_model_geometry.py`) |
| M01–M06, M08, M10–M12, M15 | Counted-MAC convention, `lm_head`, exclusions, unit, naming, conversions, band, actual-MAC enforcement, reporting obligation | Locked by the adviser 2026-12-07 or recomputed to the digit; the strongest part of the project |
| C01–C03, C06–C08, C13, C41–C43, C45–C47, C49 | OBS objective, compensation, uncompensated variant, covariance source, `G = I`, gradient curvature excluded, damping, group structures, saliency, removal schedule, snapshot contents, forward path | LIT-A against DarwinLM/SparseGPT; verified to 1e-17; C49's tolerance rationale is measured |
| C04, C05, C51, C53, C54, C55, C56, C59 | SVD form, whitening, operator scope, completeness (closed 2026-12-12), training-free premise, covariance spaces, residual identity, local-error role | Decided; C53's closure is a derivation plus a probe, not a choice |
| C11, C12, C65, C67 | Ladder direction, per-candidate MACs, attention rung unit, rank↔rung pairing | Decided; C11 needs the *contract row* reworded (§II.d #2), not re-decided |
| C09, C10, C71–C79 | Database generation, metadata, covariance spaces, error definitions, prior, storage, build identity, switch table, executed-error protocol, level 0, additivity prohibition | Decided; C73's text is stale (§II.d #3) |
| E01–E05, E09, E11, E15, E17, E18 | (1+λ), chromosome, level switch, operator switch, feasibility, seed counts (3 searching / 1 static), cross-type move, band repair, caching, determinism | Decided and tested; E11 closed 2026-12-12, its KL-backed repeat (G7) underwrites rather than reopens it. E09's only defect is that the run count printed in Ch. 3 is 42 while the runner now executes 45 (B10) |
| D01–D04, D06, D08 | Covariance data and its construction, fitness data and disjoint finalist block, test stream, separation | Decided and tested; D02's *value* (256 windows) is a config edit |
| V01–V04, V07, V08, V10, V11, V14, V17 | KL primary, PPL secondary, fitness objective, zero-shot role, parameter reduction, checkpoint size, runtime measurements and workload fixing, paired bootstrap, MACs≠speed | Decided or locked; V17 is a hard rule |
| B01, B02, B04, B06, B07 | Arm set, same-scope rule, fixed rule, random arm, dense reference | Decided; B01's *count* moved (7 default arms) — see B10 |
| I01–I14 | Hardware envelope, memory strategy, framework, build CLI, module separation, per-run record, profiling, test inventory, determinism, hashes, peak-resource statement, disk budget, orphaned-process pitfall, no CI | Decided; the resource and lineage claims are measured |

### II.c — `CONTRACT` §VII rows and inline TODOs, mapped

| Contract row / TODO | Where it lives now | Class |
|---|---|---|
| Final MAC reduction targets (20/30/40) | **M07** (string conflict) | **A** |
| MAC accounting convention | M01–M06 (Locked) | **E** |
| Candidate compression ladder (shared 5 % vs architecture-aware) | C11 (direction decided) + C61–C66 (values) | **C** — contract row is stale |
| Number of evolutionary generations | E06 (value) + E08 (what it claims) | **B** + **A** |
| Population and offspring size | E07 | **B** |
| Search-fitness dataset size | D05 / E14 | **B** |
| Covariance calibration sample size | D02 (value = 256) + D11/D12 (criterion) | **C** + **A** |
| Final test context length | D07 | **A** |
| Zero-shot benchmark subset | V05 / V06 | **D** (+ scope paragraph) |
| Number of random seeds | E09 / B10 (42 → 45 runs) | **C** |
| Qwen2.5-1.5B inclusion | S02 | **A** |
| SmolLM-1.7B inclusion | S03 | **D** |
| Runtime evaluation protocol | V09 / V18 | **D** |
| Additional ablations | A01–A07 | **D** (A01 is E — already measured) |
| §III.A inline "open decision" on targets | M07 | **A** |
| §III.B ablation-priority table | A01–A06 (rates compensation **Low**; the measurement says otherwise) | **D** + one contract edit |
| §III.D.2 "benchmark subset subject to feasibility" | V05/V06 | **D** |
| §IV.D inline TODO on ladder strategy | C11 | **C** |
| §E.5 model-scope decision | S02/S03 | **A**/**D** |

### II.d — Contradictions found (each is a concrete defect, not a preference)

| # | Contradiction | Where | Consequence | Fix |
|---|---|---|---|---|
| 1 | **Target string.** `CONTRACT` §III.A and §VII list 20/30/40; `AGENTS.md`, Ch. 3, M07 and both configs use 10/20/30 (+40 conditional) | Contract vs rest | A panel sees two budgets for one thesis; the ladder cap and grid cost depend on which is real | M07, one edit, adviser |
| 2 | **Ladder row stale.** `CONTRACT` §VII says "shared 5 % vs architecture-aware → Direction selected"; §IV.D calls it a TODO. C11 records it as **resolved** (a shared percentage rule realised on each geometry's 32-divisible width is both) | Contract §IV.D, §VII vs C11 | Invites "your ladder is ad hoc" when the rule is in fact stated | Reword the contract row to C11's formulation |
| 3 | **Operator-rule vocabulary.** E13/C73 say `{proxy, fixed_rule}` with default `proxy`; `algorithm.OPERATOR_RULES` is `{prune, svd, fixed_rule, alternate}`, the default is `alternate`, and both configs set `alternate`. `HANDOFF` §Observations still says the default is `proxy` | Register vs code | A reader cannot reproduce the uniform arm from the register | Update E13/C73 and strike the `HANDOFF` paragraph (it is already listed as withdrawn) |
| 4 | **Uniform arm.** B03 states "all-SVD… 8 of 24 MLP blocks a rung up"; the runner now has `uniform_prune`, `uniform_svd` and `alternate` | Register vs code | The row describes an arm that no longer exists, and the fix it asks for is half landed | Update B03 to the implemented definition; the remaining part (equalisation, histogram) is A/B08 |
| 5 | **F3 status.** 14_FREEZE_GATE §1 says **F3 closed 2026-12-13**; E14 still says "Needs experiment (6.1, running)"; `FREEZE_BOARD` backlogs "re-run 6.1 seeds 0–2" | Gate vs register vs board | Three statuses for one item; the audit cannot tell whether it is open | One status: "provisional, one seed; pre-register and re-run at 3 seeds" |
| 6 | **G6/D13 status.** Gate says G6 closed 2026-12-13; D13 says "Needs experiment (6.5)" | Gate vs register | Same as #5 | Update D13 |
| 7 | **Index summary stale.** `00_INDEX` §6 says Search "No", Evaluation "No", Baselines "No", SVD "No" for freeze-readiness | Index vs gate | Directly contradicts F1/F2/F5 closures and the gate's "two blockers remain" | Rewrite §6 from the gate |
| 8 | **Front door stale.** `0_DECISION_MATRIX.md` says "the six blocking items" and "F2 now decides what the thesis is actually claiming"; its "not yet closed" table still lists R10, C53 and E11 as open | Front door vs gate | A panel reading the front door concludes the thesis is un-freezable | Regenerate the front door from the folder; it is explicitly declared subordinate, so this is a bookkeeping bug that currently misleads |
| 9 | **R09 arithmetic.** "≤6,528 MACs (MLP, ≤5×10⁻⁵ of a block)"; 6,528/13,074,432 = 4.99e-4 = 0.05 % | Row internal | A wrong order of magnitude in a contribution claim | Fix to 5×10⁻⁴ |
| 10 | **ID range.** Files declare V01–V18; `10_EVALUATION.md` contains V19 | Register internal | Trivial, but "IDs are permanent" is the register's own rule | Add V19 to the ID map |
| 11 | **Run count.** B10/E09/chapter say 42; the default arm list is now 7 arms → 3 targets × (4 searching × 3 seeds + 3 static × 1) = **45** | Register vs `experiments.py` | Cost table and chapter table disagree with the runner | Recount at freeze; one number everywhere |
| 12 | **Ablation priority.** `CONTRACT` §III.B rates the compensation ablation **Low**; A01 rates it the strongest measured result in the project | Contract vs register | Under-selling the best evidence the thesis has | Promote in the contract edit (no new work) |
| 13 | **LoRA scope.** `CONTRACT` §V excludes post-compression fine-tuning; `AGENTS.md` asks to "report optional LoRA recovery separately" | Contract vs AGENTS | An apparent scope violation if recovery is reported | One sentence: recovery is a post-hoc bound, never in the loop |
| 14 | **1.5B protocol drift.** 0.5B config has `test_seq_len 2048` / 146 windows; 1.5B still 40 × 512 | Configs | If 1.5B enters, two models would be evaluated under different protocols | Finish D15/F5 in the 1.5B config at the rebuild |

---

## III. Decisions that must be resolved now

Nine items. For each: why, what to decide, the direction the evidence supports, and who gates it.

### A1 · Target string (M07) — adviser
**Why.** Two budgets are written in the binding documents. Every table, the ladder cap (C62), the
40 % row and the grid cost depend on which one is real; and `AGENTS.md` is the binding text, so the
contract is the document in error.
**Decide.** 10/20/30 as primary, 40 % conditional and dropped from the grid unless C69's envelope
check is run.
**Direction supported.** `AGENTS.md`, Ch. 3, M07 and both configs already agree; the contract is the
outlier. R04's measurement strengthens it: at 10 % the operator prize is ≈0.0002 KL, so the headline
should sit at 30 %.
**Gate.** Adviser signature (M07 is on the approval list, §3).

### A2 · Test protocol: whole stream at 2,048 (V13, D07, F5) — adviser, wording drafted
**Why.** The current protocol measures the first 6.8 % of the test stream at 512 tokens. Measured
biases: PPL understated 4–8 %, KL bias that flips sign with the allocation, arm gap understated
17–27 %. It is also the only way the PPL column is comparable to published Qwen2.5-0.5B numbers.
**Decide.** Whole-stream, 2,048-token, non-overlapping windows; state the protocol in every table
(V16).
**Direction supported.** Measurement complete (experiment 6.3), sentence drafted in the audit §VIII,
cost ≈1 min/config. There is no feasibility objection.
**Gate.** Adviser signature on the drafted sentence. Code is already decoupled for 0.5B.

### A3 · Calibration criterion sentence (D11, D12) — adviser, wording drafted
**Why.** The rule in Ch. 3 ("1 % relative Frobenius change on doubling") cannot fire at any
affordable size, so it certifies nothing. Its replacement fails for exactly one space, and the
temptation to re-express the tolerance after seeing that failure is itself a methodological defect.
**Decide.** Adopt the error-drift criterion, reported per space, with `L23.o_input` named as the
exception.
**Direction supported.** 11/12 spaces pass at 128→256 (0.19–2.33 %); the exception is visible and
its absolute residual is small. Do not adopt the post-hoc "3 % or 5e-3" variant.
**Gate.** Adviser signature (F4 is a wording decision, not a measurement).

### A4 · Realised-MAC equalisation (M09, B08) — no adviser, needs code + protocol
**Why.** The 0.5 pp band permits ±2.5 % relative compression at 10 %, which can exceed the operator
effect. Without equalisation, no arm comparison is safe even now that C1–C3 are fixed.
**Decide.** Equalise finalists to ±0.05 pp of each other (or compare by KL-vs-realised-MAC
interpolation); add the post-hoc regression check ("if slope × 0.5 pp > the arm gap, matching
failed").
**Direction supported.** Both options are cheap; the interpolation variant doubles as a figure and
removes the need for a binary "matched" definition.
**Gate.** Internal. Must precede the grid; not an adviser item.

### A5 · Uniform-arm definition (B03) — no adviser, needs one sentence + the histogram
**Why.** The row describes an arm that is neither uniform nor operator-neutral, while the code has
already added the operator-neutral pair (`uniform_prune`, `uniform_svd`) and an `alternate` rule.
**Decide.** State "uniform level (repaired) × {fixed-rule, all-OBS}", report `allocation_repairs`
and the rung histogram, and name it "uniform level (repaired)".
**Direction supported.** Implemented; only the definition and the reporting are missing.
**Gate.** Internal; one paragraph in Ch. 3.

### A6 · Gap wording and prior art (R07, R08) — adviser
**Why.** The contract's gap sentence is contradicted by LS-PRISM (per-matrix operator selection,
2025), which is not cited anywhere in the repository. This is the single most likely
proposal-defence failure.
**Decide.** Adopt the narrowed qualifier string (structural, per-block, discrete, exact counted-MAC
budget, model KL, attention/MLP granularity) and add the related-work table.
**Direction supported.** The row's own analysis shows every qualifier excludes a real paper; the
narrower claim is still novel.
**Gate.** Adviser (Ch. 2 wording).

### A7 · Pre-commit the effect size and the falsification condition (R04, R05, V15) — internal, before the grid
**Why.** These three sentences decide what counts as success. Without them a null or marginal result
is indistinguishable from a failure to design the experiment, and the 10 % budget will look like a
refutation when it is a low-signal regime.
**Decide.** Write into Ch. 3: the per-budget operator prize; the falsification condition (hybrid not
better than fixed rule **and** prune-only at matched realised MACs, ≥3 seeds, non-overlapping paired
intervals); the detection floor (≈0.01 KL invisible to marginal CIs).
**Gate.** Internal, no experiment. Must be written **before** the grid runs, or it is post-hoc.

### A8 · What "200 generations" claims (E08, with E06/E07 as its evidence) — internal
**Why.** `patience = 40` is a cost guard, and a KL plateau under a fixed fitness sample is partly a
plateau in the metric (probe 18: 80 % sign accuracy at 8 K). Calling it convergence is an
unsupported methodological claim.
**Decide.** "Cost guard; the convergence curve is reported", plus the curve itself from runs the grid
already pays for.
**Direction supported.** No experiment is needed — the curve is a by-product. Do not commission a
λ/generations study.
**Gate.** Internal.

### A9 · Declare the scope the chapter already assumes (S02, V05/V06, V09/V18) — adviser
**Why.** The draft chapter runs 1.5B as committed, and drops zero-shot and latency without saying
why, while `CONTRACT` rates latency *High* and zero-shot *supporting*, and requires adviser approval
for any reduction. A silent scope reduction is exactly what the contract's scope-freezing principle
forbids.
**Decide.** One paragraph: 0.5B is the only binding model; 1.5B is a single scale check or out;
zero-shot and latency are not measured in this study (with the V17 reason for latency).
**Direction supported.** Deferring all three is the cheapest coherent position and does not weaken
any RQ. Keeping 1.5B in the matrix adds ~21 configurations and a second budget conversion to every
table.
**Gate.** Adviser (contract §E.5, §III.D.2, §VII).

---

## IV. Decisions that can remain provisional

The approach is already clear in each case; only a value or a schedule is open, and the value is set
by a preliminary experiment that is cheap or already partly run.

| ID | What is settled now | What is provisional | How and when it closes |
|---|---|---|---|
| C62 | The cap is a rule (largest multiple of Δ keeping ≥ 30 %), not a judgement | 7 vs 8 steps, i.e. the envelope (50.57 % vs 56.84 %) and the 40 % feasibility | Decide **with M07**: if 40 % is dropped, take 7 steps and close without an experiment. If 40 % stays, the 30/40 % KL-vs-rung sweep decides |
| C69 / M13 | The envelope is computed from the built ladder | Its value after F6 and whether 40 % clears it | One `info` run after the rebuild; minutes |
| E06 / E07 | (1+λ) with λ = 16 as inherited practice; 200 generations as a configured cap | Whether 200 is enough, whether 16 is the right λ | Convergence curve per arm (G2), free with the grid. Do not run a separate study |
| E14 / D05 / D14 | Staged 8,192 → 32,768 → 65,536 with a disjoint finalist block; screening at 256 tokens, finalist at 512 | Whether staging changes the *result*, not just the cost | Seeds 0–2 re-run on post-E11 code, with the decision rule written down first. This is the one experiment worth ~4.5 h |
| E12 | The mutation set (within-type switch, cross-type move, operator flip) | The intensities (Poisson(2), 0.3/0.3) | Declare in Ch. 3; tune only if A05 is ever run |
| R11 | The map reports operator × level per block | Whether it resolves 8 classes or 15 | Follows C62; state whichever the ladder gives |
| C58 / C52 | bf16 factors; the √Σ split is the documented form | Whether bf16 conditioning bites at 40 % | Only if 40 % is adopted; then fix in the same rebuild |
| M13 | Envelope arithmetic | The number | Recompute at the rebuild |

**What must not stay provisional.** The *rule* behind each value (a 10 % step from the intermediate
width, a head per attention rung, a kept-fraction cap) is already decided and must be stated as the
justification. "Provisional" applies to the number, never to the principle.

---

## V. Decisions that can be abstracted or deferred

Grouped by how they should be handled. None of these changes the research design.

**Briefly specified in the methodology (one sentence, no subsection).**
V12 + D09 (KL/PPL token alignment) — fix the code, then a half-sentence; V16 (PPL protocol
statement) — a table caption; V19 (`dense_roundoff` vs bootstrap SE) — a footnote; M14
(ΔMACs = Δparams) — one sentence; R13/R14 (the two qualifications on "second-order" and `G = I`) —
one paragraph already drafted; C48 (biases) — a limitation bullet; C68 (`q_heads·head_dim == hidden`)
— a sentence in the pairing description.

**Documented in the implementation or experimental configuration, not in the thesis.**
C57 (`min_rank`), E16 (strict `<`), C64 (cap as a kept fraction), C63 (delete the 3648 rung), C61/C66
(the ladder values themselves), D15 (context decoupling), D16 (leakage guard), I06 (split indices in
the production JSON), B10 (run count), C52 (factor split), and the four hashes. These are how the
experiment is run, not what it claims. The register is the right home; the chapter needs at most a
pointer.

**Moved to an appendix or a code comment.**
The search's mutation algebra (E03/E04/E11/E12/E15) is already summarised in one paragraph in file
08; Ch. 3 needs that paragraph, not the derivation. Same for the bookkeeping that makes the ladder
auditable (pairing deltas, switch table).

**Deferred until implementation.**
Nothing methodological is left in this bucket — it is all C-level config work tied to the F6 rebuild.

---

## VI. Optional extensions and scope risks

| Item | Risk if kept | Recommendation |
|---|---|---|
| **Qwen2.5-1.5B in the matrix** (S02) | ~21 extra configurations, a second budget conversion in every table, a 13–17 GB database, an unprofiled search cost, and a protocol that is currently different (40 × 512) from the 0.5B one | **Single scale check or out.** If kept, run only dense + fixed rule + hybrid at one budget and state the differing block cut |
| **SmolLM-1.7B** (S03) | A new adapter plus an accounting audit for a claim no RQ needs | Out of scope; say so once |
| **Zero-shot benchmarks** (V05/V06) | ~1 day of harness work; adds a *supporting* dimension the contract wants but no RQ requires | Declare deferred, or commit explicitly. Do not leave it half-promised |
| **Latency / throughput** (V09/V18) | A separate measurement class, and the metric that most easily makes the thesis look like a systems paper | Declare deferred with the V17 reason. This is the cheapest defensible position |
| **LoRA recovery** (A10) | Excluded from the loop by C54 and by `CONTRACT` §V, but `AGENTS.md` asks for an optional separate report | Report only if already run; otherwise future work. One sentence reconciles the documents |
| **Ablation programme** (A01–A06b) | Six proposed ablations plus an open A07; contract rates two High, register rates the compensation ablation the strongest result | Keep **A01** (already measured — it is evidence, not work), **A03** (already in the grid), **A05's curve** (free). Make A02, A04, A06, A06b explicitly optional, and close A07 |
| **Sequential prune-then-SVD** (A08) | The contract's own secondary extension; needs a one-day test before it may enter | Keep deferred |
| **`G = I` vs two-sided whitening** (A09) | Would reopen the operator definition on both sides | Future work only; the shared-approximation paragraph is enough |

**Scope-risk rule for Ch. 3:** *if a chapter promises it, the freeze gate lists it with a cost.* Two
items currently violate this in opposite directions — latency is promised by the contract and
dropped by the chapter; the compensation ablation is dropped by the contract and is the strongest
result in the repository.

---

## VII. Recommended resolution roadmap

### Stage 1 — settle conceptually (no compute, 1–2 sessions)
1. **M07** target string → one edit in `CONTRACT` §III.A/§VII + adviser sign-off. Unblocks C62's
   "7 or 8 steps", C69's necessity, and the grid's budget rows.
2. **B03 + A5** uniform-arm definition and the arm table (already implemented; write it down).
3. **A8** the convergence sentence (cost guard + curve).
4. **A7** pre-commit R04/R05/V15 in Ch. 3 — **before** anything runs.
5. **R07/R08 + A6** gap wording and prior-art table (adviser batch).

### Stage 2 — the adviser meeting (one sitting, all drafted)
One pack, five signatures, all already measured: **A1** (targets), **A2** (test protocol, F5),
**A3** (calibration criterion, F4), **A6** (novelty wording), **A9** (scope: 1.5B, zero-shot,
latency). Also on the same list, needing only acknowledgement: E10 (random ×3 init, `search_hash`),
C44 (adapted forward label), D10 (fourth split). Do not split this into five conversations; the
evidence is complete for all of them.

### Stage 3 — code before the grid (hours, no adviser)
**A4** realised-MAC equalisation (with B08's regression check); **F6** ladder values applied
(C61–C66, C69) + both databases rebuilt + `build_hash` re-certified; **F5/D15** finished for the 1.5B
config if 1.5B stays; the housekeeping bundle (V12, D09, V19, E16, C57, C68, B10); the D16 guard in
`experiments.py`.

### Stage 4 — the one experiment worth running (≈5 h)
**E14/D05**: seeds 0–2 staged-vs-flat re-run on post-E11 code, **decision rule pre-registered**.
Everything else experimental is either free with the grid (G2's curve, A03) or optional (A06, A06b,
G1, G7).

### Stage 5 — deferred until after the grid
Zero-shot, latency, LoRA recovery, sequential prune-then-SVD, two-sided whitening, SmolLM,
`proxy`-prior navigation studies. None of them changes the primary claim.

### Never (close the row)
A07 as an open item; "shared 5 % vs architecture-aware" as a live choice; `uniform_operator_rule`
`proxy` as a default; 42 runs; "≈30 % SVD limit"; "six blocking items".

---

## VIII. Overall recommendation

**Work on first.** M07 (target string), then the adviser pack (A1, A2, A3, A6, A9), then
equalisation + the F6 rebuild (A4), then the one staged-fitness re-run with its rule pre-registered.
That sequence is what stands between the current repository and a frozen design. Everything in it is
either a signature, a one-line edit, or a run the grid would pay for anyway.

**Do not spend attention on yet.** λ/generations tuning, the granularity ablation, independent SVD
ranks, metric-vs-local-error studies, and any restatement of why SVD is not SOTA. Each has an
answering artefact already in the repository or a cost under two hours; none can change the research
question.

**Do not give substantial space in the methodology.** The mutation algebra, the hashes and JSON
schema, `min_rank`, the elitism tie rule, the token-count alignment, the factor-scaling split, and
the ladder's absolute channel counts. They are implementation facts; Ch. 3 needs one sentence or a
pointer each. The space belongs to the accounting convention, the two operators' honest form, the
budget matching, and the falsification condition.

**Minimum set that must be settled before the design can confidently be frozen:**

1. One target string (10/20/30), signed. **M07**
2. One test protocol (whole stream, 2,048), signed. **V13/D07**
3. One calibration criterion sentence, signed, exception named. **D11/D12**
4. Realised-MAC equalisation adopted. **M09/B08**
5. The uniform arm defined in one sentence. **B03**
6. Gap wording narrowed and LS-PRISM cited. **R07/R08**
7. The effect size, falsification condition and detection floor written into Ch. 3. **R04/R05/V15**
8. "200 generations" described as a cap with a reported curve. **E08**
9. Scope declared: 0.5B binding; 1.5B a scale check or out; zero-shot and latency deferred. **S02/V05/V09**

**And one honest caveat.** Five of these nine are signatures on work already measured; three are one
or two sentences; one (equalisation) is an afternoon of code. The register's ~70 open rows therefore
overstate the work remaining by roughly an order of magnitude — but the four stale summary pages
(§II.d #5–#8) are the reason, and until they are regenerated from the folder, any reader of the
front door will draw the wrong conclusion about the state of the thesis.
