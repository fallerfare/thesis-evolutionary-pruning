# **Thesis Decision Matrix**

**EvoHybrid-SLM — Methodological Decision Register**
**Revision 3 · 2026-12-12 · supersedes revision 2 (2026-12-09)**

> **The register now lives in [`decision_matrix/`](decision_matrix/00_INDEX.md).** This file is the front door:
> the status/class vocabulary, the freeze snapshot, every row that is not yet closed, and the ID map into the
> folder. The detailed row-by-row register — current position, freeze candidate, classification, basis,
> evidence, and what changes if the decision changes — is in the sixteen files under that folder. Nothing is
> duplicated here; if the two disagree, the folder wins and this file is the bug.

**Why revision 3 exists.** Three audits (`methodology_audit_2026-12-10`, `ladder_granularity_audit_2026-12-11`,
`sampling_and_evaluation_audit_2026-12-12` + `validation_experiments_audit`) found that several rows revision 2
marked *Decided* were decided but **unjustified**, and a few were decided and **wrong**. Revision 3 adds, for
every decision, the class of justification and the basis — a citation, a measurement in this repository, or
plain reasoning, named as such. That is what a methodology freeze requires: no "arbitrary" value survives.

---

## Status definitions

| Status | Meaning |
|---|---|
| **Locked** | Adviser-approved or contract-locked. Changing it is a methodological change. |
| **Decided** | Committed, implemented, no open question behind it. |
| **Supported** | The freeze candidate survives an audit with measured evidence; approval is procedural. |
| **Selected direction** | Approach chosen; values still configurable. |
| **Proposed** | Concrete value recommended, awaiting sign-off. |
| **Needs experiment** | A named experiment decides it; not yet run. |
| **Open** | No defensible answer yet. Must be resolved before freeze. |
| **Adviser-gated** | Requires explicit approval (frozen item, contract wording, or scope). |
| **Withdraw** | Currently claimed in the documents and refuted by the evidence. Never quote. |

## Classification (how each decision is justified)

| Class | Meaning | What a panel may demand |
|---|---|---|
| **LIT-A** | Literature-supported: explicit in a source at a checkable location | nothing beyond the citation |
| **LIT-B** | Literature-inspired adaptation: published elements, our composition | that it be described as ours |
| **OWN** | Own design choice, no direct source | a stated reason or invariant |
| **OWN-E** | Own design choice justified by a measurement made here | the probe and its re-run command |
| **ENG** | Engineering/feasibility constraint (disk, VRAM, RAM, runtime) | that it is labelled a constraint, not a principle |
| **UNSUPPORTED** | Claimed without support, or contradicted by the cited source | removal or re-grounding |

---

## Freeze snapshot (one screen)

| Section | File | Freeze-ready? | What is still moving |
|---|---|---|---|
| Research formulation | [01](decision_matrix/01_RESEARCH_FORMULATION.md) | wording only | gap wording (R07), "jointly allocates" (R10), effect-size commitment (R04/R05) |
| Model scope and geometry | [02](decision_matrix/02_MODEL_SCOPE_AND_GEOMETRY.md) | **yes** | 1.5B/SmolLM stay adviser-gated |
| MAC accounting | [03](decision_matrix/03_MAC_ACCOUNTING.md) | **yes** | target string (M07), band ≠ matched (M09) |
| OBS operator | [04](decision_matrix/04_OPERATOR_OBS.md) | **yes** | forward-path reading (C44, wording only) |
| SVD operator | [05](decision_matrix/05_OPERATOR_SVD.md) | **yes** | C53 closed 2026-12-12: under `G = I` no training-free repair exists to add |
| Candidate ladder | [06](decision_matrix/06_CANDIDATE_LADDER.md) | **yes** | values applied and validated 2026-12-13 (F6); databases stale pending rebuild |
| Database and proxy | [07](decision_matrix/07_DATABASE_AND_PROXY.md) | **yes** | `min_rank` dead field (C57, trivial) |
| Evolutionary search | [08](decision_matrix/08_SEARCH.md) | yes, modulo intensity and staging | λ/generations unvalidated (E06/E07); mutation intensity (E12) and staged fitness (E14) still open. E11 closed 2026-12-12 |
| Data splits and sampling | [09](decision_matrix/09_DATA_SPLITS_AND_SAMPLING.md) | partly | 6.1 result, calibration criterion wording, test protocol |
| Evaluation | [10](decision_matrix/10_EVALUATION.md) | **no** | test coverage/context (V13/D07) |
| Baselines and statistics | [11](decision_matrix/11_BASELINES_AND_STATISTICS.md) | **no** | uniform arm (B03), realised-MAC equalisation (B08) |
| Ablations | [12](decision_matrix/12_ABLATIONS_AND_EXTENSIONS.md) | **yes** | scope of optional ablations |
| Engineering and reproducibility | [13](decision_matrix/13_ENGINEERING_AND_REPRO.md) | **yes** | — |
| Freeze gate | [14](decision_matrix/14_FREEZE_GATE.md) | — | F7 is the only blocking item (F1–F6 closed) |
| Source register | [15](decision_matrix/15_SOURCE_REGISTER.md) | — | — |

---

## Every row that is not yet closed

The rows below are the *entire* actionable set. If a decision is not here, it is Locked, Decided or Supported
in its section file.

| ID | Decision | Status | Class | Blocking? |
|---|---|---|---|---|
| R07 | Gap statement wording must exclude LS-PRISM explicitly | Proposed (adviser) | LIT-A + OWN | proposal |
| R10 | "Jointly allocates across attention and MLP" now licensed by E11 (closed 2026-12-12); report the split per run | Decided | OWN | no |
| R15 | "≈30 % practical SVD limit" | **Withdraw** | UNSUPPORTED | proposal |
| M07 | One budget string: 10/20/30 (40 % dropped 2026-12-13, C69) | Proposed (adviser) | OWN | proposal |
| M09 | Matched budgets need realised-MAC equalisation, not just a 0.5 pp band | **Open** | OWN | **yes** (claims) |
| C44 | Attention forward path is adapted, not stock HF | **Adviser-gated** | LIT-B + OWN | wording |
| C52 | Documented √Σ factor split vs code's `UΣ` | Proposed | OWN-E | no |
| C53 | SVD is SVD-LLM's (W) ablation while OBS is full strength | **Decided** (2026-12-12) | no training-free step is missing: `H̃ = I` ⇒ `δσ_S = 0` | no |
| C57 | `ladder.svd.min_rank` is a dead field | Open (trivial) | ENG | no |
| C68 | Assert `q_heads·head_dim == hidden` for exact pairing | **Applied 2026-12-13** — build start (`require_exact_attention_pairing`) | OWN-E + ENG | no |
| E06 | 200 generations needs a convergence curve | **Needs experiment** | OWN (inherited) | grid cost |
| E07 | λ = 16 needs evidence, not inheritance | **Needs experiment** | LIT-A (practice) | grid cost |
| E08 | `patience=40` is a cost guard, not a convergence criterion | **Open** | OWN | claims |
| E10 | Random initial parent ×3 restarts (in code; changes `search_hash`) | **Adviser-gated** | OWN-E | wording |
| E11 | Cross-type budget mutation | **Decided** (implemented 2026-12-12; KL-backed confirmation G7) | OWN | no |
| E14 | Staged fitness 8,192 → 32,768 → 65,536 | **Needs experiment** (6.1) | LIT-A + OWN-E | **yes** |
| E16 | Strict `<` in elitism | Proposed (trivial) | OWN | no |
| D02 | Calibration 128 → 256 windows | Supported (config) | OWN-E | rebuild |
| D05 | Staged fitness replaces flat 8,192 | Supported (impl. landed) | OWN-E | **yes** |
| D07 | Test context 512 → 2,048 | Supported (adviser) | OWN-E | **yes** |
| D10 | `diag` is a fourth split, undocumented | **Adviser-gated** | OWN-E | contract |
| D11 | 1 % Frobenius rule → error-drift rule | **Adviser-gated** (current rule UNSUPPORTED) | OWN-E | **yes** |
| D12 | "< 3 %" per space, with the `L23.o_input` exception visible | **Open** | OWN-E | **yes** |
| D13 | Calibration context 512 vs 2,048 arm | **Needs experiment** (6.5) | ENG → exp. | no |
| D14 | Fitness context 256 → 512 at the finalist stage | Proposed | OWN-E | no |
| D15 | Decouple calibration/fitness/test contexts in the config | Proposed | ENG | **yes** (enables D07) |
| V05/V06 | Zero-shot subset and its approval | **Adviser-gated** | LIT-B | scope |
| V09 | Latency/throughput as supporting metrics | **Adviser-gated** | ENG | scope |
| V12 | KL divided by the count it sums over | Proposed (trivial) | OWN-E | no |
| V13 | Test coverage: 6.8 % prefix → whole stream | **Adviser-gated** | OWN-E | **yes** |
| V15 | State the detection floor (~0.01 KL invisible to marginal CIs) | Proposed | OWN-E | claims |
| V16 | PPL protocol statement (context, window placement) | Proposed | OWN-E | claims |
| B03 | "Uniform" arm is all-SVD and repaired | **Open** | OWN-E | **yes** (table) |
| B08 | Realised-MAC equalisation across arms | **Open** | OWN-E | **yes** |
| B09 | DP-over-local-errors baseline | **Withdrawn — not run** (2026-12-13) | LIT-B | no |
| B10 | 45 runs, not 42 or 55 (three static arms, not two); static arms 1 seed | **Decided** (count); 63-run equalisation Proposed | OWN-E | no |
| A06 | Granularity ablation (5 % vs 10 % step) | Proposed | OWN-E | no |
| I08 | Slow suite mandatory before the grid | Decided | OWN-E | no |

**Closed 2026-12-13 by F6 (ladder values applied and validated):** C61 (step 480 / 896),
C62 (seven steps, 30 % retention), C63 (no remainder rung), C64 (derived `min_kept_channels`),
C66 (`min_kept_heads = kv_heads`), C69 (40 % dropped). The rebuild that gives them a `build_hash`
is still outstanding, which is why no pre-2026-12-13 number can be quoted against them.

**Archived 2026-12-13:** A06b (independent SVD ranks) is *optional, not run* — freeze-board card G4 moved
to the Archive column and the row left this table. C67 keeps paired ranks as the primary rule and is
unaffected; pairing's cost therefore stays an estimate (`probe_23` step-size equality, one rank step
≈9e-5 nats/token against a fitness SE of 4.3e-3), not a measurement.

---

## Master ID map

| Prefix | Range | Meaning | File |
|---|---|---|---|
| R | 01–15 | research formulation, gap, contributions, falsifiability | 01 |
| S | 01–11 | model scope, geometry, adapters | 02 |
| M | 01–15 | MAC accounting, targets, band, reporting | 03 |
| C | 01–03, 06–08, 13, 41–49 | OBS: objective, compensation, groups, GQA, numerics, forward path | 04 |
| C | 04–05, 51–59 | SVD: whitening, rank, scope, completeness, factors | 05 |
| C | 11–12, 61–69 | ladder: step rule, caps, rank↔rung pairing | 06 |
| C | 09–10, 71–80 | database: schema, spaces, local diagnostic, splits, hashes | 07 |
| E | 01–18 | search: strategy, mutations, band, init, stopping | 08 |
| D | 01–16 | data splits, sample sizes, criteria, contexts | 09 |
| V | 01–18 | evaluation metrics, coverage, intervals, supporting metrics | 10 |
| B | 01–10 | baselines, matched budgets, statistics | 11 |
| A | 01–10, 06b | ablations and deferred extensions | 12 |
| I | 01–14 | engineering, resources, reproducibility | 13 |

IDs are permanent. A retired row keeps its ID with status *Withdraw*; a replacement gets a new ID.

---

## The three things a reader should take away

1. **What is solid.** The counted-MAC accounting (recomputed to the digit), the OBS operator (verified to 1e-17
   against least squares), the data separation (four disjoint splits, tested), and the reproducibility scaffolding
   (three hashes, per-run JSON, deterministic builds).
2. **What is not.** The SVD operator is the weak side of the comparison, the ladder's values are not yet a rule,
   the test protocol is a biased prefix, and the "uniform" baseline is neither uniform nor neutral. (The search
   *can* now move budget between attention and MLP — E11 closed 2026-12-12 — but its intensity and the staged
   fitness schedule are still unvalidated.)
3. **What must happen before the proposal.** The six blocking items in
   [14_FREEZE_GATE.md](decision_matrix/14_FREEZE_GATE.md) §1 — F2 (SVD completeness) now decides what the
   thesis is actually claiming.

## Change log

| Date | Revision | Change |
|---|---|---|
| 2026-12-07 | 1 | MAC convention locked (`MAC_ACCOUNTING_AND_ARCHITECTURE_AWARE_LADDER.md` §11) |
| 2026-12-09 | 2 | First full decision matrix; alignment-v2 status appended |
| 2026-12-12 | **3** | Split into `decision_matrix/` (16 files); every row classified and sourced; audit findings C1–C3/H1–H6, ladder and sampling recommendations folded in; freeze gate and withdrawn-claims register added |
| 2026-12-12 | 3 (amended) | E11 implemented and closed, R10 closed, F1 closed: cross-type budget mutation + attention/MLP split reporting; `search.p_cross_type` added, so `search_hash` changed. G7 (KL-backed confirmation) added to the freeze gate |
