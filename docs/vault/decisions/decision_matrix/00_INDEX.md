# Decision matrix — index and usage

**EvoHybrid-SLM · methodology decision register, revision 3 (2026-12-12)**
**Supersedes:** `../0_DECISION_MATRIX.md` (revision 2, 2026-12-09) as the *detailed* register. `0_DECISION_MATRIX.md`
stays as the front door and compact master list; every row there points into this folder.

This folder is the **single source of truth** for methodological decisions. `AGENTS.md` states the design
contract; `docs/vault/CONTRACT.md` states the approved scope. Where this register disagrees with either,
the disagreement is a **finding** and is listed in the row's *Status* column — do not silently reconcile it.

---

## 1. Why this revision exists

Three audits after revision 2 changed what can honestly be claimed:

| Audit | What it changed |
|---|---|
| `docs/audit/methodology/methodology_audit_2026-12-10.md` | Found the `gate`/`up` covariance-space bug (C1), the missing cross-type budget mutation (C2), an underpowered fitness sample (C3), a biased local proxy (H1), and asymmetric operator completeness (H2). Re-derived every MAC constant. |
| `docs/audit/methodology/ladder_granularity_audit_2026-12-11.md` | Showed the two configs' six absolute ladder numbers have no shared rule, and produced a percentage rule with an architecture-independent level count. |
| `docs/audit/methodology/sampling_and_evaluation_audit_2026-12-12.md` + `validation_experiments_audit.md` | Measured that the 1 % Frobenius calibration rule cannot fire, that 8,192-token fitness resolves a one-rung move only 80 % of the time, that the "whole test split" is a 6.8 % prefix biased low by 0.67 PPL, and (exp. 6.2) that 256 calibration windows satisfy an error-drift rule in 11 of 12 spaces. |

Revision 2 marked most of the methodology "Decided". Under the audits, several of those decisions were
*decided but unjustified*, and a few were *decided and wrong*. This revision therefore adds, for every row,
(a) what is actually built, (b) the freeze candidate, (c) the **class** of justification, and (d) the
**basis** — a citation, a measurement in this repository, or plain reasoning, named as such.

---

## 2. Status vocabulary (unchanged from revision 2, extended)

| Status | Meaning |
|---|---|
| **Locked** | Binding (adviser-approved or `CONTRACT.md` locked). Changing it is a methodological change. |
| **Decided** | Committed; implementation exists; no open question behind it. |
| **Supported** | The freeze candidate survives an audit with measured evidence; approval is procedural. |
| **Selected direction** | Approach chosen, implementation detail (values) still configurable. |
| **Proposed** | Concrete value recommended, awaiting sign-off. |
| **Needs experiment** | A named experiment decides it; the experiment is not run. |
| **Open** | No defensible answer yet; must be resolved before freeze. |
| **Adviser-gated** | Requires explicit adviser approval (touches a frozen item, a contract wording, or scope). |
| **Withdraw** | A claim or number currently in the documents that the evidence refutes. Never quote it. |

## 3. Classification vocabulary (from `methodology_audit_2026-12-10.md` §C, kept verbatim)

| Class | Meaning | What a panel may demand |
|---|---|---|
| **LIT-A** | Literature-supported: the statement is explicit in a source, at a checkable location. | Nothing beyond the citation. |
| **LIT-B** | Literature-inspired adaptation: every element is published, the composition is ours. | That the composition be *described* as ours and defended, not presented as published. |
| **OWN** | Own design choice with no direct source. | A stated reason, an invariant it protects, or a measurement. |
| **OWN-E** | Own design choice justified by a measurement made here. | The probe and its re-run command. |
| **ENG** | Engineering / feasibility constraint (disk, VRAM, RAM, runtime). | That it is labelled a constraint, never a principle. |
| **UNSUPPORTED** | Currently claimed in the documents without support, or contradicted by the source it cites. | Removal or re-grounding before the proposal. |

A row may carry two classes when the *direction* is published and the *value* is ours (e.g. LIT-A + ENG).

## 4. How to update this register (binding convention)

1. **One row per decision.** A row is a commitment someone could disagree with. "Use PyTorch" is not a
   decision; "evaluations are streamed per batch so a 2,048-token test fits 8 GB" is.
2. **Never renumber.** IDs are permanent. Retire a row by setting status *Withdraw* and keeping the text;
   add a new ID for the replacement.
3. **No number without provenance.** Every quantitative cell carries `[code path:line]`, `[probe N output]`,
   `[paper §/p.]` or `[calc: method]`. A number with no tag is a defect.
4. **Proposed ≠ approved.** A row changes to *Decided* only when (a) the evidence exists and (b) the
   gate named in the row (adviser / experiment) has cleared. The decision log at the bottom of each file
   records the change with a date and a commit.
5. **A change to `build_hash` or `search_hash` invalidates artefacts.** Any row that says
   "rebuild required" means the stored databases and their numbers are dead on approval.

## 5. Files

| File | Covers | Decision IDs |
|---|---|---|
| [01 research formulation](01_RESEARCH_FORMULATION.md) | gap, RQs, contributions, falsifiability, claim boundaries | R01–R15 |
| [02 model scope and geometry](02_MODEL_SCOPE_AND_GEOMETRY.md) | primary model, geometry-as-input, 1.5B, SmolLM, budget conversion | S01–S11 |
| [03 MAC accounting](03_MAC_ACCOUNTING.md) | counted-MAC convention, `lm_head`, exclusions, targets, band | M01–M15 |
| [04 OBS operator](04_OPERATOR_OBS.md) | saliency, compensation, group structure, GQA, damping, numerics | C01–C03, C06–C08, C13, C41–C49 |
| [05 SVD operator](05_OPERATOR_SVD.md) | whitening, rank rule, scope, factor split, completeness | C04–C05, C51–C59 |
| [06 candidate ladder](06_CANDIDATE_LADDER.md) | rung rules, caps, rank↔rung pairing, storage | C11–C12, C61–C69 |
| [07 database and local proxy](07_DATABASE_AND_PROXY.md) | schema, error definitions, prior, rebuild policy | C09–C10, C71–C79 |
| [08 evolutionary search](08_SEARCH.md) | (1+λ), chromosome, mutations, band, init, stopping | E01–E18 |
| [09 data splits and sampling](09_DATA_SPLITS_AND_SAMPLING.md) | four splits, sizes, criteria, contexts, leakage | D01–D16 |
| [10 evaluation protocol](10_EVALUATION.md) | KL/PPL, token counting, coverage, bootstrap, supporting metrics | V01–V16 |
| [11 baselines and statistics](11_BASELINES_AND_STATISTICS.md) | arms, uniform/fixed rule, matched realised MACs, seeds, grid | B01–B10 |
| [12 ablations and extensions](12_ABLATIONS_AND_EXTENSIONS.md) | A01–A10, deferred work, sequential prune-then-SVD | A01–A10 |
| [13 engineering and reproducibility](13_ENGINEERING_AND_REPRO.md) | hashes, JSON, determinism, resource limits, test inventory | I01–I14 |
| [14 freeze gate](14_FREEZE_GATE.md) | blocking items, decision deadlines, adviser list, withdrawn claims | — |
| [15 source register](15_SOURCE_REGISTER.md) | every citation, what it supports, strength, misuse register | — |

## 6. Where the methodology currently stands (one screen)

| Area | Freeze-ready? | Reason |
|---|---|---|
| MAC accounting | **Yes** | Recomputed to the digit; convention is documented and internally consistent. Only the *targets* need sign-off. |
| OBS operator | **Yes** | Faithful to DarwinLM Eq. 4–5, identities verified to 1e-17. Two wording qualifications (greedy, layer-wise). |
| SVD operator | **No** | Correct after C1, but it is SVD-LLM's whitening-only ablation while OBS is at full strength (H2). |
| Candidate ladder | **No** | Values are not a rule; 0.5B has a remainder rung; 1.5B contradicts `AGENTS.md` and itself. Rule is decided, values are not applied. |
| Search | **No** | The mutation cannot move budget between attention and MLP (C2), so "joint allocation" is not what the code does. |
| Data and sampling | **Partly** | Splits are genuinely disjoint; sizes and criteria are being replaced by measured ones (6.2 done, 6.1 running). |
| Evaluation | **No** | The "whole test split" is a 6.8 % prefix; context is 512 where 2,048 is comparable. Both are fixable in an hour. |
| Baselines | **No** | The "uniform" arm is neither uniform nor operator-neutral (H4), and arm comparison has no realised-MAC equalisation (H5). |
| Reproducibility | **Yes** | Hashes, per-run JSON, versions, seeds, determinism probes. Stronger than the papers it follows. |

The freeze gate with deadlines and blocking experiments is [14_FREEZE_GATE.md](14_FREEZE_GATE.md);
a board view of its items is [`../FREEZE_BOARD.md`](../FREEZE_BOARD.md) (Obsidian Kanban, cards named by ID).
