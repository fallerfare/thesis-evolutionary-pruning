# Adviser pack — the items the freeze gate defers to you

**Purpose.** One document for the consultation: every item the methodology freeze cannot close without the
adviser, with the question, the evidence already in the repository, the recommended answer, and the file that
changes if the answer differs. Nothing here is a new measurement; every number is reproducible from the
source named beside it.

**Date:** 2026-12-13 · decision register revision 3 · validation experiments 6.1 / 6.2 / 6.3 / 6.5 complete ·
F6 applied.

**Sources.** [`decision_matrix/14_FREEZE_GATE.md`](decision_matrix/14_FREEZE_GATE.md) §3 is the list this
replaces; [`../../audit/experiments/validation_experiments_audit.md`](../../audit/experiments/validation_experiments_audit.md) §VIII
carries the measurements that closed F3–F6 and G6; the decision rows are cited per item.

---

## 0. What the gate listed, and what is actually left

§3 of the gate lists eleven rows. Six of them are no longer questions:

| Row | State |
|---|---|
| Fitness staging (E14, D05) | **Closed 2026-12-13** (6.1). The decision rule — declared after the measurement, stated as such — is met: 24/48 blocks differ, held-out +0.0137 nats/token [+0.0108, +0.0165] on 65,536 tokens, 3.77× wall clock. Staged schedule adopted provisionally; seeds 1–2 are a pre-grid confirmation, not an approval. |
| Calibration criterion (D11, D12) | Measurement complete (6.2); **wording drafted** in audit §VIII — signature only → §2.4 |
| Test coverage and context (V13, D07) | Measurement, code and database complete (6.3); **protocol sentence drafted** — signature only → §2.5 |
| Calibration context (D13) | Closed (6.5): keep 128 × 512; 32 × 2,048 reported as the matched-token sensitivity arm |
| Ladder values (C61–C66) | **Applied 2026-12-13** and enforced by `validate_config`; the databases are stale pending the rebuild. Signature only → §2.1 |
| Target string (M07) | **Decided 2026-12-13**: 10 / 20 / 30, 40 % dropped, one string in `CONTRACT`, `AGENTS.md`, Ch. 3 and both configs. Signature only → §2.1 |

What was asked: **3 decisions (§1), 5 signatures (§2), 1 commit (§3)**. **All nine surviving items were
accepted on 2026-12-13** — the item-by-item record is §7. The seventh closed row, D10, was withdrawn
before the meeting: the `diag` split was retired (C80), so there is no fourth split to document and no
`n_diag` to resize.

---

## 1. Decisions only the adviser can make

### 1.1 — R07 / R08 · the gap statement and the prior-art table

**Question.** Adopt the narrowed gap statement and the related-work table that supports it?

The current sentence — "frameworks … fail to evaluate whether an automated search over operator identity …" —
is **contradicted** by LS-PRISM (*Neural Networks* 192:107909, 2025, abstract verified), which selects
operators per matrix. The narrowed claim: two **structural, MAC-reducing** operators as a **discrete per-block
search variable**, under an **exact counted-MAC budget**, scored by **model KL**, at attention/MLP block
granularity. Each qualifier excludes a real paper (unstructured: LS-PRISM; per-matrix ranks: SVD-LLM V2,
HiSVD, Duo-SVD; sub-layer rules: SPQ, LoRAP; composite within a matrix: ARMOR, OATS, LoSparse).

**Recommend.** Adopt. R08's table — LS-PRISM, SPQ, LoRAP, LPAF, LoSparse, OATS, ARMOR, EvoPress, DarwinLM,
ZipLM, OPTISHEAR, each against the axis on which it differs — is the supporting artefact.

**Not ready yet.** The narrowed paragraph and the table are still to be drafted in Ch. 2; the adviser is
approving the direction and the disclaimer set, not reading final prose.

**If refused.** The proposal keeps a claim a reviewer refutes in one search. This is the highest-risk item in
the pack and the only one where "no" is clearly worse than "yes".

### 1.2 — S02 · is Qwen2.5-1.5B in the matrix?

**Question.** Does the thesis report a 1.5B scale check?

**Cost if in.** Its own database: 17 GB on disk today (`qwen15_probe_v2`, old test split); **13.47 GB** after
the F6 ladder change; and it needs the same F5 rebuild, because `configs/qwen15_probe.json` still carries the
retired 40 × 512 test protocol. Disk is the binding resource: **40 GB free**. Then ≥3 seeds at every budget
quoted for 1.5B, at a per-run cost above the 0.5B staged 3.08 h. The 1.5B envelope is 59.56 % against 50.57 %
at 0.5B — a 9 pp difference, because C66 leaves ten removable heads at 1.5B and eight at 0.5B.

**Also required if in.** The sentence that "same 20 %" is a 27.61 % *block* cut at 0.5B and 23.56 % at 1.5B —
the budget is strictly easier on 1.5B, because `lm_head` is 15.12 % of its MACs against 27.56 % at 0.5B.

**Recommend.** Out of the thesis matrix; keep it registered and buildable (the build path is verified end to
end). If a scaling claim is wanted, scope it to **one budget, one seed**, and label it as such.

### 1.3 — V05 / V06 · zero-shot benchmark subset

**Question.** Approve ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande (MMLU optional) as the supporting
evaluation?

**State.** Nothing exists: `lm-evaluation-harness` is not a project dependency and no module references it.
Approval approves work, not a result.

**Recommend.** Approve the five-task subset **and** defer execution to post-freeze, so it cannot delay the
grid. Cheaper alternatives that need no approval: three tasks (PIQA, HellaSwag, ARC-Easy), or none — no claim
in the thesis depends on it; it is a comparability convenience.

---

## 2. Signatures — the wording or the parameter set is already fixed

### 2.1 — M07 + C61–C66 · the frozen parameter set

What is being signed is the set Chapter 3 will state, and which the code already builds and validates:

| Parameter | Value (0.5B / 1.5B) |
|---|---|
| Reduction targets | 10 / 20 / 30 % of whole-model counted MACs — **40 % dropped** |
| MLP step | `round₃₂(0.10 · intermediate)` = 480 / 896 channels (9.87 % / 10.00 %) |
| MLP depth | seven steps, deepest 3,360 / 6,272, keeping 30.9 % / 30.0 % of the width; derived `min_kept_channels` 1,504 / 2,688 |
| Attention rungs | one query head per rung, floor `min_kept_heads = kv_heads = 2` → 12 removable at 0.5B, 10 at 1.5B |
| Envelope (`max_whole_reduction`) | 50.57 % / 59.56 % |
| Predicted payload | 3.79 GB / 13.47 GB |
| Grid | 45 runs (36 searching × 3 seeds + 9 static × 1), 21.1–56.7 h searching-only |

**Why 40 % went.** Not because it is unreachable — a maxed-out MLP alone reaches 43.88 % whole-model — but
because it consumes ≈86 % of the 0.5B ladder depth, leaving an allocation space with no room left to allocate.
The 8-step variant that would have cleared it was rejected (C62).

**If refused.** The only live alternative is reinstating 40 % with the 8-step cap: +0.14 GB payload at 0.5B,
the 30 % budget consuming 52.5 % of ladder depth instead of 60 %, and one more budget row in every table. The
depth argument behind the withdrawal does not change.

**Amend.** `CONTRACT` §III.A / §VII, `AGENTS.md`, Ch. 1, Ch. 3 §3.2 / §3.4.5, Tables 3.2 / 3.3 / 3.6.

### 2.2 — E10 · random initial parent, 3 restarts

**Already true in code.** `init: random`, `init_restarts: 3` in every config; it has already changed
`search_hash`. To declare in Ch. 3 §search and `CONTRACT` §IV.E.

**Evidence.** The starting point dominated the result, but the quoted numbers are not one
comparison: at 20 % on build `9a4d0c9e` the proxy-steered start was 2.865 KL against 0.567 for a
fixed-rule start; a separate 10 % run on build `5f62dc21` began at 0.626 for a random ×3 start.
Only 2.865 vs 0.567 is same-build/same-target; the 0.626 is a different budget and database and is
**not** the 10 % counterpart of that pair. The proxy start is the hybrid arm's own worst point — the
analytic proxy ranks SVD better at 24/24 rungs of both block types by 3.4–12×, while model KL has
prune winning every MLP rung by 2.5–4×.

**Refusal changes.** Every arm's starting point, and the comparability of every run recorded before
2026-12-12.

### 2.3 — C44 · the attention forward path

**To amend.** `AGENTS.md` working rule 2: "evaluate attention through the real HF forward … not a
re-implementation". **The rule as written is unsatisfiable** for pruned blocks: with `kv_heads = 2` and
`q_heads = 14`, a retained set such as `[3, 10]` cannot pass through HF's `repeat_kv`. The code reuses the HF
primitives (RoPE, eager attention, the cache API) and restores the original query→KV identity with an explicit
map. The dense path is bit-identical; uneven-head equivalence is ≤8.8e-16 in float64 and ≤6.1e-5 in bf16 at
the layer-0 block output, against a smallest *structural* defect of 4.9e-2.

**Proposed wording.** "Evaluate attention through the HF forward path, restoring the original query→KV
identity explicitly for uneven retained head sets; reproduce the dense block output bitwise as the sanity
check."

**If read strictly.** No number changes; the results are labelled "adapted forward" instead of "real HF
forward".

### 2.4 — F4 / D11 + D12 · calibration criterion

**Drafted sentence** (audit §VIII). Covariance calibration is accepted on an *error-stability* criterion, not
on convergence of the covariance matrix: for every measured module/space, the whitened-SVD reconstruction
residual at the deepest retained rung must change by less than 3 % when the calibration sample doubles. At 256
windows × 512 tokens that holds for eleven of twelve measured pairs (0.19–2.33 % on the 128→256 doubling); it
does not hold for the output-projection whitening in the final layer (7.0 % at 128→256, 4.4 % at 256→512),
which is reported as a named exception rather than averaged away. The relative Frobenius change of the
covariance is a reported diagnostic (1.4–7.7 % at 256 windows; reaching 1 % would take 0.2–4 M tokens without
changing any retained rung).

**Deliberately not adopted.** The two-sided "ΔE < 3 % **or** ΔE < 5e-3" alternative — it was invented after
seeing the one failing space and would need its own justification.

**Amend.** Ch. 3 §3.3.

### 2.5 — F5 / V13 + D07 · test protocol

**Drafted sentence** (§VIII). The whole WikiText-2 test stream, segmented into 146 non-overlapping 2,048-token
windows (298,862 tokens); KL to the dense teacher and perplexity computed on the same tokens, context stated in
every table. The former 40 × 512 prefix (6.8 % of the stream) is retired: it understates perplexity by 4–8 %
for every configuration, understates arm differences by 17–27 %, and its KL bias changes sign with the
allocation (+6.4 % fixed-rule, −0.8 % searched), so no correction can be applied to it.

**Already live.** Code (`test_seq_len`), config (146 windows / 2,048 / batch 1), database
`outputs/databases/qwen05_probe_v3`; the production `evaluate_test` path returns dense PPL 13.076 and staged
KL 0.37150 / PPL 18.481 at 298,862 tokens.

**Amend.** `CONTRACT` §VII; Ch. 3 §3.5.

---

## 3. Commits — no decision attached

| ID | Change | Cost | Consequence |
|---|---|---|---|
| D02 | `build.calibration.n_cov` 128 → 256 | +4.5 s of collection | Halves the drift on 11 of 12 measured spaces. **`build_hash` changes**, so it rides the F6 rebuild rather than triggering one. The former D10 (`diag` as a fourth split, `n_diag` 16 → 32) is **retired, superseded by C80** and is no longer part of the rebuild. |

---

## 4. What is deliberately not asked

- **E14 / D05** (closed by 6.1), **D13** (closed by 6.5), **C53** (closed on the `G = I` identity),
  **E11 / R10** (closed 2026-12-12), **F6 / C61–C66** (applied 2026-12-13). Listing measured results as
  approvals invites reopening them; §2.1 asks only for the signature on the set they produced.
- **Latency / throughput (V09).** Deferred; Ch. 3 promises nothing.
- **B03 / B08 / M09** (uniform arm, realised-MAC equalisation). Implementation work (F7), not adviser items.

---

## 5. Rebuild ordering — why the pack should land before the grid

One rebuild, not three: **v4 = F6 ladder + D02 (cov 256)**, ≈3.79 GB at 0.5B. Every database
on disk predates the ladder change, so all of them are stale regardless; folding D02 in costs seconds.
**The fourth (`diag`) split is not part of v4** — C80 retired it on 2026-12-13 (three-way separation, and
the executed block error is an in-sample diagnostic on `cov[:16]`). A database built to the plan in an
earlier draft of this pack would carry a split the register has already deleted.
A 1.5B rebuild happens only if S02 comes back "in". E10 is search-side only and costs nothing to declare.

---

## 6. Meeting log

| # | Item | Ask | Answer | Where it lands |
|---|---|---|---|---|
| 1 | R07/R08 | narrowed gap statement + prior-art table | | Ch. 2 |
| 2 | S02 | 1.5B out of the matrix (or one budget, one seed) | | `CONTRACT` §E.5; Ch. 1–3 scope |
| 3 | V05/V06 | five-task subset, deferred to post-freeze | | `CONTRACT` §III.D.2; Ch. 3 §3.3 |
| 4 | M07 + C61–C66 | target set 10/20/30 and the applied ladder | | `CONTRACT` §III.A/§VII; `AGENTS.md`; Ch. 1; Ch. 3 §3.2, §3.4.5 |
| 5 | E10 | declare random ×3 | | Ch. 3 §search; `CONTRACT` §IV.E |
| 6 | C44 | amend AGENTS.md working rule 2 | | `AGENTS.md` |
| 7 | D11/D12 | error-stability criterion + named exception | | Ch. 3 §3.3 |
| 8 | V13/D07 | whole-stream 2,048 protocol | | `CONTRACT` §VII; Ch. 3 §3.5 |
| 9 | D02 | noted for the record; applied with the rebuild | | configs |

---

## 7. Accepted — 2026-12-13 (resolution record)

Every item below was accepted as recommended. Nothing was re-measured here: the acceptances record a
decision, and each one is written into the file named beside it.

| # | Item | Accepted as | Recorded in |
|---|---|---|---|
| 1 | R07/R08 gap statement + prior-art table | the narrowed claim (structural, per-block, discrete search variable, exact MAC budget, model KL); the prior-art table is the supporting artefact | `01_RESEARCH_FORMULATION` R07/R08 → Decided; Ch. 2 prose **owed** |
| 2 | S02 1.5B | **out of the thesis matrix**; registered and buildable; a scaling claim only at one budget and one seed | `02_MODEL_SCOPE` S02 → Decided; `CONTRACT` §E.5; `AGENTS.md` |
| 3 | V05/V06 zero-shot | five tasks approved, execution deferred to post-freeze | `10_EVALUATION` V05/V06 → Decided; `CONTRACT` §III.D.2 |
| 4 | M07 + C61–C66 parameter set | targets 10/20/30, seven-step ladder, head floor `kv_heads`, envelopes 50.57 / 59.56 % — as applied in F6 | `03`, `06`, `CONTRACT` §VII, `AGENTS.md` |
| 5 | E10 initial parent | random ×3, declared | `08_SEARCH` E10 → Decided; `CONTRACT` §IV.E |
| 6 | C44 forward path | `AGENTS.md` rule 2 amended to the HF forward path with the query→KV identity restored | `04_OPERATOR_OBS` C44 → Decided; `AGENTS.md` |
| 7 | D11/D12 calibration criterion | error stability < 3 % per space, `L23.o_proj` exception named, the 1 % Frobenius rule withdrawn | `09_DATA_SPLITS` D11/D12 → Decided; Ch. 3 §3.3 **owed** |
| 8 | V13/D07 test protocol | whole-stream 2,048, 146 windows, 298,862 tokens | `10_EVALUATION` V13, `09` D07 → Decided; `CONTRACT` §III.D.1/§VII; Ch. 3 §3.5 **owed** |
| 9 | D02 covariance 256 | applied in both probe configs; lands with the v4 rebuild | `09_DATA_SPLITS` D02 → Decided; `configs/*_probe.json` |
| — | D10 fourth split | **withdrawn before the meeting**: retired by C80, no action | `09_DATA_SPLITS` D10 → Retired |

**Still owed after this record (prose, not decisions).** Ch. 2: the narrowed gap paragraph and the prior-art
table (R08). Ch. 3: §3.3 the calibration criterion sentence, §3.5 the test-protocol sentence, §3.4.5 the
seven-step ladder, §search the random ×3 initial parent, and Table 3.5's three-way split table. The `.docx` is
the source of record for the chapters; this repository's decision documents now all agree with the accepted set.

**Ordering consequence.** D02 changes `build_hash` and format 3 refuses every existing database, so the
rebuild F6 already required is now the only path to a usable one: one build, then the grid.
