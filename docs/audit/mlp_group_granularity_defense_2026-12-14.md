# Why 32 — defending the MLP channel-group granularity

Scope: one contract constant, `contract.MLP_GROUP = 32` (`src/evohybrid/contract.py:27`), and the
question "is this defensible, and on what source?" Written 2026-12-14. Claim tags: **[paper]**
verified in the source this session, **[code]** `path:line`, **[deduced]** arithmetic shown,
**[measured]** from an existing run, **[unverified]** needs an experiment.

## 0. Short answer

32 is **not** defended as an accuracy-optimal number, and it cannot be: no source says a
32-channel group is best, and no source studies group size for LLM channel pruning. It is defensible
as a **declared space boundary** on four legs — it is the constant published structured-pruning work
uses for exactly this quantity, it is fixed for every arm and both models (so it cannot bias the
comparison, only the level), it is *coarser* than per-channel removal (so it handicaps the operator
whose freedom it restricts), and its cost is measurable with a probe already specified below. The one
thing to fix is the wording that calls a 32-group removal a "hardware-shaped slice": with arbitrary
kept groups it is a gather, not a slice (§3).

## 1. What is registered

- `C41` (class **LIT-A**): "Remove intermediate channels in multiples of 32; `down_proj` columns and
  the matching `gate`/`up` rows; MACs credited for all three matrices"
  (`docs/vault/decisions/decision_matrix/04_OPERATOR_OBS.md:17`).
- `15_SOURCE_REGISTER.md:19` carries the quote and marks it "A ✓ re-verified".

## 2. What DarwinLM actually supports [paper]

Verbatim, arXiv 2502.07780 §3.2 ("Granularity"), HTML version fetched 2026-12-14:

> "To reduce the required memory for storing the database, we enforce the number of pruned dimensions
> in the MLP modules to be a multiple of m=32. For attention modules, we prune on a per-head basis."

Three things follow, and only the first is what C41 claims:

1. The **constant 32** is published at exactly this quantity and scale. ✓
2. The **reason given is storage of the level database**, not quality. DarwinLM's `m=32` bounds how
   many distinct pruned-dimension counts the database enumerates — the same role our rung step plays.
3. It is a constraint on the **count**, not a partition: their per-dimension *selection* remains
   ordinary OBS, so the removed set is whatever 32×k dimensions the saliency ranking chose.
   Ours removes **whole consecutive 32-column blocks** (§3). That is a stronger, our-own restriction —
   an adaptation of the source, correctly classed LIT-A, but the chapter must not read as if DarwinLM
   prunes groups.

Secondary bracket, because 32 should be *located* in a range rather than justified alone [paper] —
NVIDIA's Model Optimizer (Minitron) exposes the pruning granularity as search-space divisors whose
defaults are `hidden_size_divisor=256`, `ffn_hidden_size_divisor=512`, `mamba_head_dim_divisor=8`,
`num_moe_experts_divisor=8`, `num_layers_divisor=2`
(`NVIDIA/TensorRT-Model-Optimizer`, `examples/pruning/README.md`, §Advanced Configuration, fetched
2026-12-14). So deployed width pruning works at 256-/512-channel granularity; 32 is at the fine end,
not the coarse end, of the field's range.

## 3. What the code does [code]

- `MLP_GROUP = 32` (`contract.py:27`); every rung and `min_kept_channels` must be a multiple
  (`config.py:278`, `:299`).
- `obs_group_snapshots(W, H, group_size=32, …)` (`database.py:65`) treats the 4,864 intermediate
  columns as 152 fixed blocks in original order, scores each surviving block by
  `tr(W_G (Hinv_GG)^-1 W_G^T)` (`:112–126`), removes the lowest, and downdates `Hinv` (`:136–139`).
- Kept columns stay in ascending original order (`:104`) but the kept set is an **arbitrary subset of
  blocks** — `kept_index` is the complement of whichever blocks were dropped (`:141`).

Consequence: the retained `down_proj` is a **column gather**, not a contiguous slice. So the sentence
in `docs/misc/ARCHITECTURE_AWARE_LADDER.md:124` — "the smallest granularity at which the joint
row/column removal is a clean hardware-shaped slice" — is false as written for arbitrary removals.
It is true only if removals are a prefix, which the greedy order does not give. Replace it with the
storage/unit rationale; a reviewer who has written a slicing kernel will catch the current wording.

## 4. Why 32 is defensible in *this* pipeline — the four legs

Ranked by strength, not by convenience.

1. **Neutrality across arms [deduced].** Every arm of the study — hybrid, prune-only, SVD-only, fixed
   rule, uniform, random — goes through the same `obs_group_snapshots` with the same constant, on
   both registered geometries and at every budget. A constant shared by all arms cannot bias the
   cross-arm comparison the thesis actually claims; it can only move the absolute level the arms are
   compared at. The claim at risk from 32 is therefore a *limitation statement*, not a validity threat
   to the research question.
2. **The bias it does create points against prune [deduced].** Partition-then-select is strictly
   weaker than free per-channel selection: with 152 candidate blocks the pruner can only drop 152
   discrete units, whereas DarwinLM's OBS can drop any 32×k dimensions, and SVD keeps continuous rank
   freedom. Coarsening the prune unit therefore handicaps prune relative to its best published form
   *and* relative to the operator it is being compared against. A hybrid result that still ties or
   wins under that handicap is conservative with respect to prune; a prune win is not conservative and
   must be reported as "prune, at 32-channel granularity".
3. **It is the quantity the field fixes, at the fine end of it [paper].** DarwinLM 32 for the MLP
   count; NVIDIA 256/512 for ffn width. We are inside the range, at its fine end (§2).
4. **It bounds two real budgets [measured/deduced].** 152 groups per MLP block at 0.5B (280 at 1.5B);
   the deepest ladder rung removes 105 groups (3,360 of 4,864); one rung is 15 groups (480). A
   per-column OBS pass would be 4,864 downdates per block instead of 152, and every stored level
   would sit on a 1-channel grid — the storage argument DarwinLM states, applied to our ladder.
   This is the weakest leg for *compute* (a per-column pass is affordable) and the strongest for
   *artifact* size and for keeping the rung step expressible.

## 5. What does not survive

- "32 is optimal." No source, no measurement. Delete any such reading.
- "DarwinLM prunes 32-channel groups." It does not; it constrains the count (§2).
- "The ladder-granularity ablation covers this." It does not: A06 / E3 compare a 5 % vs 10 % **rung
  step** (256 vs 480 channels per rung), which is a different knob from the 32-channel **unit**.
  Neither the register nor the freeze gate should be read as having tested group size.
- "It buys kernel alignment." Only for prefix removals; the general case is a gather (§3).

## 6. The probe: measured 2026-12-14 (`probe_28_mlp_group_granularity`)

Run from the repository root on CPU (a staged run held the GPU), `qwen05_probe_v4`
(`build_hash 1c7c0d02…`), layers 0/11/23, H rebuilt from **128 of the 256 `cov` windows**,
error on the same **16 `cov` windows** `block_errors.json` uses, damping 1%. Rows: group size
× 960 / 1,920 channels removed (rungs 2 and 4).

| group | L00 err@1920 | L11 err@1920 | L23 err@1920 | vs 32 | equivalent |
|---|---|---|---|---|---|
| 8 | 0.19817 | 0.32244 | 0.10245 | −6.9 / −5.6 / −8.5 % | +0.32–0.47 rung |
| 16 | 0.20696 | 0.33112 | 0.10763 | −2.8 / −3.0 / −3.9 % | +0.14–0.21 rung |
| **32** | **0.21286** | **0.34138** | **0.11199** | — | — |
| 64 | 0.21856 | 0.34634 | 0.11640 | +2.7 / +1.5 / +3.9 % | −0.08–0.22 rung |
| 128 | 0.22146 | 0.35593 | 0.12263 | +4.0 / +4.3 / +9.5 % | −0.21–0.52 rung |

(The 128 row at 960 removed is void — see the defect below. Freeing the same cost with a whole
rung — 960 → 1,920 channels at group 32 — costs **+53.5 / +64.1 / +57.1 %** error.)

Readings:

1. **Monotone and small.** Finer groups are monotonically better on all three blocks and both
   removal counts, as the freedom argument predicts, but the whole 8 → 128 range spans
   ≈ 0.2–0.5 of one ladder rung. The knob is second-order relative to the unit the search moves in.
2. **Anchored.** At group 32 the probe reproduces the stored in-sample `block_error` to
   **−2.2 % … −6.1 %** (probe slightly lower everywhere). The H estimate from half the windows
   shifts the level, not the ordering, and every row shares that same H.
3. **Converted to the thesis's currency [deduced, order of magnitude].** The register already holds
   the measured KL price of one block-level rung, ≈0.0015 nats/token
   (`chapter3_final_audit_2026-12-14:255`), and the search's fitness SE is 4.3e-3 nats/token
   (`C67`, `probe_23_svd_resolution`). A granularity move of 0.3–0.5 rung is therefore
   ≈5–8e-4 nats/token, i.e. **12–19 % of the fitness SE**. That is the pre-registered rule's
   condition (below the SE), satisfied on an order-of-magnitude argument — not on a measured
   local-error → KL slope, which does not exist and which this probe does not supply.
4. **Noise floor.** The dense block recomputed through the probe's float32 path differs from the
   model's bf16 output by 2.3e-3 … 3.7e-3 relative; the compression errors above are 20–100× larger.

**Conclusion to write:** the prune operator is reported at 32-channel granularity, ≈1/3 of a rung
above its per-channel form; the whole 16–64 band is worth ≤0.2 rung, below the search's fitness
resolution, and the arm comparison is unaffected because every arm shares the operator.

**Defect found by the probe, in the OBS code [code].** `obs_group_snapshots` validates only the
**largest** target (`database.py:97–99`: `targets[-1] % group_size`). A target that is not a multiple
of the group size is never reached by the greedy loop and then silently takes the fallback at
`:147–149`, which pairs `arange(W.shape[1])` with the *final compact* `W` — the 128-group, 960-removed
rows above came back as 1.21–1.23 instead of raising. The MLP ladder cannot hit this
(`config.py:278` requires rungs to be multiples of 32, and `MLP_GROUP` divides every rung), so no
stored entry is affected; it is a latent trap for any future group size or a config that admits a
non-multiple rung, and the fix is to validate **every** target, not just the last.

## 7. The sentences for Chapter 3

> MLP channels are removed in blocks of 32, the granularity at which structured LLM pruning of this
> family is specified [DarwinLM §3.2], and finer than the width divisors deployed pruning tooling
> exposes. The constant is fixed for every arm, both models and all budgets; it therefore defines the
> resolution of the prune operator and the storage of its level database, not a claim about which
> granularity is best. Because block-wise removal is weaker than free per-channel selection, the
> prune operator is reported in its coarser form and any hybrid advantage is a lower bound with
> respect to it.

## 8. Defence questions

| Question | Answer | Evidence |
|---|---|---|
| Why 32 and not 1? | Because the operator must be executable as a structured removal and the ladder must be enumerable; 32 is the published constant and the level-database bound. | §2, §4.3–4.4 |
| Why 32 and not 256, as NVIDIA uses? | 256 would coarsen the ladder to 19 groups/block and make a 480-channel rung unrepresentable; the rung rule needs a unit that divides 10 % of `intermediate`. | 4864/256 = 19; Δ = 480 |
| Doesn't this handicap prune versus SVD? | Yes, by construction; it is stated as such, and the handicap is conservative for the hybrid conclusion. | §4.2 |
| Is 32 tested? | Yes, as far as local error goes: `probe_28` (3 blocks, group 8–128) puts the whole band at 0.2–0.5 of a ladder rung, ≈12–19 % of the search's fitness SE. | §6 |
| What if 8 or 64 were better? | 8 is better by ≈1/3 rung on the block and 64 is worse by ≈0.15 rung; the arm comparison is unaffected because all arms share the unit, and the absolute prune level is reported as this granularity's. | §6, §4.1 |

## 9. Status

- Verified this session: DarwinLM's quote and its stated reason; the NVIDIA divisor defaults; every
  `path:line` above; the probe table (§6) from `probe_28_mlp_group_granularity.json`
  (`qwen05_probe_v4`, `build_hash 1c7c0d02…`, H from 128/256 `cov` windows).
- Measured: group-size → local-error curve, anchored to the stored `block_error` at −2.2…−6.1 %.
- Still unverified: the local-error → KL slope (so the KL statement in §6.3 is an order-of-magnitude
  deduction from the measured one-rung price, not a measurement), and the same curve on 1.5B.
- Open code finding from this probe: `obs_group_snapshots` validates only the largest removed count
  (`database.py:97–99`) and silently fabricates a snapshot for a non-multiple target (`:147–149`).
  No stored entry is affected; the fix is a one-line validation of every target.
- Not changed: `C41` stays **LIT-A**. The register now carries the scope note (count constraint in the
  source, 32-column partition as our adaptation) and cites this note.
- Wording still owed: `docs/misc/ARCHITECTURE_AWARE_LADDER.md:124` ("clean hardware-shaped slice")
  is false for arbitrary kept groups and should be replaced by the storage/unit rationale (§3).
