# Compression-ladder granularity audit

**Date:** 2026-12-11 · **Branch:** `1.5b` · **Scope:** the candidate compression ladder — MLP rung
spacing, attention rung granularity, SVD rank construction, and cross-model consistency.
**Status:** investigation and recommendation only. No code, configuration, or methodology was changed
to produce this document. Every recommendation that would touch a frozen decision is listed in §8.

**Evidence base**

| Source class | What was read / executed |
|---|---|
| Binding documents | `AGENTS.md` (l.50–64, 83–86), `docs/vault/CONTRACT.md` (§III.A–B, IV.C–E, VII), `docs/vault/decisions/MAC_ACCOUNTING_AND_ARCHITECTURE_AWARE_LADDER.md` (§7–§11) |
| Prior audit material | `docs/misc/ARCHITECTURE_AWARE_LADDER.md` (all), `docs/audit/methodology/methodology_audit_2026-12-10.md` (§A, B, C, §E.1, §E.5, §F.3) |
| Implementation | `contract.py` (all), `config.py` (ladder schema/validation, `svd_ranks`, envelope), `database.py` (`obs_group_snapshots`, `predict_storage`, block builders), `algorithm.py` (`_level_swap`, `_op_swap`), `baselines.py` / `benchmark.py` (preload) |
| Configurations | `configs/qwen05_probe.json`, `configs/qwen15_probe.json` |
| Literature | Full text of DarwinLM, EvoPress, SVD-LLM, SVD-LLM V2, ASVD, LAPF, SVD-Surgeon, OBD-LLM (local PDFs, `…/pruning/sources`) |
| Own runs | `docs/audit/probes/probe_12_ladder_granularity.py`, `probe_13_ladder_cap_variants.py` — executed this session on both geometries with the repository's own `contract`, `Config.svd_ranks`, `max_whole_reduction` and `predict_storage` |

**Claim tags.** **[code]** verified in source at `path:line` · **[calc]** computed this session with
repository functions (reproducible with the §9 commands) · **[paper]** checked in the local PDF, with
page · **[deduced]** inference from those numbers, mechanism stated · **[unverified]** needs an
experiment · **[rec]** recommendation. No number below is recalled; every one is either read from the
source or produced by the archived probes.

---

## 0. Verdict

The ladder is **sound in construction and unspecified in granularity**. The part that matters
scientifically — one operator per rung, SVD ranks solved so that an operator switch is cost-neutral,
a recorded per-rung pairing tolerance — is correct, auditable, and the strongest engineering element
in the project. The part that a panel will probe — *why 480 channels here and 640 there, why 75 % at 0.5B and 71.4 %
at 1.5B, why 2 kept heads here and 4 there* — has no rule behind it. Of the six absolute numbers the
two configs use (480, 640, 1216, 2048, 3648, 6400): two are consequences of a disk budget (640, 6400)
**[ladder report §8.3, §8.5]**, one is a round fraction of the block (3648 = 75 %), one contradicts
the ladder beside it (2048), and only 480 — which happens to be 9.87 % of 4864 — is compatible with
the rule the design document states. The 0.5B ladder also ends on a 288-channel remainder step.

Five findings drive the recommendations:

1. **The 0.5B MLP ladder is not uniform:** its last step is 288 channels, not 480
   **[code: `configs/qwen05_probe.json:55–65`; calc]**. The (1+λ) level swap is therefore not
   exactly budget-neutral for one class of moves.
2. **The 1.5B ladder violates `AGENTS.md:84–85`** ("MLP rungs of roughly 10 %"): 640/8960 = 7.14 %
   **[calc]**. The scaling config is the one that deviates from the binding rule.
3. **The two configs state different caps twice over:** `min_kept_channels` is 1216 at 0.5B
   (= 4864 − 3648, consistent) but 2048 at 1.5B while the ladder reaches 6400 (keeps 2560)
   **[code: `qwen15_probe.json:67`; calc]**; and the attention cap is "1 head per KV group" at 0.5B
   versus "2 per group" at 1.5B **[code: `qwen15_probe.json:82`]**.
4. **A percentage-based MLP step makes the level count architecture-independent** (14 / 8 / 5 levels
   for 5 / 10 / 15 % in *both* models under one cap rule) **[calc]** — which is the property the
   current ladders lack and the reason to prefer the rule.
5. **The paired SVD ladder is defensible and should stay primary**; it collapses SVD's per-block cost
   resolution by 75× (0.5B) / 94× (1.5B) **[calc]**, but a one-rank change is ~9×10⁻⁵ nats/token
   against a measured fitness SE of 4.3×10⁻³ **[deduced]**, i.e. not resolvable by the search. The
   restriction belongs in an ablation, not in the primary design.

### 0.1 Classification of every ladder knob

| Category | Items |
|---|---|
| **Explicit in code** | counted-MAC convention (`contract.py`); `MLP_GROUP = 32`; one whole query head per attention rung and every integer in between; `head_step: 1`; k/v never compressed; SVD scope q/o + gate/up/down; rank solved from the prune rung's actual MACs; 0.1 % pairing tolerance; `allowed()` keeps ≥1 query head per KV group |
| **Computed from geometry** | every per-entry `actual_macs`; every `block_reduction`; each SVD rank; each pairing delta; the envelope (`max_whole_reduction`); target → target-block conversion; predicted storage; `max_rank` |
| **Manually configured** | the MLP rung list and therefore the step; `min_kept_channels`; `min_kept_heads`; the attention cap; `max_disk_gb`; `budget_band_delta`; targets |
| **Assumption needing an argument** | that MLP steps should be ≈10 % of the block; that one head is the right attention unit; that SVD should be *paired* rather than independently gridded; that the ladder stops where it stops (75 % / 71.4 % / 66.7 % / 85.7 %); that a uniform step inside a type is better than an error-driven or geometric one |

The first three rows are in good shape. The fourth is where this audit does its work.

---

## 1. MLP OBS rung granularity

### 1.1 What is actually configured [code]

| | 0.5B (`qwen05_probe.json`) | 1.5B (`qwen15_probe.json`) |
|---|---|---|
| `rungs` | 0, 480, 960, 1440, 1920, 2400, 2880, 3360, **3648** (l.55–65) | 0, 640, …, 6400 (l.54–66) |
| step | 480 = **9.868 %** of 4864 | 640 = **7.143 %** of 8960 |
| last step | **288** (remainder) | 640 |
| `min_kept_channels` | 1216 = 4864 − 3648 ✓ (l.66) | 2048, but the ladder keeps **2560** ✗ (l.67) |
| levels | 9 | 11 |
| states per MLP block | 17 | 21 |

The 32-channel group is a contract constant **[code: `contract.py:27`]** and every rung is validated
to be a multiple of it **[code: `config.py:255`]**, so any step rule must round to 32. The cost model
is `mlp_prune_macs(c) = 3·h·(I − c)` **[code: `contract.py:308–312`]**, i.e. the block reduction equals
the removed fraction exactly — which is why a percentage step is also a percentage block reduction.

### 1.2 Candidate rules, computed [calc]

One cap rule is applied to every percentage candidate: the deepest rung is the largest multiple of
the step that leaves **≥ 30 %** of the intermediate width. The "current" rows are as committed.

| model | rule | Δ | realized %/rung | levels | deepest | max % | kept | DB payload | envelope | per-block move | band/move |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5B | **current** | 480 | 9.868 | 9 | 3648 | 75.00 | 1216 | **3.95 GB** | **54.33 %** | 0.261 pp | 1.91 |
| 0.5B | 5 % | 256 | 5.263 | 14 | 3328 | 68.42 | 1536 | 6.32 GB | 50.15 % | 0.139 pp | 3.59 |
| 0.5B | **10 %** | 480 | 9.868 | 8 | 3360 | 69.08 | 1504 | 3.79 GB | 50.57 % | 0.261 pp | 1.91 |
| 0.5B | 15 % | 736 | 15.132 | 5 | 2944 | 60.53 | 1920 | 2.66 GB | 45.14 % | 0.401 pp | 1.25 |
| 1.5B | **current** | 640 | 7.143 | 11 | 6400 | 71.43 | 2560 | **17.76 GB** | **59.20 %** | 0.191 pp | 2.62 |
| 1.5B | 5 % | 448 | 5.000 | 15 | 6272 | 70.00 | 2688 | 24.00 GB | 58.13 % | 0.134 pp | 3.74 |
| 1.5B | **10 %** | 896 | 10.000 | 8 | 6272 | 70.00 | 2688 | 13.36 GB | 58.13 % | 0.267 pp | 1.87 |
| 1.5B | 15 % | 1344 | 15.000 | 5 | 5376 | 60.00 | 3584 | 9.31 GB | 50.64 % | 0.401 pp | 1.25 |

`band/move` = the 0.5 pp budget band divided by one block's rung step: how many single-block landing
positions the band offers. MLP-prune payload dominates every total (2.66 of 3.79 GB at 0.5B, 9.72 of
13.36 GB at 1.5B), so payload scales almost linearly in the number of rungs — but **build time does
not**: `obs_group_snapshots` runs one greedy pass to the deepest rung and clones a snapshot at each
requested count **[code: `database.py:99–146`]**, so finer ladders cost disk, not OBS compute.

### 1.3 Target feasibility and headroom

All four existing targets are reachable under every candidate **[calc]** — required block reductions
are 13.80 / 27.61 / 41.41 / 55.22 % at 0.5B and 11.78 / 23.56 / 35.34 / 47.12 % at 1.5B. What differs
is how much of the ladder each target consumes:

| rule (0.5B) | 10 % | 20 % | 30 % | 40 % |
|---|---|---|---|---|
| current | 18 % | 37 % | 55 % | 74 % |
| 5 % | 20 % | 40 % | 61 % | 81 % |
| 10 % | 20 % | 40 % | 60 % | **80 %** |
| 15 % | 23 % | 46 % | 68 % | **91 %** |

[calc] Depth fraction = required block reduction ÷ deepest rung. The 1.5B numbers are 16/33/49/66 %
(current), 17/34/50/67 % (10 %), 20/39/59/79 % (15 %).

A ladder used to 91 % of its depth is not an allocation space any more; the search can only say
"everything near the cap". This is the argument that decides 15 %, and it is also why the cap itself
must not be an accident.

### 1.4 Assessment

**Rounding.** `round32(0.10·I)` gives 480 at 0.5B (9.868 %) and 896 at 1.5B (10.000 %). The nominal
error at 0.5B is 0.13 pp, an order of magnitude below the step. Rounding to the 32-group is not a
distortion of the rule; it is the rule realized on a legal width.

**Level count invariance is the real prize.** Under one cap rule, 5 / 10 / 15 % yield **14 / 8 / 5
levels at both models**. Today "the ladder has 11 levels" and "rung 5" describe a config file, not a
design: rung 5 is 59 % of an MLP block at 0.5B and 36 % at 1.5B.

**Whole-model move size also coincides here** — 0.261 vs 0.267 pp at 10 %, 0.139 vs 0.134 pp at 5 %
**[calc]** — because `layers·hidden·intermediate / whole` happens to be similar for the two
geometries. It is a coincidence of these two models, not an invariant; do not present it as one.

**5 % is a genuine competitor, not merely finer.** It gives 3.6 landing positions in the band instead
of 1.9, and 27 states per MLP block instead of 15 — which matters for the block-level allocation map
(contribution 4 / RQ2). Against it: it doubles MLP-prune payload (6.32 / 24.00 GB), and at 1.5B it
exceeds `max_disk_gb = 24` and is likely RAM-infeasible, since `search`, `baselines` and `benchmark`
all `preload("cpu")` the whole payload **[code: `algorithm.py:634`, `baselines.py:72`,
`benchmark.py:124`]** — 24 GB of payload plus model plus fitness cache on 32 GB. It also buys
resolution the fitness may not resolve: measured all-MLP rung-1 KL is 0.158 and the fitness SE is
0.0043 **[audit 2026-12-10 §F.3, §S2]**, so a half-step single-block move (~0.0033) sits at the noise
level at shallow budgets, while at 30–40 % (per-block effects ~0.03) it is resolvable. Its value is
concentrated at the deep end.

**15 % is dominated.** Four non-dense rungs, band/move 1.25, 91 % of the ladder consumed at the 40 %
target, and the same nominal p realizes as 15.13 / 15.00 % — no consistency benefit over 10 % that
comes anywhere near the loss of allocation freedom.

**The current values are not a rule at all.** 480 and 640 are not a constant absolute step (they
differ), not a constant percentage (9.87 vs 7.14), and not a constant whole-model cost (0.261 vs
0.191 pp). They are two numbers, one of which happens to satisfy the design document.

### 1.5 Recommendation [rec]

1. **Primary MLP rule:** `Δ = round₃₂(0.10 · I)`; **deepest rung = the largest multiple of Δ that
   keeps ≥ 30 % of `I`** (7 steps, 8 levels, both models). Realized: 0→3360 by 480 at 0.5B
   (9.868 %/rung), 0→6272 by 896 at 1.5B (10.000 %/rung).
2. **Delete the 3648 remainder rung.** It is the only non-uniform step in either ladder and it makes
   one class of level swaps cost 516,096 MACs (0.105 pp) instead of 0 **[code:
   `algorithm.py:283–301`; calc]**.
3. **Express the cap as a kept fraction, not a channel count** and set
   `min_kept_channels = I − rungs[-1]`, so the declared floor and the ladder agree.
4. **Conditional on the budget string:** if 40 % survives as a primary budget, use **8 steps
   (cap 80 %)** instead — 3840 at 0.5B (envelope 56.84 %, 3.93 GB) and 7168 at 1.5B (65.62 %,
   13.82 GB). Uniform, same rule, +0.14 / +0.46 GB, and the 40 % target drops from 80 % to 70 % of
   the ladder's depth at 0.5B **[calc, probe 13]**. This is the only place where the cap legitimately
   depends on a decision that is still open.

**Consequences.** 0.5B envelope 54.33 → 50.57 % (−3.8 pp); 1.5B payload 17.76 → 13.36 GB and 11 → 8
levels; both models acquire an identical rule, an identical level count, and a uniform step.

---

## 2. Attention OBS rung granularity

| fact | 0.5B | 1.5B |
|---|---|---|
| one head = 1/`q_heads` of q+o | 6.2500 % of the attention block | 7.1429 % |
| whole-model effect of one head | 0.0232 pp | 0.0255 pp |
| attention share of target-block MACs | 12.31 % | 11.76 % |
| irreducible k/v floor | 12.50 % | 14.29 % |
| levels / removable heads | 13 / 12 = **legal floor** | 9 / 8 = legal floor is **10** |
| deepest head removal | 85.7 % | **66.7 %** |
| one-head step vs one MLP step (at the recommended 10 % step) | ≈11× finer | ≈10× finer |

[calc]

**A percentage rule is degenerate in the relevant range.** p = 5 % and p = 10 % of `q_heads` round to
exactly one head in both models (0.70 / 1.40 of 14; 0.60 / 1.20 of 12) **[calc]**. So for any p that
would plausibly be chosen, "percentage-based attention rungs" *is* the current rule. At p = 15 % it
rounds to 2 heads, which is 14.29 % of the block at 0.5B and 16.67 % at 1.5B — the same nominal p
realized as two different fractions. A percentage rule here would add rounding error without adding a
principle.

**One head is the operator's unit, not a convenience.** A head is `head_dim` columns of `o_proj` and
the matching rows of `q_proj` **[code: `database.py:296, 314–323`]**. Anything finer is a different
operator; anything coarser is just a coarser rung. GQA legality is enforced twice — `allowed()`
refuses a removal that would leave a KV group with one surviving head **[code:
`database.py:308–312`]**, and validation requires `q_heads − deepest ≥ max(min_kept_heads, kv_heads)`
**[code: `config.py:284–290`]** — so an integer head grid is the only grid that stays representable
without re-mapping.

**The genuine cross-model inconsistency.** 0.5B keeps 2 of 14 heads (1 per KV group, the legality
floor). 1.5B keeps 4 of 12 (2 per group) although 10 removals are legal **[code:
`qwen15_probe.json:82`; `database.py:310–312`]**. The 1.5B attention ladder therefore reaches 66.7 %
against the 0.5B ladder's 85.7 %, and "rung 8 of 8" means a different depth in each model. Nothing in
the geometry forces this.

**Consequence of the asymmetry, quantified.** Attention is only ~12 % of the searchable budget, so
the envelope cost of the 1.5B cap is small (58.13 → 59.56 % if the floor is relaxed to 1 per group
**[calc]**). The reason to fix it is consistency, not envelope.

### 2.1 Recommendation [rec]

- **Keep one whole query head per rung.** It is the D1 decision, the operator's unit, and — for any
  p in [5 %, 10 %] — numerically identical to the percentage rule.
- **State the cap as a KV-group rule:** "keep at least one query head per KV group", i.e.
  `min_kept_heads = kv_heads`. That is what 0.5B already does; applied to 1.5B it yields 10 removable
  heads and 11 levels. If a 2-per-group floor is deliberate as a quality guard, apply the *same* floor
  to 0.5B (4 kept, 10 removable). Either is defensible; the present pair (2, 4) is not.
- **Do not adopt percentage attention rungs.** It would require amending D1 / `head_step` and would
  produce a larger rounding error than the rule it replaces.

---

## 3. SVD rung construction

### 3.1 Is cost-matching a sound control principle?

Yes, and it is what makes the operator bit meaningful. `_op_swap` switches operator at a fixed rung
and is gated by the per-rung `pairing_ok` flag **[code: `algorithm.py:303–317`]**; `_level_swap`
relies on the budget band, not on step equality **[code: `algorithm.py:283–301`]**. Without cost
matching, "same rung, other operator" would silently spend or free budget, and the hybrid-versus-
single-operator comparison would become a comparison of compression levels.

The principle is published one level up: DarwinLM builds its level database so that "the (absolute)
difference in inference time between adjacent levels is consistent across all levels and modules"
**[paper: DarwinLM §3.2 "Level Database Generation", p. 6]**, and EvoPress's mutation samples "until
one with a matching level step size is found" **[paper: EvoPress §3, Alg. 1, p. 5]**. Applying that
discipline *across two operators* is our composition, and should be described as such.

### 3.2 Exactness, tolerance, validity [calc]

- **Attention is exact** (delta 0 at all 12 + 8 rungs) **only because `q_heads · head_dim == hidden`**
  in both models: the solved rank is `(q − h)·head_dim/2`, integer for even `head_dim`. Nothing in the
  code asserts this. A future model with `q_heads·head_dim ≠ hidden` silently degrades to approximate
  pairing (the MLP case) and, above 0.1 %, `_op_swap` would skip operator switches at that rung.
- **MLP cannot be exact:** rank is an integer and the prune step (3·h·Δ MACs) is not a multiple of
  3·(I + h). Measured residuals are 768–6,528 MACs at 0.5B (0.006–0.050 % of a block) and 768–15,360
  at 1.5B (0.004–0.034 %) — 2–25× inside the declared 0.1 % tolerance. **So a tolerance is necessary,
  it exists, and it is recorded per rung.**
- **Every SVD rank is cheaper than dense:** `rank_for_macs` clamps to `mn/(m+n)` (756 / 1311) and
  rung 1 sits at 682 / 1180, so `r(m+n) < mn` at every rung **[code: `contract.py:347–359`]**. Cheaper
  in counted MACs; the contract already forbids reading that as wall-clock.

### 3.3 Does pairing restrict SVD?

Quantitatively yes, by 75× (0.5B) to 94× (1.5B): one MLP rank step is 17,280 / 31,488 MACs
(0.0035 / 0.0020 pp) while one prune rung is 74.7 / 93.7 rank steps wide **[calc]**. Three things
bound the significance of that:

1. **The whole-model lattice is unchanged.** The reachable-total quantum is 28,672 MACs (0.5B) /
   196,608 (1.5B), set by the attention-head and 32-channel sub-steps, and it does not move with the
   MLP step **[calc]**. And one attention head already provides 0.023 pp, 20× finer than the band.
2. **A one-rank change is below the fitness resolution.** It is ~1/75 of a rung on one of 24 blocks:
   ≈9×10⁻⁵ nats/token against a measured SE of 4.3×10⁻³ **[deduced from audit §F.3, §S2; assumes
   approximate additivity, which the thesis's own literature disputes]**.
3. **Pairing buys equal choice cardinality.** An independent rank grid would give SVD 75–94× more
   options per block than prune, which biases sampling toward SVD and confounds "operator choice" with
   "level choice". Equal one-per-rung candidates is what keeps the operator comparison controlled.

### 3.4 Recommendation [rec]

**Keep the paired ladder as primary.** Additional intermediate SVD ranks are nearly free on disk (one
factorization, sliced) but they break the 1:1 rung index that makes an operator switch well defined at
a rung; they would have to arrive as a *separate SVD ladder with its own level-switch mutation*, which
is a different search space and a different thesis.

Add **independent SVD ranks as a secondary ablation only** — SVD-only arm, one budget, one seed, 0.5B.
That answers "did pairing cost SVD anything?" with a measurement instead of an argument, and needs no
contract change. Promoting it to the primary design *would* require one (`AGENTS.md:75–77` binds ranks
to the prune rungs).

---

## 4. Cross-model consistency

| class | items | how it should appear in the write-up |
|---|---|---|
| **Architecture-independent** | 2 blocks per layer (attention q+o; MLP gate+up+down); k/v never pruned; SVD scope q/o + gate/up/down; one whole query head per attention rung; 32-channel MLP group; rank solved from the prune rung's actual MACs; 0.1 % pairing tolerance; MLP step = 10 % of `I`; cap as a *kept fraction*; ≥1 query head per KV group | stated as the ladder-generation *procedure* |
| **Necessarily geometry-dependent** | Δ in channels (480 / 896); level counts; deepest rung; every MAC figure; `lm_head` share (27.56 / 15.12 %); target→block conversion (13.80/27.61/41.41/55.22 vs 11.78/23.56/35.34/47.12 %); band width in MACs (2.47 M / 7.72 M); `max_rank` (756 / 1311) | computed, never configured; report per model |
| **Engineering constraint** | `max_disk_gb` (5 / 24); the 0.5 pp band; the 32-channel group as a hardware-shaped slice; `preload("cpu")` RAM; calibration counts; build time | labelled as feasibility, not principle |

The current ladder mislabels the third class as the first. **480, 640, 1216, 2048, 3648 and 6400 are
six absolute numbers with no shared rule**; two of them (640, 6400) are consequences of a disk budget,
3648 is a round fraction, and 2048 contradicts the ladder it sits next to.

Note also that CONTRACT §VII frames the choice as "shared 5 % ladder versus architecture-aware ladder".
At MLP level that is a false dichotomy: a **shared percentage rule realized on each geometry's
32-divisible width** is both, and it is the only formulation under which "rung 5" means the same thing
in two models. The row should be reclassified as *granularity resolved* rather than left as a choice
between two camps.

---

## 5. Final recommendation (summary table)

| # | Decision | Recommendation | Justification | Cost |
|---|---|---|---|---|
| 1 | MLP step | `Δ = round₃₂(0.10·I)` → 480 / 896 (9.87 / 10.00 %) | binding `AGENTS.md:84–85`; makes level count architecture-independent (8 levels both); near-identical whole-model move (0.261 / 0.267 pp) | 1.5B rebuild; 0.5B unchanged |
| 2 | MLP cap | deepest rung keeps ≥ 30 % of `I` (7 steps) — **8 steps if 40 % stays primary** | a kept fraction is a rule; removes the 288 remainder and the 2048/2560 contradiction | 0.5B envelope −3.8 pp (7 steps) or +2.5 pp (8 steps) |
| 3 | Attention unit | one whole query head, unchanged | the operator's unit; percentage rule is degenerate at p ≤ 10 % | none |
| 4 | Attention cap | `min_kept_heads = kv_heads` (1 per KV group) in both models | removes the 85.7 % vs 66.7 % inconsistency; D1's own legality floor | 1.5B gains 2 rungs, rebuild |
| 5 | SVD ranks | paired to prune rungs, unchanged | cost-matched operator switch; equal choice cardinality | none |
| 6 | SVD ablation | independent rank ladder, SVD-only, one budget, one seed | measures the cost of pairing instead of asserting it | ~1 search run |

---

## 6. Limitations and trade-offs

- **Storage is predicted, not written.** The figures come from `predict_storage` **[code:
  `database.py:189–210`]**, which is validated once (it predicted 3.951 GB for the built 0.5B
  database). The 24.00 GB and 13.36 GB 1.5B figures are predictions.
- **No discriminant changes were executed.** No database was rebuilt, no search re-run. Changing either
  ladder changes `build_hash`, which invalidates the stored 0.5B/1.5B probe databases and the
  10-generation certification numbers.
- **The KL-per-move arithmetic assumes approximate additivity across blocks** — the assumption
  EvoPress and OPTISHEAR argue against. It is used only to say a 75× finer SVD grid is not resolvable,
  never as a result.
- **Coarser MLP levels coarsen the allocation map.** A 7-rung ladder resolves block differences into 8
  classes; 14 rungs resolve 15. If "where does each operator win" is the headline finding (RQ2), that
  is a real cost of recommendation 1, not a bookkeeping one — and it is what experiment E3 measures.
- **The 70 % vs 80 % cap is genuinely undecided** and depends on the budget string, which CONTRACT
  §III.A already flags as open. It is not a defect of the ladder that this coupling exists; it is a
  defect to decide the cap without stating it.

---

## 7. Experiments needed before the ladder is frozen

| # | Experiment | Cost | What it decides |
|---|---|---|---|
| E1 | Error-vs-rung curve, both operators × both block types, 0.5B, on `diag` | ~10 min | whether the rungs are placed where the error moves — no curve exists today |
| E2 | KL-vs-rung at the 30 % and 40 % budgets (all blocks of one type per point) | 8 rungs × 2 ops × 2 types ≈ 5 min | **the 70 % vs 80 % cap**; where depth stops paying |
| E3 | Granularity ablation: 5 % vs 10 % ladder, 0.5B, 30 % budget, 1 seed | ≈ 2 × (build + 200 gens) ≈ 2 h | the only evidence that could overturn recommendation 1; equals CONTRACT §III.B's named ablation |
| E4 | Landing/repair audit per ladder and target: realised MACs, repair count, rung histogram for `uniform`, `fixed_rule`, `random` | minutes | whether band/move = 1.25 (15 %) is unusable or merely tight |
| E5 | 1.5B attention floor: KL at 8 vs 10 heads removed | ~3 min probe | whether to expose the deeper rung (recommendation 4) |
| E6 | Independent-rank SVD ladder, SVD-only arm, one budget, one seed | ~1 search run | the measured cost of pairing (recommendation 6) |
| E7 | Rebuild both databases and re-run the 40 % band-repair check | build + one feasibility run | confirms the envelope after the change, per Stage 3.2 of the 2026-12-10 roadmap |

E1 must use block-output error or measured KL, **not** the stored proxy: the proxy is the quantity
identified as biased in the 2026-12-10 audit (`H1`), and a ladder chosen from it inherits the bias.

---

## 8. Approval and amendment register

| Change | Classification | Why |
|---|---|---|
| 1.5B MLP step 640 → 896; cap 6400 → 6272 | **Config only.** Rebuild 1.5B DB, re-certify `build_hash`. | Aligns the scaling config with binding `AGENTS.md:84–85`; the config deviates, not the rule |
| Drop 0.5B rung 3648 | Config + rebuild. **Report to the adviser.** | Lowers `max_whole_reduction` 54.33 → 50.57 %, which is the decision-matrix row "Maximum achievable reduction — Open; empirical", and tightens the 40 % conditional target. If 40 % stays primary, adopt 8 steps (80 %) instead |
| Cap as a kept fraction; `min_kept_channels = I − rungs[-1]` | Config + documentation. No amendment. | Removes the 2048/2560 contradiction and the ad-hoc caps |
| `min_kept_heads = kv_heads` at 1.5B | Config. **Mention in the adviser note.** | Deepest 1.5B attention compression moves 66.7 → 83.3 % of heads, i.e. what "rung 10" means changes |
| Percentage attention rungs | **Would require amending D1 / `head_step`.** Not recommended. | Degenerate for p ≤ 10 %; larger rounding error above it |
| Independent SVD ranks as *primary* | **Amendment** to `AGENTS.md:75–77`. As an ablation, none. | `AGENTS.md` binds ranks to the prune rungs |
| Reclassify CONTRACT §VII "Candidate compression ladder" | Docs only; record in `docs/vault/decisions/0_DECISION_MATRIX.md` | Granularity becomes "percentage rule + architecture-specific realization", which is not the dichotomy the row poses |

Nothing in recommendations 1–6 changes a research question, an operator, the curvature approximation,
the search objective, the MAC accounting, the evaluation protocol, or the primary model. The two rows
that touch a *frozen or adviser-gated* item are the 0.5B envelope reduction and the 1.5B attention cap.

---

## 9. Reproducing the numbers

```bash
cd <repo root>

PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_12_ladder_granularity.py
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_13_ladder_cap_variants.py
```

Neither probe loads a model or a database; both are arithmetic on the geometry through
`contract.ModelDims`. Captured output (probe 12, abridged):

```
model rule     delta    pct% levels deepest    max%  kept     GB  GBmlp   env% move_pp band/mv  unif states
0.5B  current    480   9.868      9    3648  75.00%  1216   3.95   2.82  54.33   0.261    1.91 False     17
0.5B  5%         256   5.263     14    3328  68.42%  1536   6.32   5.16  50.15   0.139    3.59  True     27
0.5B  10%        480   9.868      8    3360  69.08%  1504   3.79   2.66  50.57   0.261    1.91  True     15
0.5B  15%        736  15.132      5    2944  60.53%  1920   2.66   1.56  45.14   0.401    1.25  True      9
1.5B  current    640   7.143     11    6400  71.43%  2560  17.76  14.04  59.20   0.191    2.62  True     21
1.5B  5%         448   5.000     15    6272  70.00%  2688  24.00  20.24  58.13   0.134    3.74  True     29
1.5B  10%        896  10.000      8    6272  70.00%  2688  13.36   9.72  58.13   0.267    1.87  True     15
1.5B  15%       1344  15.000      5    5376  60.00%  3584   9.31   5.78  50.64   0.401    1.25  True      9
```

```
10% ladder, cap sweep.
model steps delta deepest    max%  kept levels     GB   env% 40% depth 30% depth
0.5B      7   480    3360  69.08%  1504      8   3.79  50.57     79.9%     60.0%
0.5B      8   480    3840  78.95%  1024      9   3.93  56.84     69.9%     52.5%
1.5B      7   896    6272  70.00%  2688      8  13.36  58.13     67.3%     50.5%
1.5B      8   896    7168  80.00%  1792      9  13.82  65.62     58.9%     44.2%
```

---

## 10. Literature provenance for the ladder as a design

| Decision / principle | Source | Location | What the source actually says / supports | Our use | Strength |
|---|---|---|---|---|---|
| MLP removals in multiples of 32 | DarwinLM | §3.2 "Granularity", p. 6 | "we enforce the number of pruned dimensions in the MLP modules to be a multiple of m = 32" — the *group*, not the rung step | group size and rounding | A |
| Per-head attention pruning; k/v untouched under GQA | DarwinLM | p. 6 | "per-head basis … we avoid pruning the K and V matrices … remove the corresponding heads in the repeated K and V" | one head per rung; k/v dense | A |
| Adjacent levels differ by a **constant cost**; one step size per type | DarwinLM | §3.2 "Level Database Generation", p. 6 | "the (absolute) difference in inference time between adjacent levels is consistent across all levels and modules. (In our implementation, all attention / MLPs employ the same step size, but the step size for attention differs from that of MLPs.)" | the principle behind a uniform step and behind rank↔rung pairing | A |
| Level-switch mutation requires **matching step sizes** | EvoPress | §3, Alg. 1, p. 5 | "a second unit is sampled until one with a matching level step size is found" | why the ladder, not the repair, carries budget neutrality | A |
| Steps uniform only across same-size units is acceptable | EvoPress | §3, p. 4 | "compression steps are uniform only across layers of the same size" | all MLP blocks are identical, so this is satisfied | A |
| A published ladder may use a **fixed absolute** step | EvoPress | §4, p. 7 | "the difference between two levels corresponds to a fixed number of weights … step size of 1M weights uniformly … enables the mutation of compression levels across all layers, independently of their size" | shows a percentage step is *our* variant, not the published norm | A |
| Convergence guarantee | EvoPress | Thm 3.1, p. 5 | proven for **linear** fitness | uniformity is a search-efficiency assumption here, not a theorem | A |
| Per-layer rank by sensitivity search | ASVD | §3, p. 2 | "ASVD assesses each layer's sensitivity to decomposition at different ranks" | independent SVD ranks are a legitimate design → ablation E6 | A |
| Attention weights more rank-tolerant than MLP weights | ASVD | §1, p. 2 | "weights in Multi-Head Attention layers tend to be more resilient to decomposition compared to those in Multi-Layer Perceptron layers" | support for the fixed attention-SVD/MLP-prune baseline existing at all | A |
| Rank ↔ compression-ratio identity | SVD-LLM | §3.1, Thm 3.2 | whitening makes truncation loss the discarded singular values; `r = (1−f)mn/(m+n)` | the identity we solve from realised prune MACs | A |
| Widening-only SVD is an ablation of SVD-LLM, not "the" operator | SVD-LLM | §3.2, Tables 1–3 | the paper isolates (W) for non-fine-tuned comparison and reports it can be catastrophic at high ratios | inherited limitation, documented in the 2026-12-10 audit (`H2`) | A |
| **Cost-matched pair across two operators** | — | — | no direct source | our composition of DarwinLM's constant-level-cost principle with a two-operator database. Describe it as such | — |

The honest one-line provenance: *the discipline of an equal-cost level grid is published (DarwinLM,
EvoPress); applying it across two structurally different operators and solving SVD ranks from prune
MACs is ours, and it is a small, auditable engineering contribution rather than a new method.*

---

## 11. Files referenced

| file | role in the ladder |
|---|---|
| `src/evohybrid/contract.py` | geometry, block-cost formulas, `rank_for_macs`, budget conversions |
| `src/evohybrid/config.py` | ladder schema and validation, `svd_ranks`, envelope |
| `src/evohybrid/database.py` | one-pass greedy OBS snapshots, whitened SVD, `predict_storage`, switch table |
| `src/evohybrid/algorithm.py` | `_level_swap`, `_op_swap` + `pairing_ok`, band repair |
| `src/evohybrid/baselines.py`, `benchmark.py` | `preload("cpu")` (RAM constraint on large payloads) |
| `configs/qwen05_probe.json`, `configs/qwen15_probe.json` | the two ladders audited |
| `docs/vault/CONTRACT.md` | §III.A–B, §IV.C–E, §VII open decisions |
| `docs/vault/decisions/MAC_ACCOUNTING_AND_ARCHITECTURE_AWARE_LADDER.md` | §7 ladder direction, §10 open rows |
| `docs/misc/ARCHITECTURE_AWARE_LADDER.md` | the as-built description; §8.3–8.5 already flag the 1.5B deviation |
| `docs/audit/methodology/methodology_audit_2026-12-10.md` | measured KL per rung (§S2), fitness SE (§F.3), proxy bias (§H1) |
| `docs/audit/probes/probe_12_ladder_granularity.py` | every §1–§3 number |
| `docs/audit/probes/probe_13_ladder_cap_variants.py` | the 70 % vs 80 % cap decision |
