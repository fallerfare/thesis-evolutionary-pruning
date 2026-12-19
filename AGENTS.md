# AGENTS.md: EvoHybrid-SLM

Thesis code for **evolutionary operator selection between second-order structured pruning and
truncation-aware low-rank factorization in a small language model (Qwen2.5-0.5B)**.
Read this first. The "Design contract" section is binding: do not change it without asking,
because a methodology change after proposal approval requires a re-proposal.

## What the thesis is about
Hybrid compression methods (e.g., SPQ, LoRAP) assign operators by hand (SVD on attention,
pruning on MLP). Search-based methods (DarwinLM, EvoPress) search one operator space.
We test whether choosing the operator **per module, by search, under a hard MAC budget**
beats single-operator searches and fixed rules.

**Research question.** At equal MAC budgets, does an evolutionary search over a hybrid
database (OBS structured pruning vs. whitened SVD, per attention/MLP block) find models with
lower KL divergence and perplexity than pruning-only search, SVD-only search, a fixed
attention-SVD/MLP-prune rule, uniform allocation, and random search?

**Contribution (do not overclaim).** A MAC-matched hybrid database + training-free search, an
empirical map of where each operator wins, and a reproducible pipeline. It is NOT a new
operator, search algorithm, or theory. Never write "first to combine" in code comments or docs.
An honest negative result (pruning dominates everywhere) is an acceptable outcome.

## Design contract

### Model and budget
- **Primary model:** `Qwen/Qwen2.5-0.5B`. **Scale check:** `Qwen/Qwen2.5-1.5B` (same Qwen2
  block layout, different geometry), **out of the thesis matrix** (adviser, 2026-12-13): registered and
  buildable, no matrix runs; a scaling claim only at one budget and one seed. Both are registered in `contract.KNOWN_DIMS`; the counted-MAC
  arithmetic is per-geometry and nothing defaults to one model. Load in bf16; do decompositions in
  float32 (float64 if Cholesky is unstable).
- Geometry (hidden / MLP / layers / q heads / kv heads / head_dim): 0.5B 896 / 4864 / 24 / 14 / 2 /
  64; 1.5B 1536 / 8960 / 28 / 12 / 2 / 128. `model.dims` in a config declares the geometry and is
  checked against the checkpoint when the model loads; the database manifest records it and the
  search reads it from there.
- **Counted MACs are linear projections per processed token** — a defined accounting
  metric, not a complete inference-cost measurement. Included: q, k, v, o, gate, up, down, and
  `lm_head`. Excluded: the embedding lookup, the attention score product `QK^T`, the
  attention-weighted value product, normalization, activations, softmax, RoPE, residual adds and
  other elementwise operations. Per layer, 0.5B: q 802,816; k 114,688; v 114,688; o 802,816;
  gate/up/down 4,358,144 each (MLP block 13,074,432; attention block 1,835,008). Per token, 0.5B:
  24 layers 357,826,560; `lm_head` 136,134,656; whole model 493,961,216 (target blocks = 72.44%).
  Per token, 1.5B: 28 layers 1,310,195,712; `lm_head` 233,373,696; whole model 1,543,569,408
  (target blocks = 84.88%).
- Constraint: total actual counted MACs <= target. Enforce on **actual** MACs (round toward more
  compression or repair), never on nominal levels. Report reduction both for the searched
  modules and for the whole model; `lm_head` **is** included in the whole-model count.
- Budgets: 10%, 20%, 30% of whole-model counted MACs. There is no 40% budget: it was dropped on
  2026-12-13 (C69) because reaching it at 0.5B consumes ~86% of the MLP ladder depth and pins
  attention at its floor, i.e. it leaves almost no allocation freedom for the search.
  `lm_head` is fixed, so a whole-model target implies a larger target-block reduction, and the
  conversion depends on the geometry (`lm_head` is 27.56% of 0.5B, 15.12% of 1.5B):

  | whole-model target | target-block reduction, 0.5B | 1.5B |
  |---|---|---|
  | 10% | 13.80% | 11.78% |
  | 20% | 27.61% | 23.56% |
  | 30% | 41.41% | 35.34% |

  A "same 20% budget" comparison across the two models is therefore **not** the same block-level
  compression; state the model when quoting a budget.
- The ladder is rule-derived, not hand-tuned (F6, 2026-12-13; C61–C66): MLP step
  `Δ = round32(0.10·I)` = 480 / 896, seven steps, deepest rung = the largest multiple of Δ that
  keeps ≥ 30% of `intermediate` (3360 / 6272, keeping 1504 / 2688). No remainder rung, and
  `min_kept_channels` is *derived* (`I − deepest rung`), never a second opinion. The 30% floor is
  a constraint on the search space, not a measured quality threshold. Attention removes one query
  head per rung down to `min_kept_heads = kv_heads` (2 at both models, i.e. one head per KV group;
  12 removable at 0.5B, 10 at 1.5B). Both rules are enforced in `config.py` validation, so a
  non-uniform step or a floor that disagrees with its ladder is a config error rather than a
  convention.
- A new model needs, in this order: its geometry registered in `contract.KNOWN_DIMS`, its own
  ladder in a config (MLP rungs spaced for its `intermediate`, attention rungs for its head
  count), and for a different architecture family an adapter (SmolLM-1.7B is not implemented).

### Operators (choice is per block: attention block or MLP block)
- **A: OBS structured pruning.** Covariance H = X X^T from a calibration pass, damped by 1% of
  the mean diagonal. Closed-form compensation: delta = -W_M (Hinv_MM)^-1 Hinv_M,:.
  - MLP: remove intermediate channels in multiples of 32 (down_proj columns AND the matching
    gate/up rows; credit MACs for all three matrices).
  - Attention: remove whole heads (64 columns of o_proj AND the matching q rows). K/V are
    never pruned (GQA, as in DarwinLM). One head = 6.25% of the attention block's MACs.
  - Head selection uses the true group saliency tr(W_g (Hinv_gg)^-1 W_g^T), not a sum of
    channel costs. Never prune the hidden-dimension inputs of q_proj.
- **B: whitened SVD (SVD-LLM style, whitening only, NO LoRA update).** Cholesky H_d = S S^T,
  SVD of W S, keep rank r, W' = A B. The source method stores the balanced form
  A = U_r Sigma_r^1/2, B = Sigma_r^1/2 V_r^T S^-1; this build stores A = U_r Sigma_r,
  B = V_r^T S^-1, which reconstructs the same matrix at every rank (the split is a
  storage convention, C52).
  One stored SVD serves every rank (slice). Rank from MAC fraction f: r = int((1-f) m n / (m+n)).
  Scope: q/o (attention) and gate/up/down (MLP) with ONE shared compression fraction per rung;
  k/v excluded.
- **C: dense.** Sequential prune-then-SVD is a secondary extension, added only if a one-day
  spectrum-decay test passes a pre-set threshold.
- Curvature: **local** (G = I) for both operators so their errors are comparable. KFAC-style
  loss-aware curvature (OBD-LLM, LLM Surgeon, SVD-Surgeon) is an extension/ablation only.

### Database
- Built offline, training-free. Entries for both operators sit on the same MAC ladder with
  block-specific step sizes (MLP rungs of roughly 10%, attention rungs of one head). Each entry
  stores its actual counted MACs. The local reconstruction error is a **diagnostic**, not part of
  the entry record: it is measured separately (`block_errors.json`) on the first 16 windows of the
  covariance split (8,192 tokens), it is **in-sample** with respect to the covariance that built
  the candidate, and no rule, objective or ranking may read it (audit H1, probe 22, probe 24).
- The retired analytic proxy (an H-weighted average of per-matrix residuals) is not computed and
  not stored; nor is the second covariance pass that existed only to score it.
- Pruning stores the updated output matrix + kept indices per level. SVD factors are stored once
  per matrix. Level 0 is the dense model (no copy).

### Search
- (1+lambda) evolutionary search, initial parent = the best of three random feasible allocations
  by screening fitness (E10; no proxy-steered start), elitism.
- Mutations: level switch (raise one module, lower another; budget-neutral; swaps only within a block type),
  cross-type move (one rung up in one block type and one rung down in the other; the band repair absorbs the
  remainder, and a child is kept only if the type's MAC total actually changed — E11, closed 2026-12-12), and
  operator switch at the same rung. The attention/MLP split is therefore a **searched quantity**: every run
  reports `per_type`, `init_per_type` and `attention_share_shift`, and prose must quote that column rather
  than assert "jointly allocates" on its own.
- Fitness: KL divergence to the dense model on a small held-out set. **No backprop, no
  fine-tuning in the loop** (DarwinLM's training-aware selection is out of scope).
- Defaults: lambda = 16, 200 generations (reduce to 8 / ~100 if needed). >= 3 seeds.

### Baselines and evaluation
- All baselines are restrictions of the SAME database with the same search budget, population,
  generations, and seeds: prune-only, SVD-only (same scope as the hybrid's SVD), fixed
  attention-SVD/MLP-prune rule (operators pinned, rungs searched — the `fixed_operator` arm,
  2026-12-20), uniform allocation (static all-OBS and all-SVD), random search (searching, same
  evaluation budget, no selection). That list is the whole
  comparator set (C70). A dynamic-programming allocation on summed local errors was considered and
  **withdrawn** (B09, 2026-12-13): it is outside the research question, and an additive allocator
  would need its own validation of the 8 K-token local-error ranking. Do not add it back without a
  re-proposal, and do not treat uniform allocation as its substitute.
- Published methods are reference points, not reimplementations.
- Metrics: KL, WikiText-2 perplexity on test windows, zero-shot ARC-e/c, PIQA, HellaSwag,
  WinoGrande (MMLU optional), parameter count, measured latency. Report mean and spread over
  seeds. Report optional LoRA recovery separately (before and after).
- Ablations (optional): OBS compensation vs. plain removal; does the search rediscover the fixed rule; sequential extension.

## Working rules for agents
1. **Separate data.** There are exactly three splits: covariance calibration (`cov`), search-fitness
   (`fitness`), and held-out test (`test`), mutually disjoint, with `test` drawn from the held-out
   stream. Local reconstruction errors are measured on the first 16 `cov` windows and are therefore
   **in-sample**: report them as diagnostics only, never as validation and never as an objective.
   Never headline a KL measured on the set the search optimized; report test perplexity and
   test KL (same context length for both).
2. **Evaluate attention through the HF forward path** (biases and RoPE included), restoring the
   original query→KV identity explicitly for uneven retained head sets — HF's `repeat_kv` cannot express
   a pruned head set such as `[3, 10]` under GQA (adviser-accepted, 2026-12-13). Reuse the HF primitives
   (RoPE, eager attention, the cache API) rather than re-implementing them, and reproduce the dense block
   output bitwise as the sanity check.
3. **Same scope everywhere.** Baselines must not get a wider or narrower operator scope than
   the hybrid.
4. **Test the math.** Keep unit tests for: whitened-SVD error equals the discarded singular
   values; OBS joint update equals the least-squares refit of kept columns; removing gate/up
   rows equals zeroing the down_proj columns; head removal equals zeroing o_proj columns;
   MAC accounting (block and whole model).
5. **Resource limits.** Peak VRAM <= 8 GB. Chunk logits (vocab about 152k), cache teacher
   outputs, avoid recomputing unchanged prefixes.
6. **Reproducibility.** Every run writes a JSON with config, seed, budget, realised MACs,
   best allocation, history, and test metrics. No hidden global state in notebooks.
7. **Honesty.** Never invent or round up results. Mark unverified claims. Do not change the
   design contract silently; propose changes with the evidence for them.

## Alignment status (alignment-v2 branch)
The per-linear prototype deviations listed in earlier revisions are closed in code (see
`docs/vault/deviation_map.md` and `HANDOFF.md`):

- 48 block units (attention q+o, MLP gate+up+down), not per-linear modules.
- MLP group OBS credits gate/up/down jointly; attention OBS removes whole query heads with an
  explicit original query-to-KV map (D1 selected direction).
- SVD covers q/o and gate/up/down; k/v stay dense; ranks are solved from the prune rungs.
- Architecture-aware ladders; actual-MAC whole-model budget with `lm_head` and a two-sided band.
- Independent same-rung operator mutation plus the cross-type budget move with its split reporting (E11,
  closed 2026-12-12); three separated splits (calibration/fitness/test — the diagnostic split was
  retired on 2026-12-13, local errors are in-sample on `cov`); test KL and PPL streamed on the same
  windows.
- Baselines (prune-only, SVD-only, fixed rule = searched fixed-operator, uniform pair, random) and a
  multi-seed grid runner are present.
- Model geometry is an input, not a constant: `contract.KNOWN_DIMS` registers 0.5B and 1.5B,
  `model.dims` is part of `build_hash`, and every budget/ladder/SVD-rank conversion takes the
  geometry explicitly (there is no default). SmolLM-1.7B still needs an adapter.

## Current status (alignment-v2, partially verified)
- Real-checkpoint D1 gates pass on the installed Transformers/HF Qwen2 path: dense round trip,
  uneven-head equivalence against zeroed `o` columns, mapping integrity, MAC equivalence, and
  KV-cache equivalence. Adviser approval is still required if the real-HF-forward rule is read as
  requiring the unmodified stock forward method.
- A smoke database (`configs/qwen05_smoke.json`, 48 blocks, 2 rungs) built in ~313 s at 1.85 GB;
  the full probe database (`configs/qwen05_probe.json`) built in ~455 s at 3.95 GB. Search,
  baselines, the grid runner, streamed test evaluation, and the profiler ran end to end.
  Databases built before the geometry change are stale (the build hash now covers `model.dims`):
  rebuild the smoke database once before running the slow tests.
- 1.5B build path verified end to end on `configs/qwen15_smoke.json`; covariance collection is
  chunked (`build.calibration.cov_chunk_layers`) because one Gram matrix per layer would be ~9 GB
  for 8960-wide MLPs. A 1.5B probe database is ~15–17 GB, so disk, not VRAM, is the binding limit.
- 10-generation certification (λ=16): 0.925 s/eval median, predicted 200-generation search
  ~0.82 h, peak VRAM 5.73 GB, disk 3.95 GB (`outputs/runtime/profile_10gen.json`).
- E11/F1 landed 2026-12-12: the mutation set moves counted MACs between attention and MLP, and every result
  JSON reports the split as searched (`per_type`, `init_per_type`, `attention_share_shift`). Evidence:
  `docs/audit/probes/probe_20_cross_type_split.py`. `search_hash` changed (new `search.p_cross_type`), so
  runs recorded earlier — including both arms of experiment 6.1 — have a constant split by construction.
- The full 144–240 h grid has not been run. A 20-generation, 1-seed probe at 20% shows the D9
  proxy prior starts all-SVD at KL 2.865 and reaches 1.327, while a fixed-rule start begins at
  0.567 and reaches 0.493; `search.uniform_operator_rule` isolates this choice.
- Deferred by the plan: zero-shot benchmarks, LoRA recovery, compensation ablation, sequential
  prune-then-SVD, deployed inference latency, and other architectures.

### F6 applied 2026-12-13 (ladder values now match the methodology)
- `configs/*_probe.json` and the smoke configs carry the seven-step ladder (`Δ` 480 / 896,
  deepest 3360 / 6272), the derived `min_kept_channels` (1504 / 2688), and
  `min_kept_heads = kv_heads = 2`. `search.targets` is 10/20/30 %; `conditional_targets` is gone
  (C69, 40 % dropped). Predicted payloads: 0.5B 3.79 GB, 1.5B 13.47 GB.
- Envelopes recomputed from the built ladders: **50.57 % (0.5B)** and **59.56 % (1.5B)**
  whole-model — `max_whole_reduction` is a *whole-model* fraction, not a block-level one.
- Every database built before this point is stale (the ladder is inside `build_hash`): rebuild
  0.5B (~16 min) and 1.5B (~27 min) before any run whose numbers are quoted.
- C65 (one head per rung) and C67 (SVD ranks solved from the prune rungs) are unchanged. C68 is
  applied: `contract.require_exact_attention_pairing` is called at the start of
  `database.build_database`, so a geometry with `q_heads·head_dim != hidden` is refused before any
  block is built instead of silently degrading to approximate pairing. Both registered geometries
  remain exact (delta 0 at every attention rung); no rebuild or hash change follows from the check.
