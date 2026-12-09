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
- Model: `Qwen/Qwen2.5-0.5B` (24 layers, hidden 896, MLP 4864, 14 query heads, 2 KV heads,
  head_dim 64). Load in bf16; do decompositions in float32 (float64 if Cholesky is unstable).
- **Counted MACs are locked to linear projections per processed token** — a defined accounting
  metric, not a complete inference-cost measurement. Included: q, k, v, o, gate, up, down, and
  `lm_head`. Excluded: the embedding lookup, the attention score product `QK^T`, the
  attention-weighted value product, normalization, activations, softmax, RoPE, residual adds and
  other elementwise operations. Per layer: q 802,816; k 114,688; v 114,688; o 802,816;
  gate/up/down 4,358,144 each (MLP block 13,074,432; attention block 1,835,008). Per token:
  24 layers 357,826,560; `lm_head` 136,134,656; whole model 493,961,216 (target blocks = 72.44%).
- Constraint: total actual counted MACs <= target. Enforce on **actual** MACs (round toward more
  compression or repair), never on nominal levels. Report reduction both for the searched
  modules and for the whole model; `lm_head` **is** included in the whole-model count.
- Budgets: 10%, 20%, 30% of whole-model counted MACs (40% only if realistic without recovery).
  Because `lm_head` is fixed at 27.56%, a whole-model target implies a larger target-block
  reduction: 13.80%, 27.61%, 41.41%, 55.22%.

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
  SVD of W S, keep rank r, W' = A B with A = U_r Sigma_r^1/2, B = Sigma_r^1/2 V_r^T S^-1.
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
  stores its actual MACs and its local reconstruction error.
- Pruning stores the updated output matrix + kept indices per level. SVD factors are stored once
  per matrix. Level 0 is the dense model (no copy).

### Search
- (1+lambda) evolutionary search, uniform initial parent, elitism.
- Mutations: level switch (raise one module, lower another; budget-neutral; swaps only within
  a block type) and operator switch at the same rung.
- Fitness: KL divergence to the dense model on a small held-out set. **No backprop, no
  fine-tuning in the loop** (DarwinLM's training-aware selection is out of scope).
- Defaults: lambda = 16, 200 generations (reduce to 8 / ~100 if needed). >= 3 seeds.

### Baselines and evaluation
- All baselines are restrictions of the SAME database with the same search budget, population,
  generations, and seeds: prune-only, SVD-only (same scope as the hybrid's SVD), fixed
  attention-SVD/MLP-prune rule, uniform allocation, random search. Recommended extra:
  dynamic-programming allocation on summed local errors.
- Published methods are reference points, not reimplementations.
- Metrics: KL, WikiText-2 perplexity on test windows, zero-shot ARC-e/c, PIQA, HellaSwag,
  WinoGrande (MMLU optional), parameter count, measured latency. Report mean and spread over
  seeds. Report optional LoRA recovery separately (before and after).
- Ablations (optional): OBS compensation vs. plain removal; does the search rediscover the fixed rule; sequential extension.

## Working rules for agents
1. **Separate data.** Covariance data, search-fitness data, and final test data must differ.
   Never headline a KL measured on the set the search optimized; report test perplexity and
   test KL (same context length for both).
2. **Evaluate attention through the real HF forward** (biases and RoPE included), not a
   re-implementation. First reproduce the dense block output as a sanity check.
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

## Known deviations in the current code (fix to match the contract)
- Modules are per-linear (down_proj, o_proj, q_proj), not block-coupled.
- MLP pruning is not credited for gate/up savings; q_proj/o_proj "prune" is single-matrix
  input-column pruning, not head removal.
- SVD scope covers only o_proj/down_proj, with no SVD entries for q_proj.
- The 5% level grid is not head-aligned (attention needs one-head rungs).
- The budget covers only the searched modules (about 40% of layer MACs).
- Operator changes happen only together with level changes.
- KL is evaluated on the set the search optimized.
- The unique-evaluation counter in the log looks glitched (one jump).

## Current status (first end-to-end run, unverified code)
- Layer-local MLP tests (layers 0, 11, 23): OBS beat whitened SVD at every fraction (1.7 to 3.3x
  lower error); compensation beat plain removal (1.3 to 2.4x). Attention comparison needs a
  rerun with the real forward.
- First search (30% of q/o/down_proj MACs, about 12% of layer linear MACs): KL 0.357 (uniform)
  to 0.229 (search); test perplexity 21.11 to 19.56 vs. dense 16.52. About 3.6 h per run.
- Open: prune-only/SVD-only/random searches, multiple seeds and budgets, attention results.
