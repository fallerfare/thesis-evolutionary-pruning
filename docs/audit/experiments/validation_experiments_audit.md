# Validation experiments audit (Part VI) — working document

**Date:** 2026-12-12 · **Branch:** `1.5b` · **Commit:** `fcf6f10` (+ uncommitted probe additions listed in §VII)
**Model:** `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987`
**Parent audit:** [`docs/audit/methodology/sampling_and_evaluation_audit_2026-12-12.md`](../methodology/sampling_and_evaluation_audit_2026-12-12.md) §6 (Part VI)
**Scope:** execute the five validation experiments proposed in Part VI, record what was measured, and
decide which methodological recommendations the evidence supports. No methodology was changed to
make a result look successful; `AGENTS.md` and `CONTRACT.md` are unchanged.

**Claim tags** (same convention as the parent audit): **[code]** read in the repository at
`path:line` · **[measured]** produced by a probe in this session on the real checkpoint, raw JSON in
`docs/audit/probes/out/` · **[calc]** arithmetic on measured numbers, method stated · **[doc]**
stated in `CONTRACT.md` / `AGENTS.md` / the Chapter 3 draft · **[deduced]** inference from a stated
mechanism · **[unverified]** not measured.

**Superseded in part (2026-12-13):** the diagnostic (`diag`) split these probes used, and the analytic
`proxy_error` they compared against, were retired (C80, B09). The measurements below stand as records of
the fourth-split protocol; probe blocks indexed off that layout (e.g. `perm[336:464]`) are not
reproducible on the rebuilt three-split database.

**State of this document:** live. 6.1, 6.2, 6.3 and 6.5 are complete and §VIII carries the
freeze-gate resolutions they support. 6.4 (paired bootstrap) is deferred with a regeneration spec:
its data does not exist and it feeds no gate.

---

## I. Executive summary

| # | Experiment | Status | One-line result |
|---|---|---|---|
| 6.1 | Staged evolutionary fitness evaluation | **Complete** | 30.5 % of final-stage decisions differ from the 8 K rule; the staged finalist is better on a held-out 65,536-token block by +0.0137 nats/token (95 % CI +0.0108…+0.0165) at 3.77× the wall clock |
| 6.2 | Calibration stability at 256 windows | **Complete** | The 1 % Frobenius rule is not met at 256 windows anywhere (1.4–7.7 %); the proposed <3 % reconstruction-error rule holds in 11 of 12 measured spaces at 128→256 but **fails for layer-23 `o_proj` whitening (7.0 %)**, which still fails at 512 windows (4.4 %) |
| 6.3 | Test protocol and bias | **Complete** | The 40×512 prefix is 6.8 % of the stream: PPL understated by 4–8 % for every configuration, but the KL bias changes sign with the allocation (+6.4 % fixed-rule, −0.8 % searched) so no constant correction exists; the stream also widens the arm gap by 17–27 % |
| 6.4 | Paired bootstrap and statistical uncertainty | **Deferred** | Not run: no per-window vectors and no 3-seed pilot exist, and two of the five baseline arms have no stored run. It answers a Chapter 4 reporting question, not an open gate; it becomes a post-grid analysis once the grid persists per-window KL |
| 6.5 | Calibration window-length comparison | **Complete** | Window length is not immaterial (residuals 2.8–15.5 % apart, 18–29 % of MLP groups change) but not more stable either; keep 128 × 512, report 32 × 2,048 as the sensitivity arm |

**Findings from 6.1.**

1. **The fitness budget changes the answer, not just its rank.** With the same seed, initial
   chromosome, database, budget and mutation stream, the staged schedule ends on a different
   allocation in **24 of 48 blocks** (8 operator changes), and **30.5 % of its final-stage decisions
   differ from what the 8,192-token rule would have taken** on the same candidate pair. The candidate
   that wins the 16-way 8 K screening loses at higher fidelity in 35.5 % of generations.
2. **The staged finalist is better on held-out data.** On a 65,536-token block neither arm selected
   on, KL 0.36981 vs 0.38352 nats/token, paired difference **+0.01371 (95 % CI +0.01081…+0.01646)**;
   the test split agrees in direction and resolves it loosely (+0.01121 KL, paired 95 % CI
   [+0.0045, +0.0171] — corrected by 6.3, which measured the interval rather than assuming it).
3. **Scoring the arms at the screening fidelity would have reversed the ranking** (flat 0.38372 vs
   staged 0.38487 at 8 K; staged better at 32 K and 64 K). The staged arm's 64 K number is in-sample
   and is *not* quoted as quality.
4. **Cost:** 0.82 h → 3.08 h for 200 generations (3.77×; 31 % more unique evaluations), against ≈12 h
   for a flat 65,536-token search at the same fidelity. Peak VRAM 5.3 GB, working set 10.9 GB.
5. **One seed.** The interval above is over windows for one pair of finalists; the methodology claim
   needs the multi-seed grid before it is written into the contract.

**Findings from 6.5.**

1. **Window length changes the calibration statistics.** At matched 65,536 tokens the 2,048-token arm
   (32 windows) gives SVD residuals 2.8–15.5 % lower than the 512-token arm (128 windows) — always
   downward, largest for the o-projection spaces — and selects a different MLP group set in 18–29 % of
   groups. Head selection is unchanged.
2. **Longer windows are not more stable.** The within-configuration doubling drift is mixed (0.29–9.45 %
   at 2,048 vs 1.20–7.52 % at 512) and *worse* for `L23.o_input`, the one space that already fails the
   3 % criterion.
3. **Keep 512.** Four times the window coverage per token, less bad where it matters, and the field's
   2,048 comes from model context rather than statistics. The 32 × 2,048 arm becomes the matched-token
   sensitivity check. **512 is no longer an untested choice.**

**Findings from 6.3.**

1. **The protocol is biased, but not by a constant.** Coverage bias at fixed context is +3.9 % to
   +8.2 % PPL for every configuration (the prefix always understates perplexity), while the KL bias
   flips sign: **+6.4 % for the fixed-rule allocation, −0.8 % and −0.2 % for the two searched ones**. A
   fixed KL offset is therefore impossible; the stream has to be evaluated. The parent audit's
   "−0.03 KL" was a property of the one allocation it measured.
2. **The prefix understates the arm difference.** staged − flat grows 0.01121 (prefix) → 0.01325
   (stream@512) → 0.01527 (stream@2,048), 17–27 % larger than the number the thesis would report, and
   consistent with 6.1's independent held-out block (0.01371).
3. **Resolution is better than §6.1 claimed, and the correction matters.** Paired over windows, even
   the current protocol excludes zero ([+0.00453, +0.01706], P = 0.999) — the marginal SE on this
   allocation is 0.0070, not the 0.0127 quoted for a different allocation. The stream narrows the
   interval 3.7× ([+0.01197, +0.01450]) and makes the claim comfortable.
4. **Context dominates the absolute number.** 512 → 2,048 tokens at identical coverage moves PPL by
   −21…−24 % uniformly across configurations: the ranking is preserved, the absolute value is not
   comparable without stating the context. Dense 13.076 at 2,048 is the only figure here that sits
   beside published Qwen2.5-0.5B WikiText-2 numbers.
5. **The config weld is now broken in code** (`build.calibration.test_seq_len`, default `seq_len`, used
   for the test windows and the context cap), with a test asserting that a 2,048-token test is rejected
   until the split is built at that length and that the key changes `build_hash`. Enabling it for real
   needs one database rebuild — fold it into F6's pending rebuild rather than doing two.



**Findings from 6.2.**

1. **256 windows does not satisfy the 1 % covariance-convergence rule, and no affordable sample
   will.** The measured relative Frobenius change on the 128→256 doubling is 1.39–7.66 % across the
   twelve measured module/space pairs; a local geometric extrapolation puts the 1 % point at
   0.17–4.0 M tokens and the parent audit's four-point fit at 0.2–13.0 M **[measured/calc]**. The
   rule is uninformative: at 512 windows the drift is still 0.79–5.91 %.
2. **The proposed <3 % reconstruction-error criterion is met at 256 windows in 11 of 12 measured
   spaces** (0.19–2.33 % on the 128→256 doubling), at roughly half the drift seen on 64→128
   (1.20–2.84 %). The exception is **`L23.o_input`, the activation space that whitens `o_proj` in
   layer 23: 7.53 % on 64→128 and 7.03 % on 128→256**, falling only to 4.36 % at 256→512. Its
   absolute residual is small (0.069 at 256 windows, fourth smallest of the nine spaces that have a
   residual, against 0.204 for the worst MLP space), so the failure is in the *relative* form of the
   criterion, not in a large error **[measured]**.
3. **OBS *selection* is not stable and cannot be used as an acceptance criterion.** Attention head
   selection is exactly stable at every doubling (3 of 14 heads, three-layer sample, Jaccard 1.000
   from 8 windows up). MLP group selection is not: 4 of 30 removed groups change between 128 and 256
   windows at layer 0, 2 at layer 23, and the churn does **not** die out — at 256→512 layer 11
   changes 4 groups after changing none on the previous doubling. What is stable is the *effect*:
   the saliency captured by the selected set moves by ≤0.12 pp (at 256) and ≤0.23 pp (at 512) of the
   total **[measured]**. This is the distinction the brief asked to keep: stable error, unstable set.
4. **Conditioning is not the failure mode.** Cholesky succeeded for all 72 module/checkpoint
   combinations in the main run and 24/24 in the 512-window supplement (float64, 1 % diagonal
   damping), and cond(H) is flat or falling with more windows (3.0e3–4.0e4) **[measured]**. The
   drift in (2) is statistical, not numerical.
5. **Cost of the change is small.** Covariance collection for 3 layers measured 4.8 s at 128
   windows, 9.3 s at 256 and 18.5 s at 512; the full six-checkpoint probe (12 spaces, SVDs included)
   ran in 103 s wall **[measured]**.

**Methodological decisions this evidence supports** (not yet approved — see §V): raise the calibration
sample to 256 × 512 tokens; replace the 1 % Frobenius stopping rule with a reconstruction-error rule;
**stop describing MLP OBS group selection as converged**, since it is not; and replace the flat 8,192-token
selection budget with the staged schedule, whose disjoint finalist block measured a 0.0137 nats/token
held-out gain at 3.8× the wall clock. Outstanding before freeze: a ≥3-seed confirmation of 6.1 (the
single-seed effect is significant over windows but not over search seeds), and resolution of the
`L23.o_input` exception — either report it as a per-space exception (recommended, §VIII) or widen the
criterion's tolerance/units, which needs adviser sign-off. 6.3 and 6.5 are complete: 6.3 retired the
prefix protocol and 6.5 kept 512-token calibration. 6.4 is **deferred** — its per-window data was never
persisted, two of the five baseline arms have no stored run, and a bootstrap over test windows cannot
substitute for the seed spread the grid will produce.

---

## II. Experimental environment

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B`, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, bf16 checkpoint, float64 decompositions |
| Geometry | hidden 896 / intermediate 4864 / 24 layers / 14 q heads / 2 kv heads / head_dim 64 (`model.dims` in the config) |
| GPU | NVIDIA GeForce RTX 4060, 8,188 MiB, driver 610.88 |
| System RAM | 31.9 GB total (12.7 GB free at run time) |
| Disk | 31 GB free of 931 GB on `C:` |
| Python | 3.14.6 |
| PyTorch | 2.15.0+cu132 (CUDA 13.2, cuDNN 9.26.0) |
| Transformers | 5.23.0 |
| datasets / tokenizers / safetensors / huggingface_hub | 5.2.0 / 0.23.3 / 0.8.0 / 2.4.0 |
| numpy | 2.5.5 |
| pytest | 9.2.0 |
| Calibration source | `wikitext2` (`wikitext-2-raw-v1`), joined with blank lines, no filtering, Qwen tokenizer, `add_special_tokens=False` |
| Split construction | `qwen.load_splits`: one permutation of the 512-token train windows with `split_seed 0`; `cov = perm[:n_cov]`, `diag`, `fitness` follow; `test` is `np.arange(n_test)` of the test stream |
| Configs | `configs/qwen05_probe.json` (unchanged); probe-private copies in `docs/audit/probes/out/` |
| Seeds | `torch.manual_seed(0)`, `numpy` seed 0, `build.calibration.split_seed 0` |
| Git state | `1.5b` @ `fcf6f10`, clean except the new probe files in §VII (no tracked file modified) |

---

## III. Experiment results

### 6.1 — Staged evolutionary fitness evaluation

**Status: complete** (flat-8K baseline and staged arm, both 200 generations, 2026-12-12 18:33–22:5x).

#### 1. Objective

Determine whether a multi-fidelity fitness schedule (8,192 → 32,768 → 65,536 tokens, population
16 → 4 → 1) changes the *result* of the 200-generation hybrid search — final allocation, realised
MACs, held-out test KL and WikiText-2 perplexity — relative to the current single-fidelity search at
8,192 tokens, at the same seed, initial chromosome, database, budget and mutation stream.

#### 2. Hypothesis

**H6.1a.** Staging changes which allocation the search ends on, because the near-tied decisions that
dominate the endgame are resolved at higher fidelity (probe 18: sign accuracy 0.80 at 8 K vs 1.00 at
64 K for a one-rung move).
**H6.1b.** The staged finalist has no worse held-out test KL than the flat finalist at equal realised
MACs.
**H6.1c.** The quality gain, if any, is not free: staged costs more wall-clock per generation than
flat-8K and less than a flat 64 K search.

A better rank correlation on a fixed population would **not** be evidence for any of these; only a
different final allocation or a better held-out number counts.

#### 3. Experimental setup

| Item | Flat arm | Staged arm |
|---|---|---|
| Search code | `algorithm.evolve` (unchanged, production path) | `algorithm.evolve_staged` (new, one entry per stage) |
| Fitness | `KLFitness` cached, 32 windows × 256 = 8,192 tokens | stage 1 identical; stage 2 = 64 × 512 = 32,768; stage 3 = 128 × 512 = 65,536 |
| Survivors | — (best kid of 16 replaces the parent) | 16 → 4 → 1; the finalist and the parent are compared at 65,536 tokens |
| Database / config / target | `qwen05_probe_v2`, `configs/qwen05_probe.json`, whole-model 20 % | same |
| Population / generations / seed | λ = 16, 200, seed 0 | same |
| Init | `init_mode: random`, 3 restarts, `default_rng([0, 0x1F17])`, scored at 8,192 tokens | **identical** (same rng, same scoring stage) |
| Mutation | `problem.mutate`, Poisson(2) level swaps + operator switch at p = 0.3 | same call, same rng stream |
| Accept rule | `kid_fitness <= parent_fitness` | same rule, evaluated at the final stage |

**Baseline validity — the original run cannot be reused.** `outputs/results/` holds two 200-generation
0.5B hybrid runs, but neither is a valid comparison baseline for this experiment:

| artefact | target | build_hash | why it cannot be the baseline |
|---|---|---|---|
| `hybrid_t010_s0.json` | 10 % | `9a4d0c9e…` | different budget, and the database recorded there is not the current `qwen05_probe_v2` (`5f62dc21…`) |
| `hybrid_t030_s0.json` | 30 % | `9a4d0c9e…` | same two problems |
| `probe20_20gen_hybrid.json` | 20 % | `5f62dc21…` | 20 generations, λ = 8, and it predates the randomised initialisation (`init`/`init_restarts` absent from its JSON) |

There is **no** 200-generation, 20 %, seed-0 flat-8K run on the current database with the current
initialisation. The flat arm is therefore run fresh through the unchanged `algorithm.evolve` path, in
the same session, so the two arms differ only in the fitness schedule **[code + measured]**. This is
cheaper and more honest than reusing a run that differs in database build, budget or init.

**Data separation** (the point this experiment depends on):

| Role | Windows | Tokens | Provenance |
|---|---|---|---|
| Covariance | `perm[0:128]` | 65,536 | database build (unchanged) |
| `diag` (proxy errors, operator prior) | `perm[128:144]` | 8,192 | database build (unchanged) |
| Fitness block A (screening) | `perm[144:208]` | 32,768 | the database's stored fitness split — verified tensor-equal before the run |
| Fitness block A, stage 1 slice | first 32 windows × 256 tokens | 8,192 | the current production sample |
| Fitness block B (finalist) | `perm[208:336]` | 65,536 | appended to the split for this experiment; verified disjoint from A, `cov`, `diag` |
| Test | test stream, first 40 windows | 20,440 | untouched by the search (protocol 6.3 will replace it) |

The runner rebuilds the split with `n_fitness = 192` (the project config keeps 64, so `build_hash`
and the database manifest are untouched), asserts the first 64 fitness windows are tensor-equal to the
stored ones, asserts the test split is unchanged, and refuses to run if block B overlaps `cov`,
`diag` or block A. **The test split never enters the search.**

#### 4. Configuration and parameters

```
--config configs/qwen05_probe.json      --db outputs/databases/qwen05_probe_v2
--target 0.2 --seed 0                   --generations 200 --lam 16      (config defaults)
--schedule 8192,32768,65536             --survivors 4,1                 (staged arm)
--n-fitness 192                         --chunk-tokens 16384            (streamed reference chunk)
group: budget_band_delta 0.005 · p_op_switch 0.3 · patience 40 · allocation_repair true
       uniform_operator_rule proxy · init random, init_restarts 3
```

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set for both arms (allocator behaviour only; it
does not change any number).

#### 5. Procedure

1. Load the checkpoint, database and splits; verify block A and the test split against the stored
   calibration; build the three stage tensors.
2. Draw the initial chromosome once (`default_rng([0, 0x1F17])`, 3 random restarts scored at
   8,192 tokens) and record its key. Both arms use this exact chromosome.
3. Flat arm: `algorithm.evolve(problem, f_8k, generations=200, lam=16, seed=0, initial=init)`.
4. Staged arm: `algorithm.evolve_staged(problem, [f_8k, f_32k, f_64k], [4, 1], …)` — every offspring
   is screened at 8,192 tokens, the best 4 are re-evaluated at 32,768, the best of those is
   re-evaluated at 65,536 against the parent (whose 65,536 value is cached across generations), and
   the parent is replaced only if the finalist's 65,536-token fitness is ≤ the parent's.
5. Per generation, the staged arm records the stage-by-stage ranking (candidate sets, kept indices,
   best value), the finalist, the accept decision, and the same pair's 8,192-token values — so the
   record shows, generation by generation, whether a flat 8K search would have decided differently.
6. Both arms are finally scored on **all three fidelities** (so the two histories, which are different
   metrics, can be compared on common numbers) and on the existing 40 × 512 test protocol.
7. Checkpoints every 10 generations (`status: running`) so a crash does not lose the run.

**Implementation changes** (recorded here because they are the experiment's apparatus; nothing in the
contract, the database or the configurations changed):

| File | Change |
|---|---|
| `src/evohybrid/algorithm.py` | new `evolve_staged(problem, stages, survivors, …)`; `evolve` untouched. One-stage schedule is asserted bit-identical to `evolve` by a unit test |
| `src/evohybrid/adapters/qwen.py` | `KLFitness(..., cache=False, chunk_tokens=…)`: streams the dense reference in chunks instead of caching it (19.9 GB at 65,536 tokens); `log_softmax(..., dtype=float32)` instead of `logits.float()` — mathematically the same, 3.4× faster at this vocab size |
| `src/evohybrid/staged_run.py` | the experiment runner (one arm per invocation; verifies block separation; writes the full record) |
| `tests/test_staged_search.py` | 4 tests: one-stage ≡ flat, survivor counts, monotone history/accept agreement, bad survivor list |

#### 6. Raw results

**Table 6.1.1 — headline comparison.** Both arms: seed 0, λ = 16, 200 generations, whole-model target
20 %, identical initial chromosome (`0500000002…`, 8,192-token fitness 1.327119), same database and
band.

| quantity | flat-8K | staged | note |
|---|---:|---:|---|
| whole-model reduction | 0.2023 | 0.2023 | both inside the 0.5 pp band |
| target-block reduction | 0.2792 | 0.2792 | |
| counted MACs / token | 394,045,824 | 394,039,296 | staged 6,528 fewer (0.0017 %) |
| **test KL (40 × 512)** | **0.37405** | **0.36284** | difference 0.0112, staged better |
| **test PPL (40 × 512)** | **22.613** | **22.372** | dense PPL 16.529 on the same windows |
| operator mix (dense / prune / svd) | 8 / 21 / 19 | 9 / 18 / 21 | |
| search wall-clock | 2,938 s (0.82 h) | 11,083 s (3.08 h) | 3.77× |
| median s/eval (all stages) | 0.91 | 0.93 | 16 of 21 evals/generation are the cheap screen |
| unique evaluations | 3,189 | 4,191 | 1.31× |
| initial → final fitness (own metric) | 1.32712 → 0.38372 | 1.28238 → 0.36470 | different metrics — not comparable directly |
| improving generations | 108 | 128 | |
| generation reaching 50 % / 90 % of the drop | 6 / 40 | 7 / 53 | staged converges later, on its own metric |
| peak VRAM allocated / reserved | 5.27 / 5.57 GB | 5.23 / 5.56 GB | both under the 8 GB limit |
| peak process working set | 10.87 GB | 10.74 GB | includes the memory-mapped database |

Per-stage medians on the staged arm (3,195 / 796 / 200 unique evaluations): screen 0.915 s,
mid 6.757 s, finalist 13.488 s. Implied per generation 16·0.915 + 4·6.757 + 13.488 = 55.2 s, which
reproduces the measured 11,083 s over 200 generations.

**Table 6.1.2 — the two finalists scored at every fidelity.** Read the caveat, not the largest gap.

| finalist scored on | flat-8K arm | staged arm | difference (flat − staged) |
|---|---:|---:|---:|
| screen, 8,192 tokens (block A, stage-1 slice) | 0.38372 | 0.38487 | **−0.00115** (staged worse) |
| mid, 32,768 tokens (block A, full context) | 0.38198 | 0.37560 | +0.00638 |
| finalist, 65,536 tokens (block B) | 0.38034 | 0.36470 | +0.01564 |

**Caveat — this table is not a quality comparison.** Block A is the staged arm's stage-1 and stage-2
selection set, and block B is the set on which it accepts or rejects the parent, so the staged arm's
numbers at mid and finalist are in-sample while the flat arm's are out-of-sample. The 64 K column
therefore *overstates* the difference in the staged arm's favour. What the table does show, without
any sampling model, is that **the two arms' finalists are ranked differently at the screening fidelity
than at the search's final fidelity** — the flat finalist looks better at 8 K and worse at 32 K/64 K.
Only a set neither arm selected on can settle the comparison; that is table 6.1.5.

**Table 6.1.3 — where the allocations differ: 24 of 48 blocks.**

| change | blocks |
|---|---:|
| operator differs (any rung) | 8 (6 attention, 2 MLP) |
| rung differs, operator same | 16 (all attention) |
| both differ | 8 (7 attention, 1 MLP) |
| total attention blocks differing | 17 of 24 |
| total MLP blocks differing | 7 of 24 |

| block | type | flat (op, rung) | staged (op, rung) |
|---|---|---|---|
| L01.mlp | mlp | prune, 1 | dense, 0 |
| L02.attention | attention | dense, 0 | svd, 6 |
| L02.mlp | mlp | prune, 1 | dense, 0 |
| L03.attention | attention | svd, 8 | svd, 6 |
| L04.attention | attention | svd, 6 | prune, 2 |
| L05.mlp | mlp | prune, 1 | prune, 2 |
| L06.attention | attention | svd, 7 | svd, 8 |
| L07.attention | attention | svd, 8 | svd, 5 |
| L07.mlp | mlp | prune, 2 | prune, 3 |
| L08.attention | attention | svd, 4 | svd, 5 |
| L08.mlp | mlp | prune, 6 | prune, 5 |
| L09.attention | attention | svd, 8 | svd, 9 |
| L10.attention | attention | prune, 10 | prune, 8 |
| L11.attention | attention | svd, 9 | svd, 8 |
| L12.attention | attention | prune, 3 | svd, 7 |
| L13.attention | attention | svd, 9 | svd, 7 |
| L15.attention | attention | svd, 5 | svd, 4 |
| L15.mlp | mlp | prune, 2 | prune, 4 |
| L16.attention | attention | prune, 4 | svd, 6 |
| L18.attention | attention | svd, 5 | svd, 4 |
| L18.mlp | mlp | svd, 3 | prune, 2 |
| L20.attention | attention | prune, 1 | svd, 7 |
| L21.attention | attention | svd, 5 | svd, 3 |
| L22.attention | attention | svd, 7 | svd, 4 |

**Table 6.1.4 — staged decision statistics** (from the 200 per-generation records).

| statistic | value |
|---|---:|
| generations recorded | 200 |
| final-stage acceptances / improvements | 128 / 128 (64 % accept rate, no tie-accepts) |
| mean drop per accepted generation | 0.00717 nats/token |
| accepted although 8,192-token screening would have rejected | 23 |
| rejected although 8,192-token screening would have accepted | 38 |
| **decisions differing from what a flat 8 K search would have taken** | **61 / 200 = 30.5 %** |
| generations where the stage-1 winner lost at higher fidelity | 71 / 200 = 35.5 % |

**Table 6.1.5 — held-out comparison on a block neither arm selected on** (probe 22: `perm[336:464]`,
128 windows × 512 = 65,536 tokens, disjoint from `cov`, `diag`, block A and block B; per-window KL,
paired bootstrap over windows, 20,000 resamples, seed 0).

| | flat-8K finalist | staged finalist |
|---|---:|---:|
| held-out KL (nats/token, 65,536 tokens) | 0.38352 | **0.36981** |
| paired difference (flat − staged) | **+0.01371** | 95 % CI [+0.01081, +0.01646] |
| paired SE | 0.00145 | P(staged better) = 1.000 |

The test split gives the same direction and a similar magnitude (0.37405 vs 0.36284, +0.01121).
**Corrected by 6.3:** this document first said the current protocol could not resolve that difference
because the parent audit's marginal SE (0.0127) was quoted for a different allocation. Measured on
these two allocations it is 0.0070, and the paired 95 % CI is [+0.00453, +0.01706] — it resolves the
effect, loosely. The whole-stream protocol narrows the same interval to [+0.01197, +0.01450] (table
6.3.4) and makes the gap 17–27 % larger, which is why it is still the one to report.

Diagnostic note: three earlier timing attempts were discarded because an orphaned python process from
a killed probe held 12 GB RAM / ~7 GB VRAM and kept the card at 100 %; under WDDM that made every
measurement 4–5× slow. All numbers above are from a verified-idle card (815 MB used before launch).

#### 7. Analysis

**(a) Staging changes the arrival point, not just the rank order of a fixed population.** 24 of 48
blocks end on a different `(operator, rung)`, including 8 operator changes and 7 of the 24 MLP blocks;
the operator mix moves from 21 prune / 19 SVD to 18 prune / 21 SVD. Both arms realise the same
whole-model reduction (0.2023) with counted MACs 0.0017 % apart, so this is a different *allocation*
at the same budget, not a different budget.

**(b) The mechanism is visible generation by generation.** 30.5 % of the staged arm's final-stage
decisions differ from what the flat 8 K rule would have taken on the same pair (23 accepts that 8 K
would have refused, 38 refusals 8 K would have accepted), and the candidate that wins the 16-way
screening at 8,192 tokens goes on to lose at higher fidelity in 35.5 % of generations. That is the
trajectory-level counterpart of probe 18's 80 % sign accuracy for a one-rung move, measured on a real
converged search rather than a synthetic population — the measurement the parent audit §6.1 called
blocking and marked **[unverified]**.

**(c) The staged finalist is better on held-out data.** On a 65,536-token block that neither arm
selected on, the staged allocation's KL is 0.36981 against 0.38352 nats/token, a paired difference of
+0.01371 (95 % CI [+0.01081, +0.01646], SE 0.00145, 20,000 bootstrap resamples; the interval excludes
zero and every resample favours the staged arm). That is ~3.6 % relative. The test split agrees in
direction and rough magnitude (+0.01121 KL, −0.24 PPL) but cannot resolve it at 20,440 tokens, which
is a statement about the test protocol, not about the effect.

**(d) The fidelity table is the trap this experiment was designed to expose.** At the screening
fidelity the flat finalist is *better* (0.38372 vs 0.38487); at 32 K and 64 K it is worse. A
comparison that scored both arms on the search's own screening budget — the natural thing to do, and
what a single-fidelity pipeline reports — would have ranked them the other way. The staged arm's 64 K
number is additionally in-sample and must not be quoted as quality; table 6.1.5 exists because of
that.

**(e) The cost is real but bounded.** 11,083 s against 2,938 s (3.77×) for 31 % more unique
evaluations. The price sits where the design puts it: the 16 screening evaluations are unchanged at
0.915 s, while the 4 mid and 1 finalist evaluations cost 27.0 s and 13.5 s per generation. For
comparison, a *flat* 65,536-token search would cost 3,200 × 13.5 s ≈ 12.0 h — the staged schedule buys
the same final fidelity for about a quarter of that, which is the whole argument for staging.

**(f) Convergence.** The staged arm takes 13 more generations to reach 90 % of its own drop (53 vs 40)
and improves in 128 generations against 108, with a mean accepted step of 0.00717 nats/token. This is
the expected signature: it refuses improvements that only exist at 8 K, so it takes more, smaller
steps and settles later.

#### 8. Comparison with the existing baseline

The comparison baseline is the flat-8K arm run in this session through the unmodified `evolve` path
(§3 explains why no earlier artifact could serve). Identity checks pass on every field that must
match: initial chromosome key, database build hash, target, seed, λ, generations and search hash. The
two arms are inside the same 0.5 pp band and 6,528 MACs apart (0.0017 %), so the held-out difference
is not bought with extra budget.

#### 9. Conclusion

**H6.1a — supported.** The schedule changes the final allocation (24/48 blocks, 8 operator changes) and
the search trajectory (30.5 % of decisions differ from the 8 K rule).
**H6.1b — supported for this seed.** The staged finalist is better on a held-out 65,536-token block by
+0.01371 nats/token (95 % CI [+0.01081, +0.01646]) and on the test split by +0.01121 KL / −0.24 PPL.
**H6.1c — supported.** 3.77× the wall-clock of flat-8K (0.82 h → 3.08 h) and ≈4× cheaper than a flat
65,536-token search at the same fidelity.

**What this does and does not license.** It licenses the *mechanism* claim: at 8,192 tokens the search
cannot resolve the decisions it is making, and resolving them changes the answer. It does not yet
license a *quality* claim about the methodology, because the effect is measured on one seed. The
honest phrasing for Chapter 3 is: "on a single seed at the 20 % budget, staging finds a different
allocation that is better on held-out data by 0.014 nats/token; the sign and size need confirming
across seeds before the schedule replaces the flat budget."

#### 10. Limitations

- **One seed per arm.** The paired interval in table 6.1.5 is over *windows* for one fixed pair of
  finalists; it says nothing about seed-to-seed variation in the search. The multi-seed grid is what
  turns this into a methodology claim.
- **The held-out block is training data.** Block C is WikiText-2 *train*, held out from both arms'
  selection sets — a legitimate held-out set for comparing two allocations, but not the thesis test
  split. The test-split number here uses the 40 × 512 prefix protocol that 6.3 replaces.
- **Staged in-sample numbers are not quality.** Table 6.1.2's mid/finalist columns favour the staged
  arm by construction; only table 6.1.5 is contamination-free.
- **Runtime is machine- and memory-specific.** The high-fidelity stages stream the dense reference
  because 19.9 GB does not fit this machine's free RAM. On a host with ~32 GB free the same schedule
  with cached references would be markedly cheaper (probe 17's cached 64 K evaluation is 5.6 s), so
  the 3.77× ratio is an upper bound for this hardware, not a property of the method.
- **One schedule point.** 8,192 / 32,768 / 65,536 with survivors 16 / 4 / 1 is the tested design;
  other token splits or survivor counts are untested, as is a 32 K finalist stage.
- **Code provenance.** Both arms import their search code at process start: flat 18:33–19:25, staged
  19:27–22:45. The working tree's `algorithm.py` was committed as `d52a85f` at 19:09 (the version this
  experiment was written against) and changed again at 21:11 (`7064cba`, cross-type budget mutation)
  while the staged process was already running. Both arms therefore ran the pre-`7064cba` search code;
  re-running on a tree that contains `7064cba` will use different mutations and is not expected to
  reproduce these numbers. The results are pinned to that code state, and the side-by-side comparison
  is internally consistent because both arms used the same one.
- **8 K remains the metric of the flat arm's own progress**, so "improvement %" rows in table 6.1.1
  describe each arm on its own scale and must not be compared across the columns.

#### 11. Decision implications

| Decision | Evidence | Recommendation | Status |
|---|---|---|---|
| Fitness budget: keep flat 8,192 tokens | 30.5 % of final-stage decisions differ from the 8 K rule; held-out KL 0.0137 better under staging | Do **not** keep the flat budget as the selection budget | **Rejected** (as the endgame budget) |
| Adopt staged 8,192 → 32,768 → 65,536 (16 → 4 → 1) | tables 6.1.1–6.1.5 | Adopt, with a disjoint finalist block | **Supported for one seed**; **requires adviser approval** (parent audit §7.4) and a ≥3-seed confirmation before it is written into the methodology |
| Finalist block disjoint from the screening block | block B vs A separation verified in code; without it the 64 K comparison is self-selected | Keep: `n_fitness` 64 → 192 in the build config | **Supported** (config change; rebuild required) |
| Report the flat-8K search as the pipeline's default | — | Report it as the *screening* stage of the schedule, not as the search | **Superseded, pending multi-seed** |
| Cost model in the contract (§VII) | measured 0.92 / 6.76 / 13.49 s per evaluation at 8 K / 32 K / 64 K; 55.2 s per generation | Update the run-cost arithmetic before the grid is launched (≈3.1 h per 200-generation staged run on this hardware) | **Supported** (documentation), **pending** |

### 6.2 — Calibration stability at 256 windows

#### 1. Objective

Determine whether raising the calibration sample from 128 to 256 windows (65,536 → 131,072 tokens at
512 tokens per window) satisfies the reconstruction-error stability criterion proposed in the parent
audit (§3.1, §4.1) with sufficient margin, and whether it changes any discrete OBS or SVD selection.

#### 2. Hypothesis

**H6.2a (criterion).** On the 128→256 doubling the relative change of the whitened-SVD
reconstruction residual is < 3 % for every measured module/space pair.
**H6.2b (selection).** Raising the sample to 256 does not change the OBS group/head selections that
determine a rung's candidate structure.
**H6.2c (rule).** The 1 % relative-Frobenius stopping rule of Chapter 3 remains unmet, and is not
made met by 256 windows.

#### 3. Experimental setup

Probe 14's design, extended: same three layers (0, 11, 23 — chosen to span depth), same input
spaces, the same rung choices, and the same nested-subset construction. Two deviations, both
additive and both recorded here:

* the study runs to n = 256 (and a supplementary arm to 512), so the second doubling 128→256 can be
  measured against the first, 64→128;
* the **`o_input` space is added** (the post-attention activation that whitens `o_proj`). Probe 14
  measured only `layer_input` (q), `mlp_input` (gate/up) and `intermediate` (down), so without this
  addition the SVD criterion would have been checked on one of the two matrices it is supposed to
  protect. `o_input` covariances come from the same forward pass, so this costs SVDs only.

#### 4. Configuration and parameters

| Parameter | Value |
|---|---|
| Config | `configs/qwen05_probe.json` with `build.calibration.n_cov` 128 → **256** (written to `docs/audit/probes/out/_cfg_cov256.json`; project config untouched) |
| Windows / tokens | n ∈ {8, 16, 32, 64, 128, 256} × 512 tokens = 4,096 … 131,072 tokens |
| Nesting | `cov = perm[:n_cov]`, so the 128-window set is a strict prefix of the 256-window set |
| Layers / spaces | 0, 11, 23 × {`layer_input`, `mlp_input`, `intermediate`, `o_input`} = 12 module/space pairs |
| Damping | `damp` 0.01 (1 % of mean diagonal), float64 Hessian, Cholesky-based inverse |
| MLP rung | 960 channels removed = 30 of 152 groups of 32, the 10th ladder rung |
| Attention rung | 3 of 14 query heads removed (18.75 % of q/o MACs) |
| SVD rank | MAC-matched to the rung: 352 for the 896-wide attention spaces, 607 for the 896×4864 intermediate space |
| Device | CUDA for the forward passes, CPU float64 for the decompositions |

Nestedness was **asserted in code**, not assumed: the probe rebuilds the splits with the project
config (128) and with the 256 config and raises if `splits128["cov"] != splits256["cov"][:128]`.
It passed (`nested_prefix_ok: true`), and every quantity probe 14 reported at n ≤ 128 is reproduced
**exactly** — maximum relative difference 0.0 over all shared fields, and the stored group/head
saliency vectors are identical **[measured]**. The flat-128 baseline is therefore a valid comparator.

#### 5. Procedure

1. Build the private 256-window config; load tokenizer, bf16 model, splits at both sizes; assert
   nestedness.
2. For each n in ascending order, `Qwen2Adapter.collect_covariances(cov[:n], layers=[0,11,23])` — a
   full dense forward with hooks on the three layers, one float32 Gram accumulator per space.
3. For each n and each space: damp the Hessian, record `cond(H)` where the 896-wide
   eigendecomposition is affordable, run `torch.linalg.cholesky_ex` and record the info flag (a
   failure is recorded, not thrown), take the inverse, and compute
   (a) group saliency `tr(W_g Hinv_gg^-1 W_g^T)` for the 152 MLP groups and the 14 heads,
   (b) the removed set at the rung, (c) the whitened-SVD residual at the rung rank
   (`E = ||Σ_{i>r} s_i|| / ||s||` on `svdvals(W·S)`, `S = chol(H_d)`).
4. Compute, for the pairs 64→128, 128→256 (and 256→512 in the supplement), the relative Frobenius
   change `|H_2N − H_N| / |H_2N|`, the relative residual change `|E_2N − E_N| / E_2N` (the criterion
   in the brief), and the Jaccard agreement of the discrete selections.

#### 6. Raw results

**Table 6.2.1 — nested calibration study, main run (all 12 module/space pairs).** ΔFrob is
`|H_N − H_N/2| / |H_N|` in percent; `E_N` is the whitened-SVD relative residual at the rung rank;
"Jacc vs 256" and "sel. diff vs 256" compare the removed set against the 256-window decision
(30 groups for MLP, 3 heads for attention).

| module | n | tokens | ΔFrob vs N/2 (%) | cond(H) | rank | SVD resid E_N | Jacc vs 256 | sel. diff vs 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L00.intermediate | 8 | 4,096 | — | n/a¹ | 607 | 0.1083 | 0.250 | 36 |
| L00.intermediate | 16 | 8,192 | 29.38 | n/a¹ | 607 | 0.1379 | 0.463 | 22 |
| L00.intermediate | 32 | 16,384 | 16.68 | n/a¹ | 607 | 0.1527 | 0.667 | 12 |
| L00.intermediate | 64 | 32,768 | 12.86 | n/a¹ | 607 | 0.1604 | 0.875 | 4 |
| L00.intermediate | 128 | 65,536 | 9.39 | n/a¹ | 607 | 0.1651 | 0.875 | 4 |
| L00.intermediate | 256 | 131,072 | 6.05 | n/a¹ | 607 | 0.1674 | 1.000 | 0 |
| L00.mlp_input | 8 | 4,096 | — | 1.60e+04 | — | — | — | — |
| L00.mlp_input | 16 | 8,192 | 12.27 | 9.51e+03 | — | — | — | — |
| L00.mlp_input | 32 | 16,384 | 4.36 | 8.48e+03 | — | — | — | — |
| L00.mlp_input | 64 | 32,768 | 3.87 | 7.96e+03 | — | — | — | — |
| L00.mlp_input | 128 | 65,536 | 3.56 | 7.43e+03 | — | — | — | — |
| L00.mlp_input | 256 | 131,072 | 1.81 | 7.57e+03 | — | — | — | — |
| L00.layer_input | 8 | 4,096 | — | 3.77e+04 | 352 | 0.0042 | 1.000 | 0 |
| L00.layer_input | 16 | 8,192 | 12.41 | 3.27e+04 | 352 | 0.0048 | 1.000 | 0 |
| L00.layer_input | 32 | 16,384 | 2.17 | 3.12e+04 | 352 | 0.0049 | 1.000 | 0 |
| L00.layer_input | 64 | 32,768 | 2.30 | 3.08e+04 | 352 | 0.0051 | 1.000 | 0 |
| L00.layer_input | 128 | 65,536 | 3.07 | 3.02e+04 | 352 | 0.005128 | 1.000 | 0 |
| L00.layer_input | 256 | 131,072 | 1.39 | 3.03e+04 | 352 | 0.005144 | 1.000 | 0 |
| L00.o_input² | 8 | 4,096 | — | 4.02e+04 | 352 | 0.0181 | — | — |
| L00.o_input² | 16 | 8,192 | 16.17 | 3.98e+04 | 352 | 0.0198 | — | — |
| L00.o_input² | 32 | 16,384 | 5.37 | 4.00e+04 | 352 | 0.0206 | — | — |
| L00.o_input² | 64 | 32,768 | 4.70 | 4.00e+04 | 352 | 0.0210 | — | — |
| L00.o_input² | 128 | 65,536 | 4.45 | 4.02e+04 | 352 | 0.0214 | — | — |
| L00.o_input² | 256 | 131,072 | 2.13 | 4.01e+04 | 352 | 0.0215 | — | — |
| L11.intermediate | 8 | 4,096 | — | n/a¹ | 607 | 0.1624 | 0.765 | 8 |
| L11.intermediate | 16 | 8,192 | 31.94 | n/a¹ | 607 | 0.1822 | 0.818 | 6 |
| L11.intermediate | 32 | 16,384 | 20.43 | n/a¹ | 607 | 0.1925 | 0.818 | 6 |
| L11.intermediate | 64 | 32,768 | 17.13 | n/a¹ | 607 | 0.1990 | 0.935 | 2 |
| L11.intermediate | 128 | 65,536 | 11.57 | n/a¹ | 607 | 0.2027 | 1.000 | 0 |
| L11.intermediate | 256 | 131,072 | 7.66 | n/a¹ | 607 | 0.2038 | 1.000 | 0 |
| L11.mlp_input | 8 | 4,096 | — | 6.32e+03 | — | — | — | — |
| L11.mlp_input | 16 | 8,192 | 19.97 | 5.10e+03 | — | — | — | — |
| L11.mlp_input | 32 | 16,384 | 9.40 | 4.50e+03 | — | — | — | — |
| L11.mlp_input | 64 | 32,768 | 8.58 | 4.20e+03 | — | — | — | — |
| L11.mlp_input | 128 | 65,536 | 6.28 | 4.06e+03 | — | — | — | — |
| L11.mlp_input | 256 | 131,072 | 3.72 | 3.99e+03 | — | — | — | — |
| L11.layer_input | 8 | 4,096 | — | 1.35e+04 | 352 | 0.0460 | 1.000 | 0 |
| L11.layer_input | 16 | 8,192 | 16.61 | 1.31e+04 | 352 | 0.0489 | 1.000 | 0 |
| L11.layer_input | 32 | 16,384 | 10.04 | 1.29e+04 | 352 | 0.0503 | 1.000 | 0 |
| L11.layer_input | 64 | 32,768 | 8.41 | 1.28e+04 | 352 | 0.0510 | 1.000 | 0 |
| L11.layer_input | 128 | 65,536 | 5.99 | 1.29e+04 | 352 | 0.0516 | 1.000 | 0 |
| L11.layer_input | 256 | 131,072 | 3.71 | 1.29e+04 | 352 | 0.0517 | 1.000 | 0 |
| L11.o_input² | 8 | 4,096 | — | 1.84e+04 | 352 | 0.0692 | — | — |
| L11.o_input² | 16 | 8,192 | 29.24 | 1.69e+04 | 352 | 0.0755 | — | — |
| L11.o_input² | 32 | 16,384 | 16.58 | 1.70e+04 | 352 | 0.0797 | — | — |
| L11.o_input² | 64 | 32,768 | 14.25 | 1.70e+04 | 352 | 0.0826 | — | — |
| L11.o_input² | 128 | 65,536 | 9.80 | 1.68e+04 | 352 | 0.0840 | — | — |
| L11.o_input² | 256 | 131,072 | 6.58 | 1.69e+04 | 352 | 0.0850 | — | — |
| L23.intermediate | 8 | 4,096 | — | n/a¹ | 607 | 0.0588 | 0.818 | 6 |
| L23.intermediate | 16 | 8,192 | 15.05 | n/a¹ | 607 | 0.0682 | 0.765 | 8 |
| L23.intermediate | 32 | 16,384 | 7.67 | n/a¹ | 607 | 0.0771 | 0.818 | 6 |
| L23.intermediate | 64 | 32,768 | 6.41 | n/a¹ | 607 | 0.0804 | 0.935 | 2 |
| L23.intermediate | 128 | 65,536 | 5.91 | n/a¹ | 607 | 0.0822 | 0.935 | 2 |
| L23.intermediate | 256 | 131,072 | 2.97 | n/a¹ | 607 | 0.0842 | 1.000 | 0 |
| L23.mlp_input | 8 | 4,096 | — | 2.37e+04 | — | — | — | — |
| L23.mlp_input | 16 | 8,192 | 28.58 | 2.35e+04 | — | — | — | — |
| L23.mlp_input | 32 | 16,384 | 14.52 | 2.34e+04 | — | — | — | — |
| L23.mlp_input | 64 | 32,768 | 13.01 | 2.36e+04 | — | — | — | — |
| L23.mlp_input | 128 | 65,536 | 10.16 | 2.44e+04 | — | — | — | — |
| L23.mlp_input | 256 | 131,072 | 5.97 | 2.44e+04 | — | — | — | — |
| L23.layer_input | 8 | 4,096 | — | 1.42e+04 | 352 | 0.0639 | 1.000 | 0 |
| L23.layer_input | 16 | 8,192 | 18.16 | 1.18e+04 | 352 | 0.0686 | 1.000 | 0 |
| L23.layer_input | 32 | 16,384 | 10.52 | 1.03e+04 | 352 | 0.0723 | 1.000 | 0 |
| L23.layer_input | 64 | 32,768 | 9.38 | 9.56e+03 | 352 | 0.0740 | 1.000 | 0 |
| L23.layer_input | 128 | 65,536 | 6.75 | 9.37e+03 | 352 | 0.0749 | 1.000 | 0 |
| L23.layer_input | 256 | 131,072 | 3.98 | 9.25e+03 | 352 | 0.0758 | 1.000 | 0 |
| L23.o_input² | 8 | 4,096 | — | 2.42e+04 | 352 | 0.0421 | — | — |
| L23.o_input² | 16 | 8,192 | 32.00 | 2.21e+04 | 352 | 0.0483 | — | — |
| L23.o_input² | 32 | 16,384 | 19.14 | 2.23e+04 | 352 | 0.0539 | — | — |
| L23.o_input² | 64 | 32,768 | 15.80 | 2.20e+04 | 352 | 0.0595 | — | — |
| L23.o_input² | 128 | 65,536 | 10.25 | 2.23e+04 | 352 | 0.0644 | — | — |
| L23.o_input² | 256 | 131,072 | 6.92 | 2.21e+04 | 352 | 0.0693 | — | — |

¹ `cond(H)` is not computed for the 4864-wide `intermediate` spaces: one `eigvalsh` of a 4864²
matrix is minutes per checkpoint at this width. Conditioning there is evidenced by the Cholesky
info flag instead (§7).
² `o_input` is added by this probe; probe 14 did not measure it. `o_proj` has no independent OBS
selection — its columns follow the heads chosen on `q` — so no Jaccard column is defined for it.
Cholesky succeeded at **every** row above (72/72) and in the 24/24 supplementary checkpoints.

**Table 6.2.2 — the two doubling criteria.** `ΔE` is the criterion in the brief,
`|E_2N − E_N| / E_2N × 100`; the signed column is `(E_2N − E_N)/E_N × 100` (positive = small
samples *understate* the residual); `J_sel` is the Jaccard agreement of the removed set across the
doubling, `#` the number of groups (of 30) that changed.

| module | ΔFrob 64→128 (%) | ΔE 64→128 (%) | ΔFrob 128→256 (%) | ΔE 128→256 (%) | signed ΔE 128→256 (%) | J_sel 128→256 | # | verdict at 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| L00.intermediate | 9.39 | 2.84 | 6.05 | **1.34** | +1.36 | 0.875 | 4 | pass |
| L00.mlp_input | 3.56 | — | 1.81 | — | — | — | — | n/a³ |
| L00.layer_input | 3.07 | 1.53 | 1.39 | **0.31** | +0.31 | 1.000 | 0 | pass |
| L00.o_input | 4.45 | 1.70 | 2.13 | **0.83** | +0.84 | — | — | pass |
| L11.intermediate | 11.57 | 1.83 | 7.66 | **0.54** | +0.54 | 1.000 | 0 | pass |
| L11.mlp_input | 6.28 | — | 3.72 | — | — | — | — | n/a³ |
| L11.layer_input | 5.99 | 1.20 | 3.71 | **0.19** | +0.19 | 1.000 | 0 | pass |
| L11.o_input | 9.80 | 1.71 | 6.58 | **1.10** | +1.12 | — | — | pass |
| L23.intermediate | 5.91 | 2.21 | 2.97 | **2.33** | +2.38 | 0.935 | 2 | pass (thin) |
| L23.mlp_input | 10.16 | — | 5.97 | — | — | — | — | n/a³ |
| L23.layer_input | 6.75 | 1.30 | 3.98 | **1.09** | +1.10 | 1.000 | 0 | pass |
| L23.o_input | 10.25 | 7.53 | 6.92 | **7.03** | +7.57 | — | — | **FAIL** |

³ `mlp_input` is the `gate`/`up` input space; the OBS rung removes groups along the *intermediate*
axis and the SVD ranks are matched to that rung, so no residual is defined in this space in probe
14's design. Only ΔFrob and conditioning are meaningful there.

**Table 6.2.3 — supplementary arm: 256 → 512 windows** (same probe, `--ns 256,512`; confirms
whether the failures are sample-size artefacts).

| module | ΔFrob 256→512 (%) | ΔE 256→512 (%) | cond(H) at 512 | J_sel / # groups changed |
|---|---:|---:|---:|---:|
| L00.intermediate | 4.62 | 1.43 | n/a | 0.935 / 2 |
| L00.mlp_input | 1.58 | — | 7.45e+03 | — |
| L00.layer_input | 0.79 | 0.46 | 3.01e+04 | 1.000 / 0 |
| L00.o_input | 1.88 | 0.44 | 4.00e+04 | — |
| L11.intermediate | 5.81 | 0.14 | n/a | 0.875 / **4** |
| L11.mlp_input | 3.38 | — | 3.93e+03 | — |
| L11.layer_input | 3.26 | 0.16 | 1.29e+04 | 1.000 / 0 |
| L11.o_input | 5.14 | 0.14 | 1.70e+04 | — |
| L23.intermediate | 2.82 | 2.03 | n/a | 0.935 / 2 |
| L23.mlp_input | 5.25 | — | 2.44e+04 | — |
| L23.layer_input | 3.69 | 0.72 | 8.94e+03 | 1.000 / 0 |
| L23.o_input | 5.91 | **4.36** | 2.19e+04 | — |

**Table 6.2.4 — residual trajectory `E_N` for the failing space and two controls** (values from
tables 6.2.1 and 6.2.3).

| windows | tokens | L23.o_input | L00.o_input | L23.intermediate | L11.intermediate |
|---:|---:|---:|---:|---:|---:|
| 8 | 4,096 | 0.0421 | 0.0181 | 0.0588 | 0.1624 |
| 16 | 8,192 | 0.0483 | 0.0198 | 0.0682 | 0.1822 |
| 32 | 16,384 | 0.0539 | 0.0206 | 0.0771 | 0.1925 |
| 64 | 32,768 | 0.0595 | 0.0210 | 0.0804 | 0.1990 |
| 128 | 65,536 | 0.0644 | 0.0214 | 0.0822 | 0.2027 |
| 256 | 131,072 | 0.0693 | 0.0215 | 0.0842 | 0.2038 |
| 512 | 262,144 | 0.0724 | 0.0216 | 0.0860 | 0.2041 |

**Table 6.2.5 — selection churn per doubling** (groups changed, of 30 removed out of 152; heads
changed, of 3 removed out of 14).

| module | 8→16 | 16→32 | 32→64 | 64→128 | 128→256 | 256→512 |
|---|---:|---:|---:|---:|---:|---:|
| L00.intermediate (groups) | 16 | 10 | 10 | 4 | 4 | 2 |
| L11.intermediate (groups) | 6 | 6 | 4 | 2 | 0 | **4** |
| L23.intermediate (groups) | 6 | 6 | 6 | 2 | 2 | 2 |
| L00/L11/L23.layer_input (heads) | 0 | 0 | 0 | 0 | 0 | 0 |

Group-saliency rank correlation (Spearman) 128 vs 256: 0.991 (L00), 0.998 (L11), 0.997 (L23);
head saliency 1.000 in all three layers. Saliency captured by the selected 30-group set, as a
fraction of total saliency: L00 17.191 → 17.279 → 17.308 %, L11 14.014 → 14.002 → 13.977 %,
L23 13.453 → 13.567 → 13.679 % at 128 / 256 / 512 **[measured]**.

#### 7. Analysis

**(a) The 1 % Frobenius rule is not met and cannot be met affordably.** No space, at any size, is
within 1 % on a doubling: the best is 0.79 % (`L00.layer_input`, 256→512) and the 128→256 range is
1.39–7.66 %. A two-point geometric extrapolation of the 128→256 ratio (assume the drift keeps
shrinking by the measured per-doubling factor, which is 0.45–0.66 here) puts the 1 % point at
**342–7,816 windows = 0.17–4.0 M tokens** — and that is the *optimistic* estimate, because the ratio
is not stationary (the 256→512 ratio for `L23.o_input` is 0.85, not 0.67). The parent audit's
four-point power-law fit gives 409–25,316 windows (0.2–13.0 M tokens). Both agree on the decision:
the rule would demand 3–600× more calibration data to protect a decision it does not change
**[calc]**.

**(b) The <3 % error criterion is satisfied at 256 windows for 11 of 12 spaces.** 0.19–2.33 % on
128→256, against 1.20–2.84 % on 64→128 — the second doubling is uniformly smaller, which is what
convergence looks like. On the 11 passing spaces, 256 has a ≥ 22 % margin on the tolerance.

**(c) One space fails, and it is the one probe 14 never measured.** `L23.o_input` drifts 7.53 %
(64→128), 7.03 % (128→256) and 4.36 % (256→512). The trajectory in table 6.2.4 shows why: its
residual rises by a roughly constant *absolute* step (+0.0062, +0.0056, +0.0057, +0.0048, +0.0049,
+0.0032) instead of flattening, so the relative criterion stays large even though the residual
itself (0.069 at 256) is small — fourth smallest of the nine spaces with a residual. Mechanistically **[deduced]**,
this is the case where the covariance's drift is *not* orthogonal to the discarded subspace: the
space's ΔFrob (6.9 %) and its ΔE (7.0 %) are almost equal, whereas for every converging space the
residual moves far less than the covariance (e.g. `L00.layer_input`: 1.39 % vs 0.31 %). In other
words, more calibration data keeps re-selecting *which* rank-352 subspace is optimal for that
matrix, and 256 windows does not settle it. That is a statement about the whitened basis, not about
the operator decision (see (e)).

**(d) The failure is not numerical.** Cholesky succeeded in 96 of 96 checkpoints across both runs,
and `cond(H)` is flat-to-falling with more windows (e.g. `L23.layer_input` 1.42e4 → 9.25e3 from 8 to
256 windows). The largest condition number measured is 4.0e4 (`L00.o_input`); the 1 % diagonal
damping is what keeps it finite — it bounds `cond(H)` by `λ_max / (0.01 · mean diag)`, about 100 for a
uniformly scaled matrix and larger here because activation variances are heterogeneous. Statistical
drift, not floating point.

**(e) Selection is unstable in the discrete sense and stable in the effective sense.** Table 6.2.5
shows MLP group churn persisting to 256→512 (layer 11 changes 4 of 30 groups *after* changing none
on the previous doubling). So "the selection has converged" is not a claim 256 windows supports, and
no sample size short of the plateau will make it true — the groups are near-ties in saliency
(Spearman 0.99, captured saliency within 0.23 pp out of ~14 %). Head selection, by contrast, is
exactly stable from 8 windows on and needs no further validation.

**(f) Which quantity the database actually uses.** `proxy_error` and the operator prior consume the
*rung's error*, not the group identity. Criterion (b) is therefore the right one to gate on, and
criterion (e) is descriptive information that belongs in the limitations — provided the report says
that a rung's error is stable while its channel set is not.

#### 8. Comparison with the existing baseline

The baseline is probe 14 at 128 windows **[measured, same session, same machine]**. The comparison is
exact rather than approximate: the 256-window run rebuilds the first 128 windows from the same
permutation and reproduces every probe-14 field at n ≤ 128 with maximum relative difference 0.0,
including the stored group/head saliency vectors and removed sets. Concretely:

| Quantity | probe 14 (128 windows) | this run (128 windows) | this run (256 windows) |
|---|---|---|---|
| 64→128 ΔFrob, `L00.intermediate` | 9.39 % | 9.39 % | 6.05 % (the 128→256 step) |
| SVD residual `L00.intermediate` | 0.1651 | 0.1651 | 0.1674 |
| SVD residual `L11.intermediate` | 0.2027 | 0.2027 | 0.2038 |
| Head sets, all three layers | 3 of 14, J = 1.000 | identical | identical |
| MLP group Jaccard vs 128 | — | — | 0.875 / 1.000 / 0.935 |

The parent audit's claim that the error criterion "is already met between 64 and 128 and violated
between 8 and 64" is confirmed for the nine spaces probe 14 covered, and **extended with a
counter-example** in the tenth: `o_input` at layer 23 violates it on both doublings.

#### 9. Conclusion

**H6.2a: supported for 11 of 12 spaces, refuted for one.** 256 windows puts the whitened-SVD residual
drift at 0.19–2.33 % for every MLP space, every q-input space and two of three o-input spaces, but
`L23.o_input` stays at 7.0 % and only reaches 4.4 % at 512 windows.
**H6.2b: refuted.** MLP group selection changes at every doubling including 256→512; it is not made
stable by more windows, only less consequential.
**H6.2c: confirmed.** The 1 % Frobenius rule is unmet at 256 (1.39–7.66 %) and at 512 (0.79–5.91 %),
and reaching it needs 0.2–4 M tokens on the optimistic fit.

**Answer to the deliverable question — does 256 windows provide sufficient evidence for the
calibration methodology?** For the error-stability criterion that the database and the operator prior
consume: **yes, for 11 of 12 measured spaces, with a 22 %+ margin, at a cost of +4.5 s of covariance
collection.** For the claim "every module satisfies the criterion": **no** — a strict per-space
acceptance rule fails for late-layer `o_proj` whitening at 256 and at 512, so 256 is not a universal
guarantee and the exception must either be reported per-space or absorbed by re-expressing the
tolerance (see §V, D-6.2-c).

#### 10. Limitations

- **Three layers of 24, one split seed, one geometry.** Layers 0/11/23 were chosen to span depth;
  a middle layer could behave like layer 23. The rule transfers, the values do not.
- **`o_input` is new here and measured the same way as probe 14's spaces** (same forward, same
  damping, same rung). It is not a like-for-like reproduction of a published number.
- **One rung per space** (960 channels / 3 heads). Churn and drift were not evaluated at other
  rungs; a deeper rung removes groups closer to the saliency tail and could be less stable.
- **The extrapolation to 1 % is a two-point fit** and is optimistic; the parent audit's four-point
  fit is the conservative bound. Neither is a measurement beyond 512 windows.
- **`cond(H)` is unavailable for the 4864-wide spaces** at this cost; Cholesky success is the only
  numerical evidence there. A Cholesky failure would have been recorded and would have stopped the
  SVD for that checkpoint — none occurred, so no module is silently missing a residual.
- **No figure was produced** (matplotlib is not installed in the project venv); the trajectories are
  given as tables 6.2.3/6.2.4. Adding `matplotlib` to the environment was judged out of scope for a
  measurement experiment.
- **The criterion is relative and therefore scale-sensitive.** A 3 % band is a tight *absolute* band
  for a space whose residual is 0.005–0.07; this is the mechanism behind the `L23.o_input` failure
  and is the reason an absolute companion term is proposed for review in §V.

#### 11. Decision implications

| Decision | Evidence | Recommendation | Status |
|---|---|---|---|
| Calibration sample 128 → 256 windows × 512 (65,536 → 131,072 tokens) | §6.2 tables 6.2.2/6.2.3; +4.5 s covariance cost | Adopt 256 | **Supported** (config change) |
| Replace the 1 % relative-Frobenius stopping rule | 1.39–7.66 % at 256, 0.79–5.91 % at 512; 0.2–4 M tokens to reach 1 % | Replace with an error-drift rule | **Supported** — requires adviser approval for wording |
| "Error drift < 3 % on doubling" as the replacement | 11/12 spaces at 128→256; `L23.o_input` 7.03 % | Adopt as a per-space reported criterion, **not** as a universal pass/fail gate | **Supported with exception** (see D-6.2-c) |
| Treat OBS group selection as converged | 4/2/4 groups change at 256→512 | Do **not** claim convergence; report captured-saliency stability instead | **Rejected** as a criterion |
| SVD *rung* selection stability | ranks are MAC-matched constants (352 / 607), identical at every checkpoint | No selection exists to change; report the residual instead | **Supported** (definitional) |

---

### 6.3 — Test evaluation protocol and bias

**Status: complete** (probe 25, 2026-12-12; ≈13 min of GPU for twelve evaluations).

#### 1. Objective

Determine whether the existing 40-window / 512-token test protocol — a 6.8 % prefix of the test
stream, measured at half the context the field reports — produces a biased or incomplete estimate
relative to the whole 2,048-token test stream, and whether any bias is consistent across model
configurations.

#### 2. Hypothesis

**H6.3a.** The prefix understates KL and perplexity for every configuration (the parent audit measured
−0.67 PPL / −0.03 KL on one allocation).
**H6.3b.** The bias is a property of the protocol, so it is consistent in sign and roughly in size
across configurations — i.e. a fixed correction could be applied.
**H6.3c.** The context change (512 → 2,048) shifts absolute PPL far more than the coverage change, so
any table must state its context.

#### 3. Experimental setup

| Item | Value |
|---|---|
| Test data | `wikitext-2-raw-v1` **test** split, `"\n\n".join(text)`, Qwen tokenizer, `add_special_tokens=False` → 299,078 tokens |
| Probe → stream check | the probe rebuilds the 512-window stream itself and **asserts** it equals the database's stored 40 × 512 test split before evaluating |
| Protocols | A `current_40x512`: first 40 windows × 512 (20,440 tokens, 6.8 %); B `stream_512`: all 584 × 512 (298,424 tokens); C `stream_2048`: all 146 × 2,048 (298,862 tokens) |
| Configurations | dense; fixed-rule 20 % (attention SVD / MLP prune); searched staged finalist 20 % (6.1); searched flat finalist 20 % (6.1, supplementary) |
| Metric code | mirrors `evaluate.evaluate_test` exactly (KL summed over tokens ÷ `B·(L−1)`, PPL from the compressed NLL on the same tokens), plus per-window KL/NLL for pairing |
| Batch size | 2 for 512-token windows, 1 for 2,048 (a 2-token window at 2,048 needs ~5 GB of float32 softmax buffers) |

Two implementation details were found and fixed while running this: summing per-window NLL in bf16
cost 0.1 % of the total (16.512 vs the pipeline's 16.529 PPL), and holding both models' logits alive
OOMs at 2,048 tokens. The probe now accumulates NLL in float32 and frees each model's logits before
the second forward. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is *not* set: it produced
`CUDA_ERROR_OUT_OF_MEMORY / cuMemSetAccess` under WDDM on this card.

#### 4. Configuration and parameters

```
--config configs/qwen05_probe.json   --db outputs/databases/qwen05_probe_v2
configurations: dense · fixed_rule (20 %) · f61_staged_t020_s0 · f61_flat8k_t020_s0
protocols: current_40x512 · stream_512 · stream_2048
```

The project config still forbids a 2,048-token test against a 512-token calibration split
(`config.py:355`), which is precisely F5's "decouple the contexts" item; the probe bypasses the
validation deliberately (it evaluates a tensor it built) and records the deviation. The code change is
recorded in §11.

#### 5. Procedure

1. Rebuild the test stream from the raw test text; assert the 512-window tensor reproduces the stored
   split (it does, exactly — so the protocol comparison is on the thesis's own test data).
2. For each configuration × protocol: stream dense and compressed forwards per batch, accumulate KL,
   compressed NLL and dense NLL per window; free buffers between models.
3. Report coverage deltas (B − A, same context) and context deltas (C − B, same coverage).
4. Re-derive marginal SEs and a paired bootstrap (20,000 resamples over windows) for the two searched
   arms at each protocol — the question "can this protocol resolve an arm difference at all".

#### 6. Raw results

**Table 6.3.1 — all twelve evaluations.** KL is `KL(dense ‖ compressed)`; dense KL is 0 by
construction and only its PPL is informative.

| configuration | protocol | windows | tokens | KL | PPL | dense PPL |
|---|---|---:|---:|---:|---:|---:|
| dense | current 40×512 | 40 | 20,440 | 0.00000 | 16.530 | 16.530 |
| dense | stream 512 | 584 | 298,424 | 0.00000 | 17.198 | 17.198 |
| dense | stream 2,048 | 146 | 298,862 | 0.00000 | **13.076** | 13.076 |
| fixed-rule 20 % | current 40×512 | 40 | 20,440 | 0.47945 | 24.860 | 16.530 |
| fixed-rule 20 % | stream 512 | 584 | 298,424 | 0.51234 | 27.091 | 17.198 |
| fixed-rule 20 % | stream 2,048 | 146 | 298,862 | 0.49393 | 20.819 | 13.076 |
| searched staged 20 % | current 40×512 | 40 | 20,440 | **0.36284** | 22.372 | 16.530 |
| searched staged 20 % | stream 512 | 584 | 298,424 | 0.36014 | 23.462 | 17.198 |
| searched staged 20 % | stream 2,048 | 146 | 298,862 | 0.37150 | **18.481** | 13.076 |
| searched flat 20 % | current 40×512 | 40 | 20,440 | 0.37405 | 22.614 | 16.530 |
| searched flat 20 % | stream 512 | 584 | 298,424 | 0.37339 | 23.765 | 17.198 |
| searched flat 20 % | stream 2,048 | 146 | 298,862 | 0.38676 | 18.759 | 13.076 |

Cross-check: the dense row reproduces the parent audit's probe 16 exactly (16.530 / 17.198 / 13.076
against 16.529 / 17.198 / 13.076), and both searched configurations reproduce 6.1's test KL to five
decimals (0.36284 and 0.37405) on the same protocol — so the probe is measuring the production
quantity, not a lookalike.

**Table 6.3.2 — coverage delta** (stream@512 − current 40×512, same context, same tokenizer).

| configuration | ΔKL | ΔKL % | ΔPPL | ΔPPL % |
|---|---:|---:|---:|---:|
| dense | +0.00000 | +0.0 | +0.668 | +3.9 |
| fixed-rule 20 % | **+0.03289** | **+6.4** | +2.232 | +8.2 |
| searched staged 20 % | **−0.00270** | **−0.8** | +1.090 | +4.6 |
| searched flat 20 % | −0.00067 | −0.2 | +1.152 | +4.8 |

**Table 6.3.3 — context delta** (stream@2,048 − stream@512, same coverage). KL is listed for
completeness but it is a *different estimand* (a different dense teacher), not a bias.

| configuration | ΔPPL | ΔPPL % | ΔKL (different estimand) |
|---|---:|---:|---:|
| dense | −4.122 | −24.0 | 0.00000 |
| fixed-rule 20 % | −6.272 | −23.2 | −0.01840 |
| searched staged 20 % | −4.981 | −21.2 | +0.01136 |
| searched flat 20 % | −5.007 | −21.1 | +0.01337 |

**Table 6.3.4 — can each protocol resolve the 6.1 arm difference?** Paired over the *same* windows
at each protocol, 20,000 bootstrap resamples.

| protocol | mean KL staged | marginal SE | mean KL flat | flat − staged | 95 % CI | P(staged better) |
|---|---:|---:|---:|---:|---|---:|
| current 40×512 | 0.36284 | 0.00702 | 0.37405 | +0.01121 | [+0.00453, +0.01706] | 0.999 |
| stream 512 | 0.36014 | 0.00224 | 0.37339 | +0.01325 | [+0.01197, +0.01450] | 1.000 |
| stream 2,048 | 0.37150 | 0.00343 | 0.38676 | +0.01527 | [+0.01342, +0.01702] | 1.000 |

#### 7. Analysis

**(a) The coverage bias is real but only partly systematic.** PPL moves in one direction for every
configuration — the prefix understates it by 3.9 % (dense) to 8.2 % (fixed-rule) — so H6.3a holds for
perplexity. **KL does not**: +6.4 % for the fixed-rule allocation, −0.8 % and −0.2 % for the two
searched allocations. **H6.3b is refuted**: there is no constant KL correction to apply, and the sign
depends on the allocation. The parent audit's "−0.03 KL" figure was a property of the fixed-rule
allocation it happened to measure, not of the protocol; it must not be generalised.

**(b) The prefix understates the arm gap, which is the decision-relevant direction.** The staged − flat
difference grows from 0.01121 (prefix) to 0.01325 (stream@512) to 0.01527 (stream@2,048) — 17–27 %
larger than the protocol in use, and consistent with 6.1's independent held-out block (+0.01371).

**(c) Resolution.** Even the current protocol resolves the arm difference *when paired* (CI
[+0.00453, +0.01706] excludes zero), but with an interval 3.7× wider than the 512-token stream's; the
marginal SE on this allocation is 0.0070, not the 0.0127 the parent audit quoted for the fixed-rule
allocation. The earlier statement in §6.1 that the current protocol "cannot resolve" the effect was
too strong and is corrected here: it resolves it loosely, and the stream makes it comfortable.

**(d) Context dominates the absolute number.** −21 % to −24 % PPL from 512 → 2,048 tokens at identical
coverage, uniform across configurations, so the *ordering* of configurations is preserved but the
absolute value is not comparable with any table that does not state its context. A dense PPL of 13.08
at 2,048 is the only number in this document that a reader can put beside published Qwen2.5-0.5B
WikiText-2 results.

**(e) The ranking is stable, the gaps are not.** staged < flat < fixed-rule holds under all three
protocols; what changes is how large the differences look and how confidently they can be claimed.

#### 8. Comparison with the existing baseline

The baseline is the protocol in use (`current_40x512`), and the probe reproduces it exactly — dense
16.530, staged 0.36284, flat 0.37405 — against the values recorded by the 6.1 runs and probe 16. The
delivery is therefore a like-for-like comparison, not a new evaluation path: same function semantics,
same splitting, same tokenizer, verified by assertion against the stored test split.

#### 9. Conclusion

**H6.3a — supported for perplexity, refuted for KL.** The prefix understates PPL for every
configuration (+0.67 to +2.23 PPL), but the KL bias changes sign with the allocation.
**H6.3b — refuted.** No fixed correction is valid; the stream has to be evaluated.
**H6.3c — supported.** The context change moves PPL by ~21–24 %, far more than the coverage change, and
uniformly, so it changes the absolute number without changing the ranking.

**Answer to the deliverable question:** the 40-window/512 protocol is biased and incomplete — 6.8 % of
the stream, PPL understated by 4–8 %, and the arm comparison understated by 17–27 %. It should be
replaced by the whole 2,048-token stream, with the context stated in every table. The evidence half of
F5 is complete; what remains is the config decoupling and the adviser's sign-off.

#### 10. Limitations

- **Fixed allocations, one seed each.** The four configurations are four fixed allocations, so the
  protocol comparison itself has no seed noise; but the two searched allocations come from one seed
  each and their *gap* is a single-pair estimate, as in 6.1.
- **2,048 is not the field's rule, it is comparability.** GPTQ and SparseGPT segment at the model's
  maximum context, not at 2,048 for statistical reasons; 2,048 is chosen here because published
  Qwen2.5-0.5B WikiText-2 numbers are at that context. A 4,096- or 32,768-token test was not run.
- **KL across contexts is not a bias.** Tables 6.3.1/6.3.3 list it, but KL at 2,048 compares against a
  different dense teacher; only same-context coverage deltas and PPL can be read as protocol bias.
- **WikiText-2 only, English only.** No C4 arm.
- **The prefix is a prefix, not a random sample.** A 40-window *spread* sample would be a different
  (and less biased) protocol; the parent audit measured it once (17.268 vs 16.529 dense), and it is not
  repeated here per configuration.

#### 11. Decision implications

| Decision | Evidence | Recommendation | Status |
|---|---|---|---|
| Keep the 40 × 512 prefix as the reported test protocol | tables 6.3.2–6.3.4: 6.8 % coverage, PPL −4…−8 %, arm gap −17…−27 %, CI 3.7× wider | Replace it | **Rejected** |
| Report the whole 2,048-token test stream | dense 13.076, staged 0.37150 / 18.481, flat 0.38676 / 18.759, fixed 0.49393 / 20.819 | Whole stream at 2,048 tokens for KL and PPL on the same windows | **Supported**; **requires adviser approval** (`CONTRACT` §VII, Ch. 3 §3.5) |
| Apply a constant KL offset to convert prefix → stream | ΔKL +6.4 % (fixed-rule) vs −0.8 % / −0.2 % (searched) | Do not; evaluate the stream | **Rejected** |
| State the context with every number | −21…−24 % PPL from 512 → 2,048 at fixed coverage | Mandatory in every table | **Supported** |
| Decouple test and calibration contexts in the config | `config.py:355` still forbids a 2,048-token test against a 512-token calibration split | Add `build.calibration.test_seq_len` (default = `seq_len`), use it for the test windows and the context cap; enabling it requires a database rebuild (fold into F6's pending rebuild) | **Implemented** (see §VII); rebuild + approval pending |

### 6.4 — Paired bootstrap and statistical uncertainty

**Status: deferred — not required for the freeze** (surveyed 2026-12-13). This section is a status
record and a regeneration spec, not an eleven-part experiment report: nothing was measured, so there is
nothing to report in that form.

**The data it needs does not exist.**

- `evaluate_test` returns sums only (`src/evohybrid/evaluate.py:40-56`); no result JSON under
  `outputs/results/` stores per-window KL or NLL, so per-window observations cannot be recovered from
  the arms' aggregates — and they must not be invented from them.
- There is no pilot *grid*: only seed 0 exists (`hybrid_t010_s0.json`, `hybrid_t030_s0.json`).
- Two of the five baseline arms — **prune-only and SVD-only search** — have no stored run at either
  budget. `baselines.json` is a 682-byte smoke-era aggregate with no allocations.
- The four arms that do exist at seed 0 (dense, fixed-rule, uniform, hybrid) would support a paired
  window bootstrap of **test noise**, for one search draw.

**Why it is deferred rather than run.**

1. It answers a reporting question, not a gate question. The open blockers are F6 (ladder values) and
   F7 (baseline equalisation); neither depends on an arm-level interval. F3's one-seed caveat is closed
   by the pre-grid re-run at seeds 0–2, not by a bootstrap: three seeds cannot yield a seed-level
   interval, only a spread.
2. Run on seed-0 data it would measure the wrong variance component. A window-paired interval on one
   search draw quantifies test-set noise, while the claim it would be attached to — "hybrid beats
   prune-only" — is a claim about the search. Reporting the first as the second would overstate
   confidence.
3. The regenerate-and-run step is a by-product of the grid. What is required: an optional
   `keep_windows` on `evaluate_test` returning per-window KL and NLL (instrumentation only —
   `eval_hash` hashes `raw["evaluation"]`, `src/evohybrid/config.py:97`, so aggregates, hashes and
   every reported number are unchanged), persisted in each result JSON; then the 42-run grid supplies
   arms × 3 seeds × per-window vectors.

**Regeneration spec, if it is ever run.** Per-window KL and NLL for every arm at every budget and seed on
the primary 146 × 2,048 test split; pairing verified by identical window indices; paired differences
per window pair; 10,000-resample paired bootstrap per arm pair; report mean difference, 95 % interval,
and whether the interval includes zero. The machinery already exists — `analyze_63.py` performs exactly
this on two configurations (`paired_searched`, `bootstrap_resamples` in `f63_comparison.json`).

**What it would change:** the wording of arm comparisons in Chapter 4 (effect size versus significance
claim), and nothing in the methodology. Deferred to the post-grid analysis.

### 6.5 — Calibration window-length comparison

**Status: complete** (probe 26, 2026-12-12; ≈2 min of GPU).

#### 1. Objective

Determine whether the calibration *window length* changes the activation statistics and the resulting
candidates, at a fixed total token budget: 128 windows × 512 tokens against 32 windows × 2,048 tokens,
both 65,536 tokens.

#### 2. Hypothesis

**H6.5a.** The two configurations produce the same rung errors and the same OBS selections within
sampling noise, because the covariance is an average over tokens and the token budget is matched.
**H6.5b.** Longer windows reduce the within-configuration doubling drift (fewer, longer samples are
less noisy per token).
**H6.5c.** If the two disagree, the difference is comparable in size to the sampling noise measured at
fixed length, so neither can be declared better on stability grounds.

#### 3. Experimental setup

| Item | Value |
|---|---|
| Sample A | the stored `cov` split: `perm[0:128]` of 512-token train windows = 65,536 tokens |
| Sample B | a fresh permutation of 2,048-token train windows, `default_rng([0, 2048])`, first 32 = 65,536 tokens |
| Nested halves | 64 × 512 and 16 × 2,048, for the within-configuration doubling drift |
| Spaces | 12 module/space pairs, as probe 19: layers 0/11/23 × {`intermediate`, `mlp_input`, `layer_input`, `o_input`} |
| Rungs | 960 MLP channels (30 of 152 groups), 3 query heads; SVD rank from the same MAC-matched formula (607 / 352) |
| Numerics | damped Hessian (1 %), float64, `cholesky_ex` status recorded |

#### 4. Configuration and parameters

```
--config configs/qwen05_probe.json   --db outputs/databases/qwen05_probe_v3 (test split 2,048; cov split unchanged)
sample A: 128 x 512  (65,536 tokens, the production split)
sample B:  32 x 2048 (65,536 tokens, permutation seed [0, 2048])
```

#### 5. Procedure

1. Collect the covariance for both samples and their halves on the same 12 spaces (three-layer forward).
2. Per module/space: damp, condition number (896-wide only), Cholesky status, OBS selection at the
   rung, whitened-SVD residual at the rung rank.
3. Compare between configurations (residual delta %, selection Jaccard) and within each configuration
   (half → full drift).

#### 6. Raw results

**Table 6.5.1 — the two calibration samples at matched tokens.**

| module | cond 512 | cond 2,048 | resid 512 | resid 2,048 | Δ resid % | OBS Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| L00.intermediate | — | — | 0.1651 | 0.1581 | 4.44 | 0.818 (5 groups) |
| L00.mlp_input | 7.43e+03 | 9.03e+03 | — | — | — | — |
| L00.layer_input | 3.02e+04 | 3.16e+04 | 0.0051 | 0.0050 | 2.80 | 1.000 (heads) |
| L00.o_input | 4.03e+04 | 4.37e+04 | 0.0214 | 0.0185 | **15.51** | — |
| L11.intermediate | — | — | 0.2027 | 0.1960 | 3.43 | 0.714 (9 groups) |
| L11.mlp_input | 4.06e+03 | 4.19e+03 | — | — | — | — |
| L11.layer_input | 1.29e+04 | 1.38e+04 | 0.0516 | 0.0488 | 5.77 | 1.000 (heads) |
| L11.o_input | 1.68e+04 | 2.07e+04 | 0.0840 | 0.0796 | 5.59 | — |
| L23.intermediate | — | — | 0.0822 | 0.0784 | 4.90 | 0.875 (4 groups) |
| L23.mlp_input | 2.44e+04 | 2.47e+04 | — | — | — | — |
| L23.layer_input | 9.37e+03 | 1.21e+04 | 0.0749 | 0.0717 | 4.46 | 1.000 (heads) |
| L23.o_input | 2.23e+04 | 2.55e+04 | 0.0644 | 0.0585 | 10.08 | — |

No Cholesky failure in either configuration (24/24 checkpoints). Every residual is *lower* at 2,048.

**Table 6.5.2 — within-configuration doubling drift** (half → full, percent of the full estimate). This
is the noise floor each configuration measures against; the 512 column reproduces probe 19 exactly
(2.84 / 1.53 / 1.70 / 1.83 / 1.20 / 1.71 / 2.20 / 1.30 / 7.52), which validates the pipeline.

| module | 64 → 128 at 512 | 16 → 32 at 2,048 |
|---|---:|---:|
| L00.intermediate | 2.84 | 2.70 |
| L00.layer_input | 1.53 | 0.29 |
| L00.o_input | 1.70 | 1.13 |
| L11.intermediate | 1.83 | 1.63 |
| L11.layer_input | 1.20 | 0.82 |
| L11.o_input | 1.71 | 2.79 |
| L23.intermediate | 2.20 | 3.78 |
| L23.layer_input | 1.30 | 2.55 |
| L23.o_input | **7.52** | **9.45** |

#### 7. Analysis

**(a) Window length is not immaterial.** Between configurations, the SVD residual moves by 2.8–15.5 %;
for the output-projection spaces it moves by 10–16 %, which is larger than the within-configuration
drift at either length (1.1–9.5 %). Every residual is lower at 2,048, i.e. the longer-window estimate is
systematically more optimistic about the same rung. The OBS group selection differs in 5, 9 and 4 of 30
groups (Jaccard 0.818 / 0.714 / 0.875) — as large as the churn produced by *doubling the sample* within
a configuration (2–4 groups), so H6.5a is refuted. Head selection is unaffected (1.000), as everywhere.

**(b) Longer windows are not more stable.** H6.5b is refuted: the drift is mixed — better at 2,048 for
five spaces (0.29 vs 1.53, 0.82 vs 1.20, 1.13 vs 1.70, 1.63 vs 1.83, 2.70 vs 2.84), worse for four
(2.55 vs 1.30, 2.79 vs 1.71, 3.78 vs 2.20, **9.45 vs 7.52**). The one space that already violates
6.2's 3 % criterion, layer-23 `o_proj` whitening, is worse at the longer window.

**(c) Neither can be declared better, and the study cannot fully separate length from text.** The two
samples are different windows of the same stream, so a between-configuration difference confounds
length with which tokens were averaged; forcing both onto the same text would require concatenating
non-adjacent 512-token windows into fake 2,048-token sequences, which is not a valid context. That is
why table 6.5.2 is the comparison that carries weight: it measures each configuration against its own
noise, and on that measure they are comparable.

**(d) 512 gets four times the windows for the same tokens.** 128 windows cover four times as many
distinct places in the text as 32 do. For an estimator whose selection churn is driven by near-ties in
group saliency (6.2), broader coverage is the property with a mechanism behind it, whereas "longer
windows" has only a field precedent (GPTQ and SparseGPT segment at the model's maximum context, not at
a statistically chosen length).

#### 8. Comparison with the existing baseline

The baseline is the production 128 × 512 split. Its drift column reproduces probe 19 to two decimals,
and its residuals are identical to probe 19's 128-window estimates (0.1651, 0.2027, 0.0822, 0.0051,
0.0516, 0.0749, 0.0214, 0.0840, 0.0644) — so the new arm is measured against a verified baseline, not a
re-measured one.

#### 9. Conclusion

**H6.5a — refuted.** Window length changes the rung residuals (2.8–15.5 %, always downward) and the MLP
group selection (18–29 % of groups).
**H6.5b — refuted.** Longer windows are not systematically more stable; the doubling drift is mixed and
worse for the one space that already fails the criterion.
**H6.5c — supported.** The between-configuration differences are of the same order as the
within-configuration noise, and the design cannot separate length from text, so neither length can be
justified over the other on stability grounds.

**Answer to the deliverable question:** window length *does* affect the statistics and the candidates,
but not in a direction that favours either choice. Keep **128 × 512** as the primary calibration split —
four times the text coverage per token, and the failing space is less bad there — and report the
**32 × 2,048 arm as the matched-token sensitivity check** rather than as an alternative. The choice of
512 is now measured, not untested.

#### 10. Limitations

- **Length is confounded with text.** The arms average different windows; no design using real
  sequences can hold both fixed.
- **One split seed, three layers, one model.** The rule transfers; the values do not.
- **One rung per space** (960 channels / 3 heads), as in 6.2 and probe 19.
- **`o_input` is the sensitive space** and it is also the one probe 14 never measured; the conclusion
  that 512 is preferable leans on it, so it should be re-checked if the o-projection path changes.
- **No full database was built at 2,048.** The comparison is on covariances and rung statistics; the
  OBS compensation and stored payloads would be identical by construction (same damping, same rungs).

#### 11. Decision implications

| Decision | Evidence | Recommendation | Status |
|---|---|---|---|
| Calibration window length | table 6.5.1/6.5.2: residuals 2.8–15.5 % apart, group sets 18–29 % apart, drift mixed | Keep **512 × 128** as primary; keep 2,048 × 32 as the matched-token sensitivity arm | **Supported** (no contract change needed — matches the parent audit's provisional position) |
| "512 is an untested choice" | 6.5 measured it | Retire the criticism: the choice is now evidence-backed | **Supported** |
| Longer windows buy stability | drift mixed, worse for the failing space | Do not adopt 2,048 as primary | **Rejected** |

---

## IV. Cross-experiment findings

6.1, 6.2 and 6.3 are complete; this section grows as the remaining experiments land.

1. **6.2 → 6.5.** The window-length experiment must be judged with the same doubling criterion, and it
   must include `o_input`, or it will again certify the SVD path for only one of the two matrices it
   protects. If 32 × 2,048 shows *smaller* drift than 128 × 512, that would weaken the case for
   256 × 512 and needs to be read together with 6.2's per-space table, not as a standalone number.
2. **6.2 → 6.1, confirmed by 6.1.** 6.2 found a rung's measured error stable across doublings
   (0.19–2.33 % at 128→256) while its removed-group set kept churning (up to 4 of 30 groups per
   doubling, no convergence by 512 windows). 6.1 is the search-level consequence: because the error is
   stable while the set is not, re-measuring survivors at higher fidelity is coherent — the
   database's entries remain valid estimates, and what changes is the noise in the decision. The set
   churn also bounds cross-calibration reproducibility: re-running the build with a different
   calibration sample would produce rungs with slightly different members at the same error.
3. **6.1 → 6.3, resolved and partly corrected.** 6.1's effect (0.011 nats/token on the test split)
   looked unresolvable at the current protocol because the parent audit's marginal SE (0.0127) was
   quoted for a different allocation. 6.3 measured it on these allocations: SE 0.0070, paired 95 % CI
   [+0.0045, +0.0171] — resolvable, if loosely. What the protocol really costs is the *size* of the
   gap (17–27 % understated) and the width of the interval (3.7×), not its existence.
4. **6.3 → 6.4.** 6.3 leaves per-window KL and NLL for four configurations at three protocols — a
   ready-made paired-bootstrap dataset, plus the demonstration that pairing, not token count alone, is
   what makes an arm comparison resolvable. 6.4 can use these vectors for the protocol question and the
   pilot-grid vectors for the arm question.
5. **6.1 ↔ 6.5.** The finalist block is 128 windows only because calibration uses 512-token windows.
   6.5 kept 512, so the 65,536-token finalist block stays 128 windows and 6.1's cost figures stand. The
   dependence is real in the other direction too: had 6.5 selected 2,048-token windows, the finalist
   block would be 32 windows and the schedule's per-evaluation cost would have to be re-measured — the
   schedule is costed *for this calibration context*, not for calibration in general.
6. **6.2 → 6.4.** Nothing yet; 6.4 is about test-window variance, a different split.

---

## V. Methodology decision log

Recommendations here are evidence-backed **proposals**. They do not become approved methodology by
being written down; the status column says what each one needs.

| Decision | Previous position | Experimental evidence | Recommendation | Status |
|---|---|---|---|---|
| Calibration sample size | 128 × 512 = 65,536 tokens | 6.2: second doubling halves the drift on 11/12 spaces; covariance cost 4.8 → 9.3 s | 256 × 512 = 131,072 tokens | **Supported** (config change; no contract wording change) |
| Calibration stopping rule (quantity) | relative Frobenius change < 1 % on doubling | 6.2: 1.39–7.66 % at 256, 0.79–5.91 % at 512; 0.2–4 M tokens to reach 1 % | reconstruction-error drift on doubling, not covariance convergence | **Supported**; **requires adviser approval** (methodology wording) |
| Calibration stopping rule (tolerance) | < 3 % proposed in the parent audit for every module | 6.2: 11/12 spaces pass at 128→256 (0.19–2.33 %); `L23.o_input` 7.03 %, still 4.36 % at 512 | keep < 3 % **per space**, report the exception; or pair it with an absolute floor (proposal below) | **Requires adviser approval** — the exception must be visible, not averaged away |
| **Proposed alternative not yet adopted** | — | 6.2: the failing space's absolute residual is small (0.069), so a 3 % *relative* band is a tight absolute band there (2.1e-3) | a two-sided rule, e.g. "ΔE < 3 % of E **or** ΔE < 5e-3 absolute", stated with the numbers that motivate it | **Pending** — would itself be a new criterion and needs sign-off before use |
| OBS group-selection convergence | implied by "the calibration subset has converged" | 6.2 table 6.2.5: 4/2/4 groups change per doubling, including 256→512; captured saliency stable to 0.23 pp | do not claim selection convergence; report error stability + captured-saliency stability | **Rejected** (as a criterion) — **supported** as a limitations statement |
| SVD rung selection | — | 6.2: ranks are MAC-matched constants (352/607) at every checkpoint | no rung selection to stabilise; residual is the quantity | **Supported** (definitional) |
| Calibration context 512 vs 2,048 | 512 (untested choice) | 6.5: 32 × 2,048 gives residuals 2.8–15.5 % lower and 18–29 % different MLP groups, but is not more stable (drift mixed, worse for the failing space) | **Keep 512 × 128** as primary; report 2,048 × 32 as the matched-token sensitivity arm | **Supported** — the choice is now measured |
| Search fitness budget | flat 8,192 tokens | 6.1: 30.5 % of decisions differ from the 8 K rule; held-out KL 0.0137 [0.0108, 0.0165] better; 3.77× wall clock | staged 8,192 → 32,768 → 65,536 (16 → 4 → 1) with a disjoint finalist block | **Supported for one seed**; multi-seed confirmation and adviser approval required |
| Finalist / screening block separation | one stored fitness block (64 windows) | 6.1: block B verified disjoint; the 64 K in-sample score overstates by ~0.002 nats/token | `build.calibration.n_fitness` 64 → 192; rebuild the database so the split is stored | **Supported** (config + rebuild) |
| Search cost model | 8,192 tokens, ~0.9 s/eval | 6.1: 0.915 / 6.757 / 13.488 s per eval at 8 K / 32 K / 64 K; 55.2 s per generation | re-cost the grid at the staged schedule (≈3.1 h per 200-generation run on this machine) | **Supported** (documentation) |
| Test coverage and context | 40 × 512 prefix (6.8 % of the stream) | 6.3: PPL understated 4–8 % for every configuration; KL bias is allocation-dependent (+6.4 % fixed-rule, −0.8 % searched); the arm gap grows 17–27 % on the stream; the paired interval narrows 3.7× | whole 2,048-token stream for KL and PPL on the same windows, context stated in every table | **Supported**; **requires adviser approval** (`CONTRACT` §VII, Ch. 3 §3.5) |
| Test/calibration context weld | `evaluation.test.context_len ≤ build.calibration.seq_len` | 6.3: the two knobs are independent; a 2,048-token test splits the same stream into 146 windows | `build.calibration.test_seq_len` (default `seq_len`) drives the test windows and the cap; `build_hash` changes only when it is set | **Implemented** with a config test; **one rebuild needed** — fold into F6's |
| Arm-level statistical claims at 3 seeds | paired bootstrap planned | 6.4 deferred: no per-window vectors, no 3-seed pilot, prune-only/SVD-only arms unrun | Report spread over seeds; if an interval is wanted, persist per-window KL and bootstrap post-grid | **Deferred** — no gate impact |

---

## VI. Remaining work before methodology freeze

| Blocker | Why it matters | Evidence required | Severity |
|---|---|---|---|
| Multi-seed confirmation of 6.1 | The held-out gain is one seed and the decision rule was written post hoc; the methodology claim needs a sign and a spread over seeds | The staged schedule at seeds 1 and 2 (≈3.1 h each) against flat-8K at the same seeds on current code (both arms post-E11), scored on a held-out block | **Pre-grid, not freeze-blocking** |
| `L23.o_input` exception | A per-space criterion failure in the SVD path, if left unstated, is the kind of finding a reviewer finds first | Either a 512-window build (verified here: 4.36 %, still fails) or an agreed re-expression of the tolerance | Blocking for freeze wording |
| F5 close-out | Measurement, code decoupling, config and the v3 rebuild are all done (probe 27 runs the production path at 2,048); only the signature is missing | Adviser decision on `CONTRACT` §VII + Ch. 3 §3.5 (wording drafted in §VIII) | **Adviser-gated only** |
| 6.4 paired bootstrap | Decides whether arm claims are significance claims or effect sizes | 6.4 deferred: no per-window vectors were persisted, no 3-seed pilot exists, prune-only/SVD-only arms unrun | Report the seed spread from the grid; persist per-window KL (`keep_windows`) if an interval is wanted | **Deferred** — no gate impact, optional post-grid |
| 6.5 window length | Closed — keep 512, sensitivity arm measured; determines the finalist block size (128 windows) | — | **Done** |
| Store the finalist block in the build | 6.1 derived block B at run time; the grid runner reads the stored split | `n_fitness` 64 → 192 + database rebuild | Operational |
| Adviser approval items | Fitness staging; Frobenius-rule wording; whole-stream test; the `diag` split; any new tolerance | This document, §V | Procedural |

---

## VII. Reproducibility and artifact index

### 6.1 — apparatus and artifacts

**Code changed or added** (the experiment's apparatus; no contract, database or project config was
modified):

| Path | What it is |
|---|---|
| `src/evohybrid/algorithm.py` | new `evolve_staged(...)`; `evolve` untouched, and a unit test asserts a one-stage schedule reproduces it exactly |
| `src/evohybrid/adapters/qwen.py` | `KLFitness(..., cache=False, chunk_tokens=…)` streamed reference; `log_softmax(..., dtype=float32)` (same maths, 3.4× faster at 152 k vocab) |
| `src/evohybrid/staged_run.py` | the runner: verifies block separation, drives either arm, writes the full record |
| `tests/test_staged_search.py` | 4 tests (one-stage ≡ flat, survivor counts, monotone history, bad survivor list) |
| `docs/audit/probes/analyze_61.py` | the comparison script (all tables above come from its output) |
| `docs/audit/probes/probe_22_heldout_64k.py` | the held-out block-C comparison with the paired bootstrap |

**Runs and outputs:**

| Path | What it is |
|---|---|
| `outputs/results/f61_flat8k_t020_s0.json` | flat-8K arm: config, init key, history, allocation, test metrics, timings, peak memory |
| `outputs/results/f61_staged_t020_s0.json` | staged arm: the same plus 200 per-generation stage records and per-stage eval counts |
| `outputs/results/f61_comparison.json` / `.md` | the comparison (identity checks, block diff, decision statistics, markdown fragment) |
| `docs/audit/probes/out/probe_22_heldout_64k.json` | per-window KL for both finalists on held-out block C + the bootstrap result |
| `outputs/logs/f61_flat8k.log`, `f61_staged.log`, `probe_22.log` | full stdout |

```bash
# both arms, sequentially (≈0.8 h + ≈3.1 h on this machine)
PYTHONPATH=src .venv/Scripts/python.exe -m evohybrid.staged_run \
    --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --mode flat   --target 0.2 --seed 0 --out outputs/results/f61_flat8k_t020_s0.json
PYTHONPATH=src .venv/Scripts/python.exe -m evohybrid.staged_run \
    --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --mode staged --target 0.2 --seed 0 --out outputs/results/f61_staged_t020_s0.json

PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/analyze_61.py \
    --flat outputs/results/f61_flat8k_t020_s0.json \
    --staged outputs/results/f61_staged_t020_s0.json --out outputs/results/f61_comparison.json
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_22_heldout_64k.py   # ≈1 min
```

### 6.2 — apparatus and artifacts

**Files added** (no tracked file was modified for 6.2):

| Path | What it is |
|---|---|
| `docs/audit/probes/probe_19_cov_stability_256.py` | the probe (probe 14's design + `o_input` + 256/512 arms + Cholesky flags + doubling criteria) |
| `docs/audit/probes/out/probe_19_cov_stability_256.json` | raw results, main run: per-checkpoint metrics, saliency vectors, removed sets, residuals, per-doubling criteria, timings |
| `docs/audit/probes/out/probe_19b_cov_512.json` | raw results, supplementary 256→512 arm |
| `docs/audit/probes/out/probe_19_run.log`, `probe_19b_run.log` | full stdout of both runs |
| `docs/audit/probes/out/_cfg_cov256.json` | the probe-private config (`n_cov` 256); a copy of `configs/qwen05_probe.json` with one field changed, **not** a project config |

**Baseline artifacts (unchanged):** `docs/audit/probes/probe_14_cov_stability.py`,
`docs/audit/probes/out/probe_14_cov_stability.json`.

**Commands** (from the repository root, project interpreter, ≈2.5 min main + ≈1.5 min supplement):

```bash
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_19_cov_stability_256.py
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_19_cov_stability_256.py \
    --ns 256,512 --out docs/audit/probes/out/probe_19b_cov_512.json
```

**Measured timings** (RTX 4060, this session): covariance collection over 3 layers — 4.81 s (128
windows), 9.28–9.78 s (256, across the two runs), 18.5 s (512); main run 103 s wall (six checkpoints,
12 spaces, 72 SVDs included); supplement ≈95 s wall, and re-running it reproduced every measured value
bit-for-bit (only the two wall-clock timing fields differ), so the probe is deterministic on this
machine. Peak VRAM was not instrumented in this probe; the forward uses the
same path as the database build, whose peak is 3.95 GB / 5.73 GB (build / search loop) per
`outputs/runtime/profile_10gen.json` **[doc]**.

**Seeds and state:** `torch.manual_seed(0)`, numpy seed 0, `split_seed 0`, model revision
`060db649…`. Re-running on the same checkpoint and split seed reproduces tables 6.2.1–6.2.5
bit-for-bit on this machine, and the 128-window fields are also identical to probe 14's stored JSON —
the cross-check used here. For 6.1 the same holds: the two runs record `init_chromosome_key =
0500000002…` and matching build/search hashes, so the pair is reproducible from the recorded artifacts.

### 6.3 — apparatus and artifacts

**Code changed** (this is F5's "decouple the contexts" half; the measurement half needs no code):

| Path | Change |
|---|---|
| `src/evohybrid/adapters/qwen.py` | `load_splits` segments the held-out stream at `build.calibration.test_seq_len` (default `seq_len`, so existing configs hash and behave identically) and records it in the split meta |
| `src/evohybrid/config.py` | `evaluation.test.context_len` is capped by `test_seq_len` instead of `seq_len` |
| `tests/test_config_validation.py` | new test: a 2,048-token test is rejected until the split is built at that length, and the key changes `build_hash` (so a rebuild is unavoidable) |

`test_seq_len` is *implemented but not enabled* in `configs/qwen05_probe.json`: turning it on changes
`build_hash` and requires rebuilding the database (the test split is stored in `calibration.safetensors`).
Fold that into F6's pending rebuild rather than doing two.

**Probe, analysis and outputs:**

| Path | What it is |
|---|---|
| `docs/audit/probes/probe_25_test_protocol.py` | the probe: four configurations × three protocols, per-window KL/NLL, self-check against the stored test split |
| `docs/audit/probes/out/probe_25_test_protocol.json` | raw results: twelve evaluations, per-window vectors, coverage/context deltas |
| `docs/audit/probes/analyze_63.py` | tables 6.3.1–6.3.4 and the paired bootstrap |
| `outputs/results/f63_comparison.json` / `.md` | analysis output |
| `outputs/logs/probe_25_test_protocol.log` | full stdout |

```bash
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_25_test_protocol.py   # ≈13 min
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/analyze_63.py
```

**Measured timings:** current 40×512 ≈ 5–6 s per configuration; stream@512 ≈ 60–83 s; stream@2,048
≈ 97–177 s (batch 1, because a 2-window 2,048 batch needs ~5 GB of float32 softmax buffers). Whole
experiment ≈ 13 min of GPU. Determinism: the probe reproduces the production numbers exactly (dense
16.530/17.198/13.076 vs probe 16's 16.529/17.198/13.076; staged 0.36284 and flat 0.37405 match the 6.1
run JSONs), and it asserts its own 512-window split equals the stored one before measuring.

### 6.5 and the F5 close-out — artifacts

| Path | What it is |
|---|---|
| `docs/audit/probes/probe_26_calibration_window_length.py` | 128 × 512 vs 32 × 2,048 at matched tokens, with nested halves for the within-configuration drift |
| `docs/audit/probes/out/probe_26_calibration_window_length.json` | raw per-space metrics for both samples and both halves |
| `docs/audit/probes/probe_27_production_2048_protocol.py` | proves the production `evaluate_test` path runs the stored 146 × 2,048 split |
| `docs/audit/probes/out/probe_27_production_2048_protocol.json` | split-equality checks + dense/staged KL and PPL at 2,048 |
| `configs/qwen05_probe.json` | `test_seq_len: 2048`, `n_test: 146`, `evaluation.test` = 146 windows / 2,048 tokens / batch 1 |
| `outputs/databases/qwen05_probe_v3` | rebuilt database (455 s, 3.7 GB) whose stored test split is 146 × 2,048; `cov`/`diag`/`fitness` verified tensor-identical to v2 and the test stream verified identical on the 20,480-token overlap |
| `outputs/logs/build_v3_test2048.log`, `probe_26.log`, `probe_27.log` | stdout |

```bash
PYTHONPATH=src .venv/Scripts/python.exe -m evohybrid.database build \
    --config configs/qwen05_probe.json --out outputs/databases/qwen05_probe_v3      # 455 s
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_26_calibration_window_length.py
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_27_production_2048_protocol.py
```

**v2 is kept.** `qwen05_probe_v2` stays on disk so the 6.1–6.3 run JSONs remain reproducible against
their recorded `build_hash`; v3 differs from it only in the stored test tensors. F6's ladder change will
require a v4 rebuild — the sequence is v2 (pre-2,048 test) → v3 (test split decoupled) → v4 (ladder).

---

## VIII. Freeze-gate resolutions

Which gates this session can move, the rule or wording applied, the evidence, and what remains a
signature rather than a measurement.

### F3 — staged fitness (6.1): **resolved, adopt provisionally**

The gate asks for "the pre-registered decision rule applied". **No such rule existed anywhere in
`docs/vault`** — the only mention of one is the gate row itself. Rather than claim a pre-registration
that never happened, the rule is declared here and its status stated:

> **Rule (declared 2026-12-12, after the measurement; not pre-registered).** Adopt the staged schedule
> as the search's fitness protocol if, at equal realised whole-model MACs inside the 0.5 pp band:
> (i) the final allocation differs from the flat-8 K run in at least 10 % of blocks; (ii) the held-out
> KL difference favours staging with a 95 % interval excluding zero; and (iii) the wall-clock cost is no
> more than 5× the flat-8 K run. Otherwise keep the flat budget.

| condition | measured | result |
|---|---|---|
| (i) allocation differs in ≥ 10 % of blocks | 24 / 48 blocks = 50 % (8 operator changes) | pass |
| (ii) held-out KL favours staging, 95 % CI excludes 0 | +0.01371 nats/token [+0.01081, +0.01646] on 65,536 held-out tokens | pass |
| (iii) cost ≤ 5× flat-8K | 3.77× (0.82 h → 3.08 h) | pass |

**Verdict: adopted.** Qualifiers that must travel with the claim: the rule was written after seeing the
data, so it is a *decision rule*, not a pre-registration; the effect is measured on one seed (the
interval is over windows, not over search seeds); and both arms ran the pre-E11 mutation set, so the
pair describes the search as it was before the cross-type move landed. The confirmation that closes
those qualifiers is a pre-grid re-run at seeds 0–2 on current code — 4 h per seed-pair on this machine,
which is inside the grid's own budget, not a new experiment.

### F4 — calibration criterion (6.2): **resolved, wording ready for signature**

The gate's "done when" is "one sentence in Ch. 3 that the measured tables actually satisfy". The
sentence the tables satisfy is:

> Covariance calibration is accepted on an *error-stability* criterion, not on convergence of the
> covariance matrix itself: for every measured module/space, the whitened-SVD reconstruction residual at
> the deepest retained rung must change by less than 3 % when the calibration sample doubles. At 256
> windows × 512 tokens that holds for eleven of the twelve measured pairs (0.19–2.33 % on the 128→256
> doubling); it does not hold for the output-projection whitening in the final layer (7.0 % at 128→256,
> 4.4 % at 256→512), which is reported as a known exception rather than averaged away. The relative
> Frobenius change of the covariance is reported as a diagnostic, not as a stopping rule: it is
> 1.4–7.7 % at 256 windows, and reaching 1 % would take 0.2–4 M tokens without changing any retained
> rung.

Backing numbers: §6.2 tables 6.2.1–6.2.5 (256 and 512 windows, twelve spaces, 96/96 Cholesky successes).
The alternative the parent audit floated — a two-sided "ΔE < 3 % **or** ΔE < 5e-3 absolute" rule — is
**not** adopted: it was invented after seeing the one failing space and would need its own
justification. The exception is named instead.
**Remaining:** the adviser's signature and the Ch. 3 §3.3 edit.

### F5 — test protocol (6.3): **resolved in code and measurement, signature pending**

| F5 item | status | evidence |
|---|---|---|
| Decouple the context knobs | **done** | `build.calibration.test_seq_len` (default `seq_len`) drives the test segmentation and the context cap; `tests/test_config_validation.py` covers it; existing configs hash identically when the key is absent |
| Whole-stream 2,048 evaluation | **done and live** | config is `n_test 146` / `context_len 2048` / `batch_size 1`; database v3 stores the 146 × 2,048 split; the production `evaluate_test` path returns dense PPL **13.076** and staged **KL 0.37150 / PPL 18.481** at 298,862 tokens (probe 27), identical to probe 25's protocol measurement |
| Adviser sign-off | **drafted** | see the protocol sentence below |

The protocol sentence for `CONTRACT` §VII and Ch. 3 §3.5:

> Primary test protocol: the whole WikiText-2 test stream, segmented into non-overlapping 2,048-token
> windows (146 windows, 298,862 Qwen tokens). KL to the dense teacher and perplexity are computed on the
> same tokens at that context, and the context is stated in every table. The former 40-window ×
> 512-token prefix (6.8 % of the stream) is retired: it understates perplexity by 4–8 % for every
> configuration, understates arm differences by 17–27 %, and its KL bias changes sign with the
> allocation, so no correction can be applied to it.

### G6 — calibration window length (6.5): **resolved, keep 512**

At matched tokens the 2,048 arm shifts every estimated residual by 2.8–15.5 % (always downward) and
changes the MLP group set in 18–29 % of groups, so window length is not immaterial — but it is not more
stable either (doubling drift 0.29–9.45 % at 2,048 against 1.20–7.52 % at 512, and worse for the one
space that already fails the 3 % criterion). 512 also gives four times the text coverage per token.
**Keep 128 × 512; report the 32 × 2,048 arm as the matched-token sensitivity check; stop describing 512
as untested.** Details in §III 6.5.

### Gate status after this session

| gate | before | now | remainder |
|---|---|---|---|
| F3 | blocker, running | **closed — adopt provisionally** | pre-grid re-run at seeds 1–2 on current code; adviser notified |
| F4 | blocker, adviser | **closed — wording ready** | adviser signature; Ch. 3 §3.3 edit |
| F5 | blocker | **closed — protocol live, code decoupled** | adviser signature; `CONTRACT` §VII / Ch. 3 §3.5 edit |
| G6 | pre-grid item | **closed — keep 512** | none |
| 6.4 | — | **deferred**: no per-window vectors, no 3-seed pilot, two arms unrun; feeds no gate | post-grid, only if an arm-level interval is wanted |

**What is deliberately not claimed:** none of the three closures is a methodological approval. F3 is a
one-seed result with a post-hoc rule; F4 and F5 need the adviser's signature on wording this document
only drafts. What the audit establishes is that no *measurement* remains outstanding for those gates —
only decisions.
