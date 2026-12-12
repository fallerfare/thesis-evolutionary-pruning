# Validation experiments audit (Part VI) — working document

**Date:** 2026-12-12 · **Branch:** `1.5b` · **Commit:** `fcf6f10` (+ uncommitted probe additions listed in §VII)
**Model:** `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987`
**Parent audit:** [`docs/audit/sampling_and_evaluation_audit_2026-12-12.md`](sampling_and_evaluation_audit_2026-12-12.md) §6 (Part VI)
**Scope:** execute the five validation experiments proposed in Part VI, record what was measured, and
decide which methodological recommendations the evidence supports. No methodology was changed to
make a result look successful; `AGENTS.md` and `CONTRACT.md` are unchanged.

**Claim tags** (same convention as the parent audit): **[code]** read in the repository at
`path:line` · **[measured]** produced by a probe in this session on the real checkpoint, raw JSON in
`docs/audit/probes/out/` · **[calc]** arithmetic on measured numbers, method stated · **[doc]**
stated in `CONTRACT.md` / `AGENTS.md` / the Chapter 3 draft · **[deduced]** inference from a stated
mechanism · **[unverified]** not measured.

**State of this document:** live. Updated after each experiment. 6.2 is complete; 6.1 is running
(design and pre-run findings recorded, results pending); 6.3, 6.4 and 6.5 carry their planned
configuration only.

---

## I. Executive summary

| # | Experiment | Status | One-line result |
|---|---|---|---|
| 6.1 | Staged evolutionary fitness evaluation | **Running** (≈4.5 h) | Design and apparatus recorded; flat-8K and staged 200-generation runs in flight |
| 6.2 | Calibration stability at 256 windows | **Complete** | The 1 % Frobenius rule is not met at 256 windows anywhere (1.4–7.7 %); the proposed <3 % reconstruction-error rule holds in 11 of 12 measured spaces at 128→256 but **fails for layer-23 `o_proj` whitening (7.0 %)**, which still fails at 512 windows (4.4 %) |
| 6.3 | Test protocol and bias | **Pending** | — |
| 6.4 | Paired bootstrap and statistical uncertainty | **Pending** | — |
| 6.5 | Calibration window-length comparison | **Pending** | — |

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

**Methodological decisions this evidence supports** (not yet approved — see §V): raise the
calibration sample to 256 × 512 tokens; replace the 1 % Frobenius stopping rule with a
reconstruction-error rule; and **stop describing MLP OBS group selection as converged**, since it is
not. Outstanding before freeze: 6.1 (the blocking experiment), plus resolution of the `L23.o_input`
exception — either report it as a per-space exception or widen the criterion's tolerance/units, both
of which need adviser sign-off.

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

**Status: running** (flat-8K baseline, then staged; started 2026-12-12 18:33, expected ≈4.5 h total).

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

**In progress.** Cost model measured during the smoke runs (RTX 4060, this session, single arm on an
otherwise idle card):

| Stage | Tokens | Reference | Median s/eval | Notes |
|---|---:|---|---:|---|
| screen | 8,192 | cached (2.49 GB CPU fp16) | 1.0–1.25 | production path; 16 evals/generation |
| mid | 32,768 | streamed, 16,384-token chunks | 7.4 | 4 evals/generation |
| finalist | 65,536 | streamed, 16,384-token chunks | 15.0 | 1–2 evals/generation |

Implied: flat 200 × 16 × ~1.0 s ≈ **0.9 h**; staged 200 × (16·1.0 + 4·7.4 + 1·15.0) ≈ **3.4 h**.
The streamed stages are ~2.5× the cached cost per token (the reference forward is recomputed per
candidate and `compressor.apply` costs ~0.37 s per chunk), which is the price of not needing the
19.9 GB cache; the audit's 5.65 s/eval figure for a 64 K evaluation does not survive this machine's
allocator behaviour.

Diagnostic note: three earlier timing attempts were discarded because an orphaned python process from
a killed probe held 12 GB RAM / ~7 GB VRAM and kept the card at 100 %; under WDDM that made every
measurement 4–5× slow. All numbers above are from a verified-idle card (815 MB used before launch).

#### 7–11. Analysis, comparison, conclusion, limitations, decision implications

**Pending** — filled from `f61_flat8k_t020_s0.json`, `f61_staged_t020_s0.json` and the per-generation
records when the runs finish. The comparison will report: final chromosome and per-block
operator/level allocation (48 blocks), realised whole-model and target-block MACs, test KL and PPL
at equal realised MACs, both arms' finalists scored on all three fidelities, history and convergence,
unique evaluations per stage, wall-clock, peak VRAM/RAM, and the generation-level
"would 8 K have decided differently" statistic from the staged records.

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

**Status: pending.** Planned: dense, fixed-rule (20 % whole-model) and one searched configuration,
each evaluated with (a) the current 40 × 512-window protocol and (b) the whole 2,048-token test
stream; report the paired difference in test KL and PPL. Note the config cap
`config.py:355` (`evaluation.test.context_len ≤ build.calibration.seq_len`) — a 2,048-token test
context cannot be configured against a 512-token calibration split without an implementation
change, which will be recorded when 6.3 starts.

### 6.4 — Paired bootstrap and statistical uncertainty

**Status: pending.** Planned: recover per-window KL vectors for the pilot-grid arms, verify the
windows are paired across arms, form paired differences, bootstrap a 95 % interval, and report where
the interval includes zero. If the per-window vectors were not persisted by the pilot runs, this
experiment becomes "specify what must be regenerated" rather than an analysis — to be established
from `outputs/results/` when it starts.

### 6.5 — Calibration window-length comparison

**Status: pending.** Planned: 32 windows × 2,048 tokens against the existing 128 × 512, both
65,536 tokens, same splits and damping; compare Frobenius drift, OBS selections, SVD residual and
conditioning. This experiment inherits 6.2's finding and must use the same criterion form — including
the `o_input` space, without which it would repeat probe 14's blind spot.

---

## IV. Cross-experiment findings

Only 6.2 is complete, so this section is short by construction; it is updated as results arrive.

1. **6.2 → 6.5.** The window-length experiment must be judged with the same doubling criterion, and
   it must include `o_input`, or it will again certify the SVD path for only one of the two matrices
   it protects. If 32 × 2,048 shows *smaller* drift than 128 × 512, that would weaken the case for
   256 × 512 and needs to be read together with 6.2's per-space table, not as a standalone number.
2. **6.2 → 6.1.** The staged search makes discrete decisions on rungs whose errors 6.2 shows to be
   stable (0.19–2.33 %) while their channel sets are not. That is the regime staging is designed
   for: re-evaluating a survivor at higher fidelity is only meaningful if the fidelity changes the
   measured error, and 6.2 says the *error* is what converges. It also means a search result's
   reproducibility across calibration sizes is limited by the set churn, not by the error — a point
   that belongs in 6.1's discussion if allocations differ between the flat and staged runs.
3. **6.2 → 6.4.** Nothing yet; 6.4 is about test-window variance, a different split.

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
| Calibration context 512 vs 2,048 | 512 (untested choice) | none yet | — | **Pending** (6.5) |
| Search fitness budget and staging | flat 8,192 tokens | none yet | — | **Pending** (6.1) |
| Test coverage and context | 40 × 512 prefix | none yet | — | **Pending** (6.3) |
| Arm-level statistical claims at 3 seeds | paired bootstrap planned | none yet | — | **Pending** (6.4) |

---

## VI. Remaining work before methodology freeze

| Blocker | Why it matters | Evidence required | Severity |
|---|---|---|---|
| 6.1 staged vs flat-8K search | The entire fitness-schedule recommendation rests on whether staging changes the *result*, not just rank order | One 200-generation pair of runs, same seed/`init_chromosome`; allocation, MACs, test KL/PPL, history, cost | **Blocking** |
| `L23.o_input` exception | A per-space criterion failure in the SVD path, if left unstated, is the kind of finding a reviewer finds first | Either a 512-window build (verified here: 4.36 %, still fails) or an agreed re-expression of the tolerance | Blocking for freeze wording |
| 6.3 test-protocol bias | Chapter 4 numbers cannot be called "WikiText-2 test" until the prefix bias is converted from one allocation to the result range | Three configurations × two protocols | Needed before Chapter 4 |
| 6.4 paired bootstrap | Decides whether arm claims are significance claims or effect sizes | Per-window KL vectors for the pilot arms | Needed before Chapter 5 |
| 6.5 window length | The one literature-disputed calibration choice | 32 × 2,048 arm | Not blocking alone |
| Adviser approval items | Frobenius rule wording; 256-window config; any new tolerance | This document, §V | Procedural |

---

## VII. Reproducibility and artifact index

**Files added by this experiment** (no tracked file was modified; `git status` shows only these):

| Path | What it is |
|---|---|
| `docs/audit/probes/probe_19_cov_stability_256.py` | The probe (probe 14's design + `o_input` + 256/512 arms + Cholesky flags + doubling criteria) |
| `docs/audit/probes/out/probe_19_cov_stability_256.json` | Raw results, main run: per-checkpoint covariance metrics, saliency vectors, removed sets, residuals, per-doubling criteria, timings |
| `docs/audit/probes/out/probe_19b_cov_512.json` | Raw results, supplementary 256→512 arm |
| `docs/audit/probes/out/probe_19_run.log`, `probe_19b_run.log` | Full stdout of both runs |
| `docs/audit/probes/out/_cfg_cov256.json` | The probe-private config (`n_cov` 256); a copy of `configs/qwen05_probe.json` with one field changed, **not** a project config |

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
`060db649…`, config hash implicit in `_cfg_cov256.json`. Re-running on the same checkpoint and split
seed reproduces tables 6.2.1–6.2.5 bit-for-bit on this machine (the 128-window fields are also
identical to probe 14's stored JSON, which is the cross-check used here).
