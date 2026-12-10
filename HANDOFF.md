# HANDOFF — contract alignment v2

Branch: `alignment-v2`. This is the block-level cutover described by
`docs/misc/CONTRACT_ALIGNMENT_IMPLEMENTATION_updated.md` (revision 3). The old per-linear
prototype (`qwen_model.py`, `LevelGrid`, `--step/--max-level`, v1 manifests) is deleted, not
aliased.

## Status at handoff

Implemented: WP1–WP8 (accounting/config, adapter/D1, database v2, search, evaluation split,
baselines/grid, profiler, tests/docs). Verified end to end on the real `Qwen/Qwen2.5-0.5B`
checkpoint:

- 52 tests pass with `EVOHYBRID_SLOW=1` (38 default tests + 14 real-checkpoint/database tests).
- Smoke database: 48 blocks, 2-rung local ladder, **1.845 GB**, built in **313 s**.
- Probe database: 48 blocks, full ladder, **3.951 GB** (predicted 3.951 GB), built in **455 s**
  including covariance collection and writes.
- 10-generation certification profile (λ=16, 160 evaluations): **0.925 s/eval median**,
  predicted full 200-generation search **0.82 h**, peak VRAM **5.73 GB** (limit 8), database
  **3.95 GB**. See `outputs/runtime/profile_10gen.json`.
- Real searches, baselines, grid runner, streamed test KL/PPL, and the profiler all executed on
  the probe database.

Not done: the 144–240 h experiment grid, the 3-seed finalists, zero-shot metrics, LoRA recovery,
the compensation ablation, sequential prune-then-SVD, and deployed latency measurement. These are
§13 deferrals in the plan, not hidden omissions.

## Audit C1 fix (2026-12-10)

`gate`/`up` were whitened and scored with the attention-input covariance (`q_proj` input) instead
of the MLP input (`post_attention_layernorm` output). Both are 896 wide, so nothing in the shapes
or dimension checks could catch it.

- New covariance key `L{layer}.mlp_input`, hooked on `gate_proj` (the hook raises if the width is
  not the hidden size; the old silent accumulation into a fixed buffer is gone). `gate`/`up` SVD
  factors and their proxy errors now use it; `q` keeps `layer_input`, `o` keeps `o_input`, `down`
  keeps `intermediate`.
- `config.BUILD_CODE_VERSION = 2` is folded into `build_hash`. Every database built before this
  change is stale: `--resume` raises, and `search`/`baselines`/`experiments` refuse to run against
  it. The smoke database was rebuilt (**1.845 GB**, **311 s**); the probe database has **not** been
  rebuilt and its previous results remain withdrawn.
- Measured on the smoke calibration windows: `tr H_L00[layer_input] = 11.79`,
  `tr H_L00[mlp_input] = 372.60` (audit: 11.30 / 368.11); the collected `mlp_input` equals the Gram
  of the `post_attention_layernorm` output to 1.3e-6 (float32 accumulation), and
  `gate_proj` input == `up_proj` input == that output exactly.
- L00 MLP SVD: executed block-output error at rung 1 **14.18% → 9.72%**, rung 2 **21.99% → 15.43%**
  (smoke ladder, rank 682 / 607). The stored proxy moved **2.58% → 4.72%** at rung 1 — it now
  shares the covariance with the factorization instead of under-reporting by 5.5×.
- Attention candidates are bit-identical under both covariance maps (regression test
  `test_attention_block_ignores_mlp_input_covariance`), i.e. no unrelated projection changed.

## What changed

| Path | Change |
|---|---|
| `src/evohybrid/contract.py` | New single source of truth for locked MAC constants, per-block cost equations, budget floors/bands, target conversions, and prune↔SVD rank pairing. |
| `src/evohybrid/config.py` | New schema v2 (`build` / `search` / `evaluation` / `runtime`), strict validation, canonical `build_hash` / `search_hash` / `eval_hash`. |
| `src/evohybrid/adapters/base.py` | `BlockSpec`, `BlockEntry`, `ModelAdapter` protocol. |
| `src/evohybrid/adapters/qwen.py` | 48 block discovery, four covariance input spaces, four disjoint splits, `SVDLinear`, `SearchedAttention` with explicit query→KV gather, `Qwen2BlockCompressor`, `KLFitness`. |
| `src/evohybrid/database.py` | Rewritten around block candidates: group OBS with group saliency/compensation, joint MLP rows/columns, whole-head attention removal, whitened SVD for q/o/gate/up/down, actual MACs, switch table, storage guard, manifest v2, `build`/`info` CLIs. |
| `src/evohybrid/algorithm.py` | Rewritten search: 48-gene chromosome, integer actual-MAC band, independent level and operator mutations, all arms, result schema, seed/checkpoint support. |
| `src/evohybrid/evaluate.py` | New streamed test evaluation: dense and compressed forwards per batch, KL and PPL on identical truncated windows. |
| `src/evohybrid/baselines.py` | Dense / fixed-rule / uniform / saved-result matched table with test metrics. |
| `src/evohybrid/experiments.py` | New arms × targets × seeds runner with matched-realized summary. |
| `src/evohybrid/benchmark.py` | New stage/per-eval/memory/disk profiler and full-search prediction. |
| `configs/qwen05_probe.json` | Full probe config (D1 mapping, 10 pp MLP ladder + cap, 1-head attention rungs, SVD matched to prune rungs). |
| `configs/qwen05_smoke.json` | Small local ladder for tests and smoke runs. |
| `tests/` | Accounting, config, OBS/SVD math, search band fuzz, data separation, D1 real-checkpoint equivalence/cache, database round trip. |
| `README.md`, `docs/vault/deviation_map.md`, `docs/vault/PIPELINE.md`, `AGENTS.md` | Updated to the executed pipeline; deviation statuses closed/partial/deferred. |

Deleted: `src/evohybrid/qwen_model.py`, `src/evohybrid/smoke_test.py`, `tests/test_package.py`,
the shared 5% `LevelGrid`, per-linear ladders, and the v1 manifest reader. v1 databases are
rejected with a format-version error.

## Contract invariants now enforced

- 48 searchable blocks: 24 attention (`q_proj` + `o_proj`, k/v dense) and 24 MLP
  (`gate_proj` + `up_proj` + `down_proj`).
- Counted MACs: q, k, v, o, gate, up, down, `lm_head`; per-token; `lm_head` = 136,134,656,
  target blocks = 357,826,560, whole model = 493,961,216.
- Candidates store MACs computed from executed shapes, never from a nominal percentage.
- Budget: `B_lo(R) ≤ LM_HEAD + Σ actual_b ≤ B(R)`, integer arithmetic, floor on the upper bound.
- MLP OBS: 32-channel groups, gate/up rows and down columns removed together, all three credited,
  group saliency `tr(W_g (Hinv_gg)^-1 W_g^T)`, compensation `-W_g (Hinv_gg)^-1 Hinv_gM`.
- Attention OBS: one whole query head per rung, q rows/bias and matching o columns, k/v untouched,
  group saliency, no hidden-dimension q pruning.
- Attention switch to SVD uses rank `448 − 32h`, exactly the same attention-block MACs; MLP ranks
  are solved from prune-rung MACs and stay inside the 0.1% pairing tolerance.
- Search fitness on `fitness` only; final KL and PPL on `test` only, same context; `diag` only for
  proxy errors; all four splits disjoint.
- Result JSON carries build/search/eval hashes, target/realized MACs, band, allocation, history,
  timings, versions, seed, and test metrics.

## Quickstart

All commands run from the repository root with the virtual environment activated.

Build the probe database (~20–30 min, ~4 GB, depends on the HF cache being warm):

```text
python -m evohybrid.database build --config configs/qwen05_probe.json --out outputs/databases/qwen05_probe_v2
python -m evohybrid.database info  --db outputs/databases/qwen05_probe_v2
```

Inspect the ladder and MACs without a model: `info` prints each rung's prune parameter, SVD rank,
actual MACs, switch-table delta, target conversions, and predicted vs written storage.

Run one arm:

```text
python -m evohybrid.algorithm --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --target 0.20 --strategy hybrid --seed 0 --generations 200 --lam 16 \
    --out outputs/results/hybrid_t020_s0.json
```

`--strategy` / `--arm`: `hybrid`, `prune`, `svd`, `fixed_operator`, `fixed_rule`, `uniform`,
`random`. Run-only overrides are target, strategy, seed, generations, λ, patience, p_op_switch,
output, and device.

Baselines and grid:

```text
python -m evohybrid.baselines --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --target 0.20 --results outputs/results/hybrid_t020_s0.json --out outputs/results/baselines.json

python -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --targets 0.10 0.20 0.30 --seeds 0 1 2 --out-dir outputs/results/grid
```

Certify runtime before launching a grid:

```text
python -m evohybrid.benchmark --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --target 0.10 --generations 10 --lam 16 --seed 0 \
    --profile-out outputs/runtime/profile_10gen.json
```

Tests:

```text
python -m pytest tests -q                 # 35 fast tests
EVOHYBRID_SLOW=1 python -m pytest tests -q # + real checkpoint / smoke database (48 total)
```

The smoke database is at `outputs/databases/qwen05_smoke_v2`; rebuild it with
`configs/qwen05_smoke.json` if absent (the slow database tests skip when it is missing).

## Verification evidence

| Check | Result |
|---|---|
| Locked MACs and budget floors | Match 493,961,216 / 357,826,560 / 136,134,656 and the four target conversions exactly. |
| Config validation | Missing D1 mapping, non-one head step, target above envelope, bad band delta, bad rung spacing all fail loudly. |
| Group OBS | Snapshot columns equal the least-squares compensation `W_M + W_G H_GM H_MM^-1` to 1e-10. |
| Whitened SVD | Residual `‖(W−W_r)L‖_F²` equals the discarded singular-value sum; full rank reconstructs W. |
| Coupled MLP removal | Compact gate/up/down block equals the dense block with the removed down columns zeroed. |
| D1 attention | Dense round trip exact; uneven retained sets (13, 12, 10, 8 heads) equal the zeroed-o reference; mapping/projection/MAC checks pass; prefill + incremental decode match the zeroed-o reference (atol 1e-4). |
| Budget fuzz | 10,000 random mutations never leave the band. |
| Operator independence | Operator switches change no rung and pass the switch-table tolerance. |
| Data separation | `cov`/`diag`/`fitness` windows disjoint; `test` from the held-out stream. |
| Dense evaluator | Dense entries give KL ≈ 0 and PPL equal to dense PPL within 1e-4 relative. |
| Database round trip | Payload shapes reproduce every stored `actual_macs`; dense and block applications run; storage prediction within 10%. |
| Probe search | 1/8/20-generation runs at 20% completed; every best allocation in band. |
| Profile | 0.925 s/eval median, 0.82 h predicted full search, 5.73 GB peak VRAM, 3.95 GB disk. |

Observations from the probe search (not final results, 1 seed, 20 generations, λ=8, 20% target):

- D9 `uniform_operator_rule="proxy"` initialises every block to SVD (local proxy prefers it) and
  starts at **2.865** nats/token; after 20 generations it reaches **1.327**.
- `uniform_operator_rule="fixed_rule"` (attention SVD / MLP prune) starts at **0.567** and reaches
  **0.493** after the same budget, beating the static fixed rule.

The local proxy ranking is therefore a poor global prior on this database. The option is
search-time, is recorded in `search_hash`, and does not change the database. Default remains
`proxy` to follow D9; for the grid, `"fixed_rule"` is the evidence-supported setting pending
adviser sign-off.

## Open decisions and deviations needing sign-off

1. **D1 compatibility (adviser approval).** The selected direction is one query head per attention
   rung with an explicit original query-to-KV map. The adapter reuses the installed HF Qwen2
   attention primitives (RoPE, attention interface, cache) and passes dense/uneven/cache
   equivalence tests, but it is not the unmodified stock `Qwen2Attention.forward` for pruned
   blocks. If `AGENTS.md`'s real-HF-forward rule is read strictly, obtain adviser approval before
   treating these results as final. Do not port this mapping to another GQA layout without an
   architecture audit.
2. **Uniform/fixed-rule band repair (methodology interpretation).** One rung on every block of a
   type moves the whole model by 0.42 pp (MLP) / 0.56 pp (attention). A strictly uniform ρ
   therefore cannot hit a 0.5 pp band at 10/20/30/40%. `SearchProblem._repair` implements the
   plan's “repair toward the band” as the fewest single-block rung moves, preserving the operator
   rule. This makes the static arms matched but no longer strictly uniform; `result_to_dict`
   records `allocation_repairs` and `uniform_rho`. Set `search.allocation_repair=false` to make
   the pipeline fail loudly instead. This needs a sentence in Chapter 3 and adviser sign-off.
3. **D9 operator prior.** `search.uniform_operator_rule="proxy"` (the plan's recommendation)
   selects the per-block lower proxy error; on the real database that is SVD for MLP, while global
   KL strongly prefers OBS. The alternative `"fixed_rule"` starts at the attention-SVD/MLP-prune
   rule and makes the hybrid start at its own baseline. The option is search-time and hash-visible;
   the default is `proxy` to follow D9, but the 20-generation evidence above argues for
   `"fixed_rule"` in the grid.
4. **D5 test context.** The config uses 512-token test windows, matching the stored windows and
   keeping KL/PPL identical. 2048 with streaming is not certified.
5. **Runtime.** 0.82 h/run is measured on this RTX 4060 for the probe ladder and 10 generations;
   the full 200-generation run was not executed. Re-certify after any ladder/database change.
6. **Deferred.** Zero-shot benchmarks, LoRA recovery, compensation ablation, sequential
   prune-then-SVD, cross-architecture portability, and deployed latency.

## Regeneration and cleanup notes

- A build-section change invalidates the database hash. Rebuild; `--resume` only continues a build
  whose `build_hash` matches and rewrites the manifest.
- Search/evaluation changes reuse the database but produce different `search_hash`/`eval_hash`;
  results are comparable only when those hashes match.
- `outputs/` artifacts are gitignored. The probe and smoke databases are local, not part of the
  commit; the configs and code are sufficient to regenerate them.
- Temporary experiment configs (`outputs/tmp_fixed_start.json`) and intermediate result JSONs are
  scratch; delete them before archiving if not needed.
