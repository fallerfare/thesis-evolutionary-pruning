# Audit: model hardlocking (Qwen2.5-0.5B → 1.5B)

Date: 2026-12-10. Scope: what prevents running the pipeline on `Qwen/Qwen2.5-1.5B`
(same family, same architecture, different geometry), and what would silently
produce wrong numbers if the explicit lock were merely deleted.

Evidence: every claim marked *measured* was produced by executing the repo's own
code in the shared `.venv` against the cached 1.5B `config.json`
(`PYTHONPATH=src`). Probe scripts: `~/AppData/Local/hermes/cache/scratch/probe_1p5b_lock*.py`.

Target geometry (measured from the HF config; no explicit `head_dim`, so
`hidden/heads` = 1536/12 = 128):

| dim | 0.5B | 1.5B |
|---|---|---|
| hidden | 896 | 1536 |
| intermediate | 4864 | 8960 |
| layers | 24 | 28 |
| q / kv heads | 14 / 2 | 12 / 2 |
| head_dim | 64 | 128 |
| vocab | 151936 | 151936 |
| attention block MACs | 1,835,008 | 5,505,024 |
| MLP block MACs | 13,074,432 | 41,287,680 |
| target blocks | 357,826,560 | 1,310,195,712 |
| lm_head | 136,134,656 | 233,373,696 |
| whole model | 493,961,216 | 1,543,569,408 |
| lm_head share | 27.56% | **15.12%** |

`q_heads * head_dim == hidden` holds for both (896 and 1536), so no shape
relation in the adapter breaks. `intermediate % 32 == 0` (8960 = 280×32), so
`MLP_GROUP` is fine.

---

## 1. The explicit blocker (loud)

`contract.py:107` `ModelDims.validate_locked()` compares the dataclass for exact
equality with `QWEN25_05B` and raises otherwise; it is called unconditionally in
`adapters/qwen.py:145`.

*Measured:* `ModelDims.from_config(qwen1.5b)` builds correctly
(`hidden=1536, intermediate=8960, layers=28, q_heads=12, kv_heads=2, head_dim=128`),
then `validate_locked()` raises.

Note the equality form also rejects legitimate 0.5B variants: any build with
`build.layers` as a subset changes `layers` and would fail here.

---

## 2. Silent breakage (the real work)

These sites hardcode the 0.5B numbers independently of the lock. Deleting
`validate_locked()` does not make the pipeline correct — it makes it wrong
without complaining.

### 2.1 Stored candidate MACs are 0.5B-scale — **critical**

`database.py:218` and `:287` set `dims = contract.QWEN25_05B` inside
`build_mlp_block` / `build_attention_block`, and the entry constructors call the
contract functions without `dims`:

- `database.py:258` `contract.mlp_prune_macs(removed)`
- `database.py:278` `contract.mlp_svd_macs(rank)`
- `database.py:333` `contract.attention_prune_macs(removed)`
- `database.py:351` `contract.attention_svd_macs(rank)`

*Measured* (default vs correct 1.5B):

| call | 0.5B value | 1.5B value | factor |
|---|---|---|---|
| `mlp_prune_macs(480)` | 11,784,192 | 39,075,840 | 3.32× |
| `mlp_prune_macs(1440)` | 9,203,712 | 34,652,160 | 3.77× |
| `attention_prune_macs(1)` | 1,720,320 | 5,111,808 | 2.97× |
| `mlp_svd_macs(682)` | 11,784,960 | 21,474,816 | 1.82× |
| `attention_svd_macs(416)` | 1,720,320 | 3,342,336 | 1.94× |

Consequence: a database for 1.5B would store block entries whose
`actual_macs` are 3× too small against a *correct* `base_macs` taken from
`BlockSpec.dense_macs` (the adapter computes those from the real config). The
derived `BlockEntry.block_reduction` (`adapters/base.py:42`) is then nonsense —
*measured* 0.715 for a 480-channel MLP cut that actually removes 5.4%. Every
budget check, rung comparison, `_snap(rho)` and repair move downstream consumes
that number. This is the failure mode that matters: the MAC budget is the
headline constraint of the thesis and it would be enforced against fictional
costs.

### 2.2 SVD ranks derived from the wrong geometry — **critical**

`config.py:120` `Config.svd_ranks(block_type, dims=QWEN25_05B)`. `load_config`
never passes dims, so `build_mlp_block` / `build_attention_block` / `predict_storage`
all use ranks solved for 896/4864.

*Measured*, with a 1.5B-shaped ladder `[0, 640, …, 6400]` / heads `[0..8]`:

- `cfg.svd_ranks("mlp")` (0.5B dims) → **raises** `ValueError: channels_removed must be in [0, 4864)` as soon as any rung exceeds 4864. So a full-depth 1.5B ladder cannot even be ranked.
- `cfg.svd_ranks("mlp", dims15)` → `[1241, 1171, 1100, 1030, 960, 890, 820, 777, …]`
- `cfg.svd_ranks("attention")` (0.5B) → `[416, 384, …]`; correct → `[704, 640, 576, …]`

### 2.3 Config validation cannot express a 1.5B ladder — **blocker at load time**

`config.py:149` `validate_config(cfg, dims=QWEN25_05B)`, called from
`load_config` (`:145`) before any checkpoint is known.

*Measured:* one and the same 1.5B-appropriate config is
`REJECTED` under default dims with

```
- ladder.mlp_prune rungs must be below the intermediate size
- ladder.mlp_prune deepest rung keeps fewer channels than min_kept_channels
```

and `ACCEPTED` with `validate_config(cfg, dims15)`. The same applies to the
`search.targets <= max_whole_reduction` check: *measured* 0.880 under default
dims vs 0.592 with the real dims for the same ladder, so the envelope check is
simultaneously too permissive and too strict depending on the ladder.

### 2.4 Search budget uses the 0.5B model denominator — **blocker at search time**

`algorithm.py:71` `SearchProblem(..., dims=contract.QWEN25_05B)`;
`build_problem` (`:542`) never overrides it; `baselines.py:84` constructs
`SearchProblem` directly with the same default.

*Measured:* for R = 20%, `budget_whole` is 395,168,972 under default dims but
1,234,855,526 for 1.5B, while a real 1.5B allocation costs at least
`lm_head` = 233,373,696 and in practice ~1.5e9. Every chromosome is outside the
band, so `uniform_allocation` raises `InfeasibleTarget` — after the database has
already been built. `SearchProblem.realised()` and `result_to_dict`'s
`target_block_budget` are wrong for the same reason.

### 2.5 Switch table denominator — **silently disables MLP operator switches**

`database.py:539` divides the prune/SVD pair delta by
`contract.ATTENTION_BLOCK` / `contract.MLP_BLOCK`; the `pairing_ok` flag gates
`SearchProblem._op_swap` (`algorithm.py:308-311`).

*Measured:* for a 640-channel MLP rung the true pair delta is 13,824 MACs.
Against the 1.5B block (41,287,680) that is 0.000335 → `pairing_ok = True`.
Against the hardcoded 0.5B block (13,074,432) it is **0.001057 → `pairing_ok =
False`**, so once entry MACs are fixed but this line is not, every MLP operator
switch is refused and the hybrid search silently degrades to operator-fixed.
(Attention is exact — delta 0 — so it is unaffected.)

### 2.6 Manifest accounting, storage guard, and reporting

- `database.py:406-417` writes real `model_dims` (correct) next to
  `contract.WHOLE_MODEL` / `TARGET_BLOCKS` / `LM_HEAD` (0.5B). *Measured*
  mismatch: 493,961,216 vs 1,543,569,408. `HybridDatabase.summary()`/`info()`
  print the wrong totals and `test_database_v2.py:27-29` asserts the constants.
- `database.py:499` `dataclasses.replace(contract.QWEN25_05B, layers=len(...))`
  feeds `max_whole_reduction` a model that is 0.5B wide with 28 layers.
- `database.py:691-692` `info()` prints budget conversions from the defaults.
- `database.py:183` `predict_storage` uses the 0.5B dims. *Measured* payload
  ratio for a comparable ladder: **3.68×** (3.95 GB probe → **≈14.5 GB**). The
  `max_disk_gb` guard (`smoke` = 4.0) would therefore let a 4× oversized build
  start instead of refusing it. Disk is the binding resource here, not VRAM.

### 2.7 Attention pruning group size

`database.py:37` `ATTENTION_GROUP = contract.QWEN25_05B.head_dim` (= 64). On
1.5B the o_proj has 12×128 = 1536 columns; grouping at 64 yields 24 half-head
groups, and `keep // ATTENTION_GROUP` (`:310`) then emits head ids up to 23
against 12 real heads. It happens to fail loudly because `query_to_kv_map`
(`adapters/qwen.py:281`) rejects an out-of-range mapping, but the group size must
come from `dims.head_dim`.

### 2.8 Small latent bug found while tracing

`database.py:408` records `"layers": len(adapter.layers)` in `model_dims`, while
`HybridDatabase.check_model` (`:642-651`) compares directly against
`dims.layers` parsed from the checkpoint. Any `build.layers` subset build is
therefore rejected when the model is loaded, and `validate_locked`'s equality
check would already have rejected it. Not 1.5B-specific, but it is in the same
"dimensions must match" path.

---

## 3. What is already model-agnostic (verified)

- `ModelDims.from_config` (`contract.py:91`): handles the missing `head_dim` key
  and derives 128 correctly.
- `Qwen2Adapter._discover` (`adapters/qwen.py:149`) derives every block from
  `model.config` and validates the real projection shapes against `dims`.
- `SearchedAttention` (`:314`) reads `head_dim`, `scaling`, `config`, `layer_idx`
  from the live module; the pruned path uses `base.head_dim`. No 64/896 anywhere.
- `query_to_kv_map` generalises (12/2 = 6 query heads per KV group; max
  removable while keeping ≥1 per group = 10 of 12 — *measured*).
- `obs_group_snapshots`, `whitened_svd_factors`, `relative_output_error`, the
  covariance hooks, `KLFitness`, `evaluate_test`, `benchmark.py` are shape-generic.
  The log-prob cache is vocab-bound and the vocab is identical, so VRAM does not
  change materially (1.5B bf16 weights ≈ 3.1 GB).
- All `contract` functions already take `dims` (`contract.py:143-250`) — the
  plumbing exists, only the call sites default.

---

## 4. Consequences for the methodology (needs an adviser decision)

Numbers below are *measured* with the repo's contract code against the 1.5B dims.

- `lm_head` falls from 27.56% to **15.12%** of whole-model MACs; the searchable
  blocks rise to **84.88%**. A whole-model target therefore implies a *smaller*
  target-block cut than on 0.5B:

  | whole-model target | required target-block reduction (0.5B) | (1.5B) |
  |---|---|---|
  | 10% | 13.80% | **11.78%** |
  | 20% | 27.61% | **23.56%** |
  | 30% | 41.41% | **35.34%** |
  | 40% | 55.22% | **47.12%** |

  The 0.5B figures are from `AGENTS.md`; the 1.5B column is computed here. Any
  "same 20% budget" comparison across the two models is a *different* amount of
  compression per block, and the budget is strictly easier on 1.5B.
- Ladder granularity: one 640-channel MLP rung = 7.14% of the MLP block and
  0.191% of the whole model; one head = 7.14% of the attention block and 0.026%
  of the whole model. The 0.5 pp band (7,717,847 MACs) still contains the
  smallest single-block move (2,949,120), so `_repair` remains viable.
- The 0.5B probe ladder cannot be reused: heads cap at 12 (deepest rung must keep
  ≥2), MLP rungs must be re-spaced for 8960, and `min_kept_channels` must grow.
- `AGENTS.md:27` and `docs/vault/CONTRACT.md` name 0.5B as the single binding
  model; `docs/vault/deviation_map.md:10` already records "model agnosticism:
  partial". Extending to 1.5B is a design-contract change under rule 7 and needs
  a re-proposal, not a silent code edit.

---

## 5. Proposed change set (mechanical, ~1 session)

1. `contract.py`: replace `validate_locked` with `validate_structural()` that
   checks only the invariants the accounting relies on (`kv_heads | q_heads`,
   at least one head removable per KV group, `intermediate % MLP_GROUP == 0`,
   SVD ranks resolvable) plus membership in `KNOWN_DIMS = {"Qwen/Qwen2.5-0.5B":
   QWEN25_05B, "Qwen/Qwen2.5-1.5B": QWEN25_15B}`; unknown geometry warns and
   proceeds only with an explicit opt-in flag (so a typo'd model cannot silently
   half-work).
2. Make `dims` a **required** argument on `budget_*`, `target_block_reduction`,
   `attention_*_macs`, `mlp_*_macs`, `block_macs`, `rank_for_macs`,
   `validate_config`, `Config.max_whole_reduction`, `Config.svd_ranks`,
   `predict_storage`, `build_*_block`, `_switch_table`, `SearchProblem`.
   Removing the `= QWEN25_05B` default turns every forgotten call site into a
   `TypeError` instead of a wrong MAC. Keep module constants + `QWEN25_05B` as
   reference values for tests and docs.
3. Thread `adapter.dims` through the database build and derive
   `ATTENTION_GROUP` from `dims.head_dim`; write real accounting into the
   manifest and have `HybridDatabase` expose `.dims` (from `model_dims`, with the
   layer-count ambiguity fixed).
4. `algorithm.build_problem` / `baselines` take `db.dims`.
5. `load_config(source, dims=None)`; CLI resolves dims from the database manifest
   (search/eval) or `AutoConfig.from_pretrained` (build, cached, no weights).
6. Add `configs/qwen15_probe.json` with rungs derived for 8960/28/12 and a
   `max_disk_gb` that reflects ~14.5 GB.
7. Tests: parameterise the contract tests over both geometries; add
   (a) a 1.5B config validates and a 0.5B ladder under 1.5B dims is rejected,
   (b) entry `actual_macs` equal recomputed MACs from the stored payload shapes
   for the 1.5B build, (c) `problem.dims is db.dims`, (d) the switch table
   stays `pairing_ok` on 1.5B.
8. `feasibility.py`: take `--model`/dims so the feasibility table can be
   regenerated for 1.5B.
9. Re-run the real-checkpoint D1 gates (`tests/test_attention_d1.py`) with
   `MODEL_ID` / expected head counts parameterised — the attention path should
   pass unchanged, but it is currently only certified on 0.5B.
10. `AGENTS.md` / `docs/vault/CONTRACT.md`: primary 0.5B + secondary 1.5B, with
    the changed MAC shares and the per-model budget conversion above.

---

## 6. Resolution (2026-12-10)

The change set above was implemented. Summary of what landed, plus two corrections to this
audit.

### 6.1 Corrections to §2 and §3

- **§3 said VRAM "does not change materially" for 1.5B. That is true for search/evaluation and
  false for the build.** `collect_covariances` allocated one float32 Gram matrix per layer per
  space *on the GPU*: `28 x (3 x 1536^2 + 8960^2) x 4 B = 9.8 GB`, plus 3.1 GB of bf16 weights,
  against an 8.59 GB card. The 1.5B build would have OOMed with no relation to the hardcoding.
  Fixed by accumulating on the CPU and flushing a single reused GPU scratch set at the end of
  each layer's forward, plus `build.calibration.cov_chunk_layers` to bound the CPU side.
- **§2.5 (switch-table denominator) only bites in the mixed state.** A fully 0.5B-scaled build
  computes both the delta and the denominator in 0.5B space, so `pairing_ok` stays true. The
  gate closes only once entry MACs are corrected and line 539 is not — which is exactly the
  half-finished migration the finding warns about. The fix (`dims` denominators) is in place and
  `tests/test_database_v2.py::test_switch_table_pairing` now checks it against `db.dims`.

### 6.2 What was implemented

| Finding | Resolution |
|---|---|
| §1 explicit lock | `validate_locked` replaced by `ModelDims.validate_structural` + `validate_for_model` against `contract.KNOWN_DIMS` (0.5B and 1.5B registered); unknown geometry needs `model.allow_unknown_dims`. |
| §2.1 entry MACs | `dims` threaded into both block builders; every entry's `actual_macs` now comes from the real geometry. `test_payload_macs_match_stored` re-derives them from the stored payload shapes. |
| §2.2 SVD ranks | `Config.svd_ranks` uses `cfg.dims`; `rank_for_macs` takes `dims`. |
| §2.3 config validation | `load_config` resolves `model.dims` (or the cached HF config) and validates the ladder, the targets and the envelope against it; a 0.5B ladder on 1.5B is rejected by the envelope check. |
| §2.4 search budget | `SearchProblem` requires the geometry, defaults to `db.dims`, and raises rather than guessing. |
| §2.5 switch table | Denominators are `dims.*`; the MLP pairing stays inside tolerance on 1.5B. |
| §2.6 manifest / storage guard | `dims.as_dict()` and the dims-derived MACs are written to the manifest; `HybridDatabase.dims` reads them back; `predict_storage` uses the real dims (so the disk guard now bites: the 1.5B probe ladder predicts ~16 GB). |
| §2.7 attention group | `group = dims.head_dim`. |
| §2.8 partial builds | `build.layers` must be `null`/`"all"`: the old subset path left unbuilt layers dense but uncredited in the budget, i.e. silently wrong. Refused with an explanation. |
| No defaults anywhere | Every contract/config/database/algorithm signature that needs geometry requires it; `tests/test_contract_accounting.py::test_budget_requires_a_geometry` pins that. |

New configs: `configs/qwen15_probe.json` (MLP rungs 640..6400 of 8960, attention rungs 1..8 of 12,
`cov_chunk_layers: 4`, `max_disk_gb: 24`) and `configs/qwen15_smoke.json`. New test module:
`tests/test_model_geometry.py`. `feasibility.py` takes `--model` and reproduces the committed 0.5B
JSON byte for byte. `tests/test_attention_d1.py` runs on either checkpoint via
`EVOHYBRID_TEST_MODEL` / `EVOHYBRID_TEST_CONFIG`.

### 6.3 Verification

- `pytest tests -q`: 57 passed, 14 skipped (slow); `EVOHYBRID_SLOW=1` → 71 passed.
- 0.5B smoke database rebuilt after the refactor is **bit-reproducible** (two consecutive builds
  byte-identical). Versus the pre-refactor build, every prune payload and the `down_proj` SVD
  factors are byte-identical; the `gate`/`up` SVD coefficients differ only in bf16 rounding from a
  3.8e-19 relative difference in the damping reduction, which rotates SVD bases inside
  near-degenerate subspaces (product unchanged to 6.3e-9, proxy errors bitwise identical). The
  damping scalar is now reduced in float64 on the CPU so this cannot recur. Evidence:
  `docs/audit/probes/probe_9_cov_determinism.py`, `probe_10_build_reproducibility.py`,
  `probe_11_cov_device_ab.py`.
- 1.5B smoke database built end to end: 56 blocks, 4.449 GB (predicted 4.449), 1621 s, peak VRAM
  6.78 GB; manifest/payload/switch-table/storage tests pass against it.

### 6.4 What this does not do

- SmolLM-1.7B. It is a different architecture family (Llama-style) and needs its own adapter; the
  geometry work here is a prerequisite, not a substitute. `configs/` and `contract.KNOWN_DIMS` are
  the two places to extend.
- It does not certify the 1.5B *search* cost. The 10-generation profile was taken on 0.5B; the
  1.5B per-evaluation cost is roughly 3x per token count and must be re-certified with
  `benchmark.py` before a 1.5B grid.
- It does not change the thesis scope. `AGENTS.md` now names 1.5B as the scale check and records
  the per-model budget conversion; whether 1.5B enters the matrix is still the adviser decision
  recorded in `docs/vault/CONTRACT.md` §E.5.
