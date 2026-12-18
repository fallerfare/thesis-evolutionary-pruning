# EvoHybrid-SLM

Thesis code for evolutionary operator selection between **group-OBS structured pruning** and
**whitened truncated SVD** on Qwen2.5 models, per decoder block, under a hard whole-model MAC
budget. The primary model is Qwen2.5-0.5B; Qwen2.5-1.5B is the scale check. Every counted-MAC
number, budget conversion, ladder and SVD rank is derived from the geometry of the model being
compressed (`model.dims` in the config, `contract.KNOWN_DIMS` for the registered set), so the
pipeline is not tied to one checkpoint.

The candidate database, search, and evaluation are training-free. Search fitness is KL to the dense
model on a held-out **fitness** split; final metrics are KL and WikiText-2 perplexity on a held-out
**test** split.

See `HANDOFF.md` for the implementation summary and `docs/misc/CONTRACT_ALIGNMENT_IMPLEMENTATION_updated.md`
for the plan. `AGENTS.md` and `docs/vault/CONTRACT.md` remain the binding methodology.
The manuscript master (Chapter 3, Research Methodology) is
`docs/thesis/CSC198_Chapter3.docx`, with a markdown view at `docs/thesis/CSC198_Chapter3_draft.md`;
`docs/thesis/README.md` records the workflow and lineage.

## Requirements

Python 3.10+; PyTorch, Transformers, safetensors, NumPy, packaging. `datasets` is needed for the
default WikiText-2 splits. The primary target is an RTX 4060 (8 GB) with 32 GB system RAM.

```text
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows
# source .venv/bin/activate           # Linux/macOS
python -m pip install --upgrade pip
python -m pip install -e ".[wikitext,dev]"
```

Install the PyTorch wheel matching the machine's driver first; see
https://pytorch.org/get-started/locally/.

## Layout

| Module | Role |
|---|---|
| `evohybrid.contract` | Per-geometry MAC accounting, budget floors, block-cost equations, SVD/prune pairing, registered geometries |
| `evohybrid.config` | Three-category config (`build` / `search` / `evaluation`), validation, hashes |
| `evohybrid.adapters.qwen` | 48 block units, four covariance spaces, disjoint splits, block runtime, D1 attention mapping, KL fitness |
| `evohybrid.database` | Block candidates (OBS + SVD), actual MACs, switch table, storage guard, manifest v2 |
| `evohybrid.algorithm` | Chromosome over 48 blocks, budget band, independent operator/level mutations, arms, result JSON |
| `evohybrid.evaluate` | Streamed test KL and PPL on the same windows/context |
| `evohybrid.baselines` | Dense / fixed-rule / uniform / saved-result table |
| `evohybrid.experiments` | Arms × targets × seeds grid with matched-realized summary |
| `evohybrid.fitness_backend` | Fitness-evaluation interface; `LocalBackend` (this process, the default) |
| `evohybrid.ray_backend` | Optional Ray backend: one persistent worker per GPU over LAN or a private VPN |
| `evohybrid.benchmark` | Runtime and memory profiler, flat-search prediction |

Old per-linear modules (`qwen_model.py`, `LevelGrid`, the v1 manifest reader) are deliberately gone.
The reader requires manifest format 3. The directory suffix `_v2` in the examples is just a name.

## Quickstart

Build the candidate database (full probe ladder, ~4.4 GB, ~20–30 min on the RTX 4060):

```text
python -m evohybrid.database build --config configs/qwen05_probe.json --out outputs/databases/qwen05_probe_v2
python -m evohybrid.database info  --db outputs/databases/qwen05_probe_v2
```

`info` prints every rung's prune parameter, SVD rank, actual MACs, switch-table delta, storage, and
target conversion. A `build_hash` mismatch between a config and a database is a hard error.

### Run one staged evolutionary search

Use `evohybrid.experiments` for production searches, even for a single arm. This example runs
`hybrid` at a 20% whole-model MAC reduction with seed 0, then evaluates the winner on the held-out test split:

```text
python -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 --arms hybrid --targets 0.20 --seeds 0 --test-finalists --out-dir outputs/results/staged_single
```

Each generation screens offspring on 8,192 fitness tokens, re-scores the best four on 32,768,
and scores one finalist on a disjoint 65,536-token fitness block. This last stage is still search,
not test evaluation. `--test-finalists` adds test KL and perplexity; omit it for search only.
Check `staged` in `outputs/results/staged_single/hybrid_t0.20_s0.json`: it should be `true`.

### Spread fitness evaluation over several GPU machines (optional)

For the shared LAN setup, double-click **Open dashboard.cmd** on the laptop
or run `python3 dashboard/server.py --open` from the repository root in Ubuntu.
The [dashboard guide](dashboard/README.md) covers machine settings, compatibility
checks, short trials, grid runs and logs. The [LAN quickstart](docs/distributed/LAN_QUICKSTART.md)
has the matching shell commands and troubleshooting steps.

`--backend ray --address <head-ip>:6379` on `evohybrid.experiments` or `evohybrid.staged_run`
evaluates each stage's candidates on a Ray cluster, one worker per GPU, with the same search
semantics and `search_hash` as a local run. Install with `pip install -e ".[wikitext,ray]"`.
Follow the [two PCs and a laptop setup](docs/distributed/SETUP.md#3-two-pcs-and-a-laptop)
to copy the database, start Ray, check each GPU and compare a trial run with local search.

### Run the full staged grid

```text
python -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 --targets 0.10 0.20 0.30 --seeds 0 1 2 --test-finalists --out-dir outputs/results/staged_grid
```

The default grid runs `hybrid`, `prune`, `svd`, and `random` for every seed. The static arms
(`fixed_rule`, `uniform_prune`, `uniform_svd`) do not search and run once per target.
For a baseline table using the single-run result above:

```text
python -m evohybrid.baselines --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 --target 0.20 --results outputs/results/staged_single/hybrid_t0.20_s0.json --out outputs/results/baselines.json
```

### Flat 8K diagnostics (not the production search)

The standalone `evohybrid.algorithm` CLI runs flat fitness. For a flat control with the grid
runner, add `--flat` and use a different `--out-dir`: the runner skips completed cells by filename,
which does not include the schedule. For the paired hybrid validation experiment specifically,
`evohybrid.staged_run` selects the schedule explicitly with `--mode staged` or `--mode flat`.

The benchmark below profiles **flat 8K**; its runtime prediction does not cover staged search:

```text
python -m evohybrid.benchmark --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --target 0.10 --generations 10 --lam 16 --seed 0 \
    --profile-out outputs/runtime/profile_10gen.json
```

The profiler records model/calibration/build/preload/cache/search/test stages, per-evaluation
median/p95, peak VRAM/RAM, disk bytes, and `predicted_full_search_s`. A peak above 8 GB is reported
as non-compliant.

## Configuration

One JSON file, three logical categories:

- `build` changes require regenerating the database (hash-covered);
- `search` changes reuse the database and are visible in `search_hash`;
- `evaluation` changes reuse both and are visible in `eval_hash`.

Search-time allocation controls: `search.allocation_repair` (default `true`) applies the minimal
single-block rung repair needed to enter the 0.5 pp band; set it to `false` to fail loudly instead.
`search.uniform_operator_rule` is `alternate` (the shipped default: deterministic 50/50 within each block type), `fixed_rule` (attention SVD / MLP prune), `prune` or `svd`. No rule reads a measured local error.
the 20-generation probe favours `fixed_rule`, and the setting is recorded in `search_hash`.

`configs/qwen05_probe.json` is the full probe ladder: MLP rungs at 480-channel steps plus a 3648 cap,
one query head per attention rung, and SVD ranks solved from each prune rung's MACs. The attention
ladder uses the selected D1 direction: one query head per rung with an explicit original
query-to-KV mapping. It is validated on the installed HF Qwen2 eager/SDPA path for dense, uneven, and
KV-cache cases; if the real-HF-forward rule is read as requiring the unmodified stock forward method,
adviser approval for this adapter is still required (see `HANDOFF.md`).

`configs/qwen05_smoke.json` is a small local ladder used by the tests and smoke runs.

`configs/qwen15_probe.json` and `configs/qwen15_smoke.json` are the same two ladders for
Qwen2.5-1.5B: MLP rungs at 640-channel steps up to 6400 (of 8960), attention rungs 1–8 (of 12
query heads, 4 kept), `cov_chunk_layers: 4`. The ladders are model-specific on purpose — rungs are
spaced for the model's `intermediate_size` and head count, and a 0.5B ladder reused on 1.5B covers
far too little of the MLP block to reach the same targets.

### Geometry

`model.dims` (`hidden`, `intermediate`, `vocab`, `layers`, `q_heads`, `kv_heads`, `head_dim`)
declares the geometry. It is part of `build_hash`, is checked against the loaded checkpoint when
the model loads, and is recorded in the database manifest, from which the search reads it. Omitting
it makes the loader fall back to the cached Hugging Face config of `model.id`. A geometry that is
not in `contract.KNOWN_DIMS` and does not match a registered shape is refused unless the config
sets `model.allow_unknown_dims: true`, because every budget conversion depends on it.

Adding a model: register its geometry, write a ladder for it, and — for a different architecture
family — add an adapter. SmolLM-1.7B is not implemented.

`build.calibration.cov_chunk_layers` bounds how many layers' covariances are held in memory at
once. One Gram matrix per layer is `8960^2 x 4 B` for a 1.5B MLP, so collecting all 28 at once
would need ~9 GB; the default chunk is 8 layers (4 for 1.5B).

The architecture-only feasibility tables are regenerable per geometry:

```text
python -m evohybrid.feasibility --model qwen2.5-0.5b      # tests/feasibility-results.json
python -m evohybrid.feasibility --model qwen2.5-1.5b --output tests/feasibility-results-qwen15.json
```

## Tests

```text
python -m pytest tests -q
```

Slow tests use the real checkpoint and (if present) `outputs/databases/qwen05_smoke_v2`:

```text
EVOHYBRID_SLOW=1 python -m pytest tests -q
```

Covered: locked MAC accounting and budget floors, config validation/hashes, group OBS versus a
least-squares compensation, whitened-SVD error versus discarded singular values, coupled MLP
pruning, budget-band fuzzing (10k mutations), independent operator switches, result schema, data
separation, D1 dense/uneven/KV-cache equivalence, and database round trips.

## Status and limits

Implemented and exercised end to end on the real checkpoint: database build, search, band
enforcement, baselines, streamed test evaluation, and profiling. Both the smoke database
(1.85 GB) and the full probe database (3.95 GB) are built. The 144–240 h experiment grid has not
been launched; the 10-generation certification predicts about 0.82 h per 200-generation run on
this machine.

The 1.5B path is built and verified to the same level: `configs/qwen15_smoke.json` produces 56
blocks, 4.449 GB (predicted 4.449 GB) in 1621 s with a peak of 6.78 GB VRAM, and
`configs/qwen15_probe.json` is expected to land near 16 GB of database (the 0.5B probe ladder
scales by 3.68x), so disk is the constraint for a full 1.5B ladder. The 1.5B search cost has not
been profiled; re-run `benchmark.py` before launching a 1.5B grid.

Zero-shot benchmarks, LoRA recovery, the compensation ablation, sequential prune-then-SVD, and
deployed inference latency remain deferred (see the plan's §13). Counted MACs are not a latency
claim.
