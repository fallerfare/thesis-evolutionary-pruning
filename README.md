# EvoHybrid-SLM

Thesis code for evolutionary operator selection between **group-OBS structured pruning** and
**whitened truncated SVD** on Qwen2.5-0.5B, per decoder block, under a hard whole-model MAC budget.

The candidate database, search, and evaluation are training-free. Search fitness is KL to the dense
model on a held-out **fitness** split; final metrics are KL and WikiText-2 perplexity on a held-out
**test** split.

See `HANDOFF.md` for the implementation summary and `docs/misc/CONTRACT_ALIGNMENT_IMPLEMENTATION_updated.md`
for the plan. `AGENTS.md` and `docs/vault/CONTRACT.md` remain the binding methodology.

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
| `evohybrid.contract` | Locked MAC constants, budget floors, block-cost equations, SVD/prune pairing |
| `evohybrid.config` | Three-category config (`build` / `search` / `evaluation`), validation, hashes |
| `evohybrid.adapters.qwen` | 48 block units, three covariance spaces, disjoint splits, block runtime, D1 attention mapping, KL fitness |
| `evohybrid.database` | Block candidates (OBS + SVD), actual MACs, switch table, storage guard, manifest v2 |
| `evohybrid.algorithm` | Chromosome over 48 blocks, budget band, independent operator/level mutations, arms, result JSON |
| `evohybrid.evaluate` | Streamed test KL and PPL on the same windows/context |
| `evohybrid.baselines` | Dense / fixed-rule / uniform / saved-result table |
| `evohybrid.experiments` | Arms × targets × seeds grid with matched-realized summary |
| `evohybrid.benchmark` | Runtime and memory profiler, full-search prediction |

Old per-linear modules (`qwen_model.py`, `LevelGrid`, the v1 manifest reader) are deliberately gone.
Database format version 2 rejects v1 databases.

## Quickstart

Build the candidate database (full probe ladder, ~4.4 GB, ~20–30 min on the RTX 4060):

```text
python -m evohybrid.database build --config configs/qwen05_probe.json --out outputs/databases/qwen05_probe_v2
python -m evohybrid.database info  --db outputs/databases/qwen05_probe_v2
```

`info` prints every rung's prune parameter, SVD rank, actual MACs, switch-table delta, storage, and
target conversion. A `build_hash` mismatch between a config and a database is a hard error.

Run one search arm:

```text
python -m evohybrid.algorithm --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --target 0.20 --strategy hybrid --seed 0 --generations 200 --lam 16 \
    --out outputs/results/hybrid_t020_s0.json
```

Strategies: `hybrid`, `prune`, `svd`, `fixed_operator`, `fixed_rule`, `uniform`, `random`.
Every searching arm uses the same database, budget band, λ, generations, and seed; the static arms
have a zero search budget by construction. `--no-final-eval` skips the streamed test pass.

Baselines and the full grid:

```text
python -m evohybrid.baselines --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --target 0.20 --results outputs/results/hybrid_t020_s0.json --out outputs/results/baselines.json

python -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
    --targets 0.10 0.20 0.30 --seeds 0 1 2 --out-dir outputs/results/grid
```

Runtime certification before a full grid:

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
`search.uniform_operator_rule` is `proxy` (D9 default) or `fixed_rule` (attention SVD / MLP prune);
the 20-generation probe favours `fixed_rule`, and the setting is recorded in `search_hash`.

`configs/qwen05_probe.json` is the full probe ladder: MLP rungs at 480-channel steps plus a 3648 cap,
one query head per attention rung, and SVD ranks solved from each prune rung's MACs. The attention
ladder uses the selected D1 direction: one query head per rung with an explicit original
query-to-KV mapping. It is validated on the installed HF Qwen2 eager/SDPA path for dense, uneven, and
KV-cache cases; if the real-HF-forward rule is read as requiring the unmodified stock forward method,
adviser approval for this adapter is still required (see `HANDOFF.md`).

`configs/qwen05_smoke.json` is a small local ladder used by the tests and smoke runs.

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
Zero-shot benchmarks, LoRA recovery, the compensation ablation, sequential prune-then-SVD, and
deployed inference latency remain deferred (see the plan's §13). Counted MACs are not a latency
claim.
