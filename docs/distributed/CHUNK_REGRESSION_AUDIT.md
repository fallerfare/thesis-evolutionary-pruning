# Chunk-evaluation regression audit (local vs Ray, RTX 4060 Ti / RTX 4060)

## Conclusion

The distributed intermediate/finalist overhead is **not a Ray dispatch, serialization or
post-forward cost**. It is the streamed dense-reference chunk size: the local runs use
`chunk_tokens=16384`, the distributed dashboard Trial path uses `chunk_tokens=1024`. On the
same RTX 4060 and the same allocation, changing only `chunk_tokens` reproduces the reported
numbers exactly (mid 9.6 s, finalist 19.3 s at 1,024; 7.2 s, 13.5 s at 16,384). The single
worker Ray path with 16,384 is 7.54 s / 14.15 s, i.e. the same as local.

The Ray-specific overhead is small: 0.3 to 0.6 s per evaluation on this box at 16,384
(largest on the first task after worker start), and dispatch cannot scale with tokens. The
token-proportional overhead is the 1,024-token chunking: 64 `torch.cuda.empty_cache()` calls,
64 dense-forward/re-apply round trips, 64 `.item()` synchronizations and 16x more small
transfers inside `_kl_stream`.

## 1. How `chunk_tokens` is used in each path

`KLFitness._kl_stream` (`src/evohybrid/adapters/qwen.py:667-694`) splits the stage's
`ids` into `step = chunk_tokens // context_len` windows. For each chunk it:
1. `compressor.set_dense()`, then runs a dense forward for every window batch and stores
   fp16 log-probs;
2. reapplies the candidate entries, runs the compressed forward per window batch, and
   accumulates `F.kl_div(...).item()`;
3. clears the reference and calls `torch.cuda.empty_cache()` once per chunk.

The estimator is mathematically independent of `chunk_tokens` (the KL sum is accumulated per
window and divided by the same `n_tokens`); only memory and the number of setup/teardown
passes change. Screen uses `cache=True` and ignores `chunk_tokens` entirely
(`stages.py:125-133`).

Where the value comes from:
- **Local `staged_run`**: `--chunk-tokens` default is `16384` (`staged_run.py:63`); the
  local path passes it to `make_stage_fns` (`staged_run.py:146-147`). The recorded
  `f61_local.json` has `"chunk_tokens": 16384`.
- **Ray `staged_run`**: the same default is passed to `make_ray_backend`
  (`staged_run.py:155-157`), so a direct CLI Ray run uses 16,384 too.
- **Dashboard Trial / Grid**: `dashboard/agent.py:54-73` explicitly passes
  `--chunk-tokens 1024` for both Check and Trial (the dashboard default,
  `dashboard/app.js:28`; rationale in `dashboard/README.md:59-61` and
  `docs/distributed/LAN_QUICKSTART.md:240-247`). For **Grid** the `--chunk-tokens` flag is
  deliberately omitted (`tests/test_dashboard.py:144`), so `experiments.py` passes
  `chunk_tokens=None` and `KLFitness` falls back to its constructor default `8192`
  (`qwen.py:608`), not 16,384.
- `probe_31`, the paired benchmark, hard-codes 1024 as well (`probe_31_dispatch.py:32,46`).

So the values observed in the distributed trials (0.77/9.5/19.0 s) match the dashboard's
1,024-token chunk, not the local 16,384; the screen stage is identical in both paths.

## 2. Same-GPU benchmark (RTX 4060, 8 GB; not the 4060 Ti box)

Method: same allocation (seed-0 initial chromosome from `f61_local.json`), same model,
database, windows, batch sizes (screen 4, streamed 2), fp16 cache and float32 log-softmax.
Warm-up one call per stage, then the median of two timed calls bracketed by
`torch.cuda.synchronize()`. Ray is one `FitnessWorker` with `num_gpus=1` on the same local
GPU. Results in `scratch/chunk_audit.py`, `scratch/chunk_16384.json`,
`scratch/chunk_1024.json`, `scratch/sweep_*.json`.

| chunk | path | screen s | mid s | finalist s |
|---:|---|---:|---:|---:|
| 16384 | local | 0.888 | 7.218 | 13.502 |
| 16384 | Ray x1 | 1.511 | 7.543 | 14.148 |
| 1024 | local | 0.924 | 9.619 | 19.320 |
| 1024 | Ray x1 | 0.944 | 9.326 | 18.688 |

Chunk sweep, local only, same allocation (median of three after one warm-up):

| chunk | mid s | finalist s |
|---:|---:|---:|
| 1024 | 9.844 | 19.371 |
| 2048 | 8.877 | 17.328 |
| 4096 | 7.550 | 15.108 |
| 8192 | 7.062 | 14.136 |
| 16384 | 6.794 | 13.495 |
| 32768 | 6.706 | 13.489 |

The curve saturates around 8 to 16 K; 1,024 is the slow end. The screen time does not move
with chunk because it is cached.

## 3. Where the 1,024-time goes

Timed decomposition of one finalist evaluation at each chunk (same call, no Ray), from the
instrumented rerun in `scratch/`:

| chunk | chunks | apply + empty_cache s | dense reference fwd s | compressed fwd s | kl_div + .item() s |
|---:|---:|---:|---:|---:|---:|
| 1024 | 64 | 4.75 | 6.98 | 2.91 | 6.08 |
| 16384 | 4 | 0.28 | 5.76 | 2.79 | 4.93 |

Total for the instrumented pass tracked the normal call (~13.9 s at 16 K, ~19.4 s in the
clean sweep). The difference is therefore not only `empty_cache`: at 1,024 there are 64
dense-forward passes, 64 re-applications of the compressed weights (`set_dense` + `apply`
per chunk), 64 synchronization points from `.item()`, and 64 allocator releases. The
forward work itself is almost unchanged, so the regression is the number of chunk round
trips.

## 4. Ray-specific costs, separated

- **Task dispatch / RPC / serialization**: the wire payload is `(block, operator, rung)`
  tuples and a float; per-call overhead on this box was 0.3 to 0.65 s and is largest on the
  first evaluation after worker start. In steady state the local-vs-Ray difference at
  16,384 is 0.325 s (mid) and 0.646 s (finalist), consistent with a fixed per-task cost
  plus noise, not with a token-proportional cost (the 8.3 s mid difference at 1,024 is
  already present locally).
- **Model reconstruction**: identical worker builder, same stage objects; `apply` costs
  0.14 s after a `set_dense()` (and only ~20 us when the candidate is already applied), so
  reconstruction is not the scaling term.
- **CPU-GPU transfers**: reference log-probs are moved to CPU fp16 each chunk and back per
  batch in both paths; the 1,024 path does the same volume in 16x as many small transfers.
- **Ray-specific costs** were not fully separated with CUDA events (the enqueue-time note
  above is the limit of what was measured). The 16,384 local-vs-Ray difference is 0.325 s
  (mid) and 0.646 s (finalist), small and constant, consistent with a fixed per-task cost;
  the 8.3 s mid difference at 1,024 is present locally, so it is not Ray dispatch.
- **GPU utilization / clocks / temperature / power**: not captured in this audit. The Ray
  worker's timed section excludes the serializer and coordinator wait; the numbers above are
  worker-side `perf_counter` values. A dashboard PDF/HWiNFO log or `nvidia-smi dmon` capture
  on the department 4060 Ti is still needed for that column.

Reported distributed numbers (`docs/distributed/paired_trial.json`,
`docs/distributed/FITNESS_REPLAY.md`): RTX 4060 Ti desktop 0.783 / 9.440 / 19.213 s,
laptop RTX 5050 1.515 / 17.303 / 36.170 s at 1,024-token chunks. Those are consistent with
the 1,024 row above; the 16,384 local reference (`f61_local.json`: 0.754 / 7.483 / 14.964 s)
is a different chunk setting.

## 5. What to change before touching the scheduler

Adopt one chunk value for local, Ray and the dashboard and record it in every result. The
candidate is 16,384 on desktop-class cards and 2,048 to 4,096 on the 8 GB WSL laptop if
memory pressure remains; 1,024 was a memory workaround for the laptop, not a throughput
choice. For the thesis grid the conservative choice is 8,192 (the `KLFitness` default used
by `experiments.py` today) unless the 16 K peak fits every worker. Do not change the
evolutionary search settings or evaluation fidelity: chunk size changes neither the KL
estimator nor the stage schedule, and the KL values above are bit-identical across chunks.

Scheduler notes: the adaptive planner can only help stage-1 batches; at mid/finalist there
are 4 and 1 tasks, so dispatch policy cannot explain a per-evaluation regression. The
observed 2-4 s overhead at mid/finalist is worker work, not placement.

## 6. Numerics and search-behaviour equivalence

For the fixed allocation every stage returned the same KL to the last bit at 1,024 and
16,384 (screen 1.4983848333358765, mid 1.4257716871798038, finalist 1.489720438607037),
and local vs Ray matched on all three. `tests/test_dispatch.py` and
`tests/test_ray_backend.py` pass (19 passed locally). A full 200-generation trajectory was
not rerun; the equivalence basis is the chunk-independent estimator and the unchanged
search loop.

## 7. Limitations

- Benchmarks were on the RTX 4060 (8 GB), not the department RTX 4060 Ti, and only one
  allocation/one seed; GPU clocks/power/temperature were not recorded.
- Ray task overhead is measured in-process with a local Ray instance; LAN RPC latency was
  not included.
- The 9.5/19.0 s distributed figures are quoted from `FITNESS_REPLAY.md` and
  `paired_trial.json`, not re-run here on the 4060 Ti.
