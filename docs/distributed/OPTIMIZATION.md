# Distributed engineering options

Use the same checkout and database on every worker. Leave the default
legacy scheduler enabled for thesis runs. The adaptive policy is experimental.
Different GPUs gave different fitness values for identical allocations in
[the replay study](FITNESS_REPLAY.md). A policy change can affect rankings,
acceptance, later mutations and the stopping generation. Compare trajectories
and hardware assignments before pooling runs.

## Controls

Both staged_run and experiments accept --scheduler legacy or --scheduler adaptive.
The CLI overrides runtime.ray.scheduler. Default legacy retains longest-idle
dispatch. Local evaluation has no scheduler. Dashboard Trial offers either
policy and defaults to legacy. Dashboard Grid keeps the configured policy.

Both CLIs verify by default. --no-verify-finalist reports historical observations
for the accepted allocation, including null for an unavailable stage. Dashboard
Trial defaults to this mode and always passes --no-test. --verify-finalist
re-evaluates each stage independently. Grid verification applies to staged
searching cells only. Static arms keep their original scoring path. Held-out test KL and
perplexity remain controlled separately by the existing test options.

The best.fitness and history fields retain the search observations.
fitness_comparison records search, verification, absolute_delta and source.
finalist_fitness_by_stage retains the independently measured values when enabled.
The reporting path reads the final key from each existing stage cache within
the same search. There is no global cache or cross-worker equivalence claim.
Resumed scores describe the original observations, including any batch changes
listed in checkpoint_settings. Initial restart selection, paired screen
diagnostics and the initial acceptance threshold remain intact. The initial
screen is reused only for the same local callable or a single Ray actor on the
same backend. A mixed-worker run keeps the paired parent measurement.

## Dispatch

The coordinator learns during required evaluations. The initial restart batch
measures screen speed. Before a stage has measurements, relative screen times
guide assignment. Once samples arrive, stage times are independent per worker.
runtime.ray.scheduler_alpha defaults to 0.25, an exponential moving average
with roughly seven independent samples of equivalent weight, enough to smooth
a single noisy task while tracking changes within several evaluations.
The first sample is provisional. The second replaces it before smoothing starts,
because the first screen on the laptop once took 21.49 seconds.

Use --calibration CHECK_JSON to import measured timings from a Ray check.
Dashboard adaptive trials look for the latest check from the last hour, a
short-lived hint for the current work session. Only timing samples for the
compressed check allocation with matching workload, environment, worker host
and GPU are used. Cold starts and mismatches fall back to online estimation.
A new backend or batch change clears estimates. Chunk and stage definitions
are fixed over the backend lifetime.

At most two remaining waves of work trigger integer planning. This bounds
replanning cost while covering the four-survivor stage on two devices. A heap
merges each worker's predicted finish times, including remaining work in flight.
For n equal-cost candidates and w workers this takes O(w + n log w) per plan.
Taking the earliest n finish slots minimizes predicted makespan for constant
per-worker durations. Only idle slots are dispatched. Replan at completions.
Longer queues remain work conserving. Failed tasks retain the existing retry
and retirement policy. A restarted run rebuilds workers at resume.

The task log records candidate digest, phase, assignment, timing and peak memory.
Cold estimates are null. backend.performance summarizes successful task times
within evaluation barriers. Idle includes coordinator and transfer overhead.
generation_s excludes checkpoint writes and setup and covers the current
session. search_s retains its historical inclusive meaning. Settings are
recorded separately from build, search and evaluation hashes.

## Short paired benchmark

Run from the repository root with the cluster environment active and a fresh
output directory. The command uses two warm workers, seed 0, 20% whole-model
reduction, batch 4/2 and 1024-token chunks. It never calls the test evaluator.

    PYTHONPATH=src python docs/audit/probes/probe_31_dispatch.py --address "$HEAD_ADDR:6379" --db "$EVOHYBRID_DB" --out outputs/runtime/paired

A and B use legacy, C and D use adaptive. A and C verify. Each starts with
fresh timing estimates. Shared model and database startup is printed separately.
Compare generation_s, verification_s, session_total_s, stage_records, history,
best.per_block and the accompanying task logs. Repeat with reversed run order
before drawing performance conclusions on a thermally constrained laptop.

Summarize an existing A/B/C/D directory with the following command.

    python docs/audit/probes/summarize_dispatch.py outputs/runtime/paired

The summary checks the initial allocation, hardware models, versions, hashes,
split checksums, batch settings, and search parameters. It reports end-to-end
time within each warm session, generation mean and median, per-batch times,
utilization during evaluation barriers, accepted allocation and decisions.
The summary contains no host addresses or local database paths.
