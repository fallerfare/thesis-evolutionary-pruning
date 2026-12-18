# EvoHybrid distributed dashboard

Double-click **Open dashboard.cmd** on the Windows laptop. Alternatively, from
the repository root in Ubuntu, run the following command.

```bash
python3 dashboard/server.py --open
```

Keep the terminal open and use [the local dashboard](http://127.0.0.1:8765).
If that port is in use, pass `--port 8766` and open the address printed in the
terminal. The dashboard uses Python's standard library. You can start it
without activating the thesis environment. Opening the page loads local
settings only.

## Connect the machines

1. Open **Connection settings** with the gear. The defaults reflect the
   [LAN quickstart](../docs/distributed/LAN_QUICKSTART.md) for PC 1
   (`donkey@10.10.33.198`) and the local laptop (`10.10.33.87`). Check current
   addresses with `ip -br -4 addr` in Ubuntu. You can add PC 2 as another SSH
   worker. Each machine supplies one GPU.
2. Check each virtual environment, clean checkout and database directory.
   Use absolute Linux paths or `~/`. The default checkout is
   `~/.cache/evohybrid/lan-f5cc6cd`. The dashboard runs commands from that
   checkout and uses the selected environment. Keep the same clean revision on
   all machines. The dashboard itself only needs to be on the laptop.
3. Click **Inspect cluster**. Expand any failed checks and open **Machines**
   to compare GPU, RAM, software and revision details. **Verify files** hashes
   the entire database on each machine and compares the copies. Inspection
   alone checks the manifest, build and presence of required files.
4. Follow the [LAN firewall steps](../docs/distributed/LAN_QUICKSTART.md#4-allow-the-return-connection-and-join-the-laptop)
   before joining workers. Restrict access to the participating computers. The
   dashboard listens on loopback only and leaves firewall rules unchanged.
   In **Machines**, reuse a healthy head or select **Start head** on PC 1,
   then **Join worker** on each worker. Review and confirm each command.
   Wait 45 seconds and **Refresh cluster** to check Ray membership.

Remote control requires verified SSH host keys, key-based login with
`~/.ssh/evohybrid` and `python3` on remote machines. The controller sends the
node helper over SSH for each action. The dedicated Ray token stays in
`~/.ray/evohybrid.token` with mode `600` on every machine. Use the
[setup guide](../docs/distributed/SETUP.md) for new computers and populate
the model and dataset caches before running offline. The dashboard saves
addresses, users and paths in `~/.config/evohybrid/dashboard.json` on the laptop.

## Run an experiment

Start with **Check**. **View command** previews a Bash command without running
it. **Review** shows the target and asks for confirmation. A dashboard launch
rechecks the cluster and starts a single driver on PC 1.

| Mode | What it does |
| --- | --- |
| Check | Evaluates the dense and uniform fixed-rule candidates on every GPU at all three stages. Review the fitness spreads and peak GPU memory before proceeding. |
| Trial | Runs a staged hybrid search for 1 to 200 generations at one budget and seed. It skips held-out evaluation. Use it to test the setup. |
| Grid | Runs selected Qwen2.5-0.5B methods at 10%, 20% or 30% whole-model counted MAC reduction. Searching methods use seeds 0, 1 and 2. Static methods run once per target. The summary includes held-out test KL and perplexity. |

The previous two-GPU check exhausted the laptop's WSL RAM. Check and Trial
default to a proposed 1,024-token streaming chunk. Stage 1 still caches
8,192 tokens. Grid uses the existing 8,192-token default. Verify adequate RAM
and [numerical consistency](../docs/distributed/SETUP.md#5-numerical-consistency)
before a grid. The dashboard warns about different ML package versions for
diagnostics and blocks grid launches until they match. See the
[memory and PyTorch fixes](../docs/distributed/LAN_QUICKSTART.md#troubleshooting).

## Plan the six modes

Open **Experiments → Thesis matrix**. The default plan selects all 45 runs.
Clear a mode, a uniform variant or a budget to narrow the plan. **Select full
matrix** restores all selections. Review the count and generated command before
starting. This page has its own selections, separate from the Workspace shortcut.

| Mode | Seeds per budget | Runs at 10%, 20% and 30% combined |
| --- | --- | ---: |
| Hybrid search | 0, 1, 2 | 9 |
| Pruning only | 0, 1, 2 | 9 |
| SVD only | 0, 1, 2 | 9 |
| Random search | 0, 1, 2 | 9 |
| Fixed rule | Static, recorded as 0 | 3 |
| Uniform allocation | Static all-OBS and all-SVD, each recorded as 0 | 6 |

The [baseline register](../docs/vault/decisions/decision_matrix/11_BASELINES_AND_STATISTICS.md)
groups the two uniform variants under one mode. The existing runner handles
budget repair, seed selection, stopping and evaluation. Random search screens
its candidates and escalates only the best draw. Its token cost differs from
the evolutionary searches.

## Revisit the decisions

Use **Experiments → Decision probes**. **Archive** reads the recorded JSON
locally, even when PC 1 is offline. **Run** launches the selected script on
the laptop using its configured clean checkout and environment. The CPU/GPU
label indicates the requested device. Stop other GPU work first and check
available memory before starting model probes. The laptop needs the model
and data cached locally for offline work.

### GPU batch benchmark (probe 29)

Choose **Experiments → Decision probes → GPU batch benchmark → Run** on
an idle laptop GPU. Open the result in **Run history → View charts and analysis**.
The dashboard supplies the diagnostic script and records its hash separately
from the clean runtime revision. This also works with the checkpoint bundle.

| Profile | Screen / mid / finalist windows per forward | Stream chunk (tokens) |
| --- | --- | ---: |
| Current | 4 / 2 / 2 | 1,024 |
| Moderate | 6 / 3 / 3 | 1,536 |
| High | 8 / 4 / 4 | 2,048 |

The probe uses Qwen2.5-0.5B at 20% whole-model MAC reduction and seed 0.
Current selects the candidates once. Every profile replays those same 16, 4
and 1 candidate slots in order on the standard fitness splits, including any
duplicates. The timer covers the fitness calls with CUDA synchronization.
It excludes candidate selection, cache setup, one warm-up replay and Ray
overhead. Each result includes three timed samples, median speedup relative
to Current and the largest absolute per-candidate KL difference from the
Current medians. This measures combined batch and chunk changes on one GPU.
It does not estimate distributed generation time or held-out quality.

PyTorch peak counters reset for each profile. Allocated and reserved peaks
include cache setup and warm-up. The allocator is capped at 8 decimal GB
or device capacity, whichever is smaller. These counters exclude memory
outside the PyTorch allocator. A larger profile that runs out of memory is
flagged and excluded from timing comparisons. The production limits stay unchanged.

To collect a separate PC 1 report from a clean checkout containing the new
dashboard and probe, activate its virtual environment, set `EVOHYBRID_DB`
to the database directory, and run from that checkout on an idle GPU.

```bash
out=$(mktemp -d)
PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python -u dashboard/probes.py 29_gpu_batches --out "$out"
echo "$out/probe.json"
```

Open that JSON in the dashboard's analysis view to inspect PC 1 independently.

### Probe outputs

Each run gets its own WSL directory under `~/.cache/evohybrid/dashboard/p-…`.
It contains a log, the working copy and, on success, `probe.json`. The wrapper
records the original and executed script hashes, runtime commit and config
hash. It redirects old database paths to the configured, build-checked copy.
Probe 26 uses the first 128 covariance windows at length 512 to preserve the
script's stated 65,536-token comparison with 32 windows at length 2,048.
The project config contains 256 covariance windows today. Original sources
and archived evidence stay unchanged.

The [decision map](../docs/audit/experiments/probe_experiments_methodology_map_2026-12-15.md)
explains the limits of each diagnostic. Probe 20 used a retired local-error
objective. Probes 25 and 27 rely on older plans or splits. These three are
archive-only. The paired uncertainty audit recomputes statistics from archived
probes 18 and 25. Its numbers describe the historical protocol. Local block
errors are in-sample diagnostics and never feed the experiment runner.

## Read the figures and statistics

Open **Run history** and choose a job. **Analyze saved cells** takes a snapshot
of completed grid cells, including during a running or interrupted job.
Reopen it for a fresh snapshot. **View charts and analysis** opens completed
outputs. Use **Analysis → Open JSON** for a saved grid summary, snapshot, trial,
compatibility report or dashboard probe. File imports stay in the browser.
Only snapshots with the individual cell data include the per-block allocation
map and generation histories. A trial curve is search fitness.

The bundled [Chart.js 4.4.9](vendor/Chart.LICENSE.md) renders the recorded
values offline. Change budget and figure to compare methods. Expand **Figure
data** to check plotted values. Export the chart as PNG, the values as CSV, or
the full report and computed statistics as JSON.

- Each budget has its own seed means, minimum, maximum and sample SD. A single
  observation has no SD. Missing and failed observations never count as zero.
- The primary contrast is hybrid minus comparator test KL in nats/token.
  Negative favors hybrid. The secondary contrast is the difference in log
  perplexity. Searching arms pair by seed. Each hybrid seed uses the same
  single observation for a static reference.
- The [interval protocol](../docs/vault/decisions/decision_matrix/10_EVALUATION.md)
  uses a paired circular moving-block bootstrap of 146 ordered held-out
  windows, 2,047 scored positions per window. A browser worker performs 10,000
  draws at block lengths 10 and 5, with fixed generator Mulberry32 and seed
  365. The final block wraps and truncates to 146 observations. The tables
  give the percentile 95% intervals and the primary bootstrap standard error.
  These intervals describe the test stream for fixed allocations. They do
  not estimate uncertainty across independent searches.
- Analyze one grid at a time. Pairing checks the reported build, test
  protocol, per-window vectors, aggregate consistency and ordered dense
  reference values. These checks cannot authenticate a hand-edited file.
  The dashboard flags costs outside the rounded ±0.05 percentage-point
  margin around the target MAC ceiling using Qwen2.5-0.5B geometry.
  Unmatched results are descriptive. It performs no post-hoc equalization,
  materiality decision, cross-budget significance test or automatic win claim.

## Pause, resume and extend

Use the same clean Git revision with `src/evohybrid/checkpoints.py` on every
node. The original `lan-f5cc6cd` checkout predates these controls. Update the
runtime paths in Connection settings and restart the dashboard after updating.
Earlier trial reports lack the random generator state and cannot be resumed.

### Install the packaged runtime on the LAN

With Git access on both machines, run these commands in each Ubuntu checkout
to create a separate runtime from the published branch.

```bash
git fetch origin distribute &&
git worktree add --detach "$HOME/.cache/evohybrid/lan-checkpoint" FETCH_HEAD
```

For offline deployment, if you have the locally generated
`outputs/runtime/evohybrid-checkpoints.bundle`, run the
following once from the project root in Lappy Ubuntu. This assumes the default
PC 1 SSH details and existing `lan-f5cc6cd` Git checkouts on both machines.
It adds separate detached worktrees and leaves the old directories available.

```bash
(
set -e
bundle="$PWD/outputs/runtime/evohybrid-checkpoints.bundle"
head=donkey@10.10.33.198
key="$HOME/.ssh/evohybrid"
scp -i "$key" "$bundle" "$head:evohybrid-checkpoints.bundle"
git -C "$HOME/.cache/evohybrid/lan-f5cc6cd" fetch --no-tags "$bundle" checkpoint-runtime
git -C "$HOME/.cache/evohybrid/lan-f5cc6cd" worktree add --detach "$HOME/.cache/evohybrid/lan-checkpoint" FETCH_HEAD
ssh -i "$key" "$head" 'cd ~/.cache/evohybrid/lan-f5cc6cd && git fetch --no-tags "$HOME/evohybrid-checkpoints.bundle" checkpoint-runtime && git worktree add --detach "$HOME/.cache/evohybrid/lan-checkpoint" FETCH_HEAD'
)
```

After current jobs finish, stop Ray on the worker and then PC 1. Open the
updated dashboard from this project. Set both runtime paths to
`~/.cache/evohybrid/lan-checkpoint`, keeping the database and venv paths.
Start the head and rejoin the worker so Ray loads the new code. Confirm
the matching revision in Machines. The database does not need a rebuild.

### Run controls

For new dashboard trials and grids choose **Save every (generations)** from
1 to 200 (default 10). The latest checkpoint per search replaces the previous
one atomically. The initial parent, interval multiples, changed settings, a
pause and the last generation all trigger saves. Checkpoints include the
initial allocation, parent, NumPy generator state, stage caches, history,
patience counter, evaluation timings, mutation counts and Ray task records.

Open a job in **Run history** on the laptop.

- **Change settings** queues the save interval and GPU batch size for the next
  generation boundary. Screen / later windows per forward are 4 / 2 (default),
  2 / 1 or 1 / 1. The screen reference cache is rebuilt for the new batch.
  Token counts, offspring count, survivors and held-out evaluation stay fixed.
  Batch changes may affect numerical round-off. For comparable grid results,
  keep one batch setting across methods. Changes are recorded in cell reports.
- **Pause safely** finishes the current generation or grid evaluation, saves
  progress and releases the GPU workers. Wait for **Paused** before shutting
  down Ray. A trial already scoring its final result can finish instead.
- **Resume from checkpoint** rechecks the cluster and starts the driver on
  PC 1. After a hard interruption, only work after the latest save is repeated.
  Grid resumes include previously completed cells in the summary. Static
  allocations have no generations and are saved at cell completion.
- **Extend trial** sets a new total. For 10 more generations after generation
  10, enter 20. Previous reports are archived under `previous-*` within the job.
  A fresh launch from Workspace still starts an independent search.

For a manual staged CLI run, reuse the same output path and arguments with
`--resume`. Set `--checkpoint-every 5` and `--fitness-batch 2` as needed.
For trials the checkpoint sits beside `trial.json` as `trial.checkpoint.json`.
For grids retain the entire output directory. A changed code revision, database
manifest or search protocol invalidates the checkpoint.

## Monitor, recover and shut down

Open **Run history → Refresh history** to reconnect, or **Load laptop probes
only** to stay local. Open a run to see the
latest log output, refreshed every four seconds while active, or download a
completed report. PC 1 keeps logs, JSON files and grid cell outputs in
`~/.cache/evohybrid/dashboard/<run-id>/`. Commands pasted manually into Bash
use separate directories and stay outside this history.

Closing the browser or pressing Ctrl+C in the dashboard terminal leaves
remote work running. Keep Ubuntu running for local probes. **Stop job** targets the selected dashboard driver and
its process group. Wait for it to exit before using **Stop Ray** on the
workers, then the head. **Stop Ray** affects other Ray work on that machine.
Remove any temporary firewall rule and
[verify cleanup](../docs/distributed/LAN_QUICKSTART.md#6-shut-down-and-verify-cleanup).


### Trial scheduling and verification

Choose **GPU scheduling** in Trial. Legacy keeps longest-idle dispatch.
Adaptive learns from a recent matching Check and ongoing tasks. It is
experimental because GPU assignment can change KL. Keep Grid on legacy.
Enable **Verify finalist on all stages** for independent measurements.
Trial defaults to recorded search observations and always skips held-out
evaluation. Open the completed Trial report for task counts, GPU timings,
stage makespans and finalist assignments. Install the updated runtime on
both machines before using these controls.

See the [distributed options](../docs/distributed/OPTIMIZATION.md).
