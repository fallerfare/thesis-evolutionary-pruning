# Distributed fitness evaluation: setup and operation

This guide covers running **one** staged EvoHybrid search with its fitness evaluations spread over
several GPU machines. It is an engineering change to *where* fitness is computed. It does not
change the search protocol: mutation, the MAC band and its repair, the (1+λ) accept rule with the
1e-12 margin, the 8,192 / 32,768 / 65,536-token stages with 16 → 4 → 1 survivors, the
`(fitness, index)` tie-break, the dense reference handling and the seeds are all unchanged. The
`search_hash` is unchanged too, because every cluster setting lives in the config's `runtime`
section, which is not hashed.

Status: the local path and the distributed plumbing are tested on CPU (see "What has been
tested"). **No run on real GPUs, on two machines, or over a VPN has been done yet.** Those are the
first validation steps in the checklist at the end.

## 1. How it works

```text
                 coordinator (search state, RNG, caches, ranking, acceptance)
                                 |
                  FitnessBackend.evaluate(stage, batch)   <- one barrier per stage
                   /                                  \
          LocalBackend                              RayBackend
     (this process, in order)            one persistent actor per GPU (Ray)
                                           /           |            \
                                   worker 0        worker 1       worker N
                                  RTX 4060 Ti      RTX 3060       other GPU
```

- `evohybrid.fitness_backend` defines the interface. A backend receives a list of candidates for
  one stage and returns one value per candidate, **in the order it received them, after all of them
  are finished**. The coordinator then ranks. Because of that barrier, the order in which workers
  finish cannot change ranking or selection.
- Each generation sends at most one batch per stage: up to 16 new offspring for stage 1, the 4
  survivors for stage 2, and the finalist for stage 3 (cached candidates are not re-sent). The
  random restarts of the start chromosome are one batch of three.
- `evohybrid.ray_backend.RayBackend` starts one Ray actor per GPU. Each actor loads the model, the
  database and the fitness split **from its own disk** once, builds the same `KLFitness` stages as a
  local run, and keeps them for the whole run. A task is only a list of `(block, operator, rung)`
  tuples, and the reply is one float plus timing metadata.
- Dispatch is dynamic: the longest-idle worker takes the next task, so a faster GPU ends up doing
  more of the work.
- In Ray mode the coordinator never loads the model. It rebuilds the token split on the CPU only to
  know what every worker must reproduce. A machine can therefore be both the coordinator and a
  worker without two copies of the model on one 8 GB card.

### Compatibility gate (before any task)

Every worker must match the coordinator on all of the following, or the run refuses to start:

| Check | Source |
|---|---|
| Database `build_hash` | the worker's own `manifest.json` |
| Fitness split: window indices, stage shapes, calibration checksums | the worker rebuilds the split from its own tokenizer and data |
| Number of stages | from the schedule |
| Code revision: git commit plus a hash of uncommitted changes | `provenance.git_state()`; can be disabled with `--allow-code-mismatch` |
| Model geometry | `db.check_model(model)` on the worker |

The worker also receives the coordinator's full config, so `search_hash` and `eval_hash` are equal
by construction.

### Failure handling

- If a task raises an error, its worker dies, or it runs longer than `task_timeout_s`, the task is
  retried on a different worker, up to `max_retries` extra attempts.
- A worker that times out is killed and retired, because a running evaluation cannot be safely
  interrupted. A worker that fails `max_worker_failures` tasks in a row is retired too.
- If a task cannot be completed, or no workers remain, the backend raises `BackendError`. The search
  stops **inside** the generation, before ranking or acceptance. Nothing is skipped, and no
  placeholder value is ever ranked.
- `experiments` writes the usual `<tag>.failed.json` record and then stops the whole grid instead
  of failing every remaining cell the same way. Cells that are already complete are skipped when the
  grid is restarted (existing behaviour).
- Every task is counted once. Identical candidates in one batch are evaluated once and the value is
  shared, and a second result for a finished task would be logged as a duplicate and ignored.

### What each run records (Ray mode)

- `backend` in the result JSON: cluster resources and nodes, each worker's host, IP, GPU name and
  memory, CUDA runtime, package versions, Ray version, code revision, database path, load time,
  dense round-off, settings, and all failures and retirements.
- `worker_stats`: tasks per stage, busy time and peak VRAM for each worker.
- `<tag>.tasks.jsonl` next to the result (or `<out>.tasks.jsonl` for `staged_run`): one row per
  attempt with the batch, stage, task id, worker, host, attempt number, status, fitness, evaluation
  seconds, wall seconds and peak VRAM.
- Seeds, configs, hashes and provenance are recorded exactly as in a local run.

## 2. Local mode (default, one GPU)

Nothing changes. These commands are the same as before; `--backend local` is the default.

```text
python -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 --arms hybrid --targets 0.20 --seeds 0 --test-finalists --out-dir outputs/results/staged_single
python -m evohybrid.staged_run --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 --mode staged --out outputs/results/f61_staged_t020_s0.json
```

## 3. Distributed LAN mode

### 3.1 Operating system

Use **Linux** on every machine if you can. Ray's own documentation says that on Windows "support
for multi-node Ray clusters is currently experimental and untested"
([Ray installation docs](https://docs.ray.io/en/master/installation.html)). Single-machine Ray on
Windows works, but a two-PC cluster of Windows machines is not a supported setup. Options, best
first:

1. Native Linux (for example Ubuntu 22.04 or 24.04) with the NVIDIA driver.
2. WSL2 on Windows 11 with **mirrored networking** (so the WSL2 IP is the LAN IP) and the NVIDIA
   WSL driver. Check that `nvidia-smi` works inside WSL2. This is not verified for this project.
3. Native Windows on both machines: try it only with the check command in 3.6, and expect problems.

All machines must run the same Python minor version and the same Ray version (Ray refuses to
connect otherwise). Keep PyTorch and Transformers at the same versions too. Different CUDA builds
are allowed for different GPUs, but they are recorded per worker.

### 3.2 Install on every machine

```text
git clone <your copy of the repository> && cd thesis-evolutionary-pruning
git checkout <the same commit on every machine>
python -m venv .venv && source .venv/bin/activate
# install the PyTorch wheel for this machine's driver first (https://pytorch.org/get-started/locally/)
python -m pip install -e ".[wikitext,ray]"
```

### 3.3 Local artifacts on every machine

Every worker reads these from its own disk. Nothing large crosses the network.

- **The database**: copy the built directory (for example `outputs/databases/qwen05_probe_v2`) to
  each machine, or build it once per machine from the same config. Then check with
  `python -m evohybrid.database info --db <path>` that `build_hash` matches. If the path differs
  from the coordinator's, set `EVOHYBRID_DB=<local path>` in the shell **before** `ray start` on
  that machine.
- **The model**: the Hugging Face cache must contain `Qwen/Qwen2.5-0.5B` at the pinned revision. Run
  one local command once with internet access, or copy the cache directory. To run with no internet,
  set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` before `ray start`.
- **The data**: the `datasets` cache must contain WikiText-2, because the worker rebuilds the
  fitness split and checks it against the coordinator. Any difference is refused at startup.

### 3.4 Network

- Use one private network; wired Ethernet is best. No internet access is needed during the run.
- Ask the department whether you may run cluster services and open ports between the machines.
- Pin Ray's ports so you can open exactly those in the firewall, **only** for the other cluster
  machines:

| Port | Use |
|---|---|
| 6379 | head node (GCS), what `--address` points to |
| 8076 | object manager (set with `--object-manager-port`) |
| 8077 | node manager (set with `--node-manager-port`) |
| 10002–10100 | worker processes (`--min-worker-port`, `--max-worker-port`) |
| 8265 | dashboard (optional; keep it closed or local only) |

Never expose these ports to the internet. Ray runs any code that a connected client sends.

### 3.5 Start the cluster

On the head machine (example IP 192.168.1.100, which also runs the coordinator and one worker):

```text
source .venv/bin/activate
export EVOHYBRID_DB=$PWD/outputs/databases/qwen05_probe_v2   # only if paths differ
ray start --head --node-ip-address=192.168.1.100 --port=6379 \
  --object-manager-port=8076 --node-manager-port=8077 \
  --min-worker-port=10002 --max-worker-port=10100 --num-gpus=1 --disable-usage-stats
```

On each additional machine (example 192.168.1.101):

```text
source .venv/bin/activate
export EVOHYBRID_DB=/path/to/qwen05_probe_v2               # only if paths differ
ray start --address=192.168.1.100:6379 --node-ip-address=192.168.1.101 \
  --object-manager-port=8076 --node-manager-port=8077 \
  --min-worker-port=10002 --max-worker-port=10100 --num-gpus=1 --disable-usage-stats
```

`ray status` on any machine should show every node and the total GPU count. To add a third or
fourth computer later, repeat the second command on it. No source code changes are needed: the
backend starts one worker per GPU it finds (or `runtime.ray.num_workers`).

### 3.6 Check the cluster before a real run

```text
python -m evohybrid.ray_backend check --config configs/qwen05_probe.json \
  --db outputs/databases/qwen05_probe_v2 --address 192.168.1.100:6379 --out outputs/runtime/cluster_check.json
```

This starts the workers, runs the compatibility gate, prints each worker's host, GPU and load time,
then scores the dense model and the fixed-rule allocation at all three stages **on every worker**
and prints the spread between GPUs. Keep the JSON: it is the cross-GPU numerical record that the
thesis needs (see section 5).

### 3.7 Run

```text
python -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
  --arms hybrid --targets 0.20 --seeds 0 --test-finalists --out-dir outputs/results/ray_single \
  --backend ray --address 192.168.1.100:6379

python -m evohybrid.staged_run --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 \
  --mode staged --out outputs/results/f61_staged_t020_s0_ray.json --backend ray --address 192.168.1.100:6379
```

Run the coordinator on the head machine. It stays connected for the whole search; if it exits, the
workers are released. `--flat` (experiments) and `--mode flat` (staged_run) are local diagnostics
only, and are refused with `--backend ray`. The test evaluation (`--test-finalists`, or by default
in `staged_run`) runs on a worker, on that worker's copy of the test split.

To stop the cluster: `ray stop` on every machine.

### 3.8 Configuration (optional)

CLI flags override these. The section is validated by `config.validate_config`. It is outside
`search_hash`, so adding it does not invalidate earlier results.

```json
"runtime": {
  "checkpoint_every": 10,
  "backend": "ray",
  "ray": {
    "address": "192.168.1.100:6379",
    "num_workers": null,
    "gpus_per_worker": 1,
    "task_timeout_s": [600, 1200, 1800],
    "startup_timeout_s": 3600,
    "max_retries": 2,
    "max_worker_failures": 3,
    "require_same_code": true,
    "poll_s": 1.0
  }
}
```

- `num_workers: null` starts one worker per GPU in the cluster.
- `gpus_per_worker: 1` gives each actor a whole GPU, so there is at most one evaluation per GPU at a
  time. Values below 1 would put two models on one card; do not use them on 8–12 GB cards.
- `task_timeout_s` is one value or one per stage. Set it to several times the slowest expected
  evaluation on the slowest GPU, measured with the check command. A timeout retires that worker.

## 4. Optional: different locations over a private VPN

The same backend works over a private VPN such as [Tailscale](https://tailscale.com/). It is not a
dependency of the code.

1. Install the VPN on every machine and confirm that the machines can reach each other's VPN
   addresses (for example `ping 100.x.y.z`), and that the ports in 3.4 are open on the VPN interface.
2. Use the VPN addresses everywhere: `--node-ip-address=<own 100.x address>` on every `ray start`,
   and `--address <head 100.x address>:6379` for workers and the coordinator.
3. Run the check command, then a short search (5–10 generations) before anything long.

Restrict access to trusted machines with the VPN's access controls. Do not open Ray ports on a
public interface. Expect relay paths and unstable links to slow the run down or interrupt it: every
stage waits for its slowest task. A dropped worker is retried on the others, but if the head or
coordinator connection drops, the run stops. This mode has not been tested.

## 5. Numerical consistency

The distributed search is identical to a local one only if every evaluation returns the same
number. The CPU tests showed two things:

- With matched thread settings, the Ray backend reproduced the local result bit for bit: history,
  stage records, best allocation and test metrics.
- When the coordinator ran with its default thread count and the Ray workers ran single-threaded
  (Ray sets `OMP_NUM_THREADS=1` in workers when it is unset), fitness values differed by about
  1e-8 relative. All decisions were still the same in that small run, but that is not a guarantee.

On GPUs the KL is computed on the device, but **different GPU models (4060 Ti vs 3060) are not
assumed to give bitwise equal values**. Before quoting distributed results:

1. Run `ray_backend check` and record the spread at each stage.
2. Compare the spread with the fitness differences that decide rankings and acceptances (the
   per-generation `stage_records` show how close the competing values are).
3. Run one short search locally and with the cluster, with the same seed, and compare
   `stage_records`. Document any difference in trajectory.

If the spread can flip a ranking, the cleanest fix is to run each stage on a single GPU model, or to
accept the difference and report it. Do not change the search to hide it.

## 6. What has been tested, and what has not

Tested in a CPU-only container (no GPU, one machine):

- `tests/test_fitness_backend.py`: the current `evolve_staged`, `random_search_staged` and
  `start_chromosome` equal a frozen copy of the pre-change loops (`tests/_reference_search.py`) on a
  synthetic problem: same histories, stage records, evaluation counts, best allocation and the same
  sequence of fitness calls. It also covers a backend that finishes tasks in scrambled order, an
  abort before acceptance, and `run()` with lists and backends.
- `tests/test_ray_backend.py` (runs when Ray is installed): a real local Ray runtime with CPU workers
  and injected failures. It covers equality with the reference search, dedup, worker death, timeout
  and retirement, transient errors, unrecoverable failure (abort), refusal of a worker with a
  different `build_hash` or code revision, and the test-evaluation and cross-check helpers.
- An end-to-end dry run with a tiny random Qwen2 model (2 layers) and a database built from it:
  `experiments` (hybrid, random and fixed_rule; two seeds; test evaluation) and `staged_run`
  (staged and flat) produced **identical** result JSONs before and after the change. The Ray backend
  with two CPU workers produced identical results when thread settings matched (see section 5), and
  `ray_backend check` ran.

Not tested (no GPUs or second machine were available):

- CUDA workers, VRAM use, and the RTX 4060 Ti / RTX 3060 pair.
- Two or more machines over LAN, firewall and port settings, WSL2 or Windows clusters.
- VPN mode.
- Speedup. The ideal round counts in the design document are upper bounds: stage 2 has four
  candidates and stage 3 has one, so adding GPUs helps stage 1 most.

## 7. Validation checklist (run in this order)

| Step | Command or action | Pass condition |
|---|---|---|
| 1 Local regression | `pytest` | all pass (Ray tests run if Ray is installed) |
| 2 Connectivity | `ray status` on each node | all nodes and GPUs listed |
| 3 Artifact compatibility | `ray_backend check` | every worker passes the gate |
| 4 One candidate on each GPU | `ray_backend check` | no OOM; times recorded |
| 5 Cross-GPU comparison | `ray_backend check --out ...` | spread recorded and assessed (section 5) |
| 6 One generation | `experiments ... --generations 1 --backend ray` vs local | same `stage_records`, or the difference is documented |
| 7 Short search | 10 generations, local vs Ray, same seed | coherent result; `tasks.jsonl` has no duplicates or missing tasks |
| 8 Worker failure | stop one worker's machine (`ray stop`) mid-run | tasks retried on the others; run finishes, or aborts with a clear error |
| 9 Scaling | add a third node with `ray start` | picked up with no code change |
| 10 Benchmark | full search, local vs Ray | wall time, speedup, per-worker busy time and peak VRAM from `worker_stats` |

## 8. Limitations and future work

- Workers cannot join or leave during a run, and a retired worker is not restarted. Restart the
  search to use it again; completed grid cells are skipped.
- One candidate is never split across GPUs.
- There is no coordinator checkpoint/resume of RNG and cache state inside a search. The existing
  `checkpoint_every` partial JSON is still written. A long run that dies restarts its cell.
- The coordinator and its connection to the head node are a single point of failure.
