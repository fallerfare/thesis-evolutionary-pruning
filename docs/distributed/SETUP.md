# Distributed fitness evaluation: setup and operation

This guide covers running **one** staged EvoHybrid search with its fitness evaluations spread over
several GPU machines. It is an engineering change to *where* fitness is computed. It does not
change the search protocol: mutation, the MAC band and its repair, the (1+λ) accept rule with the
1e-12 margin, the 8,192 / 32,768 / 65,536-token stages with 16 → 4 → 1 survivors, the
`(fitness, index)` tie-break, the dense reference handling and the seeds are all unchanged. The
`search_hash` is unchanged too, because every cluster setting lives in the config's `runtime`
section, which is not hashed.

For two RTX 4060 desktops and an RTX 5050 Laptop, [start with the machine setup](#3-two-pcs-and-a-laptop).
The backend has passed single-machine CPU tests. Multi-machine CUDA, LAN and VPN runs
still need validation.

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
                                  RTX 4060         RTX 4060       RTX 5050 Laptop
```

- `evohybrid.fitness_backend` defines the interface. A backend receives a list of candidates for
  one stage and returns one value per candidate, **in the order it received them, after all of them
  are finished**. For the same scores, completion order cannot change the ranking.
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

- If a search task raises an error, its worker dies, or it exceeds `task_timeout_s`, RayBackend
  retries it up to `max_retries` times. It prefers an idle worker that has not tried that task.
- A worker that times out is killed and retired, because a running evaluation cannot be safely
  interrupted. A worker that fails `max_worker_failures` tasks in a row is retired too.
- If a task cannot be completed, or no workers remain, the backend raises `BackendError`. The search
  stops **inside** the generation, before ranking or acceptance. Nothing is skipped, and no
  placeholder value is ever ranked.
- For a `BackendError` during search, `experiments` writes `<tag>.failed.json` and stops the grid.
  Startup, cross-check and held-out test errors fall outside this retry and recording loop.
  Restarting the grid skips completed cells.
- Identical candidates within a batch share one evaluation. The coordinator counts each
  successful task once and ignores any duplicate result.

### What each run records (Ray mode)

- `backend` in the result JSON: cluster resources and nodes, each worker's host, IP, GPU name and
  memory, CUDA runtime, package versions, Ray version, code revision, database path, load time,
  dense round-off, settings, and all failures and retirements.
- `worker_stats` records tasks per stage, busy time and peak allocated VRAM per worker.
  These counters accumulate across cells in one grid invocation.
- The `.tasks.jsonl` file next to the result records batch, stage, task ID, worker, host,
  attempt number and status. Successful attempts include fitness, timings and peak VRAM.
  Failed attempts include the error.
- Seeds, configs, hashes and provenance are recorded exactly as in a local run.

## 2. Local mode (default, one GPU)

The supplied probe config defaults to `--backend local`.

```text
python -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 --arms hybrid --targets 0.20 --seeds 0 --test-finalists --out-dir outputs/results/staged_single
python -m evohybrid.staged_run --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v2 --mode staged --out outputs/results/f61_staged_t020_s0.json
```

## 3. Two PCs and a laptop

Start with the two desktops. Add the laptop between runs, then repeat the checks. This example
assumes one CUDA GPU per participating machine and a trusted private LAN. Replace the example
addresses with the machines’ actual LAN IPv4 addresses. Keep them stable for the run.

| Machine | Example IP | Job |
|---|---|---|
| PC 1, RTX 4060 | `192.168.1.100` | Ray head, search coordinator, GPU worker, result files |
| PC 2, RTX 4060 | `192.168.1.101` | GPU worker |
| Laptop, RTX 5050 | `192.168.1.102` | Optional third GPU worker, plugged in with sleep disabled |

Only PC 1 launches the search. Each GPU must fit a complete model and evaluation. The cards
do not pool VRAM. If the laptop lacks memory or a stable connection, leave it out of Ray and
use it as an SSH terminal to PC 1. In that case, run the coordinator inside `tmux` on PC 1
so closing the laptop leaves the search running. The terminal needs no model, database or Ray.
A CPU-only head is also possible with `--num-gpus=0`. It still needs the project, database,
tokenizer and data. Run the local GPU comparison on a GPU desktop in that case.

### 3.1 Prepare Linux on each participating machine

[Ray supports multi-node deployments on Linux](https://docs.ray.io/en/latest/cluster/getting-started.html).
Use native Ubuntu 24.04 with a working NVIDIA driver where possible. The following Windows 11
22H2+ path uses WSL2 and still needs validation on your network.

1. Install or update the Windows NVIDIA driver. [NVIDIA’s WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
   explains why installing a Linux display driver inside WSL can break GPU access.
2. For a new installation, run `wsl --install -d Ubuntu-24.04` in administrator PowerShell.
   Restart if prompted, open Ubuntu and create the Linux user. Run `wsl --update` and
   `wsl --list --verbose` in PowerShell. Confirm version 2. See [Install WSL](https://learn.microsoft.com/en-us/windows/wsl/install).
3. Merge the following setting into `%UserProfile%\.wslconfig`. Save work in all WSL sessions,
   run `wsl --shutdown` in PowerShell, then reopen Ubuntu. Check Windows and Hyper-V firewall
   rules in section 3.4. [Mirrored networking](https://learn.microsoft.com/en-us/windows/wsl/networking#mirrored-mode-networking)
   allows LAN peers to reach WSL directly.

```ini
[wsl2]
networkingMode=mirrored
```

Run the remaining commands in **Bash inside Linux**, including on Windows hosts.

```bash
nvidia-smi
ip -br -4 addr
free -h
df -h "$HOME"
```

Check host RAM as well as VRAM. [WSL defaults to half the host's RAM](https://learn.microsoft.com/en-us/windows/wsl/wsl-config).
A 16 GB laptop can be tight. The screen reference and one default streamed chunk each use
about 2.49 GB of host memory (8,192 × 151,936 × 2 bytes), alongside database pages, Python,
Ray and the OS. Check `free -h` and `nvidia-smi` during the trial. Keep peak VRAM within 8 GB.

### 3.2 Install the same environment on each node

Use a full checkout. `distributed-files.zip` contains only selected files and lacks the configs
and core modules. For a fresh Ubuntu checkout, run the following on each machine.

```bash
sudo apt-get update
sudo apt-get install -y git python3.12-venv
git clone --branch distribute https://github.com/fallerfare/thesis-evolutionary-pruning.git
cd thesis-evolutionary-pruning
git rev-parse HEAD
git status --short
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Compare revisions. If they differ, use `git checkout --detach <PC-1-commit>` on the other
clean checkouts. Keep the working trees clean. Choose the same CUDA-enabled PyTorch wheel
for all cards and drivers using the [PyTorch installer](https://pytorch.org/get-started/locally/).
For the RTX 5050 Laptop and RTX 4060 desktops with compatible drivers, try the
[CUDA 13.0 build](https://pytorch.org/blog/pytorch-2-12-release-blog/).

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[wikitext,ray,dev]" "ray[default]==2.61.0"
python -m pip check
python -V
python -m pip freeze --exclude-editable > "$HOME/evohybrid-packages.txt"
python - <<'PY'
import torch, ray, transformers, datasets
print(torch.__version__, torch.version.cuda, ray.__version__, transformers.__version__, datasets.__version__)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
print(torch.cuda.get_device_name(), (x @ x)[0, 0].item())  # expect 64.0
PY
```

Use the same Python minor and exact Ray version. Compare the package lists and align
PyTorch, Transformers, NumPy and datasets. Run these tests before starting the cluster.
The Ray tests create a local CPU runtime. A skip for missing Ray leaves that path untested.

```bash
python -m pytest -q tests/test_fitness_backend.py tests/test_ray_backend.py
```

### 3.3 Build once on PC 1 and copy to the workers

From the repository root in the active environment, set these variables **on each machine**.
Repeat them if you open a new shell. Use an absolute local path on every node so Ray workers
can find the database regardless of their working directory.

```bash
export CFG=configs/qwen05_probe.json
export EVOHYBRID_DB="$PWD/outputs/databases/qwen05_probe_v2"
export HEAD_IP=192.168.1.100
mkdir -p outputs/runtime outputs/databases
```

On **PC 1 only**, build into an empty destination. You can reuse a complete, compatible
database. The reader requires `format_version: 3` even though this example directory ends in
`_v2`. Generate the checksum list for the database you will use.

```bash
python -m evohybrid.database build --config "$CFG" --out "$EVOHYBRID_DB" --device cuda
(cd "$EVOHYBRID_DB" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > outputs/runtime/db.sha256
```

Copy the **entire directory** and `outputs/runtime/db.sha256` to the same relative locations
on PC 2 and the laptop. Use removable storage or an existing secure file transfer. For example,
with SSH enabled on PC 1, run these from each worker's checkout with a fresh destination.
Replace `user` and adjust the remote path if needed.

```bash
scp -r "user@$HEAD_IP:thesis-evolutionary-pruning/outputs/databases/qwen05_probe_v2" outputs/databases/
scp "user@$HEAD_IP:thesis-evolutionary-pruning/outputs/runtime/db.sha256" outputs/runtime/
```

On **every node**, verify all files against PC 1. The `build_hash` identifies the build
configuration. Only the file checksums verify that the copies contain the same bytes.
With internet access, populate the pinned Qwen2.5-0.5B, tokenizer and WikiText-2 caches
and verify the 192-window fitness rebuild before starting Ray.

```bash
(cd "$EVOHYBRID_DB" && sha256sum -c -) < outputs/runtime/db.sha256
python -m evohybrid.database info --db "$EVOHYBRID_DB"
python - <<'PY'
import os
from evohybrid import stages
from evohybrid.adapters import qwen
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase
from evohybrid.ray_backend import coordinator_stages
cfg = load_config(os.environ["CFG"])
db = HybridDatabase(os.environ["EVOHYBRID_DB"])
assert db.build_hash == cfg.build_hash, "Database and config differ"
print(db.build_hash)
coordinator_stages(cfg, db, 192, stages.DEFAULT_SCHEDULE)
m = cfg.model
qwen.load_model(m["id"], "cuda", m["dtype"], m["revision"])
PY
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

Stop on any error. For a CPU-only head, omit the CUDA checks and model load there.
Set the offline variables **before** `ray start` and keep them in the coordinator shell.
If a cache is missing, stop Ray on that node, unset both offline variables, repeat the cache
step, then restart it. Keep the code compatibility check enabled.

### 3.4 Set up Ray on PC 1, PC 2 and the laptop

**PC 1 creates the cluster token once.** PC 2 and the laptop use copies of that token.
If the laptop only serves as an SSH terminal, skip Ray setup on it.

#### Restrict network access

Use wired Ethernet where possible. Only run Ray on a network you control or have permission
to use. Any client with cluster access can execute code on the nodes. Restrict inbound traffic
to the other participating IPs on the private interface. Never forward Ray ports through a router.
For an untrusted LAN, use an isolated private VPN (section 4).
See [Ray security](https://docs.ray.io/en/latest/ray-security/index.html) and
[Ray ports](https://docs.ray.io/en/latest/core/configure.html#ports-configurations).

| Destination | TCP ports in the commands below | Service |
|---|---|---|
| PC 1 | 6379 | Head control service (GCS) |
| Every node | 8076, 8077 | Object and node managers |
| Every node | 8078, 8079, 8080, 8081 | Runtime environment agent, dashboard agent gRPC and HTTP, metrics |
| Every node | 10002–10100 | Worker processes |

Allow peer traffic in both directions. Keep the dashboard (8265) and Ray Client (10001)
closed to the network. This setup runs the Python driver directly on PC 1. If a port is in
use, change the corresponding flag and firewall rule together. On WSL check both the host
and Hyper-V firewalls. Avoid global inbound exceptions.

#### All participating machines — prepare the shell

Use Ubuntu Bash in the project directory with the environment from section 3.2.
Repeat this block in each new shell used to start Ray, check status or run the coordinator.
Use PC 1’s actual LAN IP on every machine.

```bash
source .venv/bin/activate
ray --version
export HEAD_IP=192.168.1.100
unset RAY_AUTH_TOKEN
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN_PATH="$HOME/.ray/evohybrid.token"
mkdir -p "$HOME/.ray"
```

#### PC 1 — generate or reuse the head token

[Ray 2.61 enables token authentication by default](https://docs.ray.io/en/latest/core/internals/token-authentication.html).
The command below keeps an existing EvoHybrid token. On first setup it temporarily clears
the custom path so Ray can generate or reuse its default token at `~/.ray/auth_token`.
It copies that token to `~/.ray/evohybrid.token` without displaying it. If the default
token belongs to another cluster, use the dedicated token option below instead.

```bash
if [[ ! -e "$RAY_AUTH_TOKEN_PATH" ]]; then
  (unset RAY_AUTH_TOKEN_PATH && ray get-auth-token --generate >/dev/null) &&
    install -m 600 "$HOME/.ray/auth_token" "$RAY_AUTH_TOKEN_PATH"
fi
```

**Only if PC 1’s default token belongs to another cluster**, create a separate secret
with this alternative. It refuses to overwrite an existing EvoHybrid token.

```bash
(umask 077 && set -o noclobber && python -c 'import secrets; print(secrets.token_hex(32))' > "$RAY_AUTH_TOKEN_PATH")
```

#### PC 2 and laptop — copy PC 1’s token

Run this on **each GPU worker** if PC 1 has SSH enabled. Replace `user` with PC 1’s
Linux username. Verify the SSH host key before accepting a new connection. Alternatively,
transfer PC 1’s `~/.ray/evohybrid.token` privately to the same path on each worker.
Leave each worker’s default `~/.ray/auth_token` intact. Local tests may have created
different tokens there.

```bash
(umask 077 && scp "user@$HEAD_IP:.ray/evohybrid.token" "$RAY_AUTH_TOKEN_PATH")
```

#### All participating machines — verify the token

```bash
chmod 600 "$RAY_AUTH_TOKEN_PATH" &&
  ray get-auth-token >/dev/null && echo "Token OK"
```

Wait for `Token OK` on each machine before starting Ray. This confirms that the local
file is readable. Joining PC 1 in section 3.5 verifies that the tokens match. If a worker
reports an authentication error, repeat the copy from PC 1 and check the shell settings.
Keep token files and their contents out of Git, logs, screenshots and chat.

### 3.5 Start the cluster

In each prepared Bash shell, define the same options. This example assumes Ray 2.61.0.
Check `ray start --help` if your version differs.

```bash
ray get-auth-token >/dev/null
ports=(--object-manager-port=8076 --node-manager-port=8077
       --runtime-env-agent-port=8078 --dashboard-agent-grpc-port=8079
       --dashboard-agent-listen-port=8080 --metrics-export-port=8081
       --min-worker-port=10002 --max-worker-port=10100)
```

**PC 1** starts the head once. It also advertises its RTX 4060.

```bash
ray start --head --node-ip-address="$HEAD_IP" --port=6379 --include-dashboard=false \
  "${ports[@]}" --num-gpus=1 --disable-usage-stats
```

Wait for `Ray runtime started`. **Before connecting PC 2**, check the head in the same
Ubuntu terminal on PC 1.

```bash
ray status --address="$HEAD_IP:6379"
```

Expect one active node and one GPU in total. If the check fails, follow
[Troubleshoot Ray on PC 1](#troubleshoot-ray-on-pc-1) before adding workers.

**PC 2** joins using its own IP and the head address.

```bash
ray start --address="$HEAD_IP:6379" --node-ip-address=192.168.1.101 \
  "${ports[@]}" --num-gpus=1 --disable-usage-stats
```

Run sections 3.6 and 3.7 with two GPUs first. Between runs, **the laptop** can then join.

```bash
ray start --address="$HEAD_IP:6379" --node-ip-address=192.168.1.102 \
  "${ports[@]}" --num-gpus=1 --disable-usage-stats
```

#### Troubleshoot Ray on PC 1

If `ray status` reports `ConnectionError: Could not find any running Ray instance`,
the current shell could not discover a cluster. The command only checks status.
The head may still be running in a different environment.

1. Open the same Ubuntu installation on **PC 1** that you used for setup. On Windows,
   open the Ubuntu WSL2 terminal. Activate the project environment and check the LAN address.

```bash
cd ~/thesis-evolutionary-pruning
source .venv/bin/activate
command -v ray
ray --version
hostname -I
ip -br -4 addr
```

2. Confirm that `ray` comes from `.venv/bin`. Replace the example below with PC 1’s
   LAN IPv4 from the interface reachable by PC 2. If WSL only shows a private NAT
   address, revisit [mirrored networking](#31-prepare-linux-on-each-participating-machine).
   Restore the shared token settings and check whether anything is listening on port 6379.

```bash
export HEAD_IP=192.168.1.100
unset RAY_AUTH_TOKEN
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN_PATH="$HOME/.ray/evohybrid.token"
ray get-auth-token >/dev/null
ss -ltnp 'sport = :6379'
```

3. Choose the next step based on the output.

   - **Token check failed.** Repeat the [Ray setup for PC 1](#34-set-up-ray-on-pc-1-pc-2-and-the-laptop)
     before continuing.
   - **A listener appears.** Try `ray status --address="$HEAD_IP:6379"`. If it works,
     keep using the explicit address. If it fails, identify the listener and check the
     address, port and token used at startup before starting another head.
   - **No listener appears.** If the head uses the guide’s port, restore the database
     path and offline variables from section 3.3 in any new shell. Repeat the
     [section 3.5](#35-start-the-cluster) options block and PC 1 startup command, then
     repeat the explicit status check. The options block sets the ports for the firewall.

If startup still fails, save the full `ray start --head` error, `ray --version` output
and the shell you used. Check `/tmp/ray/session_latest/logs/gcs_server.err` if it exists.
Keep the token private.

### 3.6 Verify membership and cross-GPU results on PC 1

```bash
ray status --address="$HEAD_IP:6379"
N=2   # change to 3 after the laptop joins
python -m evohybrid.ray_backend check --config "$CFG" --db "$EVOHYBRID_DB" \
  --address "$HEAD_IP:6379" --out "outputs/runtime/cluster_check_$N.json"
```

**Stop if the counts or hosts are wrong.** Expect two active nodes and two GPUs initially,
then three of each. The backend uses the GPUs Ray advertises. A check with one missing
machine can still succeed. Inspect `backend.workers` for the expected IPs and GPU names.
The report should contain six candidate/stage combinations (dense and fixed rule, three
stages each), each with one finite score per worker. Check `worker_stats` for peak VRAM,
and keep the report. The command reports numerical spread without imposing a threshold.
Follow section 5 before interpreting results.

If a node is missing, check its advertised LAN IP, token file, software versions and firewall.
If the check reports a split or code mismatch, compare Git state, caches and checksums.
If a worker runs out of memory, leave it out and recheck the remaining cluster. Restart the
affected Ray node after changing exported variables. Workers inherit their startup environment.

### 3.7 Compare trial runs on PC 1, then launch the search

Use separate directories for local, two-GPU, three-GPU and production results. The grid
runner skips completed filenames even when the backend or generation count changes.
Start with one generation at 20% whole-model counted MAC reduction on Qwen2.5-0.5B.
Run the commands sequentially so the local model releases its GPU before Ray starts actors.

```bash
trial=(--config "$CFG" --db "$EVOHYBRID_DB" --arms hybrid --targets 0.20 --seeds 0)
G=1
python -m evohybrid.experiments "${trial[@]}" --generations "$G" --backend local \
  --out-dir "outputs/results/local_g$G"
python -m evohybrid.experiments "${trial[@]}" --generations "$G" --backend ray \
  --address "$HEAD_IP:6379" --out-dir "outputs/results/ray${N}_g$G"
python - "$N" "$G" <<'PY'
import json, sys
from pathlib import Path
n, g = sys.argv[1:]
def read(folder):
    path = Path("outputs/results") / folder / "hybrid_t0.20_s0.json"
    data = json.loads(path.read_text())
    assert data["staged"] and data["generations_run"] == int(g)
    return data
a, b = read(f"local_g{g}"), read(f"ray{n}_g{g}")
for key in ("build_hash", "search_hash", "eval_hash", "stage_records", "history", "best"):
    print(key, "equal" if a[key] == b[key] else "DIFFERS")
print("Worker stats", b["worker_stats"])
print("Failures", b["backend"]["failures"])
print("Search seconds, local and Ray", a["timings"]["search_s"], b["timings"]["search_s"])
PY
```

Investigate differences and failures. Check `hybrid_t0.20_s0.tasks.jsonl` for successful
work on each expected host. Repeat the block with `G=10`. After adding the laptop, repeat
3.6 and both trials with `N=3`. Reuse the matching local control. Compare timings and scores
before deciding whether to include the laptop. A slow GPU can hold up the whole stage.
To exclude it, run `ray stop` on the laptop between runs and recheck membership on PC 1.

For a full-length **single cell** with held-out test KL and perplexity, use the following on PC 1.
The [README](../../README.md#run-the-full-staged-grid) lists the full grid. Use the same
`--backend ray --address "$HEAD_IP:6379"` flags and a separate production directory for it.

```bash
python -m evohybrid.experiments "${trial[@]}" --test-finalists --backend ray \
  --address "$HEAD_IP:6379" --out-dir "outputs/results/ray${N}_production"
```

Keep the coordinator alive. The first live worker evaluates the held-out test split.
`--flat` and `staged_run --mode flat` are local diagnostics. When finished, run `ray stop`
on each participating worker machine, then on PC 1. This stops the local Ray services.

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

For Tailscale, follow the [separate setup guide for two PCs and a laptop](TAILSCALE.md).
It covers access grants, Linux and WSL2 addresses, authentication and trial runs.
The following general steps apply to other private VPNs.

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

The RTX 4060 and RTX 5050 Laptop may give different KL values. Before quoting distributed
results, check whether the differences affect decisions.

1. Run `ray_backend check` and record the spread at each stage.
2. Compare the spread with the parent and finalist fitness gap in `stage_records` for the
   hybrid trials. The records show the best score and the indices retained at each stage.
   They omit the full ranking, so these two probe candidates cannot rule out every rank change.
3. Compare `kept`, `finalist`, `accepted` and the final allocation across same-seed trials.
   Distinguish small score differences from changes in which candidates survived.

If adding the laptop changes decisions, document the divergence and repeat the check with
the two RTX 4060s. The backend has no per-stage GPU model selector.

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

The single-machine Windows CPU rerun with Python 3.12 and Ray 2.61.0 passed 34 fitness
backend tests and 9 Ray tests. The following still need validation on the machines.

- CUDA workers, VRAM use, and the two RTX 4060s with the RTX 5050 Laptop.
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
| 7 Short search | 10 generations, local vs Ray, same seed | one successful attempt per task ID in the completed run's task log |
| 8 Optional failure drill | during a disposable trial only, stop Ray on PC 2, then rejoin after the trial | retries succeed or the search stops with a clear error |
| 9 Scaling | add the laptop between runs and repeat steps 2–7 | three distinct worker hosts evaluate candidates |
| 10 Benchmark | full search, local vs Ray | compare `timings.search_s` and wall time separately, record busy time and VRAM from `worker_stats` |

## 8. Limitations and future work

- Workers cannot join or leave during a run, and a retired worker is not restarted. Restart the
  search to use it again; completed grid cells are skipped.
- One candidate is never split across GPUs.
- An interrupted search restarts its cell. The `staged_run` partial JSON records progress.
  Neither runner restores RNG and cache state from it.
- The coordinator and its connection to the head node are a single point of failure.

See [scheduling, calibration and finalist verification](OPTIMIZATION.md) for Trial and Grid options.
