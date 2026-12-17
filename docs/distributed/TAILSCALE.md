# Run EvoHybrid over Tailscale

Use this guide when the computers are on different networks or you want a private link
between them. Start with the two desktops. Add the laptop between runs and measure whether
it helps. Run all Ray and Python commands in **Linux Bash**.

| Machine | GPU | Example Tailscale IPv4 | Role |
|---|---|---|---|
| PC 1 | RTX 4060 | `100.101.1.10` | Ray head, GPU worker, search coordinator and results |
| PC 2 | RTX 4060 | `100.101.1.11` | GPU worker |
| Laptop | RTX 5050 Laptop | `100.101.1.12` | Optional GPU worker |

**Replace all example IPs** with the addresses from step 1, including those in the policy.
Only PC 1 launches the search. Each GPU scores complete candidates from local files.
This procedure still needs a live multi-machine test.

## 1. Connect each participating machine

Use native Ubuntu 24.04 where possible. For a Windows machine, install Ubuntu under WSL2
and confirm `wsl --list --verbose` shows version 2 in PowerShell. Check `nvidia-smi` in Ubuntu.
See the [Windows and GPU prerequisites](SETUP.md#31-prepare-linux-on-each-participating-machine).

**WSL2 networking** — Tailscale generally recommends the Windows client. For this guide,
Ray needs a local Linux Tailscale interface, so the WSL option uses the
[advanced WSL2 installation](https://tailscale.com/docs/install/windows/wsl2).
Disconnect the Windows Tailscale client first, provided you have another way to reach that
computer. Running both clients together can break connectivity. The WSL option uses its
own VPN address and does not require the LAN guide’s mirrored networking setting.
If the laptop only connects by SSH to PC 1, keep its Windows client and skip the GPU setup there.

For a fresh installation, follow the [Linux installation instructions](https://tailscale.com/docs/install/linux)
in Ubuntu on each machine. Sign in to the same private Tailscale network (tailnet) using
the browser link from `tailscale up`. Approve the devices if your tailnet requires it.

```bash
sudo apt-get update
sudo apt-get install -y curl git python3.12-venv
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
tailscale status
tailscale ip -4
ip -4 addr show dev tailscale0
```

Record the IPv4 for each machine. **Stop if the Linux interface lacks that address.**
A Windows host address or a WSL NAT address cannot substitute for it in these commands.
If WSL shows a duplicate machine name, identify the Linux node by its IP in the
[Machines page](https://login.tailscale.com/admin/machines).

## 2. Restrict access before running Ray

A Ray client can run code on the cluster. Use only trusted devices. Keep Ray inaccessible
from public and ordinary LAN interfaces, even if a service listens on all addresses.
Check the host firewall and any existing LAN exceptions. Leave router port forwarding,
Tailscale Funnel, the Ray dashboard (8265) and Ray Client (10001) out of this setup.
See [Ray security](https://docs.ray.io/en/latest/ray-security/index.html) and
[Ray port configuration](https://docs.ray.io/en/latest/core/configure.html#ports-configurations).

In [Tailscale Access controls](https://login.tailscale.com/admin/acls), use these
[grants](https://tailscale.com/docs/reference/syntax/grants) for a dedicated cluster.
They allow the workers to reach PC 1’s control service and all nodes to communicate
in both directions. Omit the laptop IP throughout if it will only be an SSH terminal.

```json
{
  "grants": [
    {
      "src": ["100.101.1.11", "100.101.1.12"],
      "dst": ["100.101.1.10"],
      "ip": ["tcp:6379"]
    },
    {
      "src": ["100.101.1.10", "100.101.1.11", "100.101.1.12"],
      "dst": ["100.101.1.10", "100.101.1.11", "100.101.1.12"],
      "ip": ["tcp:8076-8081", "tcp:10002-10100"]
    }
  ]
}
```

**Grants are additive.** A broad allow-all rule still permits other devices to reach Ray.
On a shared tailnet, have the administrator merge the entries, review overlapping rules
and preserve unrelated access. Check the policy editor for errors before saving.
See [Tailscale grant examples](https://tailscale.com/docs/reference/examples/grants).

For optional `scp` or remote control with an existing OpenSSH server on PC 1, add a
separate grant to the array for authorized source IPs only. This example allows both
workers to pull the database. Verify the SSH host key before transferring credentials.

```json
{"src":["100.101.1.11","100.101.1.12"],"dst":["100.101.1.10"],"ip":["tcp:22"]}
```

On every participating machine, set the addresses and check each online peer.
Keep the same Bash session for the remaining steps.

```bash
export HEAD_IP=100.101.1.10
export PC2_IP=100.101.1.11
export LAPTOP_IP=100.101.1.12
export NODE_IP="$(tailscale ip -4)"
for peer in "$HEAD_IP" "$PC2_IP" "$LAPTOP_IP"; do
  if [[ "$peer" != "$NODE_IP" ]]; then tailscale ping "$peer"; fi
done
```

Omit offline peers from the loop. A direct connection is preferable. A DERP relay can
work with higher latency. `tailscale ping` checks the VPN path. The Ray check in step 5
tests actual application traffic. See [Tailscale connection types](https://tailscale.com/docs/reference/connection-types).

## 3. Prepare the project and data

On each node, start in your Linux home directory. Use the full checkout. The repository’s
`distributed-files.zip` omits required modules and configs. For an existing checkout,
activate its environment and verify the revision and packages.

```bash
cd "$HOME"
git clone --branch distribute https://github.com/fallerfare/thesis-evolutionary-pruning.git
cd thesis-evolutionary-pruning
git rev-parse HEAD
git status --short
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[wikitext,ray,dev]" "ray[default]==2.61.0"
python -m pip check
python -m pytest -q tests/test_fitness_backend.py tests/test_ray_backend.py
```

Use the same clean commit, Python minor, Ray version and ML packages on all nodes.
The example assumes drivers compatible with the CUDA 13.0 wheel. Run the
[CUDA and bf16 check](SETUP.md#32-install-the-same-environment-on-each-node)
on each GPU. On **every node**, set these paths from the project root.

```bash
export CFG=configs/qwen05_probe.json
export EVOHYBRID_DB="$PWD/outputs/databases/qwen05_probe_v2"
unset RAY_AUTH_TOKEN
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN_PATH="$HOME/.ray/evohybrid.token"
mkdir -p outputs/runtime outputs/databases "$HOME/.ray"
```

On **PC 1 only**, build once or reuse a compatible format-3 database. Skip the build
command if reusing it. Generate the checksum list. Create the dedicated
[Ray authentication token](https://docs.ray.io/en/latest/core/internals/token-authentication.html)
once and keep it outside Git. Skip token creation if this cluster already has one.

```bash
python -m evohybrid.database build --config "$CFG" --out "$EVOHYBRID_DB" --device cuda
(cd "$EVOHYBRID_DB" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > outputs/runtime/db.sha256
(
  umask 077
  set -o noclobber
  python -c 'import secrets; print(secrets.token_hex(32))' > "$RAY_AUTH_TOKEN_PATH"
)
```

On **PC 2 and the participating laptop**, copy the database directory, checksum list
and same token using secure storage or the SSH grant above. For fresh destinations,
replace `user` with PC 1’s Linux username. Never paste the token into chat or a run log.

```bash
scp -r "user@$HEAD_IP:thesis-evolutionary-pruning/outputs/databases/qwen05_probe_v2" outputs/databases/
scp "user@$HEAD_IP:thesis-evolutionary-pruning/outputs/runtime/db.sha256" outputs/runtime/
(umask 077 && scp "user@$HEAD_IP:.ray/evohybrid.token" "$RAY_AUTH_TOKEN_PATH")
chmod 600 "$RAY_AUTH_TOKEN_PATH"
```

On **every node**, verify the copies and download the pinned Qwen model, tokenizer and
WikiText-2 data while online. Stop if any checksum, model load or split check fails.

```bash
(cd "$EVOHYBRID_DB" && sha256sum -c -) < outputs/runtime/db.sha256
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
coordinator_stages(cfg, db, 192, stages.DEFAULT_SCHEDULE)
m = cfg.model
qwen.load_model(m["id"], "cuda", m["dtype"], m["revision"])
PY
```

## 4. Start Ray on the Tailscale addresses

If switching from a LAN cluster, finish any running work and stop those Ray services
first. In **each participating shell**, run the following before `ray start`. For a fresh
shell, first restore the IP variables in step 2, activate `.venv` and restore the path and
authentication variables in step 3. Keep Tailscale connected throughout the run.

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
ray get-auth-token >/dev/null
ports=(--object-manager-port=8076 --node-manager-port=8077
       --runtime-env-agent-port=8078 --dashboard-agent-grpc-port=8079
       --dashboard-agent-listen-port=8080 --metrics-export-port=8081
       --min-worker-port=10002 --max-worker-port=10100)
```

**PC 1** starts the head and advertises its RTX 4060. Check that `NODE_IP` equals `HEAD_IP`.

```bash
[[ "$NODE_IP" == "$HEAD_IP" ]] && ray start --head --node-ip-address="$NODE_IP" \
  --port=6379 --include-dashboard=false "${ports[@]}" --num-gpus=1 --disable-usage-stats
```

**PC 2** joins first. After the two-PC trial finishes, repeat this same command on the
**laptop**. Each machine uses its own `NODE_IP`.

```bash
ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" \
  "${ports[@]}" --num-gpus=1 --disable-usage-stats
```

## 5. Verify and run on PC 1 only

```bash
N=2   # set to 3 after the laptop joins
ray status --address="$HEAD_IP:6379"
python -m evohybrid.ray_backend check --config "$CFG" --db "$EVOHYBRID_DB" \
  --address "$HEAD_IP:6379" --out "outputs/runtime/tailscale_check_$N.json"
```

Expect two active nodes and two GPUs, then three of each. Check `backend.workers` in the
report for the expected Tailscale IPs and GPU names. A missing host can go unnoticed if
the remaining GPUs pass. Confirm finite scores for both candidates at all three stages
on every GPU, check the numerical spread and keep peak VRAM within 8 GB.

Run a one-generation Qwen2.5-0.5B trial at 20% whole-model counted MAC reduction.
Keep each output directory distinct so the grid runner cannot skip a new trial because
it finds an older result with the same filename.

```bash
trial=(--config "$CFG" --db "$EVOHYBRID_DB" --arms hybrid --targets 0.20 --seeds 0)
G=1
python -m evohybrid.experiments "${trial[@]}" --backend local --generations "$G" \
  --out-dir "outputs/results/tailscale_local_g$G"
python -m evohybrid.experiments "${trial[@]}" --backend ray --address "$HEAD_IP:6379" \
  --generations "$G" --out-dir "outputs/results/tailscale_${N}gpu_g$G"
```

Compare `stage_records`, `best` and `timings.search_s` in the two `hybrid_t0.20_s0.json`
files. Check `worker_stats`, `backend.failures` and `hybrid_t0.20_s0.tasks.jsonl` in the
distributed run. Repeat with `G=10`. After the laptop joins, repeat step 5 with `N=3`
and reuse the matching local controls. [Document any changes in selection](SETUP.md#5-numerical-consistency).
Each stage waits for its slowest task, so keep the laptop only if the measurements support it.

For one full-length search with held-out test KL and perplexity, run this after validating
the chosen worker count. Use a fresh output directory for a different cluster or trial.

```bash
python -m evohybrid.experiments "${trial[@]}" --backend ray --address "$HEAD_IP:6379" \
  --test-finalists --out-dir "outputs/results/tailscale_${N}gpu_production"
```

## 6. Troubleshooting and shutdown

| Symptom | What to check |
|---|---|
| VPN ping works but Ray fails | Check TCP grants, host firewalls, matching Ray versions and the shared token. Verify each node advertises its own Linux Tailscale IP. |
| Slow or unstable runs | Run `tailscale status` and `tailscale netcheck`. Compare the two-PC trial with the three-GPU trial. [Troubleshoot relay paths](https://tailscale.com/docs/reference/troubleshooting/network-configuration/derp-routing). |
| Laptop runs out of memory | Check `free -h` and `nvidia-smi`. Stop its Ray services between searches and recheck with `N=2`. |
| Connection drops | Restore the VPN and restart affected Ray nodes. Repeat the membership check. A new search picks up rejoined workers. An interrupted cell restarts from the beginning. |

Keep PC 1 awake. If controlling it remotely, launch the coordinator in `tmux` on PC 1
so an SSH disconnect leaves it running. When finished, run `ray stop` on the laptop
if participating, then PC 2, then PC 1. Remove any temporary SSH or cluster grants
when no longer needed. Leave unrelated Tailscale access intact.
