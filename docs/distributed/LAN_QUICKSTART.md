# Two-GPU Ray quickstart on a local network

Use this guide for **PC 1 (Ubuntu, RTX 4060 Ti)** and **the laptop (Ubuntu on WSL2, RTX 5050)**.
PC 1 runs the coordinator and one GPU worker. The laptop runs the second worker.
Use a trusted LAN with direct peer access. No VPN or router port forwarding is needed.

**Last test, 17 December 2026.** SSH worked. All 101 database checksums and the three
fitness-stage signatures matched. Both GPUs joined Ray. The laptop then hit Ray's
host-memory limit at 7.07 GiB out of 7.41 GiB. The two-GPU check did **not** finish.
We stopped the laptop worker and verified removal of the temporary firewall rule.
PC 1's head was left running with the corrected database path and dedicated token.

The database, token and clean code copies already exist on this pair. The commands
below consolidate the session commands into repeatable blocks. The smaller chunk
and package changes remain untested.

| Order | Where | What to run |
|---|---|---|
| 1 | Both | [Activate the environments](#1-open-the-two-shells) and [check the shared revision](#2-check-the-environment) |
| 2 | PC 1 | [Align PyTorch](#align-pytorch) before comparing scores, then [check or restart the head](#3-start-or-reuse-the-head) |
| 3 | Laptop | [Allow PC 1 temporarily and join](#4-allow-the-return-connection-and-join-the-laptop) |
| 4 | PC 1 | [Retry with a smaller chunk](#5-check-both-gpus-on-pc-1) |
| 5 | Laptop | [Stop the worker and remove the rule](#6-shut-down-and-verify-cleanup), even on failure |

For recovery, see [SSH](#ssh-recovery), [tokens and checksums](#database-and-token-setup),
[WSL memory](#wsl-host-memory-exhaustion) and [path errors](#path-shell-and-connection-errors).

## 1. Open the two shells

Run Bash in Ubuntu. Keep one shell open on each computer. Replace the addresses if
DHCP has changed them. The recorded head was `10.10.33.198` and the laptop was
`10.10.33.87`. Check `ip -br -4 addr` on both. On WSL, `wslinfo --networking-mode`
should print `mirrored`. For WSL installation and networking, see [SETUP section 3.1](SETUP.md#31-prepare-linux-on-each-participating-machine).

**Laptop shell.** Start in the existing Windows checkout. Adjust its path if needed.

```bash
cd /mnt/c/Users/Yelfia/Documents/Thesis/thesis-evolutionary-pruning
export PROJECT="$PWD"
source "$HOME/.venvs/evohybrid/bin/activate"
export HEAD_IP=10.10.33.198 NODE_IP=10.10.33.87
export EVOHYBRID_DB="$HOME/.cache/huggingface/qwen5_probe_v4"
export PC1="donkey@$HEAD_IP"
ssh_opts=(-i "$HOME/.ssh/evohybrid" -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes)
ip -4 route get "$HEAD_IP"
ssh "${ssh_opts[@]}" "$PC1" 'whoami; hostname'
```

For **PC 1**, use its own terminal or open a second laptop terminal and run
`ssh -i ~/.ssh/evohybrid -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes donkey@10.10.33.198`.
If login fails, see [SSH recovery](#ssh-recovery). Run this block in the PC 1 shell.

```bash
cd "$HOME/Downloads/Haganas_Serate_Villanueva/thesis-evolutionary-pruning"
export PROJECT="$PWD"
source "$PROJECT/.venv/bin/activate"
export HEAD_IP=10.10.33.198 NODE_IP=10.10.33.198
export EVOHYBRID_DB="$PROJECT/outputs/databases/qwen5_probe_v4"
```

**Both shells.** Use these absolute paths before starting Ray. They override the
older project default `qwen05_probe_v2`. The extracted directory is spelled
`qwen5_probe_v4` on both machines. Its manifest uses format 3.

```bash
export CFG=configs/qwen05_probe.json
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH="$HOME/.ray/evohybrid.token"
unset RAY_AUTH_TOKEN
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$PROJECT/outputs/runtime" "$HOME/.ray" "$HOME/.cache/evohybrid/reports"
printf 'Head %s | Node %s | DB %s\n' "$HEAD_IP" "$NODE_IP" "$EVOHYBRID_DB"
test -f "$EVOHYBRID_DB/manifest.json" && echo "Manifest present"
```

Stop on missing files or a failed check. For a fresh computer, follow
[database and token setup](#database-and-token-setup) before continuing.
Both tested machines already had the model and dataset cached. To populate a
missing cache, unset both offline variables, follow [SETUP section 3.3](SETUP.md#33-build-once-on-pc-1-and-copy-to-the-workers)
and restore the offline variables before starting Ray.

## 2. Check the environment

**Both shells.** Use the same clean commit. During the test, PC 1 had untracked
files at `f5cc6cd` and the laptop had the extra quickstart commit `d3211e3`. We
used a small checkout of the common revision in the Linux cache. This leaves both
working directories, virtual environments and databases in place. For another
revision, set the same full SHA and a fresh cache path on each host.

```bash
rev=f5cc6cd5772978f8ac1a374f198b2460f68fac40
export RUN="$HOME/.cache/evohybrid/lan-f5cc6cd"
prepare_run_directory() {
  if [[ ! -e "$RUN" ]]; then
    git init -q "$RUN" || return 1
    git -C "$RUN" fetch --quiet --depth=1 --no-tags "$PROJECT" "$rev" || return 1
    git -C "$RUN" checkout -q --detach FETCH_HEAD || return 1
  fi
  test "$(git -C "$RUN" rev-parse HEAD)" = "$rev" || return 1
  test -z "$(git -C "$RUN" status --porcelain)" || return 1
  cd "$RUN" || return 1
  export PYTHONPATH="$RUN/src"
}
prepare_run_directory || echo "Stop here. Check the cached revision or choose a fresh RUN path."
```

Use this runtime directory for the driver and both workers. Keep the code
compatibility check enabled. These commands use the Ray CLI directly because
`outputs/runtime/ray-quickstart.sh` in `d3211e3` resets the database path.

```bash
(
  set -eo pipefail
  test "$PWD" = "$RUN"
  test -s "$RAY_AUTH_TOKEN_PATH"
  chmod 600 "$RAY_AUTH_TOKEN_PATH"
  ray get-auth-token >/dev/null
  (cd "$EVOHYBRID_DB" && sha256sum --quiet -c -) < "$PROJECT/outputs/runtime/db.sha256"
  python -m pip check
  python - <<'PY'
import hashlib, json, os, sys
from pathlib import Path
import datasets, numpy, ray, torch, transformers
from evohybrid import provenance, stages
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase
from evohybrid.ray_backend import coordinator_stages

state = provenance.git_state()
print(state)
assert Path(state["repo"]) == Path.cwd() and not state["dirty"]
print(sys.version.split()[0], ray.__version__, torch.__version__, torch.version.cuda,
      transformers.__version__, datasets.__version__, numpy.__version__)
assert sys.version_info[:3] == (3, 11, 9) and ray.__version__ == "2.61.0"
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name())
cfg = load_config(os.environ["CFG"])
db = HybridDatabase(os.environ["EVOHYBRID_DB"])
assert db.build_hash == cfg.build_hash and len(db.blocks) == 48
st, meta = coordinator_stages(cfg, db, 192, stages.DEFAULT_SCHEDULE)
signature = json.dumps(stages.stage_signature(st, meta), sort_keys=True).encode()
print("Build", db.build_hash, "Fitness", hashlib.sha256(signature).hexdigest())
PY
)
```

Compare both outputs. The commit, build and fitness hashes must agree. The
original pair used Python 3.11.9, Ray 2.61.0, Transformers 5.27.1, datasets 5.2.0
and NumPy 2.4.6. **PyTorch differed.** See [align PyTorch](#align-pytorch)
before comparing numerical results.

## 3. Start or reuse the head

**Both shells.** Define the port array again whenever you open a new shell.

```bash
ports=(--object-manager-port=8076 --node-manager-port=8077
       --runtime-env-agent-port=8078 --dashboard-agent-grpc-port=8079
       --dashboard-agent-listen-port=8080 --metrics-export-port=8081
       --min-worker-port=10002 --max-worker-port=10100
       --num-gpus=1 --disable-usage-stats)
```

**PC 1 only.** Check the existing service first.

```bash
pgrep -x gcs_server || echo "No local Ray head process"
timeout 15 ray status --address="$HEAD_IP:6379"
```

If the corrected head is already running and reachable, skip the next block.
A running Ray process keeps the environment it inherited at startup. The old head
had an invalid `/Downloads/.../qwen05_probe_v4` path and used its default token.
After confirming there were no other jobs or workers, we ran `ray stop` on PC 1
and restarted it. That command stops **all local Ray services**. Check with the
other users first. An authentication error alone does not prove a head is idle.

**PC 1 only, when the head is stopped:**

```bash
ray start --head --node-ip-address="$HEAD_IP" --port=6379 \
  --include-dashboard=false "${ports[@]}"
ray status --address="$HEAD_IP:6379"
```

## 4. Allow the return connection and join the laptop

Use a [controlled network](https://docs.ray.io/en/latest/ray-security/index.html).
Ray can execute code on each machine. Restrict TCP 6379 on PC 1 to the workers.
Restrict TCP 8076–8081 and 10002–10100 on both hosts to the other participating IPs.
Keep 8265 and 10001 closed. Never forward these ports on the router.

**Laptop, Administrator PowerShell, only for an approved test.** The initial join
succeeded, then the head missed five health checks. TCP 8077 from PC 1 timed out.
This [Hyper-V rule](https://learn.microsoft.com/en-us/powershell/module/netsecurity/new-netfirewallhypervrule)
restored the return path. It covers WSL services listening on those ports, so
verify both current IPs first. The previous approval covered one test and expired.
This version uses a foreground timer instead of the original cleanup signal.
Keep the window open. Press Enter after the test to remove the rule early.
It expires through the cleanup block after eight minutes if this shell stays open.

```powershell
$name = 'EvoHybrid-Temporary-LAN'
if (Get-NetFirewallHyperVRule -Name $name -PolicyStore ActiveStore -ErrorAction SilentlyContinue) {
    throw 'A rule with this name already exists. Inspect it before continuing.'
}
New-NetFirewallHyperVRule -Name $name -DisplayName $name -PolicyStore ActiveStore `
    -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Direction Inbound `
    -LocalAddresses '10.10.33.87' -RemoteAddresses '10.10.33.198' `
    -Protocol TCP -LocalPorts '8076-8081','10002-10100' -Action Allow -ErrorAction Stop
try {
    $until = (Get-Date).AddMinutes(8)
    while ((Get-Date) -lt $until) {
        if ([Console]::KeyAvailable -and [Console]::ReadKey($true).Key -eq 'Enter') { break }
        Start-Sleep -Milliseconds 500
    }
} finally {
    Remove-NetFirewallHyperVRule -Name $name -PolicyStore ActiveStore -Confirm:$false -ErrorAction Stop
}
```

**Laptop, Ubuntu shell from steps 1–3.** Start one worker.

```bash
ray start --address="$HEAD_IP:6379" --node-ip-address="$NODE_IP" "${ports[@]}"
sleep 3
ray status --address="$HEAD_IP:6379"
```

Expect two active nodes and two GPUs. Confirm membership again after 45 seconds.
If the laptop drops out, see [troubleshooting](#troubleshooting).

## 5. Check both GPUs on PC 1

**PC 1 only.** This function gives each attempt a fresh report. The original run
used `check_two_gpus` with no arguments, equivalent to the default 8,192-token
stream chunk. It ran out of WSL RAM. Run only the proposed retry below in the
next approved window.

```bash
check_two_gpus() {
  report="$HOME/.cache/evohybrid/reports/check-$(date +%s).json"
  timeout 275 python -u -m evohybrid.ray_backend check \
    --config "$CFG" --db "$EVOHYBRID_DB" --address "$HEAD_IP:6379" \
    --num-workers 2 "$@" --out "$report"
}
check_two_gpus --chunk-tokens 1024
```

A timeout, worker failure or missing report is a failed check. On success,
verify both addresses, six candidate/stage combinations and twelve finite scores.

```bash
python - "$report" <<'PY'
import json, math, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
workers = d["backend"]["workers"]
assert {w["node_ip"] for w in workers} == {"10.10.33.198", "10.10.33.87"}
assert len(workers) == 2 and not d["backend"]["failures"]
assert len(d["candidates"]) == 6
assert {(c["candidate"], c["stage"]) for c in d["candidates"]} == {
    (name, stage) for name in ("dense", "uniform_fixed_rule") for stage in (1, 2, 3)}
for c in d["candidates"]:
    assert len(c["rows"]) == 2 and {r["worker"] for r in c["rows"]} == {0, 1}
    assert all(math.isfinite(r["fitness"]) for r in c["rows"])
    print(c["candidate"], c["stage"], "spread", c["spread"])
for w in d["worker_stats"]:
    print(w["host"], "peak GPU GiB", w["peak_vram_gb"])
    assert w["peak_vram_gb"] <= 8
PY
```

Review the spread using [SETUP section 5](SETUP.md#5-numerical-consistency).
These are fitness diagnostics. No held-out metrics or production runs were obtained.

## 6. Shut down and verify cleanup

**Laptop first.** After the check, stop its worker. On PC 1 run the same stop
command only if everyone is finished with that head.

```bash
ray stop
pgrep -x raylet || echo "No local Ray worker"
```

**Administrator PowerShell.** Press Enter in the timer window. If the window
closed unexpectedly, use this cleanup block in a new elevated window. Expect zero.

```powershell
$name = 'EvoHybrid-Temporary-LAN'
if (Get-NetFirewallHyperVRule -Name $name -PolicyStore ActiveStore -ErrorAction SilentlyContinue) {
    Remove-NetFirewallHyperVRule -Name $name -PolicyStore ActiveStore -Confirm:$false -ErrorAction Stop
}
@(Get-NetFirewallHyperVRule -PolicyStore ActiveStore `
    -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -ErrorAction Stop |
    Where-Object Name -eq $name).Count
```

## Database and token setup

Run this only for missing files or a new database. Reuse the original database.
Verify its build hash before copying. Keep the dedicated [Ray token](https://docs.ray.io/en/latest/ray-security/token-auth.html)
out of Git, chat and terminal output. A worker's default `~/.ray/auth_token`
can belong to a different cluster.

**PC 1, after step 1.** Generate a dedicated secret once. Preserve existing
checksum files if they differ so you can investigate the database version.

```bash
(
  set -euo pipefail
  umask 077
  test -f "$EVOHYBRID_DB/manifest.json"
  if [[ ! -e "$RAY_AUTH_TOKEN_PATH" ]]; then
    (set -C; python -c 'import secrets; print(secrets.token_hex(32))' > "$RAY_AUTH_TOKEN_PATH")
  fi
  test -s "$RAY_AUTH_TOKEN_PATH"
  chmod 600 "$RAY_AUTH_TOKEN_PATH"
  ray get-auth-token >/dev/null
  tmp=$(mktemp)
  trap 'rm -f -- "$tmp"' EXIT
  (cd "$EVOHYBRID_DB" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$tmp"
  for f in "$PROJECT/outputs/runtime/db.sha256" "$HOME/.ray/db.sha256"; do
    if [[ -e "$f" ]]; then cmp "$tmp" "$f"; else install -m 600 "$tmp" "$f"; fi
  done
  wc -l "$tmp"
)
```

**Laptop, after step 1.** Pull the two files over SSH. This works if one file
already exists. An existing file must match the incoming copy. For a checksum
failure, compare the named files with PC 1 and re-copy the affected payloads.
Never regenerate the expected list from the laptop's copy.

```bash
(
  set -euo pipefail
  umask 077
  tmp=$(mktemp -d)
  trap 'rm -f -- "$tmp/db.sha256" "$tmp/evohybrid.token"; rmdir "$tmp"' EXIT
  scp "${ssh_opts[@]}" "$PC1:.ray/db.sha256" "$PC1:.ray/evohybrid.token" "$tmp/"
  test -s "$tmp/evohybrid.token"
  grep -Eq '^[[:xdigit:]]{64}  \./manifest\.json$' "$tmp/db.sha256"
  (cd "$EVOHYBRID_DB" && sha256sum --quiet -c -) < "$tmp/db.sha256"
  for f in "$PROJECT/outputs/runtime/db.sha256" "$RAY_AUTH_TOKEN_PATH"; do
    src="$tmp/$(basename "$f")"
    if [[ -e "$f" ]]; then cmp -s "$src" "$f" || { echo "Existing $f differs"; exit 1; }
    else install -m 600 "$src" "$f"; fi
  done
  ray get-auth-token >/dev/null
  echo "Database verified and token readable"
)
```

## Troubleshooting

### WSL host memory exhaustion

**Confirmed failure.** Ray stopped the laptop worker at 95.3% of the WSL
memory limit. The laptop reported 15.31 GiB of usable physical RAM. The
8 GB GPU limit is separate. Watch these values in a second laptop shell.

```bash
free -h
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
grep -Ei 'memory pressure|out of memory|threshold|marked as dead' \
  /tmp/ray/session_latest/logs/raylet.out | tail -10
```

**Proposed fixes, in order.**

1. Close unused applications. Try the smaller check in step 5. The
   [streaming code](../../src/evohybrid/adapters/qwen.py) only reduces
   temporary references for stages 2 and 3. Stage 1 still caches 8,192 tokens,
   and the worker preloads the database. A startup failure may persist.
   Keep the 8,192 / 32,768 / 65,536 token schedule and Ray's
   [memory monitor](https://docs.ray.io/en/latest/core/scheduling/ray-oom-prevention.html).
2. If Windows has enough headroom, consider a **10 GB WSL ceiling** for a
   separate test. This applies to all WSL2 distributions. Stop Ray on the
   laptop and save work in every WSL session first. In Windows PowerShell:

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory
notepad.exe "$env:USERPROFILE\.wslconfig"
```

Merge these settings into the existing section, preserving other keys.
The [WSL configuration reference](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)
explains how memory limits work.

```ini
[wsl2]
networkingMode=mirrored
memory=10GB
```

Save the file, then run `wsl --shutdown` in PowerShell. Reopen Ubuntu, run
`free -h` and repeat step 1. Remove the added `memory` line and shut WSL down
again to restore the previous default. If Windows has too little headroom,
leave the laptop out of GPU evaluation and use it as an SSH terminal.

**Optional after a successful check, under a separate approved test window.**
For a one-generation diagnostic on PC 1, the following command accepts the
same chunk size. The production `evohybrid.experiments` CLI at this revision
does **not** accept `--chunk-tokens`. The `trial` shortcut uses that CLI.

```bash
python -m evohybrid.staged_run --mode staged --backend ray \
  --address "$HEAD_IP:6379" --num-workers 2 --config "$CFG" --db "$EVOHYBRID_DB" \
  --target 0.20 --seed 0 --generations 1 --chunk-tokens 1024 --no-test \
  --out "$HOME/.cache/evohybrid/reports/trial-$(date +%s).json"
```

This diagnostic uses Qwen2.5-0.5B at a 20% whole-model counted MAC reduction.
It does not evaluate held-out test windows. Repeat the shutdown procedure afterward.

### Align PyTorch

**Observed difference.** PC 1 used PyTorch 2.15.0 with CUDA 13.2. The laptop
used 2.14.1+cu130 with CUDA 13.0. The memory error alone does not establish
that this version difference caused it.

**Proposed PC 1 fix.** Match the laptop in an isolated virtual environment
using the [CUDA 13.0 wheel](https://download.pytorch.org/whl/cu130/torch/).
Run after step 2, before starting a new cluster. Leave the working environment
available for rollback. Use a fresh destination and check disk space first.

```bash
aligned="$HOME/.venvs/evohybrid-cu130"
install_aligned_env() {
  test ! -e "$aligned" || { echo "Choose an unused environment path"; return 1; }
  "$PROJECT/.venv/bin/python" -m venv "$aligned" || return 1
  "$aligned/bin/python" -m pip install --upgrade pip || return 1
  "$aligned/bin/python" -m pip install 'torch==2.14.1+cu130' \
    --index-url https://download.pytorch.org/whl/cu130 || return 1
  "$aligned/bin/python" -m pip install -e "${RUN}[wikitext,ray,dev]" \
    'ray[default]==2.61.0' 'transformers==5.27.1' 'datasets==5.2.0' 'numpy==2.4.6' || return 1
  "$aligned/bin/python" -m pip check
}
install_aligned_env && source "$aligned/bin/activate"
```

Repeat the step 2 version and CUDA checks in the new environment. In future
PC 1 shells, activate `~/.venvs/evohybrid-cu130/bin/activate` in step 1 if
the checks passed. Restart an idle head to pick up the new environment.
To roll back, activate `"$PROJECT/.venv/bin/activate"` and restart the idle head.

### SSH recovery

**Laptop.** For `Permission denied (publickey,password)`, first verify the
username and key. If a new key is needed, generate it once and protect it with
a passphrase. The test used a dedicated key without a passphrase for unattended
access. Keep the private file readable only by its owner.

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
if [[ ! -e ~/.ssh/evohybrid && ! -e ~/.ssh/evohybrid.pub ]]; then
  ssh-keygen -t ed25519 -f ~/.ssh/evohybrid -C yelfia-evohybrid
fi
chmod 600 ~/.ssh/evohybrid
cat ~/.ssh/evohybrid.pub
```

**PC 1 owner.** Compare the host fingerprint below with the laptop's SSH prompt
before accepting a new host. Add only the laptop's public key, on one line.
The [OpenSSH restrictions](https://man.openbsd.org/sshd.8) permit a shell
from the indicated address with forwarding disabled.

```bash
whoami
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
mkdir -p ~/.ssh
chmod 700 ~/.ssh
read -r -p "Paste the laptop's ssh-ed25519 public key: " pub
if [[ "$pub" == ssh-ed25519\ * ]]; then
  entry="from=\"10.10.33.87\",restrict,pty $pub"
  grep -qxF "$entry" ~/.ssh/authorized_keys 2>/dev/null ||
    printf '\n%s\n' "$entry" >> ~/.ssh/authorized_keys
  chmod 600 ~/.ssh/authorized_keys
fi
```

If the laptop's address changes, edit the existing `from=` restriction and
firewall addresses. Remove the specific key line with `nano ~/.ssh/authorized_keys`
to revoke future access. A changed host fingerprint requires verification on PC 1.

### Path, shell and connection errors

| Symptom | Action |
|---|---|
| `NODE_IP: command not found` or a stray carriage return | Fix `.env` in the checkout root with the commands below. |
| `.venv/bin/activate` missing | Use the laptop's `~/.venvs/evohybrid/bin/activate`. PC 1 has a repository-local environment. |
| Manifest missing | Use step 1's absolute database paths. PC 1 needs the home prefix and the exact `qwen5_probe_v4` spelling. |
| Git reports many changes on WSL | Run `git -c core.autocrlf=true status --short` first. Only if that resolves line endings, use `git config --local core.autocrlf true` in the Windows checkout. The clean runtime copy avoids untracked files on PC 1. |
| Ray reports an address error | Use `"$HEAD_IP:6379"` once. In this setup `HEAD_ADDR` contains only the IP. Write `--node-ip-address` without a space after the dashes. |
| Worker joins, then misses health checks | Check `ip -4 route get "$HEAD_IP"` on the laptop. While the worker is listening and the rule is active, run `timeout 4 bash -c 'exec 3<>/dev/tcp/10.10.33.87/8077'` on PC 1. A timeout suggests inbound filtering or Wi-Fi client isolation. Use a trusted LAN that permits peer traffic. |

**Optional laptop .env repair.** Step 1 sets the variables directly. Use this
only for an existing trusted Bash-compatible file with the original three keys.

```bash
cd "$PROJECT"
sed -i -E 's/\r$//; s/^(NODE_IP|HEAD_ADDR|EVOHYBRID_DB)[[:blank:]]*=[[:blank:]]*/\1=/' .env
sed -i 's|^EVOHYBRID_DB=.*|EVOHYBRID_DB="$HOME/.cache/huggingface/qwen5_probe_v4"|' .env
grep -qxF '/.env' .git/info/exclude || printf '\n/.env\n' >> .git/info/exclude
bash -n .env && { set -a; source ./.env; set +a; }
export HEAD_IP="$HEAD_ADDR"
test -f "$EVOHYBRID_DB/manifest.json" && echo "Manifest present"
```
