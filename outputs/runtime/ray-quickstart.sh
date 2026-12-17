#!/usr/bin/env bash
# Run from the checkout root in Ubuntu, with the project's Python environment active.
# Start Ray only after restricting access to the trusted peers on the private network.
set -euo pipefail
mode=${1:-help}
case "$mode" in
  lan|prepare|verify|head|worker|check|trial) ;;
  *) echo "Usage: bash outputs/runtime/ray-quickstart.sh {lan|prepare|verify|head|worker HEAD_IP|check [N]|trial}"; exit 2 ;;
esac
fail() { echo "$*" >&2; exit 1; }
if [[ "$mode" != prepare && "$mode" != verify ]]; then
    # Read the local routing table only. Do not select an overlay or loopback address.
    if command -v wslinfo >/dev/null && [[ "$(wslinfo --networking-mode)" != mirrored ]]; then
        fail "Use WSL mirrored networking for direct LAN access."
    fi
    node=$(python3 - "${NODE_IP:-}" <<'PY'
import ipaddress, json, subprocess, sys
def ip(*args):
    return json.loads(subprocess.check_output(["ip", "-j", "-4", *args]))
preferred = sys.argv[1]
interfaces = {r.get("dev") for r in ip("route", "show", "default")}
private = list(map(ipaddress.ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))
ips = []
for dev in ip("addr", "show", "up"):
    name = dev["ifname"]
    if name.startswith(("lo","tailscale","zt","wg","tun","tap","docker","veth","br-")):
        continue
    for addr in dev["addr_info"]:
        value = addr["local"]
        if (value == preferred if preferred else name in interfaces) and any(ipaddress.ip_address(value) in net for net in private):
            ips.append(value)
if len(ips) != 1:
    sys.exit("Check ip -br -4 addr and export NODE_IP to select this computer's private LAN IPv4.")
print(ips[0])
PY
    )
    echo "Local LAN IPv4: $node"
    if [[ "$mode" == lan ]]; then exit 0; fi
    head=$node
    if [[ "$mode" == worker ]]; then
        head=${2:?Supply PC 1 LAN IPv4 address}
        [[ "$head" != "$node" ]] || fail "Use PC 1's address, not the worker's."
        python3 - "$head" "$node" <<'PY'
from ipaddress import IPv4Address, IPv4Network
import json, subprocess, sys
head = IPv4Address(sys.argv[1])
if not any(head in IPv4Network(net) for net in ("10.0.0.0/8","172.16.0.0/12","192.168.0.0/16")):
    raise SystemExit("Supply PC 1's private LAN IPv4.")
route = json.loads(subprocess.check_output(["ip","-j","-4","route","get",str(head)]))[0]
if route.get("prefsrc") != sys.argv[2]:
    raise SystemExit("The route to PC 1 does not use the selected LAN address.")
PY
    fi
fi
export CFG=configs/qwen05_probe.json
export EVOHYBRID_DB="$PWD/outputs/databases/qwen05_probe_v2"
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH="$HOME/.ray/evohybrid.token"
unset RAY_AUTH_TOKEN
[[ -f "$CFG" ]] || fail "Run from the project root."
git rev-parse HEAD
[[ -z "$(git status --porcelain)" ]] || fail "Check local Git changes before starting."
python - <<'PY'
import sys, torch, ray, transformers, datasets, numpy, evohybrid
print(sys.version.split()[0], torch.__version__, ray.__version__, transformers.__version__, datasets.__version__, numpy.__version__)
if sys.version_info[:3] != (3, 11, 9) or ray.__version__ != "2.61.0":
    raise SystemExit("Activate the team's Python 3.11.9 and Ray 2.61.0 environment.")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA and BF16 are required for this GPU setup.")
PY
mkdir -p outputs/runtime outputs/databases "$HOME/.ray"
if [[ "$mode" == prepare ]]; then
    unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
    if [[ ! -f "$EVOHYBRID_DB/manifest.json" ]]; then
        [[ ! -d "$EVOHYBRID_DB" || -z "$(ls -A "$EVOHYBRID_DB")" ]] || fail "Check the incomplete database first."
        python -m evohybrid.database build --config "$CFG" --out "$EVOHYBRID_DB" --device cuda
    fi
    python - <<'PY'
from evohybrid.database import HybridDatabase
from evohybrid.config import load_config
import os
if HybridDatabase(os.environ["EVOHYBRID_DB"]).build_hash != load_config(os.environ["CFG"]).build_hash:
    raise SystemExit("Database/config mismatch.")
PY
    (cd "$EVOHYBRID_DB" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > outputs/runtime/db.sha256
    if [[ ! -e "$RAY_AUTH_TOKEN_PATH" ]]; then
        (umask 077; set -C; python -c 'import secrets; print(secrets.token_hex(32))' > "$RAY_AUTH_TOKEN_PATH")
    fi
    echo "Securely copy the database, outputs/runtime/db.sha256 and ~/.ray/evohybrid.token to each worker."
    exit 0
fi
[[ -s "$RAY_AUTH_TOKEN_PATH" ]] || fail "Missing ~/.ray/evohybrid.token from PC 1."
[[ -s outputs/runtime/db.sha256 && -f "$EVOHYBRID_DB/manifest.json" ]] || fail "Missing PC 1 database or checksums."
chmod 600 "$RAY_AUTH_TOKEN_PATH"
ray get-auth-token >/dev/null
if [[ "$mode" == verify ]]; then
    unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
    (cd "$EVOHYBRID_DB" && sha256sum --quiet -c -) < outputs/runtime/db.sha256
    python - <<'PY'
import os
from evohybrid import stages
from evohybrid.adapters import qwen
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase
from evohybrid.ray_backend import coordinator_stages
cfg = load_config(os.environ["CFG"])
db = HybridDatabase(os.environ["EVOHYBRID_DB"])
if db.build_hash != cfg.build_hash:
    raise SystemExit("Database/config mismatch.")
coordinator_stages(cfg, db, 192, stages.DEFAULT_SCHEDULE)
m = cfg.model
qwen.load_model(m["id"], "cuda", m["dtype"], m["revision"])
print("Checksums, split and model load passed.")
PY
    exit 0
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
echo "Node $node, head $head"
ports=(--object-manager-port=8076 --node-manager-port=8077 --runtime-env-agent-port=8078
       --dashboard-agent-grpc-port=8079 --dashboard-agent-listen-port=8080 --metrics-export-port=8081
       --min-worker-port=10002 --max-worker-port=10100 --num-gpus=1 --disable-usage-stats)
case "$mode" in
  head) ray start --head --node-ip-address="$node" --port=6379 --include-dashboard=false "${ports[@]}" ;;
  worker) ray start --address="$head:6379" --node-ip-address="$node" "${ports[@]}" ;;
  check)
    n=${2:-2}
    ray status --address="$head:6379"
    python -m evohybrid.ray_backend check --config "$CFG" --db "$EVOHYBRID_DB" \
      --address "$head:6379" --num-workers "$n" --out "outputs/runtime/lan_check_$n.json"
    ;;
  trial)
    python -m evohybrid.experiments --config "$CFG" --db "$EVOHYBRID_DB" --backend ray \
      --address "$head:6379" --arms hybrid --targets 0.20 --seeds 0 --generations 1 \
      --out-dir "outputs/results/lan_trial_$(date +%Y%m%d_%H%M%S)"
    ;;
esac
