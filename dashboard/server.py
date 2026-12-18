"""Loopback-only controller. Run with python3 dashboard/server.py from Linux or WSL."""

import argparse
import base64
import ipaddress
import json
import mimetypes
import os
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath

if __package__:
    from . import agent, probes
else:
    import agent
    import probes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROFILE = Path.home() / ".config/evohybrid/dashboard.json"
ASSETS = {
    "/": HERE / "index.html",
    "/style.css": HERE / "style.css",
    "/app.js": HERE / "app.js",
    "/lab.js": HERE / "lab.js",
    "/lab.css": HERE / "lab.css",
    "/statistics.js": HERE / "statistics.js",
    "/chart.js": HERE / "vendor/chart.umd.js",
    "/probe-map": ROOT / "docs/audit/experiments/probe_experiments_methodology_map_2026-12-15.md",
    "/machines.svg": HERE / "machines.svg",
    "/guide": ROOT / "docs/distributed/LAN_QUICKSTART.md",
}
NETWORKS = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
RUNTIME = "~/.cache/evohybrid/lan-optimized-9e0fad3"
PROJECT = "~/Downloads/Haganas_Serate_Villanueva/thesis-evolutionary-pruning"
DEFAULTS = [
    {
        "ip": "10.10.33.198",
        "user": "donkey",
        "db": PROJECT + "/outputs/databases/qwen5_probe_v4",
        "venv": PROJECT + "/.venv",
        "run": RUNTIME,
    },
    {
        "ip": "10.10.33.87",
        "user": "",
        "db": "~/.cache/huggingface/qwen5_probe_v4",
        "venv": "~/.venvs/evohybrid",
        "run": RUNTIME,
    },
]
LOCK = threading.Lock()
SESSION = secrets.token_urlsafe(32)


def validate_hosts(hosts):
    if not isinstance(hosts, list) or len(hosts) not in (2, 3):
        raise ValueError("Use one head, the local laptop and optionally a second remote worker.")
    ips = set()
    for i, host in enumerate(hosts):
        if (
            not isinstance(host, dict)
            or host.keys() != DEFAULTS[0].keys()
            or not all(isinstance(v, str) for v in host.values())
        ):
            raise ValueError("Incomplete machine settings.")
        ip = ipaddress.IPv4Address(host["ip"])
        if not any(ip in network for network in NETWORKS) or ip in ips:
            raise ValueError("Each machine needs a different private LAN IPv4 address.")
        ips.add(ip)
        valid_user = not host["user"] if i == 1 else re.fullmatch(r"[a-zA-Z_][\w.-]{0,31}", host["user"], re.ASCII)
        if not valid_user:
            raise ValueError("Check the Ubuntu username. Leave it empty on the local laptop.")
        for field in ("db", "venv", "run"):
            path = host[field]
            if not re.fullmatch(r"~?/[\w ./+-]{1,300}", path) or ".." in Path(path).parts or path.strip() != path:
                raise ValueError("Use absolute Linux paths beginning with / or ~/ and no parent traversal.")
    return hosts


def settings():
    if PROFILE.exists():
        return validate_hosts(json.loads(PROFILE.read_text()))
    return DEFAULTS


def parameters(kind, opts):
    if not isinstance(opts, dict):
        raise TypeError("Invalid run settings.")

    def number(name, choices):
        value = opts.get(name)
        if type(value) is not int or value not in choices:
            raise ValueError(f"Invalid {name}.")
        return value

    def subset(name, choices):
        items = opts.get(name)
        if (
            not isinstance(items, list)
            or not items
            or any(type(x) is not type(choices[0]) or x not in choices for x in items)
        ):
            raise ValueError(f"Select at least one valid value for {name}.")
        return [c for c in choices if c in items]

    settings = {}
    if kind in ("trial", "grid", "resume", "tune"):
        opts = {"every": 10, "batch": 4, **opts}
        settings = {"every": number("every", range(1, 201)), "batch": number("batch", (1, 2, 4))}
    if kind in ("resume", "tune"):
        if kind == "resume" and "generations" in opts:
            settings["generations"] = number("generations", range(1, 201))
        return settings
    if kind == "grid":
        return {**settings, "arms": subset("arms", agent.ARMS), "targets": subset("targets", [10, 20, 30])}
    if kind in ("trial", "check"):
        result = {"chunk": number("chunk", [512, 1024, 2048, 4096, 8192])}
        if kind == "trial":
            scheduler = opts.get("scheduler", "legacy")
            verify = opts.get("verify", False)
            if scheduler not in ("adaptive", "legacy") or type(verify) is not bool:
                raise ValueError("Invalid Trial scheduler or verification setting")
            if "scheduler" in opts or "verify" in opts:
                result.update(scheduler=scheduler, verify=verify)
            result.update(
                target=number("target", [10, 20, 30]),
                seed=number("seed", [0, 1, 2]),
                generations=number("generations", range(1, 201)),
                **settings,
            )
        return result
    return {}


def redact(text):
    text = re.sub(r"\x1b\[[\d;]*[a-zA-Z]", "", text)
    text = re.sub(r"(?i)(?:ray_auth_token|password|api[_-]?key)\s*[=:]\s*\S+", "[redacted]", text)
    return re.sub(r"\b[a-fA-F0-9]{64,}\b", "[digest]", text)


def invoke(hosts, index, op, job_id="", opts=None):
    if sys.platform != "linux":
        raise ValueError("Start the dashboard from Ubuntu WSL to control Ray.")
    host = hosts[index]
    req = {
        "host": host,
        "head": hosts[0]["ip"],
        "nodes": [h["ip"] for h in hosts],
        "op": op,
        "options": opts or {},
        "id": job_id,
    }
    if op == "probe":
        if index != 1:
            raise ValueError("Run probes on the local laptop.")
        req["probeArgs"] = probes.command(opts["key"], agent.ROOT / job_id)
        req["nodes"] = [host["ip"]]
    data = base64.urlsafe_b64encode(json.dumps(req).encode()).decode()
    cmd = [sys.executable, "-", data]
    if index != 1:
        # The only dynamic remote shell argument is a base64url data record.
        cmd = [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "UpdateHostKeys=no",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "ConnectTimeout=6",
            "-o",
            "ClearAllForwardings=yes",
            "-i",
            str(Path.home() / ".ssh/evohybrid"),
            host["user"] + "@" + host["ip"],
            "python3",
            "-",
            data,
        ]
    try:
        result = subprocess.run(
            cmd,
            check=False,
            input=(HERE / "agent.py").read_bytes(),
            capture_output=True,
            timeout={"verify": 240, "start": 180}.get(op, 110),
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Node timed out. Refresh its state before retrying.") from exc
    if result.returncode:
        raise ValueError(redact(result.stderr.decode(errors="replace")[-600:]) or "Node did not respond.")
    try:
        reply = json.loads(result.stdout.splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise ValueError("Invalid node response. Check Python 3 and SSH shell startup files.") from exc
    if "error" in reply:
        raise ValueError(redact(reply["error"]))
    if op == "inspect":
        reply["value"]["errors"] = [redact(msg) for msg in reply["value"]["errors"]]
    if op == "detail":
        reply["value"]["log"] = redact(reply["value"]["log"])
    return reply["value"]


def parallel(hosts, op):
    def read(i):
        try:
            return invoke(hosts, i, op)
        except (OSError, ValueError) as exc:
            return {"errors": [str(exc)]}

    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        return list(pool.map(read, range(len(hosts))))


def cluster(hosts):
    facts = parallel(hosts, "inspect")
    tokens = [f.pop("tokenDigest", None) for f in facts]
    ips = {h["ip"] for h in hosts}
    members = facts[0].get("members", [])

    def same(key):
        return bool(facts[0].get(key)) and all(f.get(key) == facts[0][key] for f in facts)

    checks = {
        "network": all(f.get("ipMatch") for f in facts),
        "environment": all(agent.environment_ready(f) for f in facts),
        "revision": same("commit") and all(f.get("clean") and f.get("repo") for f in facts),
        "database": same("manifest") and all(f.get("files") and f.get("db") == f.get("build") for f in facts),
        "token": bool(tokens[0]) and len(set(tokens)) == 1,
        "packages": all(same(k) for k in ("torch", "cuda", "numpy", "datasets", "transformers")),
        "membership": len(members) == len(hosts)
        and {n["ip"] for n in members if n["gpus"] == 1} == ips
        and all(f.get("raylet") for f in facts),
    }
    return {"facts": facts, "checks": checks, "time": time.time()}


def require_cluster(hosts, op):
    state = cluster(hosts)
    problems = [k for k, ok in state["checks"].items() if not ok and (k != "packages" or op == "grid")]
    if problems:
        raise ValueError("Resolve these checks first. " + ", ".join(problems) + ". Refresh the cluster.")
    if op in ("trial", "grid") and any(f.get("checkpointing") is False for f in state["facts"]):
        raise ValueError("Update the runtime checkout on every node to the same checkpoint-capable revision.")
    if op in ("trial", "grid"):
        outdated = [h["run"] + " on " + h["ip"] for h, f in zip(hosts, state["facts"])
                    if not f.get("optimized")]
        if outdated:
            raise ValueError("Scheduler and finalist verification options unavailable in "
                             + ", ".join(outdated) + ". Select the optimized runtime in Machines > Settings.")


def preview(op, hosts, index, options):
    def quote(arg):
        if arg.startswith("~/.cache/evohybrid/dashboard/RUN_ID"):
            return '"$OUT"' + arg.removeprefix("~/.cache/evohybrid/dashboard/RUN_ID")
        return '"$HOME"/' + shlex.quote(arg[2:]) if arg.startswith("~/") else shlex.quote(arg)

    host = hosts[index]
    out = PurePosixPath("~/.cache/evohybrid/dashboard/RUN_ID")
    args = (
        probes.command(options["key"], out)
        if op == "probe"
        else agent.command(op, host, hosts[0]["ip"], len(hosts), options, out)
    )
    return "\n".join(
        [
            "(",
            "set -e",
            "cd " + quote(host["run"]),
            "source " + quote(host["venv"] + "/bin/activate"),
            'export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1',
            "export EVOHYBRID_DB=" + quote(host["db"]),
            "unset RAY_AUTH_TOKEN",
            'export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH="$HOME/.ray/evohybrid.token"',
            *(
                [
                    'mkdir -p "$HOME/.cache/evohybrid/dashboard"',
                    'OUT=$(mktemp -d "$HOME/.cache/evohybrid/dashboard/manual-XXXXXXXX")',
                    'echo "$OUT"',
                ]
                if op in (*agent.RUNS, "probe")
                else []
            ),
            " ".join(map(quote, args)),
            ")",
        ]
    )


def dispatch(data):
    op = data.get("op")
    hosts = settings()
    if op == "settings":
        return hosts
    if op == "catalog":
        return list(probes.CATALOG.values())
    if op == "archive":
        return probes.archive(data.get("key"))
    if op == "probe":
        key = data.get("key")
        options = {"key": probes.spec(key)["key"]}
        if data.get("preview"):
            return {"command": preview("probe", hosts, 1, options)}
        if data.get("confirm") != hosts[1]["ip"]:
            raise ValueError("Review the laptop settings again.")
        return invoke(hosts, 1, op, f"p-{int(time.time())}-{secrets.token_hex(4)}", options)
    if op == "probeJobs":
        return invoke(hosts, 1, "jobs")
    if op == "save":
        new = validate_hosts(data.get("hosts"))
        PROFILE.parent.mkdir(parents=True, exist_ok=True)
        agent.atomic(PROFILE, new)
        return new
    if op == "inspect":
        return cluster(hosts)
    if op == "verify":
        results = parallel(hosts, "verify")
        for i, row in enumerate(results):
            if row.get("errors"):
                raise ValueError(hosts[i]["ip"] + " — " + row["errors"][0])
        if any(r != results[0] for r in results):
            raise ValueError("File lists or checksums differ. Recopy the database from PC 1.")
        return {"message": f"All {results[0]['count']} files match across {len(hosts)} machines."}
    if op == "jobs":
        return invoke(hosts, 0, op)
    if op in ("pause", "resume", "tune"):
        job_id = data.get("id")
        if not isinstance(job_id, str) or not re.fullmatch(r"\d{10}-[0-9a-f]{8}", job_id):
            raise ValueError("Invalid PC 1 job identifier.")
        if data.get("confirm") != hosts[0]["ip"]:
            raise ValueError("Review the target machine again.")
        options = parameters(op, data.get("options", {}))
        if op == "resume":
            kind = invoke(hosts, 0, "detail", job_id)["job"]["kind"]
            require_cluster(hosts, kind)
        return invoke(hosts, 0, op, job_id, options)
    if op in ("detail", "report", "cancel", "snapshot"):
        job_id = data.get("id", "")
        if not isinstance(job_id, str) or not re.fullmatch(r"(?:p-)?\d{10}-[0-9a-f]{8}", job_id):
            raise ValueError("Invalid job identifier.")
        return invoke(hosts, int(job_id.startswith("p-")), op, job_id)
    if op not in (*agent.RUNS, "start", "stop"):
        raise ValueError("Unknown action.")
    i = data.get("node", 0)
    if type(i) is not int or not 0 <= i < len(hosts) or (op in agent.RUNS and i):
        raise ValueError("Invalid node.")
    options = parameters(op, data.get("options", {}))
    if data.get("preview"):
        return {"command": preview(op, hosts, i, options)}
    if data.get("confirm") != hosts[i]["ip"]:
        raise ValueError("Review the target machine again.")
    if op == "stop" and i:
        try:
            jobs = invoke(hosts, 0, "jobs")
        except (OSError, ValueError):
            # A worker still needs to be stoppable after the head disconnects.
            jobs = []
        if any(j["state"] == "running" for j in jobs):
            raise ValueError("Stop the dashboard job on PC 1 before stopping a worker.")
    if op in agent.RUNS:
        require_cluster(hosts, op)
    return invoke(hosts, i, op, f"{int(time.time())}-{secrets.token_hex(4)}", options)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, mime="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get("Host") != self.server.authority or self.path not in ASSETS:
            return self.send(404, {})
        file = ASSETS[self.path]
        body = file.read_bytes()
        if self.path == "/":
            body = body.replace(b"__SESSION__", SESSION.encode())
        mime = {".js": "text/javascript", ".md": "text/plain"}.get(file.suffix)
        self.send(200, body, mime or mimetypes.guess_type(file.name)[0])

    def do_POST(self):
        if (
            self.path != "/api"
            or self.headers.get("Host") != self.server.authority
            or self.headers.get("Origin") != "http://" + self.server.authority
            or self.headers.get("X-Session") != SESSION
            or self.headers.get("Content-Type") != "application/json"
        ):
            return self.send(403, {"error": "Reload this local dashboard."})
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if not 0 < size <= 12000:
                raise ValueError("Invalid request size.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or not isinstance(data.get("op"), str):
                raise TypeError("Invalid request.")
            with LOCK:
                result = dispatch(data)
            return self.send(200, {"result": result})
        except (ValueError, OSError, TypeError, KeyError) as exc:
            return self.send(400, {"error": redact(str(exc))})


def serve(port=8765):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.authority = f"127.0.0.1:{server.server_port}"
    return server


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    httpd = serve(args.port)
    url = "http://" + httpd.authority
    print(f"Open {url} on this computer. Ctrl+C stops the dashboard. Jobs continue on PC 1.", flush=True)
    if args.open:
        import shutil
        import webbrowser

        if shutil.which("explorer.exe"):
            subprocess.Popen(["explorer.exe", url])
        else:
            webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.server_close()
