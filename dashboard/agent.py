"""Fixed operations for a Linux node. The controller sends this module over SSH on stdin."""

import base64
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path.home() / ".cache/evohybrid/dashboard"
TOKEN = Path.home() / ".ray/evohybrid.token"
CFG = "configs/qwen05_probe.json"
PORTS = [
    "--object-manager-port=8076",
    "--node-manager-port=8077",
    "--runtime-env-agent-port=8078",
    "--dashboard-agent-grpc-port=8079",
    "--dashboard-agent-listen-port=8080",
    "--metrics-export-port=8081",
    "--min-worker-port=10002",
    "--max-worker-port=10100",
    "--num-gpus=1",
    "--disable-usage-stats",
]
RUNS = ("check", "trial", "grid")
ARMS = ("hybrid", "prune", "svd", "fixed_rule", "uniform_prune", "uniform_svd", "random")


def command(op, host, head, count, options, out):
    """Return an argument vector, never a shell command."""
    address = head + ":6379"
    if op == "start":
        mode = (
            ["--head", "--port=6379", "--include-dashboard=false"] if host["ip"] == head else ["--address=" + address]
        )
        return ["ray", "start", *mode, "--node-ip-address=" + host["ip"], *PORTS]
    if op == "stop":
        return ["ray", "stop"]
    common = ["--config", CFG, "--db", host["db"], "--address", address, "--num-workers", str(count)]
    if op == "check":
        return [
            "python",
            "-u",
            "-m",
            "evohybrid.ray_backend",
            "check",
            *common,
            "--chunk-tokens",
            str(options["chunk"]),
            "--out",
            str(out / "check.json"),
        ]
    common.extend(["--checkpoint-every", str(options.get("every", 10)),
                   "--fitness-batch", str(options.get("batch", 4)), "--control", str(out / "control.json")])
    if op == "trial":
        return [
            "python",
            "-u",
            "-m",
            "evohybrid.staged_run",
            "--mode",
            "staged",
            "--backend",
            "ray",
            *common,
            "--chunk-tokens",
            str(options["chunk"]),
            "--target",
            str(options["target"] / 100),
            "--seed",
            str(options["seed"]),
            "--generations",
            str(options["generations"]),
            "--log-every",
            "1",
            "--no-test",
            "--scheduler", options.get("scheduler", "legacy"),
            "--verify-finalist" if options.get("verify", False) else "--no-verify-finalist",
            "--out",
            str(out / "trial.json"),
        ]
    if op == "grid":
        return [
            "python",
            "-u",
            "-m",
            "evohybrid.experiments",
            "--backend",
            "ray",
            *common,
            "--arms",
            *options["arms"],
            "--targets",
            *[str(t / 100) for t in options["targets"]],
            "--seeds",
            "0",
            "1",
            "2",
            "--test-finalists",
            "--out-dir",
            str(out),
        ]
    raise ValueError("Unknown action")


def execute(argv, timeout=15, cwd=None):
    p = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout or "Command failed")[-700:])
    return p.stdout.strip()


def atomic(path, value):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(value), encoding="utf-8")
    part.replace(path)


def configure(host):
    host = dict(host)
    for key in ("db", "venv", "run"):
        host[key] = str(Path(host[key]).expanduser())
    env = Path(host["venv"])
    os.environ.pop("RAY_AUTH_TOKEN", None)
    os.environ.update(
        VIRTUAL_ENV=str(env),
        PATH=str(env / "bin") + ":" + os.environ["PATH"],
        PYTHONPATH=str(Path(host["run"]) / "src"),
        RAY_AUTH_MODE="token",
        RAY_AUTH_TOKEN_PATH=str(TOKEN),
        EVOHYBRID_DB=host["db"],
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        PYTHONNOUSERSITE="1",
        RAY_USAGE_STATS_ENABLED="0",
    )
    return host


# Run in the selected ML environment. No Ray connection is made here.
VERSIONS = """
import json, sys, torch
from importlib.metadata import version
from evohybrid.config import load_config
from evohybrid import provenance
from pathlib import Path
cfg = load_config('configs/qwen05_probe.json')
try:
    from evohybrid.staged_run import parse_args
    trial = parse_args(["--config", "configs/qwen05_probe.json", "--db", ".",
                        "--mode", "staged", "--out", "unused", "--scheduler", "adaptive",
                        "--no-verify-finalist", "--calibration", "unused"])
    optimized = trial.scheduler == "adaptive" and trial.verify_finalist is False
except (ImportError, AttributeError, SystemExit):
    optimized = False
print(json.dumps(dict(python=sys.version.split()[0], ray=version('ray'), torch=torch.__version__,
    optimized=optimized,
    transformers=version('transformers'), datasets=version('datasets'), numpy=version('numpy'),
    gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else '',
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(), cuda=torch.version.cuda,
    build=cfg.build_hash, repo=Path(provenance._REPO).resolve()==Path.cwd().resolve())))
"""
MEMBERS = """
import ray, sys, json
ray.init(address=sys.argv[1], logging_level='ERROR')
try:
    print(json.dumps([dict(ip=n['NodeManagerAddress'], gpus=n['Resources'].get('GPU',0))
                      for n in ray.nodes() if n['Alive']]))
finally:
    ray.shutdown()
"""


def environment_ready(facts):
    return bool(
        facts.get("python") == "3.11.9" and facts.get("ray") == "2.61.0" and facts.get("gpu") and facts.get("bf16")
    )


def inspect(host, head):
    run = Path(host["run"])
    db = Path(host["db"])
    facts = {"errors": [], "hostname": os.uname().nodename, "checked": time.time(),
             "checkpointing": (run / "src/evohybrid/checkpoints.py").is_file()}
    mem = {
        s.split(":")[0]: round(int(s.split()[1]) / 1048576, 2)
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith(("MemTotal:", "MemAvailable:"))
    }
    facts.update(memory=mem["MemTotal"], available=mem["MemAvailable"])
    addrs = json.loads(execute(["ip", "-j", "-4", "addr", "show", "up"]))
    facts["ipMatch"] = any(a["local"] == host["ip"] for d in addrs for a in d["addr_info"])
    facts["raylet"] = (
        subprocess.run(
            ["pgrep", "-u", str(os.getuid()), "-x", "raylet"], check=False, stdout=subprocess.DEVNULL
        ).returncode
        == 0
    )
    if TOKEN.is_file() and TOKEN.stat().st_size and not TOKEN.stat().st_mode & 0o077:
        # Only compare the digest in the local controller. Never include it in the UI.
        secret = TOKEN.read_bytes().strip()
        if secret:
            facts["tokenDigest"] = hashlib.sha256(secret).hexdigest()
    try:
        manifest = (db / "manifest.json").read_bytes()
        m = json.loads(manifest)
        facts["db"] = m["build_hash"]
        facts["manifest"] = hashlib.sha256(manifest).hexdigest()
        facts["files"] = (
            m["format_version"] == 3
            and len(m["blocks"]) == 48
            and (db / "calibration.safetensors").is_file()
            and all((db / b["file"]).is_file() for b in m["blocks"])
        )
    except (OSError, ValueError, KeyError, TypeError):
        facts["errors"].append("Check the database directory and manifest.json.")
    try:
        facts["commit"] = execute(["git", "rev-parse", "HEAD"], cwd=run)
        facts["clean"] = not execute(["git", "--no-optional-locks", "status", "--porcelain"], cwd=run)
    except (OSError, RuntimeError):
        facts["errors"].append("Check the clean runtime checkout path.")
    try:
        python = str(Path(host["venv"]) / "bin/python")
        facts.update(json.loads(execute([python, "-c", VERSIONS], 40, run).splitlines()[-1]))
    except (OSError, RuntimeError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
        facts["errors"].append("Environment check failed. " + str(exc)[-350:])
    if host["ip"] == head and facts["raylet"] and facts.get("tokenDigest") and facts.get("ray"):
        try:
            raw = execute([python, "-c", MEMBERS, head + ":6379"], 18, run)
            facts["members"] = json.loads(raw.splitlines()[-1])
        except (OSError, RuntimeError, ValueError, IndexError, subprocess.TimeoutExpired):
            facts["errors"].append("Ray membership unavailable. Check the head address and token.")
    return facts


def verify(host):
    """Hash database files locally so the controller can compare copies."""
    db = Path(host["db"])
    digest = hashlib.sha256()
    files = sorted(p for p in db.rglob("*") if p.is_file())
    if not (db / "manifest.json").is_file():
        raise ValueError("Missing database manifest")
    for path in files:
        if path.is_symlink():
            raise ValueError("Use regular database files")
        sha = hashlib.sha256()
        with path.open("rb") as fp:
            for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                sha.update(chunk)
        digest.update(f"{sha.hexdigest()}  ./{path.relative_to(db)}\n".encode())
    return {"count": len(files), "digest": digest.hexdigest()}


# The driver survives SSH disconnects. Record completion even when the CLI fails.
SUPERVISOR = """
import json, os, signal, subprocess, sys, time
from pathlib import Path
folder = Path(sys.argv[1])
def finish(sig, frame):
    raise SystemExit(130)
signal.signal(signal.SIGTERM, finish)
code = 1
try:
    p = subprocess.Popen(sys.argv[2:])
    code = p.wait()
except SystemExit:
    code = 130
finally:
    part = folder / 'exit.tmp'
    part.write_text(json.dumps({'code':code,'ended':time.time()}))
    part.replace(folder/'exit.json')
"""


def running(folder, meta):
    pid = meta["pid"]
    try:
        return os.getpgid(pid) == pid and str(folder).encode() in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return False


def check_report(data, expected):
    workers = data["backend"]["workers"]
    if len(workers) != len(expected) or {w["node_ip"] for w in workers} != set(expected) or data["backend"]["failures"]:
        raise ValueError("Unexpected GPU membership or worker failures")
    pairs = {(name, n) for name in ("dense", "uniform_fixed_rule") for n in (1, 2, 3)}
    for entry in data["candidates"]:
        pairs.remove((entry["candidate"], entry["stage"]))
        rows = entry["rows"]
        if (
            len(rows) != len(expected)
            or {r["worker"] for r in rows} != set(range(len(expected)))
            or not all(math.isfinite(r["fitness"]) for r in rows)
        ):
            raise ValueError("Missing or non-finite worker scores")
    peaks = [r["peak_vram_gb"] for r in data["worker_stats"]]
    if pairs or len(peaks) != len(expected) or not all(0 < p <= 8 for p in peaks):
        raise ValueError("Incomplete stage checks or GPU memory outside the 8 GiB limit")
    return {"peak": max(peaks), "spread": max(c["spread"] for c in data["candidates"])}


def check_grid(data, opts):
    static = {"fixed_rule", "uniform_prune", "uniform_svd"}
    expected = {
        (arm, target / 100, seed)
        for arm in opts["arms"]
        for target in opts["targets"]
        for seed in ([0] if arm in static else [0, 1, 2])
    }
    rows = data["rows"]
    if data["n_failed"] or len(rows) != len(expected):
        raise ValueError("Some cells failed or are missing. Inspect summary.json on PC 1.")
    for row in rows:
        expected.remove((row["arm"], row["target"], row["seed"]))
        if not all(math.isfinite(row["test"][k]) for k in ("kl", "ppl")):
            raise ValueError("Missing held-out test metrics.")
    return len(rows)


def summary(folder):
    meta = json.loads((folder / "job.json").read_text())
    if not (folder / "exit.json").exists():
        return dict(meta, state="running" if running(folder, meta) else "interrupted")
    meta.update(json.loads((folder / "exit.json").read_text()))
    if meta["code"] == 75 and meta.get("checkpointing"):
        return dict(meta, state="paused")
    meta["state"] = "cancelled" if meta["code"] == 130 else "failed" if meta["code"] else "completed"
    if meta["code"]:
        return meta
    try:
        data = json.loads((folder / meta["file"]).read_text())
        if meta["kind"] == "check":
            meta.update(check_report(data, meta["nodes"]))
        elif meta["kind"] == "grid":
            meta["cells"] = check_grid(data, meta["options"])
        elif data.get("status") != "done":
            raise ValueError("Run has no final result")
    except (KeyError, ValueError, OSError, TypeError, IndexError) as exc:
        meta.update(state="failed", error="Report validation failed. " + str(exc))
    return meta


def jobs():
    return [
        summary(p.parent)
        for p in sorted(ROOT.glob("*/job.json"), reverse=True)
        if re.fullmatch(r"(?:p-)?\d{10}-[0-9a-f]{8}", p.parent.name)
    ]


def checkpoint_info(folder, meta):
    if not meta.get("checkpointing"):
        return
    options = json.loads((folder / "control.json").read_text())
    meta["options"].update(batch=options["batch"], every=options["every"])
    meta["pausing"] = options.get("pause", False) and meta["state"] == "running"
    paths = sorted(folder.glob("*.checkpoint.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for path in paths:
        tag = path.name.removesuffix(".checkpoint.json")
        if meta["kind"] == "grid" and (folder / (tag + ".json")).exists():
            continue
        data = json.loads(path.read_text())
        meta["checkpoint"] = {"generation": data["search"]["generation"], "cell": tag}
        break
    meta["resumable"] = meta["state"] != "running" and (
        (meta["kind"] == "trial" and "checkpoint" in meta and
         (meta["state"] != "completed" or meta["checkpoint"]["generation"] < 200))
        or (meta["kind"] == "grid" and meta["state"] != "completed" and (folder / "grid-plan.json").exists())
    )


def control_job(req, host):
    import fcntl

    folder = ROOT / req["id"]
    with (ROOT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        job = summary(folder)
        if not job.get("checkpointing") or job["nodes"] != req["nodes"]:
            raise ValueError("This job requires its original cluster and checkpoint support.")
        checkpoint_info(folder, job)
        options = job["options"]
        if req["op"] == "resume":
            if not job["resumable"]:
                raise ValueError("This run has no available checkpoint.")
            options.update(req["options"])
            if job["kind"] == "trial":
                generation = job["checkpoint"]["generation"]
                if options["generations"] < generation + int(job["state"] == "completed"):
                    raise ValueError("Choose a later generation total to extend a finished trial.")
            req.update(op=job["kind"], options=options)
            args = command(req["op"], host, req["head"], len(req["nodes"]), options, folder)
            args[0] = str(Path(host["venv"]) / "bin/python")
            return start_locked(req, host, [*args, "--resume"], resume=True)
        if job["state"] != "running" or job["pausing"]:
            raise ValueError("This job has stopped or is already pausing.")
        options.update(req["options"])
        atomic(folder / "control.json", dict(batch=options["batch"], every=options["every"],
                                             pause=req["op"] == "pause"))
        return {"message": "Request queued for the next safe boundary."}


def launch(request, host, args):
    import fcntl

    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return start_locked(request, host, args)


def start_locked(request, host, args, resume=False):
    if any(x["state"] == "running" for x in jobs()):
        raise ValueError("A dashboard job is already running on this machine.")
    out = ROOT / request["id"]
    out.mkdir(exist_ok=resume)
    options = request["options"]
    checkpointing = request["op"] in ("grid", "trial") and "--control" in args
    if request["op"] == "trial" and options.get("scheduler") == "adaptive":
        latest = max(ROOT.glob("*/check.json"), key=lambda p: p.stat().st_mtime, default=None)
        if latest and time.time() - latest.stat().st_mtime < 3600:
            args = [*args, "--calibration", str(latest)]
    if checkpointing:
        atomic(out / "control.json", {"every": options["every"], "batch": options["batch"]})
    if resume:
        archive = out / f"previous-{time.time_ns()}"
        archive.mkdir()
        # Keep job.json visible until its replacement is ready, even if Popen fails.
        atomic(archive / "job.json", json.loads((out / "job.json").read_text()))
        for name in ("exit.json", "trial.json", "trial.tasks.jsonl", "summary.json"):
            if (out / name).exists():
                (out / name).replace(archive / name)
    with (out / "run.log").open("ab") as log:
        if resume:
            log.write(b"\n--- Resuming saved run ---\n")
            log.flush()
        process = subprocess.Popen(
            [sys.executable, "-c", SUPERVISOR, str(out), *args],
            cwd=host["run"],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    op = request["op"]
    meta = {
        "id": out.name,
        "kind": op,
        "checkpointing": checkpointing,
        "started": time.time(),
        "pid": process.pid,
        "options": request["options"],
        "nodes": request["nodes"],
        "file": "summary.json" if op == "grid" else op + ".json",
    }
    atomic(out / "job.json", meta)
    return meta


def grid_progress(folder, options, *, snapshot=False):
    # Use only filenames derived from the launch plan. Summary paths are never opened.
    rows = []
    for arm in options["arms"]:
        seeds = [0] if arm in ("uniform_prune", "uniform_svd", "fixed_rule") else [0, 1, 2]
        for target in options["targets"]:
            for seed in seeds:
                name = f"{arm}_t{target / 100:.2f}_s{seed}.json"
                try:
                    cell = json.loads((folder / name).read_bytes())
                except (OSError, ValueError):
                    continue  # file may still be in the process of being written
                if cell.get("status") != "done" or not cell.get("test"):
                    continue
                if (cell.get("strategy"), cell.get("target"), cell.get("seed")) != (arm, target / 100, seed):
                    raise ValueError(f"Unexpected method, seed or target in {name}.")
                row = {"arm": arm, "seed": seed, "target": target / 100}
                if snapshot:
                    for k in (
                        "build_hash",
                        "eval_hash",
                        "search_hash",
                        "history",
                        "test",
                        "whole_model_realized",
                        "target_block_realized",
                        "attention_share_shift",
                        "generations_run",
                    ):
                        row[k] = cell.get(k)
                    row["whole_model_cost"] = cell["best"]["whole_model_cost"]
                    row["allocation"] = [
                        {k: b[k] for k in ("block", "operator", "rung", "actual_macs")}
                        for b in cell["best"]["per_block"]
                    ]
                rows.append(row)
    return rows


def main(req):
    os.umask(0o077)
    op = req["op"]
    host = configure(req["host"])
    if op in ("pause", "resume", "tune"):
        return control_job(req, host)
    if op == "inspect":
        return inspect(host, req["head"])
    if op == "verify":
        return verify(host)
    if op == "jobs":
        return jobs()[:100]
    if op in ("cancel", "detail", "report", "snapshot"):
        folder = ROOT / req["id"]
        meta = summary(folder)
        if op == "cancel":
            if meta["state"] != "running" or not running(folder, meta):
                raise ValueError("The job has already stopped.")
            os.killpg(meta["pid"], signal.SIGTERM)
            return {"message": "Stop requested for this job."}
        if op == "report":
            return json.loads((folder / meta["file"]).read_text())
        if op == "snapshot":
            if meta["kind"] != "grid":
                raise ValueError("Choose a grid job.")
            rows = grid_progress(folder, meta["options"], snapshot=True)
            if not rows or len({(r["build_hash"], r["eval_hash"], r["search_hash"]) for r in rows}) != 1:
                raise ValueError("Check that the saved cells share one build and evaluation protocol.")
            return {
                "job": meta["id"],
                "build_hash": rows[0]["build_hash"],
                "rows": rows,
                "partial": meta["state"] != "completed",
                "plan": meta["options"],
            }
        checkpoint_info(folder, meta)
        with (folder / "run.log").open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 18000))
            log = stream.read().decode(errors="replace")
        cells = grid_progress(folder, meta["options"]) if meta["kind"] == "grid" else []
        return {"job": meta, "log": log, "path": str(folder), "cells": cells}
    if op == "probe":
        args = req["probeArgs"]
        args[0] = str(Path(host["venv"]) / "bin/python")
        return launch(req, host, args)
    args = command(op, host, req["head"], len(req["nodes"]), req.get("options", {}), ROOT / req["id"])
    args[0] = str(Path(host["venv"]) / "bin" / args[0])
    if op in RUNS:
        return launch(req, host, args)
    if op == "start":
        facts = inspect(host, req["head"])
        if facts["raylet"]:
            raise ValueError("Ray is already running on this machine. Refresh its status.")
        if not facts.get("ipMatch"):
            raise ValueError("The selected LAN address is missing on this machine. Check Settings.")
        if not facts.get("tokenDigest"):
            raise ValueError("Check the dedicated token and its owner-only permissions.")
        if not facts.get("files") or facts.get("db") != facts.get("build"):
            raise ValueError("Check the database files and runtime build. Inspect this machine for details.")
        if not facts.get("repo") or not facts.get("clean"):
            raise ValueError("Use a clean checkout with a matching Python source path.")
        if not environment_ready(facts):
            raise ValueError("Check Python 3.11.9, Ray 2.61.0 and BF16 GPU availability.")
    if op == "stop" and host["ip"] == req["head"] and any(j["state"] == "running" for j in jobs()):
        raise ValueError("Stop the dashboard job before stopping the head.")
    # Detach Ray's file descriptors from SSH so background processes cannot hold the stream open.
    with tempfile.TemporaryFile() as log:
        proc = subprocess.run(
            args,
            check=False,
            cwd=host["run"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=90,
        )
        if proc.returncode:
            log.seek(0)
            raise ValueError(log.read().decode(errors="replace")[-800:])
    return {"message": "Ray started. Refresh membership after 45 seconds." if op == "start" else "Ray stopped."}


if __name__ == "__main__":
    try:
        value = main(json.loads(base64.urlsafe_b64decode(sys.argv[1])))
        print(json.dumps({"value": value}, allow_nan=False))
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"error": str(exc)[:1000] or type(exc).__name__}))
