"""Offline checks for the LAN control panel. No remote connections or accelerators needed."""

import copy
import http.client
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from dashboard import agent, server


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "PROFILE", tmp_path / "profile.json")
    monkeypatch.setattr(agent, "ROOT", tmp_path / "jobs")


def test_probe_catalog_is_local_and_replay_is_allowlisted(monkeypatch):
    monkeypatch.setattr(server, "invoke", lambda *args: pytest.fail("unexpected run"))
    catalog = server.dispatch({"op": "catalog"})
    for entry in catalog:
        assert (server.ROOT / entry["script"]).is_file()
        if entry["archive"]:
            item = server.dispatch({"op": "archive", "key": entry["key"]})
            assert item["archive"] and item["data"] and item["sha256"]
            json.dumps(item, allow_nan=False)
        request = {"op": "probe", "key": entry["key"], "preview": True}
        if entry["resource"] == "Archive":
            with pytest.raises(ValueError, match="retired"):
                server.dispatch(request)
        else:
            cmd = server.dispatch(request)["command"]
            assert "probes.py" in cmd and entry["key"] in cmd
            with pytest.raises(ValueError):
                server.dispatch({**request, "preview": False})
    for op in ("archive", "probe"):
        with pytest.raises(ValueError):
            server.dispatch({"op": op, "key": "../../.env", "preview": True})


def test_probe_history_is_separate_from_head(monkeypatch):
    monkeypatch.setattr(server, "invoke", lambda hosts, node, action, *args: (node, action))
    assert server.dispatch({"op": "probeJobs"}) == (1, "jobs")
    assert server.dispatch({"op": "report", "id": "p-1234567890-12345678"}) == (1, "report")
    assert server.dispatch({"op": "report", "id": "1234567890-12345678"}) == (0, "report")
    assert server.dispatch({"op": "probe", "key": "0_obs_identities", "confirm": server.DEFAULTS[1]["ip"]}) == (
        1,
        "probe",
    )


def test_full_thesis_grid_and_partial_snapshots(tmp_path):
    opts = {"arms": list(agent.ARMS), "targets": [10, 20, 30]}
    for arm in opts["arms"]:
        for target in opts["targets"]:
            for seed in range(3):
                data = {
                    "strategy": arm,
                    "target": target / 100,
                    "seed": seed,
                    "status": "done",
                    "best": {"whole_model_cost": 1, "per_block": []},
                    "history": [3, 2],
                    "test": {"kl": 1, "ppl": 2},
                }
                agent.atomic(tmp_path / f"{arm}_t{target / 100:.2f}_s{seed}.json", data)
    rows = agent.grid_progress(tmp_path, opts, snapshot=True)
    assert len(rows) == 45
    assert agent.check_grid({"rows": rows, "n_failed": 0}, opts) == 45
    assert all(r["seed"] == 0 for r in rows if r["arm"].startswith(("uniform", "fixed")))
    path = tmp_path / "hybrid_t0.20_s2.json"
    path.write_text("{")
    assert len(agent.grid_progress(tmp_path, opts)) == 44
    agent.atomic(path, data)
    with pytest.raises(ValueError, match="Unexpected"):
        agent.grid_progress(tmp_path, opts)


def test_no_remote_calls_on_load_and_http_protection(monkeypatch):
    monkeypatch.setattr(server, "invoke", lambda *a: pytest.fail("unexpected command"))
    httpd = server.serve(0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        client = http.client.HTTPConnection(httpd.authority, timeout=4)
        client.request("GET", "/")
        page = client.getresponse().read()
        assert server.SESSION.encode() in page
        h = {"Content-Type": "application/json", "Origin": "http://" + httpd.authority, "X-Session": server.SESSION}
        for headers, expected in [
            (h, 200),
            ({**h, "Origin": "http://evil.invalid"}, 403),
            ({**h, "Host": "other.invalid"}, 403),
            ({**h, "X-Session": "wrong"}, 403),
        ]:
            client.request("POST", "/api", '{"op":"settings"}', headers)
            resp = client.getresponse()
            assert resp.status == expected
            resp.read()
        client.request("GET", "/../.env")
        assert client.getresponse().status == 404
        client.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


@pytest.mark.parametrize(
    "key,value",
    [
        ("ip", "127.0.0.1"),
        ("ip", "8.8.8.8"),
        ("ip", "10.10.33.87"),
        ("user", "-oProxyCommand"),
        ("db", "~/db;echo"),
        ("run", "$(echo foo)"),
        ("venv", "/tmp/../root"),
        ("ip", "bad"),
    ],
)
def test_profiles_are_restricted(key, value):
    hosts = copy.deepcopy(server.DEFAULTS)
    hosts[0][key] = value
    with pytest.raises(ValueError):
        server.validate_hosts(hosts)


def test_profile_round_trip_and_command_previews():
    hosts = copy.deepcopy(server.DEFAULTS)
    hosts.append(dict(hosts[0], user="worker", ip="10.10.33.99"))
    hosts[0]["db"] = "~/my data/db"
    server.dispatch({"op": "save", "hosts": hosts})
    assert server.settings() == hosts
    check = server.dispatch({"op": "check", "preview": True, "options": {"chunk": 1024}})["command"]
    assert "--chunk-tokens 1024" in check and "--num-workers 3" in check
    assert '"$HOME"/' in check and "'my data/db'" in check
    grid = server.preview("grid", hosts, 0, {"arms": ["hybrid", "svd"], "targets": [10, 30]})
    assert "--test-finalists" in grid and "--seeds 0 1 2" in grid and "--chunk-tokens" not in grid
    assert "--targets 0.1 0.3" in grid
    trial = server.preview("trial", hosts, 0, {"chunk": 512, "generations": 1, "target": 20, "seed": 0})
    assert "--mode staged" in trial and "--target 0.2" in trial and "--no-test" in trial
    head = server.preview("start", hosts, 0, {})
    worker = server.preview("start", hosts, 1, {})
    assert "--head" in head and "--include-dashboard=false" in head
    assert "--address=10.10.33.198:6379" in worker and "--node-ip-address=10.10.33.87" in worker
    for command in [check, grid, trial, head, worker]:
        assert "--allow-code-mismatch" not in command
        if sys.platform == "linux":
            subprocess.run(["bash", "-n"], input=command, text=True, check=True)


@pytest.mark.parametrize(
    "data",
    [
        {"op": "check", "options": {"chunk": 1}},
        {"op": "stop", "node": 0},
        {"op": "arbitrary"},
        {"op": "detail", "id": "../bad"},
        {"op": "trial", "node": 1, "options": {}},
        {"op": "grid", "options": {"targets": [40], "arms": ["hybrid"]}},
        {"op": "grid", "options": {"targets": [10], "arms": ["x ; true"]}},
        {"op": "trial", "options": {"target": 20, "generations": True, "chunk": 1024, "seed": 1}},
    ],
)
def test_invalid_requests_and_unconfirmed_actions(data, monkeypatch):
    monkeypatch.setattr(server, "invoke", lambda *a: pytest.fail("unexpected command"))
    with pytest.raises(ValueError):
        server.dispatch(data)


def test_preflight_mismatch_and_token_privacy(monkeypatch):
    hosts = server.DEFAULTS
    members = [{"ip": h["ip"], "gpus": 1} for h in hosts]
    node = {
        "tokenDigest": "private",
        "python": "3.11.9",
        "ray": "2.61.0",
        "ipMatch": True,
        "gpu": "GPU",
        "bf16": True,
        "manifest": "same",
        "db": "1",
        "build": "1",
        "files": True,
        "clean": True,
        "repo": True,
        "raylet": True,
        "commit": "revision",
        "torch": "1",
        "cuda": "1",
        "datasets": "1",
        "numpy": "1",
        "transformers": "1",
        "members": members,
    }
    other = dict(node)
    monkeypatch.setattr(server, "parallel", lambda *args: [node.copy(), other.copy()])
    facts = server.cluster(hosts)
    assert all(facts["checks"].values()) and "private" not in json.dumps(facts)
    other.update(commit="mismatch", tokenDigest="different", torch="2")
    assert not any(server.cluster(hosts)["checks"][k] for k in ("revision", "token", "packages"))
    monkeypatch.setattr(server, "invoke", lambda *a: pytest.fail("unexpected command"))
    with pytest.raises(ValueError, match="revision"):
        server.dispatch({"op": "check", "confirm": hosts[0]["ip"], "options": {"chunk": 1024}})
    other = dict(node, torch="2")
    with pytest.raises(ValueError, match="packages"):
        server.dispatch({"op": "grid", "confirm": hosts[0]["ip"], "options": {"arms": ["hybrid"], "targets": [20]}})
    members.pop()
    assert not server.cluster(hosts)["checks"]["membership"]


def test_checksums_and_sensitive_output(tmp_path):
    f = tmp_path / "manifest.json"
    f.write_text("one")
    before = agent.verify({"db": tmp_path})
    f.write_text("two")
    assert before != agent.verify({"db": tmp_path})
    assert "private" not in server.redact("RAY_AUTH_TOKEN=private")
    assert "abc" * 22 not in server.redact("abc" * 22)


def test_stop_worker_while_busy_or_disconnected(monkeypatch):
    request = {"op": "stop", "node": 1, "confirm": server.DEFAULTS[1]["ip"]}
    monkeypatch.setattr(server, "invoke", lambda *a: [{"state": "running"}])
    with pytest.raises(ValueError, match="Stop the dashboard job"):
        server.dispatch(request)

    def offline_head(hosts, node, op, *args):
        if node == 0:
            raise OSError("No route to host")
        return op

    monkeypatch.setattr(server, "invoke", offline_head)
    assert server.dispatch(request) == "stop"


def test_unsafe_ray_start_is_rejected(monkeypatch):
    host = server.DEFAULTS[1]
    req = {"op": "start", "host": host, "head": server.DEFAULTS[0]["ip"], "nodes": [], "id": "test"}
    monkeypatch.setattr(agent, "configure", lambda h: h)
    monkeypatch.setattr(agent.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected command"))
    monkeypatch.setattr(agent.os, "umask", lambda mask: None)
    facts = {"raylet": False, "ipMatch": True}
    monkeypatch.setattr(agent, "inspect", lambda *args: facts)
    with pytest.raises(ValueError, match="token"):
        agent.main(req)
    facts["tokenDigest"] = "present"
    with pytest.raises(ValueError, match="database"):
        agent.main(req)
    facts["raylet"] = True
    with pytest.raises(ValueError, match="already running"):
        agent.main(req)


@pytest.mark.parametrize("code, state", [(1, "failed"), (0, "failed"), (130, "cancelled")])
def test_missing_output_never_counts_as_success(tmp_path, code, state):
    agent.atomic(tmp_path / "job.json", {"file": "trial.json", "kind": "trial"})
    agent.atomic(tmp_path / "exit.json", {"code": code, "ended": 0})
    assert agent.summary(tmp_path)["state"] == state


def test_compatibility_report_gates():
    expected = ["a", "b"]
    data = {
        "backend": {"workers": [{"node_ip": ip} for ip in expected], "failures": []},
        "worker_stats": [{"peak_vram_gb": 4}, {"peak_vram_gb": 5}],
        "candidates": [
            {
                "candidate": name,
                "stage": stage,
                "spread": 0.1,
                "rows": [{"worker": i, "fitness": 0.3} for i in range(2)],
            }
            for stage in (1, 2, 3)
            for name in ("dense", "uniform_fixed_rule")
        ],
    }
    assert agent.check_report(data, expected)["peak"] == 5
    data["worker_stats"][0]["peak_vram_gb"] = 9
    with pytest.raises(ValueError):
        agent.check_report(data, expected)
    data["candidates"][0]["rows"][0]["fitness"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        agent.check_report(data, expected)


def test_static_cells_and_test_metrics():
    opts = {"arms": ["hybrid", "fixed_rule"], "targets": [20]}
    data = {
        "n_failed": 0,
        "rows": [
            {"arm": arm, "target": 0.2, "seed": seed, "test": {"kl": 1.0, "ppl": 2.0}}
            for arm, seed in [("hybrid", 0), ("hybrid", 1), ("hybrid", 2), ("fixed_rule", 0)]
        ],
    }
    assert agent.check_grid(data, opts) == 4
    data["rows"].pop()
    with pytest.raises(ValueError):
        agent.check_grid(data, opts)


@pytest.mark.skipif(sys.platform != "linux", reason="process groups and /proc are Linux features")
def test_detached_job_and_cancellation(tmp_path, monkeypatch):
    req = {"id": "1234567890-00000000", "op": "trial", "options": {}, "nodes": ["local"]}
    host = {"run": str(tmp_path)}
    folder = agent.ROOT / req["id"]
    result = folder / "trial.json"
    processes = []
    popen = subprocess.Popen

    def start(*args, **kwargs):
        processes.append(popen(*args, **kwargs))
        return processes[-1]

    monkeypatch.setattr(agent.subprocess, "Popen", start)
    agent.launch(req, host, [sys.executable, "-c", f"open({str(result)!r},'w').write('{{\"status\":\"done\"}}')"])
    processes[-1].wait(timeout=6)
    assert agent.summary(folder)["state"] == "completed"
    req["id"] = "1234567890-11111111"
    agent.launch(req, host, [sys.executable, "-c", "import time; print('started',flush=True); time.sleep(15)"])
    live = agent.ROOT / req["id"]
    try:
        for _ in range(80):
            if "started" in (live / "run.log").read_text():
                break
            time.sleep(0.05)
        assert agent.summary(live)["state"] == "running"
        with pytest.raises(ValueError, match="already running"):
            agent.launch(req, host, [])
        with monkeypatch.context() as patch:
            patch.setattr(agent, "configure", lambda h: h)
            old = os.umask(0o077)
            try:
                agent.main(dict(req, op="cancel", host=host))
            finally:
                os.umask(old)
        processes[-1].wait(timeout=5)
        assert agent.summary(live)["state"] == "cancelled"
    finally:
        if processes[-1].poll() is None:
            os.killpg(processes[-1].pid, 15)


def test_checkpoint_options_and_history(tmp_path):
    for bad in [{"every": 0}, {"every": True}, {"batch": 8}, {"generations": 201}]:
        with pytest.raises(ValueError):
            server.parameters("resume", bad)
    opts = server.parameters("trial", dict(chunk=512, seed=0, target=20, generations=100,
                                           batch=2, every=7))
    cmd = server.preview("trial", server.DEFAULTS, 0, opts)
    assert "--checkpoint-every 7" in cmd and "--fitness-batch 2" in cmd
    agent.atomic(tmp_path / "job.json", dict(kind="trial", options=opts, checkpointing=True))
    agent.atomic(tmp_path / "exit.json", dict(code=75, ended=1))
    agent.atomic(tmp_path / "control.json", dict(every=5, batch=1, pause=True))
    agent.atomic(tmp_path / "trial.checkpoint.json", {"search": {"generation": 17}})
    job = agent.summary(tmp_path)
    agent.checkpoint_info(tmp_path, job)
    assert job["state"] == "paused" and job["resumable"] and not job["pausing"]
    assert job["checkpoint"]["generation"] == 17
    assert job["options"]["every"] == 5 and job["options"]["batch"] == 1


@pytest.mark.skipif(sys.platform != "linux", reason="uses file locks")
def test_resume_does_not_launch_on_worker(monkeypatch):
    host = server.DEFAULTS[0]
    name = "1234567890-00000000"
    folder = agent.ROOT / name
    folder.mkdir(parents=True)
    options = dict(chunk=512, seed=0, target=20, generations=10, batch=4, every=3)
    agent.atomic(folder / "job.json", dict(kind="trial", nodes=["a","b"], options=options,
                                          checkpointing=True, file="trial.json"))
    agent.atomic(folder / "exit.json", dict(code=0, ended=1))
    agent.atomic(folder / "trial.json", dict(status="done"))
    agent.atomic(folder / "control.json", dict(batch=4, every=3))
    agent.atomic(folder / "trial.checkpoint.json", {"search":{"generation":10}})
    req = dict(id=name, nodes=["a","b"], head="a", op="resume", options={"generations":10})
    with pytest.raises(ValueError, match="later"):
        agent.control_job(req, host)
    monkeypatch.setattr(agent, "start_locked", lambda req, host, args, resume: args)
    req["options"]["generations"] = 20
    cmd = agent.control_job(req, host)
    assert "--resume" in cmd and cmd[cmd.index("--generations")+1] == "20"
    with pytest.raises(ValueError):
        server.dispatch(dict(op="resume", id="p-"+name, confirm=host["ip"]))


@pytest.mark.skipif(sys.platform != "linux", reason="uses file locks")
def test_pause_and_tune_are_queued_without_signalling_workers(monkeypatch):
    name = "1234567890-abcdef00"
    folder = agent.ROOT / name
    folder.mkdir(parents=True)
    agent.atomic(folder / "job.json", dict(kind="grid", nodes=["head"], options={},
                                          checkpointing=True, file="summary.json"))
    agent.atomic(folder / "control.json", dict(batch=4, every=10))
    monkeypatch.setattr(agent, "running", lambda *_: True)
    req = dict(id=name, nodes=["head"], op="tune", options=dict(batch=2, every=4))
    agent.control_job(req, {})
    agent.control_job(dict(req, op="pause", options={}), {})
    assert json.loads((folder / "control.json").read_text()) == dict(batch=2, every=4, pause=True)
    with pytest.raises(ValueError, match="pausing"):
        agent.control_job(req, {})


def test_trial_dispatch_controls():
    options = dict(chunk=1024, target=20, seed=0, generations=1)
    cmd = server.preview("trial", server.DEFAULTS, 0, server.parameters("trial", options))
    assert "--no-verify-finalist" in cmd and "--scheduler legacy" in cmd and "--no-test" in cmd
    options.update(scheduler="adaptive", verify=True)
    cmd = server.preview("trial", server.DEFAULTS, 0, server.parameters("trial", options))
    assert "--verify-finalist" in cmd and "--scheduler adaptive" in cmd and "--no-test" in cmd
    for invalid in ({"scheduler": "bad"}, {"verify": "false"}):
        with pytest.raises(ValueError):
            server.parameters("trial", {**options, **invalid})


@pytest.mark.parametrize("kind", ["trial", "grid"])
def test_matching_stale_runtimes_cannot_launch_search(monkeypatch, kind):
    nodes = [dict(checkpointing=True, optimized=False, commit="same") for _ in server.DEFAULTS]
    monkeypatch.setattr(server, "cluster", lambda hosts: {"facts": nodes, "checks": {"revision": True}})
    with pytest.raises(ValueError, match="Scheduler and finalist verification"):
        server.require_cluster(server.DEFAULTS, kind)
    server.require_cluster(server.DEFAULTS, "check")
    for node in nodes:
        node["optimized"] = True
    server.require_cluster(server.DEFAULTS, kind)
