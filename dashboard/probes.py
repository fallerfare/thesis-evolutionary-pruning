"""Run selected audit scripts in private working directories on the laptop."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = Path("docs/audit/probes")
CONFIG = Path("configs/qwen05_probe.json")
SLOPES = Path("docs/audit/chapter3/chapter3_remediation_2026-12-14")
# Historical evidence is never edited, and retired objectives stay read-only.
CATALOG = {}


def register(key, title, purpose, resource, *, db=False, archive=True, target=None):
    stem = "probe_" + key
    path = AUDIT / "out" / (stem + ".json")
    if key.startswith("28_"):
        path = AUDIT / (stem + ".json")
    if target:
        stem = "probe_mac_tolerance_slope"
        path = SLOPES / f"probe_slope_t{target:03}_v4.json"
    CATALOG[key] = {
        "key": key,
        "title": title,
        "purpose": purpose,
        "resource": resource,
        "db": db,
        "script": str((AUDIT / (stem + ".py")).as_posix()),
        "target": target,
        "archive": path.as_posix() if archive else None,
    }


register(
    "0_obs_identities",
    "OBS identities",
    "Check grouped compensation and the inverse update against direct solves.",
    "CPU",
    archive=False,
)
register(
    "19_cov_stability_256",
    "Calibration stability",
    "Check how covariance estimates change as the sample grows to 256 windows.",
    "GPU",
)
register(
    "26_calibration_window_length",
    "Calibration context",
    "Compare 128 × 512 with 32 × 2,048 covariance windows using equal token counts.",
    "GPU",
    db=True,
)
register(
    "22_operator_local_errors",
    "Operator reconstruction",
    "Inspect in-sample errors on covariance windows. Diagnostic only.",
    "CPU",
    db=True,
)
register(
    "23_svd_resolution",
    "SVD and pruning ladders",
    "Compare the actual projection MACs at corresponding rungs.",
    "CPU",
    db=True,
)
register(
    "24_attention_rung4",
    "Attention head removal",
    "Check retained head groups and local errors at rungs 2 and 4. Diagnostic only.",
    "CPU",
    db=True,
)
register(
    "28_mlp_group_granularity",
    "MLP group size",
    "Compare 8–128 channel groups at three layers. In-sample diagnostic only.",
    "CPU",
    db=True,
)
register(
    "15_fitness_reliability",
    "Screening reliability",
    "Check rank agreement as the fitness sample grows.",
    "GPU",
    db=True,
)
register(
    "18_near_tied",
    "Near-tied candidates",
    "Measure paired uncertainty for one-rung changes on the fitness split.",
    "GPU",
    db=True,
)
register(
    "17_runtime_scaling",
    "Evaluation cost",
    "Measure runtime at increasing token counts. The original extrapolation uses an older grid.",
    "GPU",
    db=True,
)
register(
    "29_gpu_batches",
    "GPU batch benchmark",
    "Compare Current (4/2/2), Moderate (6/3/3) and High (8/4/4) on the same 20% fitness workload. "
    "One warm-up and three timed replays per profile on one GPU.",
    "GPU",
    db=True,
    archive=False,
)
register(
    "20_cross_type_split",
    "Attention and MLP allocation",
    "Historical check of cross-type moves. Its local-error surrogate is retired.",
    "Archive",
)
register(
    "25_test_protocol",
    "Test context and coverage",
    "Compare archived evaluation protocols. Reproduction needs the retired split and two historical plans.",
    "Archive",
)
register(
    "27_production_2048_protocol",
    "Test window migration",
    "Historical v2 to v3 split comparison. The current database has no diagnostic split.",
    "Archive",
)
register(
    "statistics_365",
    "Paired uncertainty audit",
    "Recompute the archived window dependence and power audit using probes 18 and 25.",
    "CPU",
    archive=False,
)
for budget in (10, 20, 30):
    register(
        f"slope_{budget}",
        f"MAC tolerance at {budget}%",
        "Measure local fitness sensitivity to small cost differences before the grid.",
        "GPU",
        db=True,
        target=budget,
    )


def spec(key):
    if not isinstance(key, str) or key not in CATALOG:
        raise ValueError("Unknown probe.")
    return CATALOG[key]


def archive(key):
    info = spec(key)
    if not info["archive"]:
        raise ValueError("No archived output for this probe.")
    path = ROOT / info["archive"]
    return {"key": key, "source": info["archive"], "sha256": digest(path), "data": read_json(path), "archive": True}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    # Some historical probes wrote NaN for unavailable statistics.
    return json.loads(path.read_bytes(), parse_constant=lambda _: None)


def command(key, out):
    if spec(key)["resource"] == "Archive":
        raise ValueError("This probe needs a retired protocol. Open the archived output.")
    return ["python", "-u", str(Path(__file__).resolve()), key, "--out", str(out)]


def run(key, out):
    info = spec(key)
    command(key, out)
    runtime = Path.cwd()
    source = runtime / info["script"]
    # The LAN runtime bundle contains the model code but predates this diagnostic.
    if key == "29_gpu_batches":
        source = ROOT / info["script"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain"]):
        raise ValueError("Choose a clean runtime checkout in Settings.")
    if info["resource"] == "GPU":
        import torch

        if not torch.cuda.is_available():
            raise ValueError("This probe needs a CUDA GPU.")
    work = out / "work"
    (work / AUDIT / "out").mkdir(parents=True, exist_ok=False)
    (work / "configs").mkdir()
    shutil.copyfile(runtime / CONFIG, work / CONFIG)
    shutil.copyfile(runtime / "pyproject.toml", work / "pyproject.toml")
    script = work / info["script"]
    code = source.read_text(encoding="utf-8")
    record = {
        "key": key,
        "source": info["script"],
        "commit": commit,
        "sha256": digest(source),
        "config_sha256": digest(runtime / CONFIG),
        "python": sys.version.split()[0],
    }
    if key == "29_gpu_batches":
        record["script_origin"] = "dashboard"
    if info["db"]:
        from evohybrid.config import load_config

        db = Path(os.environ["EVOHYBRID_DB"]).resolve()
        manifest = read_json(db / "manifest.json")
        if manifest["build_hash"] != load_config(str(CONFIG)).build_hash:
            raise ValueError("Configured database and probe build differ.")
        if key.startswith(("22_", "24_")) and not (db / "block_errors.json").is_file():
            raise ValueError("The diagnostic block_errors.json is missing.")
        record.update(database=str(db), build_hash=manifest["build_hash"])
        # Preserve the audit source in Git. Redirect database paths in the private copy.
        for version in ("v2", "v3", "v4"):
            code = code.replace("qwen05_probe_" + version, "qwen05_probe_current")
        link = work / "outputs/databases/qwen05_probe_current"
        link.parent.mkdir(parents=True)
        link.symlink_to(db, target_is_directory=True)
    if key == "26_calibration_window_length":
        # The legacy script describes 128 windows but would now take all 256.
        assignment = 'cov512 = splits["cov"]'
        if code.count(assignment) != 1:
            raise ValueError("Check probe 26's sample definition before running this revision.")
        code = code.replace(assignment, assignment + "[:128]")
        record["sample"] = "First 128 covariance windows at 512 vs 32 at 2048, 65536 tokens each"
        print(record["sample"], flush=True)
    script.write_text(code, encoding="utf-8")
    record["executed_sha256"] = digest(script)
    args = [sys.executable, "-u", info["script"]]
    result = work / AUDIT / "out" / (script.stem + ".json")
    if key == "statistics_365":
        record["inputs"] = {}
        for other in ("18_near_tied", "25_test_protocol"):
            path = Path(spec(other)["archive"])
            shutil.copyfile(runtime / path, work / path)
            record["inputs"][str(path)] = digest(work / path)
        result = result.with_suffix(".txt")
    if key.startswith("28_"):
        result = script.with_suffix(".json")
    if info["target"]:
        args += ["--target", str(info["target"] / 100), "--out", str(result)]
    print(info["title"], "·", commit, flush=True)
    print("Source", info["script"], "· database", record.get("database", "unused"), flush=True)
    process = subprocess.run(
        args, cwd=work, check=True, text=True, stdout=subprocess.PIPE if key == "0_obs_identities" else None
    )
    if key == "0_obs_identities":
        log = process.stdout
        print(log, flush=True)
        if "RESULT: PASS" not in log:
            raise ValueError("The OBS identity test did not pass.")
        data = {"result": "PASS", "output": log}
    elif key == "statistics_365":
        data = {"output": result.read_text(encoding="utf-8")}
    else:
        data = read_json(result)
    record.update(data=data, status="done")
    (out / "probe.json").write_text(json.dumps(record, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=CATALOG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.key, args.out.resolve())
