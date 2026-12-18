"""Summarize a paired probe without publishing host addresses or internal paths."""
import json
from pathlib import Path
from statistics import mean, median
import sys


def summarize(root):
    runs = {}
    reference = None
    for label in "ABCD":
        data = json.loads((root / f"{label}.json").read_text())
        tasks = [json.loads(line) for line in (root / f"{label}.tasks.jsonl").read_text().splitlines()]
        if any(t["status"] != "ok" for t in tasks):
            raise ValueError(f"{label}: retry or failure in benchmark")
        identity = {k: data[k] for k in ("build_hash", "search_hash", "eval_hash", "target", "seed",
                                         "init_chromosome_key", "schedule_tokens", "survivors",
                                         "chunk_tokens", "calibration_checksums", "generations",
                                         "lambda", "versions", "checkpoint_settings")}
        identity["hardware"] = sorted(w["gpu"]["gpu_name"] for w in data["backend"]["workers"])
        if reference is not None and reference != identity:
            raise ValueError(f"{label}: unmatched benchmark inputs")
        reference = identity
        performance = data["backend"]["performance"]
        span = sum(b["makespan_s"] for b in performance["batches"])
        workers = {}
        for worker in performance["workers"]:
            workers[worker["gpu"]] = {
                "completed": worker["tasks"], "busy_s": worker["busy_s"],
                "utilization_within_batches": worker["busy_s"] / span,
                "stage_means_s": worker["stages"],
                "finalists": worker["finalists"]}
        generations = data["generation_s"]
        runs[label] = dict(policy=data["backend"]["settings"]["scheduler"],
                           verify=data["verify_finalist"], times=data["timings"],
                           generation_mean_s=mean(generations), generation_median_s=median(generations),
                           batches=performance["batches"], workers=workers,
                           peak_gib=max(t["peak_vram_gb"] for t in tasks),
                           calls=len(tasks), history=data["history"], fitness=data["fitness_comparison"],
                           allocation=[[r["block"], r["operator"], r["rung"]] for r in data["best"]["per_block"]],
                           whole_macs=data["best"]["whole_model_cost"],
                           decisions=[dict(accepted=r["accepted"], kept=[s["kept"] for s in r["stages"]])
                                      for r in data["stage_records"]])
    for run in runs.values():
        run["same_allocation_as_A"] = run["allocation"] == runs["A"]["allocation"]
        run["same_decisions_as_A"] = run["decisions"] == runs["A"]["decisions"]
        run["speedup_vs_A"] = runs["A"]["times"]["session_total_s"] / run["times"]["session_total_s"]
    return dict(inputs=reference, runs=runs)


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
