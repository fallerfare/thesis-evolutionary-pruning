"""Coordinator-only completion estimates. Never consume search randomness."""
from heapq import heapify, heapreplace


def plan(cost, remaining, count):
    """Choose the first count completion slots across arithmetic progressions."""
    heap = [(remaining.get(i, 0) + dt, i) for i, dt in cost.items()]
    heapify(heap)
    assigned = {}
    end = 0
    for _ in range(count):
        end, i = heap[0]
        assigned[i] = assigned.get(i, 0) + 1
        heapreplace(heap, (end + cost[i], i))
    return assigned, end


class Estimates:
    def __init__(self, alpha):
        if not 0 < alpha <= 1:
            raise ValueError("scheduler_alpha must be in (0, 1]")
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.samples = {}
        self.cold = set()

    def observe(self, worker, stage, seconds):
        key = worker, stage
        # The first forward may include GPU/kernel startup. Replace that
        # provisional estimate with the first warm observation before smoothing.
        if key not in self.samples:
            self.cold.add(key)
        elif key in self.cold:
            self.cold.remove(key)
            self.samples[key] = seconds
        old = self.samples.get(key, seconds)
        self.samples[key] = old + self.alpha * (seconds - old)

    def costs(self, workers, stage):
        # Transfer relative speed from screen until this stage has samples.
        screen = {i: self.samples.get((i, 0)) for i in workers}
        known = [x for x in screen.values() if x]
        default = sum(known) / len(known) if known else 1
        ratios = [self.samples[i, stage] / screen[i] for i in workers
                  if (i, stage) in self.samples and screen[i]]
        scale = sum(ratios) / len(ratios) if ratios else 1
        return {i: self.samples.get((i, stage), (screen[i] or default) * scale)
                for i in workers}


def summary(rows):
    batches, workers = {}, {}
    for row in rows:
        if row["status"] != "ok" or "makespan_s" not in row:
            continue
        key = row.get("session", 0), row["batch"]
        batches[key] = {k: row[k] for k in ("stage", "makespan_s", "estimated_s", "phase")}
        worker = workers.setdefault((key[0], row["worker"]), dict(
            session=key[0], worker=row["worker"], gpu=row["gpu"], busy_s=0, tasks=0,
            stages={}, finalists=[]))
        worker["busy_s"] += row["seconds"]
        worker["tasks"] += 1
        worker["stages"].setdefault(row["stage"], []).append(row["seconds"])
        if row["stage"] == 2:
            worker["finalists"].append([row["task_id"], row["phase"], row["fitness"]])
    for (session, _), w in workers.items():
        span = sum(b["makespan_s"] for (s, _), b in batches.items() if s == session)
        w["idle_s"] = max(0, span - w["busy_s"])
        w["stages"] = {k: sum(v)/len(v) for k, v in w["stages"].items()}
    return dict(workers=list(workers.values()), batches=list(batches.values()))


def calibration_samples(report, current):
    """Match check measurements by environment instead of transient actor index."""
    import math
    previous = report.get("backend") or {}
    if not current.get("workload") or previous.get("workload") != current["workload"]:
        return

    def identity(worker):
        gpu = worker.get("gpu", {})
        return (worker.get("host"), gpu.get("gpu_name"), gpu.get("cuda_runtime"),
                worker.get("versions"), worker.get("code"))

    for worker in current["workers"]:
        matches = [old["worker"] for old in previous.get("workers", [])
                   if identity(old) == identity(worker)]
        if len(matches) != 1:
            continue
        for candidate in report.get("candidates", []):
            if candidate["candidate"] != "uniform_fixed_rule":
                continue
            for row in candidate["rows"]:
                seconds = row["seconds"]
                if row["worker"] == matches[0] and math.isfinite(seconds) and seconds > 0:
                    yield worker["worker"], candidate["stage"] - 1, seconds


def legacy_makespan(costs, idle_order, count):
    """Simulate longest-idle dispatch, then dispatch to the next free actor."""
    times = [(0, rank, i) for rank, i in enumerate(idle_order)]
    heapify(times)
    end = 0
    for index in range(count):
        free, _, worker = times[0]
        finish = free + costs[worker]
        end = max(end, finish)
        heapreplace(times, (finish, len(times) + index, worker))
    return end
