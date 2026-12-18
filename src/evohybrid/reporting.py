"""Report historical observations without inserting them into a new fitness cache."""
import argparse
import time


def arguments(parser):
    parser.add_argument("--calibration", help="Ray check JSON with matching workload and workers")
    parser.add_argument("--scheduler", choices=("legacy", "adaptive"), default=None)
    parser.add_argument("--verify-finalist", action=argparse.BooleanOptionalAction, default=True,
                        help="Independently replay the accepted allocation (default enabled)")


def report(payload, names, functions, entries, scores, verify, backend=None):
    from .fitness_backend import candidate_digest, entry_spec
    started = time.monotonic()
    candidate = candidate_digest(entry_spec(entries))
    payload["finalist_candidate"] = candidate
    rows = {}
    if backend is not None:
        backend.phase = "verification"
    try:
        for k, (name, fn, score) in enumerate(zip(names, functions, scores, strict=True)):
            replay = float(fn(entries)) if verify else None
            rows[name] = dict(search=score, verification=replay,
                              source="evaluated" if verify else "cached" if score is not None else "omitted",
                              absolute_delta=abs(score - replay) if verify and score is not None else None)
            if backend is not None:
                for phase, value in (("search", score), ("verification", replay)):
                    if value is None:
                        continue
                    match = next((task for task in reversed(backend.task_log)
                                  if task.get("candidate") == candidate and task["stage"] == k
                                  and task.get("phase") == phase and task.get("fitness") == value), None)
                    if match:
                        rows[name][phase + "_task"] = {field: match.get(field) for field in
                                                       ("session", "task_id", "host", "gpu", "batch_size")}
    finally:
        if backend is not None:
            backend.phase = "search"
    payload["verify_finalist"] = verify
    payload["fitness_comparison"] = rows
    payload["finalist_fitness_by_stage"] = {
        k: v["verification" if verify else "search"] for k, v in rows.items()}
    payload["verification_s"] = time.monotonic() - started if verify else 0
    print("Finalist observations", rows, flush=True)
