"""Atomic generation checkpoints for staged trials and grid cells."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def arguments(parser):
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--fitness-batch", type=int, choices=(1, 2, 4),
                        help="Screen windows per forward, half as many on streamed stages (minimum 1)")
    parser.add_argument("--control", type=Path, help="Dashboard control file")


def database_id(db):
    manifest = Path(db.path) / "manifest.json"
    return [db.build_hash, hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None]


def read_control(path):
    return json.loads(path.read_text()) if path and path.exists() else {}


def settings(args, cfg):
    control = read_control(args.control)
    every = args.checkpoint_every
    if every is None:
        every = cfg.runtime.get("checkpoint_every", 10)
    every = control.get("every", every)
    batch = control.get("batch", args.fitness_batch or cfg.search["fitness"]["batch_size"])
    if type(every) is not int or every < 1 or type(batch) is not int or batch not in (1, 2, 4):
        raise ValueError("Invalid checkpoint interval or fitness batch size")
    return every, batch, control.get("pause") is True


def chromosome(ch):
    return [ch.rungs.tolist(), ch.ops.tolist()]


def decode(values):
    from .algorithm import Chromosome
    return Chromosome(np.array(values[0], dtype=np.int64), np.array(values[1], dtype=np.int8))


class Pause(SystemExit):
    def __init__(self):
        print("Paused safely. Resume from Run history.", flush=True)
        super().__init__(75)


class Checkpoint:
    def __init__(self, path, identity, args, cfg, backend=None):
        self.path = Path(path)
        self.args, self.cfg, self.backend = args, cfg, backend
        self.identity = json.loads(json.dumps(identity))
        self.saved = None
        self.elapsed = 0
        self.changes = []
        self.write_s = 0.0
        self.session = 0
        if args.resume and self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf8"))
            if data["version"] != 1 or data["identity"] != self.identity:
                raise ValueError("Incompatible checkpoint. Check revision, database and search settings.")
            self.saved = data["search"]
            self.initial = data["initial"]
            self.elapsed = data["seconds"]
            self.changes = data["changes"]
            self.session = data["session"] + 1
            if backend is not None:
                backend.task_log.extend(data["tasks"])
        if backend is not None:
            backend.session = self.session
        self.started = time.monotonic()

    def start(self, make_initial):
        if self.saved is None:
            ch, meta = make_initial()
            self.initial = [chromosome(ch), meta]
            return ch, meta
        return decode(self.initial[0]), self.initial[1]

    def seconds(self):
        return self.elapsed + time.monotonic() - self.started

    def restore(self, problem, generations, rng):
        data = self.saved
        parent = decode(data["parent"])
        gen = data["generation"]
        caches = [{bytes.fromhex(k): v for k, v in stage.items()} for stage in data["caches"]]
        if (not 0 <= gen <= generations or len(data["history"]) != gen + 1
                or len(data["records"]) != gen or not problem.feasible(parent)
                or caches[data["stage"]].get(parent.key()) != data["history"][-1]):
            raise ValueError("Invalid checkpoint or requested generation total")
        rng.bit_generator.state = data["rng"]
        problem.last_repair_moves = data["repairs"]
        problem.last_rho = data["rho"]
        if data["uniform_initial"] is not None:
            problem.last_initial = decode(data["uniform_initial"])
        print(f"Restored generation {gen} from {self.path.name}", flush=True)
        return (gen, parent, caches, data["history"], data["records"],
                data["mutation_counts"], data["eval_seconds"], data["stale"])

    def boundary(self, problem, gen, parent, stage, history, records, rng, caches,
                 mutation_counts, eval_seconds, stale, final):
        every, batch, pause = settings(self.args, self.cfg)
        options = {"batch": batch, "every": every}
        changed = not self.changes or self.changes[-1]["options"] != options
        if changed:
            self.changes.append({"after_generation": gen, "options": options})
        if changed or pause or final or gen % every == 0:
            started = time.monotonic()
            state = dict(generation=gen, parent=chromosome(parent), stage=stage,
                         history=history, records=records, rng=rng.bit_generator.state,
                         caches=[{k.hex(): v for k, v in stage_cache.items()} for stage_cache in caches],
                         mutation_counts=mutation_counts, eval_seconds=eval_seconds, stale=stale,
                         repairs=problem.last_repair_moves, rho=problem.last_rho,
                         uniform_initial=(chromosome(problem.last_initial)
                                          if problem.last_initial is not None else None))
            tasks = self.backend.task_log if self.backend is not None else []
            for row in tasks:
                row.setdefault("session", self.session)
            atomic(self.path, dict(version=1, identity=self.identity, initial=self.initial,
                                   search=state, seconds=self.seconds(), changes=self.changes,
                                   session=self.session, tasks=tasks))
            self.write_s += time.monotonic() - started
            print(f"Checkpoint saved at generation {gen} ({self.path.name})", flush=True)
        if pause:
            raise Pause()
        if self.backend is not None and not final:
            self.backend.set_fitness_batch(batch)
