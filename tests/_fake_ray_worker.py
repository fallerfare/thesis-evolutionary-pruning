"""Builder for Ray-backend tests: a CPU worker around the synthetic fitness.

Failure injection (``spec["fake"]["fail"]``) lets the tests kill, hang or break
one worker after a given number of tasks, to check retries, timeouts and the
safe abort without a GPU cluster.
"""

from __future__ import annotations

import os
import time

from _fake_search import FakeDB, stage_value

from evohybrid.ray_backend import WorkerState


class _Stage:
    def __init__(self, stage, counter, fail, index):
        self.stage, self.counter, self.fail, self.index = stage, counter, fail, index
        self.n_calls = 0

    def __call__(self, entries):
        self.n_calls += 1
        self.counter[0] += 1
        f = self.fail
        if f and f.get("worker") in (self.index, "all") and self.counter[0] > int(f.get("after", 0)):
            mode = f.get("mode")
            if mode == "die":
                os._exit(1)
            if mode == "hang":
                time.sleep(3600)
            if mode == "raise":
                raise RuntimeError(f"injected failure on worker {self.index}")
        if f and f.get("delay_worker") == self.index:
            time.sleep(float(f.get("delay_s", 0.05)))
        return stage_value(self.stage, entries)


def build_fake_worker(spec: dict) -> WorkerState:
    fake = spec.get("fake") or {}
    index = int(spec.get("worker_index", 0))
    counter = [0]
    fns = [_Stage(k, counter, fake.get("fail"), index) for k in range(int(fake.get("n_stages", 3)))]
    build_hash = fake.get("build_hash", "fake-build")
    if fake.get("bad_hash_worker") == index:
        build_hash = "something-else"
    return WorkerState(fns=fns, db=FakeDB(int(fake.get("layers", 2))), build_hash=build_hash,
                       signature={"fake": True}, dense_roundoff=0.0,
                       info={"fake": True},
                       test_fn=lambda entries, **kw: {"kl": stage_value(9, entries), **kw})
