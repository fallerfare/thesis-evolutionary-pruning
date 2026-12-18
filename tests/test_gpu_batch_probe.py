"""CPU checks for the workload replay. No model or real CUDA allocator required."""
import json
from types import SimpleNamespace

import pytest
import torch

from _fake_search import make_problem, make_stages
from docs.audit.probes import probe_29_gpu_batches as probe


@pytest.mark.parametrize("oom", [None, 6, 8])
def test_identical_profiles_and_independent_peaks(oom):
    resets, calls, saves = [], {}, []
    cuda = SimpleNamespace(
        synchronize=lambda: None, empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: resets.append(True),
        max_memory_allocated=lambda: len(resets) * 10**9,
        max_memory_reserved=lambda: len(resets) * 10**9 + 10**8,
    )

    def build(batch, chunk):
        assert chunk == batch * 256
        if batch == oom:
            raise torch.cuda.OutOfMemoryError()
        calls[batch] = []
        return make_stages(log=calls[batch])

    p = make_problem(layers=6)
    result = {"profiles": []}
    probe.benchmark(build, p, SimpleNamespace(set_dense=lambda: None), cuda, result,
                    lambda data: saves.append(json.dumps(data, allow_nan=False)))
    assert len(saves) == len(resets) == 3
    assert [len(stage) for stage in result["candidates"]] == [16, 4, 1]
    assert [r["peak_allocated_gb"] for r in result["profiles"]] == [1, 2, 3]
    expected = calls[4][-21:]
    for row in result["profiles"]:
        batch = row["windows"][0]
        assert row["windows"] == [batch, batch // 2, batch // 2]
        if batch == oom:
            assert row["status"] == "out of memory" and "median_s" not in row
        else:
            assert calls[batch][-84:] == expected * 4
            assert row["max_abs_kl_delta"] == 0
            assert len(row["samples"]) == 3
            assert row["median_s"] > 0


def test_paired_differences_and_speedup():
    def sample(t, first):
        return dict(seconds=t, stage_seconds=[t/3]*3, fitness=[first, 1.0])

    row = probe.summarize([sample(2, 0.1), sample(3, 0.2), sample(50, 0.3)],
                          [sample(6, 0.2)])
    assert row["speedup"] == 2
    assert row["max_abs_kl_delta"] == pytest.approx(0.1)
