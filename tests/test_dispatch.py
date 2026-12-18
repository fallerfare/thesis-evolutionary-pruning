import pytest

from evohybrid.dispatch import Estimates, plan
from evohybrid.reporting import report
from evohybrid.ray_backend import ray_settings


@pytest.mark.parametrize("costs,count,want", [
    ([19.21, 36.17], 1, {0: 1}),
    ([9.44, 17.3], 4, {0: 3, 1: 1}),
    ([1, 5], 4, {0: 4}),
    ([1, 1, 1], 6, {0: 2, 1: 2, 2: 2}),
    ([1], 3, {0: 3}),
])
def test_plan(costs, count, want):
    assert plan(dict(enumerate(costs)), {}, count)[0] == want


def test_estimates():
    est = Estimates(0.25)
    est.observe(0, 0, 1)
    est.observe(1, 0, 2)
    est.observe(0, 2, 20)
    assert est.costs([0, 1], 2) == {0: 20, 1: 40}
    est.observe(1, 2, 32)
    assert est.costs([0, 1], 2)[1] == 32
    est.observe(1, 2, 20)
    est.observe(1, 2, 24)
    assert est.costs([0, 1], 2)[1] == 21
    est.reset()
    assert not est.samples
    with pytest.raises(ValueError):
        ray_settings(None, scheduler="typo")


def test_verification_is_independent():
    calls = []
    payload = {}
    names = ["screen", "mid", "finalist"]
    for verify in (False, True):
        report(payload, names, [lambda x: calls.append(x) or 3.] * 3,
               [], [1., None, 2.], verify)
        assert len(calls) == 3 * verify
        rows = payload["fitness_comparison"]
        assert rows["finalist"]["search"] == 2.
        assert rows["mid"]["source"] == ("evaluated" if verify else "omitted")
        assert rows["finalist"]["absolute_delta"] == (1. if verify else None)


def test_import_matches_host_and_workload():
    from evohybrid.dispatch import calibration_samples

    old = dict(worker=0, host="desktop", gpu={"gpu_name": "4060"}, versions={"torch": "v"})
    workload = dict(fitness_batch=4, chunk_tokens=1024)
    data = dict(backend=dict(workload=workload, workers=[old]), candidates=[
        dict(candidate="uniform_fixed_rule", stage=2, rows=[dict(worker=0, seconds=9.4)])])
    current = dict(workload=workload, workers=[dict(old, worker=1)])
    assert list(calibration_samples(data, current)) == [(1, 1, 9.4)]
    current["workload"] = dict(workload, fitness_batch=2)
    assert not list(calibration_samples(data, current))
    current["workload"] = workload
    current["workers"][0]["host"] = "laptop"
    assert not list(calibration_samples(data, current))
