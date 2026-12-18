import pytest

from docs.audit.probes.trial_scores import parent_scores
from evohybrid.checkpoints import decode


def test_rejected_child_is_never_used_for_parent_comparison():
    parent = [[1], [1]]
    key = decode(parent).key().hex()
    records = [{"accepted": False, "stages": [{"best": 0.5}]}]
    trial = dict(history=[1, 1], stage_records=records, best={"fitness": 1},
                 blocks=[{"name": name} for name in ("screen", "mid", "finalist")],
                 finalist_fitness_by_stage=dict(screen=2, mid=3, finalist=1.125))
    state = dict(history=[1, 1], records=records, parent=parent, stage=2,
                 caches=[{key: 2}, {"other": 0.5}, {key: 1}])
    scores = parent_scores(trial, {"search": state})
    assert scores["mid"]["search"] is None
    assert scores["screen"]["absolute_delta"] == 0
    assert scores["finalist"]["absolute_delta"] == 0.125
    state["parent"] = [[2], [1]]
    with pytest.raises(ValueError):
        parent_scores(trial, {"search": state})
