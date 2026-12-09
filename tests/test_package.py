import pytest

from evohybrid import algorithm


def test_level_grid_defaults():
    grid = algorithm.LevelGrid()
    assert grid.reduction(18) == pytest.approx(0.90)


def test_module_ladder_budget_entries():
    spec = algorithm.ModuleSpec(
        name="L0.down_proj",
        block_type="mlp",
        d_out=64,
        d_in=128,
        allowed_ops=("prune", "svd"),
        default_op="prune",
    )
    ladder = algorithm.build_module_ladder(spec, algorithm.LevelGrid())

    assert ladder[("dense", 0)].param == 128
    # prune 90%: remove round(0.9 * 128) = round(115.2) = 115 columns, keep 13
    assert ladder[("prune", 18)].param == 13
    # svd 90%: r = floor(0.1 * 64 * 128 / (64 + 128)) = floor(4.27) = 4
    assert ladder[("svd", 18)].param == 4
