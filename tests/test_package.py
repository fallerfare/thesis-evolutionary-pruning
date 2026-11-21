from evohybrid import algorithm


def test_level_grid_defaults():
    grid = algorithm.LevelGrid()
    assert grid.reduction(18) == 0.8999999999999999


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
    assert ladder[("prune", 18)].param == 10
    assert ladder[("svd", 18)].param == 5
