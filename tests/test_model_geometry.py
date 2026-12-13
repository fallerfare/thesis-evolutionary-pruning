"""Geometry is a build input, not a global constant.

These tests pin the behaviour that replaced the Qwen2.5-0.5B hard lock: dims
travel with the config, they are validated against a registry, and a ladder that
belongs to another model is refused rather than silently converted.
"""

import copy

import pytest

from evohybrid import contract
from evohybrid.config import Config, ConfigError, load_config, validate_config


def test_registered_geometries_pass():
    for model_id, dims in contract.KNOWN_DIMS.items():
        dims.validate_structural()
        dims.validate_for_model(model_id)


def test_unregistered_geometry_requires_opt_in():
    odd = contract.ModelDims(hidden=1024, intermediate=4096, vocab=32000, layers=12,
                             q_heads=16, kv_heads=4, head_dim=64)
    odd.validate_structural()
    with pytest.raises(ValueError, match="not registered"):
        odd.validate_for_model("someone/unknown-1B")
    odd.validate_for_model("someone/unknown-1B", allow_unknown=True)


def test_a_known_shape_under_another_name_is_accepted():
    """The accounting depends on the shape, not on the model id."""
    contract.QWEN25_15B.validate_for_model("some/fine-tune-of-qwen1.5b")
    contract.QWEN25_05B.validate_for_model("")


def test_registered_id_with_wrong_dims_is_rejected():
    with pytest.raises(ValueError, match="registered as"):
        contract.QWEN25_15B.validate_for_model("Qwen/Qwen2.5-0.5B")


def test_structural_invariants():
    with pytest.raises(ValueError, match="multiple of the MLP group"):
        contract.ModelDims(hidden=64, intermediate=100, vocab=32, layers=4, q_heads=4,
                           kv_heads=2, head_dim=16).validate_structural()
    with pytest.raises(ValueError, match="more query heads than KV heads"):
        contract.ModelDims(hidden=64, intermediate=64, vocab=32, layers=4, q_heads=4,
                           kv_heads=4, head_dim=16).validate_structural()
    with pytest.raises(ValueError, match="multiple of"):
        contract.ModelDims(hidden=64, intermediate=64, vocab=32, layers=4, q_heads=6,
                           kv_heads=4, head_dim=16).validate_structural()


def test_1p5b_config_loads_with_its_own_ladder():
    cfg = load_config("configs/qwen15_probe.json")
    assert cfg.dims == contract.QWEN25_15B
    assert cfg.svd_ranks("mlp")[1] == 1180          # 896 channels removed (10 % step, C61)
    assert cfg.svd_ranks("attention")[1] == 704
    assert cfg.max_whole_reduction() == pytest.approx(0.5955929180996051, abs=1e-9)


def test_a_0p5b_ladder_cannot_be_reused_on_the_1p5b_geometry():
    """A ladder spaced for 4864 channels is not a 1.5B ladder.

    It is structurally legal on 8960 channels, so nothing catches it at the rung
    level -- but it covers far less of the MLP block and the configuration's own
    targets become unreachable.
    """
    raw = copy.deepcopy(load_config("configs/qwen15_probe.json").raw)
    raw["build"]["ladder"]["mlp_prune"]["rungs"] = [0, 480, 960, 1440]
    raw["build"]["ladder"]["mlp_prune"]["min_kept_channels"] = 8960 - 1440
    with pytest.raises(ConfigError, match="exceeds the ladder envelope"):
        validate_config(Config(raw, dims=contract.QWEN25_15B))

    # A uniform ladder that descends below the 30 % retention floor is refused on its
    # own terms (C62), even when its declared floor agrees with it (C64).
    raw["build"]["ladder"]["mlp_prune"]["rungs"] = [2048 * i for i in range(5)]   # keeps 768
    raw["build"]["ladder"]["mlp_prune"]["min_kept_channels"] = 8960 - 8192
    with pytest.raises(ConfigError, match="retention floor"):
        validate_config(Config(raw, dims=contract.QWEN25_15B))


def test_config_dims_must_match_the_model_id():
    raw = copy.deepcopy(load_config("configs/qwen15_probe.json").raw)
    raw["model"]["id"] = "Qwen/Qwen2.5-0.5B"       # 1.5B dims under the 0.5B id
    with pytest.raises(ConfigError, match="registered as"):
        validate_config(Config(raw))


def test_build_hash_covers_the_geometry():
    raw = copy.deepcopy(load_config("configs/qwen15_probe.json").raw)
    base = Config(copy.deepcopy(raw)).build_hash
    raw["model"]["dims"]["q_heads"] = 16
    assert Config(copy.deepcopy(raw)).build_hash != base


def test_both_configs_report_their_own_budget_conversion():
    d05 = load_config("configs/qwen05_probe.json")
    d15 = load_config("configs/qwen15_probe.json")
    assert d05.dims.lm_head_share == pytest.approx(0.2756, abs=1e-4)
    assert d15.dims.lm_head_share == pytest.approx(0.1512, abs=1e-4)
    # Same whole-model target, different block-level requirement.
    assert (1 - contract.budget_blocks(0.20, d05.dims) / d05.dims.target_blocks_macs
            == pytest.approx(0.27608974582546364, abs=1e-12))
    assert (1 - contract.budget_blocks(0.20, d15.dims) / d15.dims.target_blocks_macs
            == pytest.approx(0.23562425000517784, abs=1e-12))


def test_search_problem_refuses_to_guess_the_geometry():
    from evohybrid.algorithm import SearchProblem

    with pytest.raises(ValueError, match="needs the model geometry"):
        SearchProblem([], object(), 0.20, 0.005)


def test_partial_layer_builds_are_refused():
    raw = copy.deepcopy(load_config("configs/qwen05_smoke.json").raw)
    raw["build"]["layers"] = [0, 1]
    with pytest.raises(ConfigError, match="partial build"):
        validate_config(Config(raw))
