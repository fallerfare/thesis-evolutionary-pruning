import copy

import pytest

from evohybrid.config import ConfigError, load_config


def _cfg():
    return load_config("configs/qwen05_probe.json")


def test_probe_config_loads():
    cfg = _cfg()
    assert cfg.raw["schema_version"] == 2
    assert cfg.build_hash and cfg.search_hash and cfg.eval_hash
    # F6 (C61-C66): seven-step 10 % ladder, 30 % retention floor, envelope 50.57 %.
    assert cfg.max_whole_reduction() == pytest.approx(0.5056884142094266)
    assert cfg.svd_ranks("attention")[1] == 416
    assert cfg.svd_ranks("mlp")[1] == 682


def test_f6_ladder_invariants():
    """C61/C62/C63: one 10 % step, seven steps, never below 30 % retained (both models)."""
    for path, intermediate, step in (("configs/qwen05_probe.json", 4864, 480),
                                     ("configs/qwen15_probe.json", 8960, 896)):
        cfg = load_config(path)
        rungs = cfg.mlp_rungs
        assert len(rungs) == 8, f"{path}: expected 7 non-dense MLP rungs"
        assert all(b - a == step for a, b in zip(rungs, rungs[1:])), path
        assert intermediate - rungs[-1] >= 0.30 * intermediate
        # C64: the declared floor is the ladder's deepest kept width, not a second opinion.
        assert cfg.ladder["mlp_prune"]["min_kept_channels"] == intermediate - rungs[-1]


def test_f6_attention_floor_is_kv_heads():
    """C66: min_kept_heads = kv_heads, and the rung list reaches that floor."""
    for path in ("configs/qwen05_probe.json", "configs/qwen15_probe.json"):
        cfg = load_config(path)
        dims = cfg.dims
        assert dims is not None
        assert cfg.ladder["attention_prune"]["min_kept_heads"] == dims.kv_heads
        assert cfg.attention_rungs[-1] == dims.q_heads - dims.kv_heads
        assert all(b - a == 1 for a, b in zip(cfg.attention_rungs, cfg.attention_rungs[1:]))


def test_forty_percent_is_not_an_adopted_target():
    """C69: 40 % was dropped; the target set is 10/20/30 and has no conditional row."""
    for path in ("configs/qwen05_probe.json", "configs/qwen15_probe.json"):
        cfg = load_config(path)
        assert cfg.search["targets"] == [0.1, 0.2, 0.3]
        assert "conditional_targets" not in cfg.search


def test_remainder_rung_is_rejected():
    """C63: a non-uniform step makes the level swap cost MACs, so it is invalid."""
    raw = copy.deepcopy(_cfg().raw)
    raw["build"]["ladder"]["mlp_prune"]["rungs"] = [0, 480, 960, 1440, 1728]
    raw["build"]["ladder"]["mlp_prune"]["min_kept_channels"] = 4864 - 1728
    with pytest.raises(ConfigError, match="one step size"):
        load_config(raw)


def test_ladder_cannot_descend_below_the_retention_floor():
    """C62: the eighth step would keep 21 % of `intermediate`, so it is refused."""
    raw = copy.deepcopy(_cfg().raw)
    raw["build"]["ladder"]["mlp_prune"]["rungs"] = [480 * i for i in range(9)]   # 8 steps
    raw["build"]["ladder"]["mlp_prune"]["min_kept_channels"] = 4864 - 3840
    with pytest.raises(ConfigError, match="retention floor"):
        load_config(raw)


def test_declared_channel_floor_must_equal_the_ladder():
    """C64: the declared floor and the rung list are one fact."""
    raw = copy.deepcopy(_cfg().raw)
    raw["build"]["ladder"]["mlp_prune"]["min_kept_channels"] = 3072
    with pytest.raises(ConfigError, match="must equal intermediate minus"):
        load_config(raw)


def test_declared_attention_floor_must_equal_kv_heads():
    """C66: 4 kept heads at a 2-KV-head model is the asymmetry the rule removes."""
    raw = copy.deepcopy(_cfg().raw)
    raw["build"]["ladder"]["attention_prune"]["min_kept_heads"] = 4
    with pytest.raises(ConfigError, match="kv_heads"):
        load_config(raw)


def test_search_change_does_not_change_build_hash():
    cfg = _cfg()
    other = copy.deepcopy(cfg.raw)
    other["search"]["lambda"] = 8
    cfg2 = type(cfg)(other)
    assert cfg2.build_hash == cfg.build_hash
    assert cfg2.search_hash != cfg.search_hash


def test_build_change_changes_build_hash():
    cfg = _cfg()
    other = copy.deepcopy(cfg.raw)
    other["build"]["ladder"]["mlp_prune"]["rungs"][1] = 448
    cfg2 = type(cfg)(other)
    assert cfg2.build_hash != cfg.build_hash


def test_missing_mapping_is_rejected():
    raw = copy.deepcopy(_cfg().raw)
    del raw["build"]["ladder"]["attention_prune"]["mapping"]
    with pytest.raises(ConfigError, match="D1"):
        load_config(raw)


def test_unsupported_head_step_is_rejected():
    raw = copy.deepcopy(_cfg().raw)
    raw["build"]["ladder"]["attention_prune"]["head_step"] = 2
    with pytest.raises(ConfigError, match="head_step"):
        load_config(raw)


def test_target_above_envelope_is_rejected():
    raw = copy.deepcopy(_cfg().raw)
    raw["search"]["targets"] = [0.60]
    with pytest.raises(ConfigError, match="envelope"):
        load_config(raw)


def test_band_delta_range():
    raw = copy.deepcopy(_cfg().raw)
    raw["search"]["budget_band_delta"] = 0.05
    with pytest.raises(ConfigError, match="budget_band_delta"):
        load_config(raw)


def test_test_context_is_decoupled_from_the_calibration_context():
    """A 2,048-token test needs a 2,048-token *test split*, not a 2,048-token calibration."""
    raw = copy.deepcopy(_cfg().raw)
    raw["build"]["calibration"].pop("test_seq_len", None)   # pre-decoupling behaviour
    raw["evaluation"]["test"]["context_len"] = 2048
    with pytest.raises(ConfigError, match="test_seq_len"):
        load_config(raw)                                    # cap is still seq_len (512)

    raw["build"]["calibration"]["test_seq_len"] = 2048
    cfg = load_config(raw)
    assert cfg.evaluation["test"]["context_len"] == 2048
    # the stored test split is part of the build, so its length must change the hash.
    # Construct (not load) the key-less variant: it is intentionally invalid as a config,
    # because a 2,048-token context needs the 2,048-token split.
    without = copy.deepcopy(raw)
    without["build"]["calibration"].pop("test_seq_len")
    assert cfg.build_hash != type(cfg)(without).build_hash
