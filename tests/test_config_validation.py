import copy

import pytest

from evohybrid.config import ConfigError, load_config


def _cfg():
    return load_config("configs/qwen05_probe.json")


def test_probe_config_loads():
    cfg = _cfg()
    assert cfg.raw["schema_version"] == 2
    assert cfg.build_hash and cfg.search_hash and cfg.eval_hash
    assert cfg.max_whole_reduction() == pytest.approx(0.5433016020431856)
    assert cfg.svd_ranks("attention")[1] == 416
    assert cfg.svd_ranks("mlp")[1] == 682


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
