import math

import pytest

from evohybrid import contract


def test_locked_constants():
    assert contract.Q == 802_816
    assert contract.K == contract.V == 114_688
    assert contract.O == 802_816
    assert contract.ATTENTION_BLOCK == 1_835_008
    assert contract.GATE == contract.UP == contract.DOWN == 4_358_144
    assert contract.MLP_BLOCK == 13_074_432
    assert contract.LAYER == 14_909_440
    assert contract.TARGET_BLOCKS == 357_826_560
    assert contract.LM_HEAD == 136_134_656
    assert contract.WHOLE_MODEL == 493_961_216
    assert contract.TARGET_BLOCKS + contract.LM_HEAD == contract.WHOLE_MODEL


@pytest.mark.parametrize("reduction,whole,blocks,block_reduction", [
    (0.10, 444_565_094, 308_430_438, 0.13804487291273182),
    (0.20, 395_168_972, 259_034_316, 0.27608974582546364),
    (0.30, 345_772_851, 209_638_195, 0.4141346159435454),
    (0.40, 296_376_729, 160_242_073, 0.5521794888562772),
])
def test_budget_conversions(reduction, whole, blocks, block_reduction):
    assert contract.budget_whole(reduction) == whole
    assert contract.budget_blocks(reduction) == blocks
    assert contract.target_block_reduction(reduction) == pytest.approx(block_reduction, rel=0, abs=1e-12)
    lo, hi = contract.budget_band(reduction, 0.005)
    assert hi == whole
    assert lo == math.floor(whole - 0.005 * contract.WHOLE_MODEL)


def test_block_macs_match_dense():
    assert contract.block_macs("attention", "dense", 0) == contract.ATTENTION_BLOCK
    assert contract.block_macs("mlp", "dense", 0) == contract.MLP_BLOCK
    assert contract.attention_prune_macs(0) == contract.ATTENTION_BLOCK
    assert contract.attention_svd_macs(448) == contract.ATTENTION_BLOCK
    assert contract.mlp_prune_macs(0) == contract.MLP_BLOCK
    assert contract.mlp_svd_macs(0) == 0
    # At rank min(m, n) the factorized matmul is more expensive than the dense one.
    assert contract.mlp_svd_macs(896) > contract.MLP_BLOCK


@pytest.mark.parametrize("heads", [1, 2, 6, 12])
def test_attention_operator_pairing_is_exact(heads):
    prune = contract.attention_prune_macs(heads)
    rank = contract.rank_for_macs("attention", prune)
    assert rank == 448 - 32 * heads
    assert contract.attention_svd_macs(rank) == prune


def test_mlp_pairing_tolerance():
    for channels in (480, 960, 1440, 1920):
        prune = contract.mlp_prune_macs(channels)
        rank = contract.rank_for_macs("mlp", prune)
        assert abs(prune - contract.mlp_svd_macs(rank)) / contract.MLP_BLOCK <= 0.001


def test_whole_from_block_relations():
    assert contract.whole_from_block(0.50) == pytest.approx(
        0.5 * contract.TARGET_BLOCKS / contract.WHOLE_MODEL)
    assert contract.max_whole_reduction(0.75, 0.75) == pytest.approx(0.5433016020431856)
