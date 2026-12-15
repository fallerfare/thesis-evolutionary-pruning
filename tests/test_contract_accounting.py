import math

import pytest

from evohybrid import contract

D05 = contract.QWEN25_05B
D15 = contract.QWEN25_15B


def test_0p5b_reference_constants():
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
def test_budget_conversions_0p5b(reduction, whole, blocks, block_reduction):
    assert contract.budget_whole(reduction, D05) == whole
    assert contract.budget_blocks(reduction, D05) == blocks
    assert contract.target_block_reduction(reduction, D05) == pytest.approx(block_reduction, rel=0, abs=1e-12)
    lo, hi = contract.budget_band(reduction, 0.005, D05)
    assert hi == whole
    assert lo == math.floor(whole - 0.005 * contract.WHOLE_MODEL)


@pytest.mark.parametrize("reduction,whole,blocks,block_reduction,band_lo", [
    (0.10, 1_389_212_467, 1_155_838_771, 0.11781212500258897, 1_381_494_619),
    (0.20, 1_234_855_526, 1_001_481_830, 0.23562425000517784, 1_227_137_678),
    (0.30, 1_080_498_585, 847_124_889, 0.3534363750077668, 1_072_780_737),
    (0.40, 926_141_644, 692_767_948, 0.4712485000103557, 918_423_796),
])
def test_budget_conversions_1p5b(reduction, whole, blocks, block_reduction, band_lo):
    """The same whole-model target is a different target-block cut on 1.5B.

    ``lm_head`` falls from 27.56% to 15.12% of the whole model, so the
    searchable blocks carry a larger share and the required block reduction is
    smaller.
    """
    assert contract.budget_whole(reduction, D15) == whole
    assert contract.budget_blocks(reduction, D15) == blocks
    assert contract.target_block_reduction(reduction, D15) == pytest.approx(block_reduction, rel=0, abs=1e-12)
    lo, hi = contract.budget_band(reduction, 0.005, D15)
    assert (lo, hi) == (band_lo, whole)
    assert D15.lm_head_share == pytest.approx(0.1511909310915807, abs=1e-12)
    assert D15.target_block_share == pytest.approx(0.8488090689084193, abs=1e-12)


@pytest.mark.parametrize("dims", [D05, D15], ids=["0.5b", "1.5b"])
def test_block_macs_match_dense(dims):
    assert contract.block_macs("attention", "dense", 0, dims) == dims.attention_block
    assert contract.block_macs("mlp", "dense", 0, dims) == dims.mlp_block
    assert contract.attention_prune_macs(0, dims) == dims.attention_block
    # Rank at which the two factorized matmuls cost the dense one.
    s = dims.q_heads * dims.head_dim
    full_rank = dims.hidden * s // (dims.hidden + s)
    assert contract.attention_svd_macs(full_rank, dims) == dims.attention_block
    assert contract.mlp_prune_macs(0, dims) == dims.mlp_block
    assert contract.mlp_svd_macs(0, dims) == 0
    # At full rank the factorized matmul is more expensive than the dense one.
    assert contract.mlp_svd_macs(min(dims.intermediate, dims.hidden), dims) > dims.mlp_block


@pytest.mark.parametrize("dims", [D05, D15], ids=["0.5b", "1.5b"])
def test_attention_operator_pairing_is_exact(dims):
    for heads in range(1, dims.q_heads):
        prune = contract.attention_prune_macs(heads, dims)
        rank = contract.rank_for_macs("attention", prune, dims)
        assert contract.attention_svd_macs(rank, dims) == prune


@pytest.mark.parametrize("dims", [D05, D15], ids=["0.5b", "1.5b"])
def test_mlp_pairing_tolerance(dims):
    for groups in (1, 2, 5, 10, 15):
        channels = groups * contract.MLP_GROUP
        if channels >= dims.intermediate:
            continue
        prune = contract.mlp_prune_macs(channels, dims)
        rank = contract.rank_for_macs("mlp", prune, dims)
        assert abs(prune - contract.mlp_svd_macs(rank, dims)) / dims.mlp_block <= 0.001


def test_whole_from_block_relations():
    assert contract.whole_from_block(0.50, D05) == pytest.approx(
        0.5 * contract.TARGET_BLOCKS / contract.WHOLE_MODEL)
    assert contract.whole_from_block(0.50, D15) == pytest.approx(0.42440453445420967)
    assert contract.max_whole_reduction(0.75, 0.75, D05) == pytest.approx(0.5433016020431856)
    assert contract.max_whole_reduction(0.75, 0.75, D15) == pytest.approx(0.6366068016813144)


@pytest.mark.parametrize("dims", [D05, D15], ids=["0.5b", "1.5b"])
def test_dims_round_trip(dims):
    assert contract.ModelDims.from_dict(dims.as_dict()) == dims
    assert dims.with_layers(3).layers == 3
    assert dims.with_layers(3).whole_model < dims.whole_model


def test_budget_requires_a_geometry():
    """No accounting function may silently fall back to one model."""
    with pytest.raises(TypeError):
        contract.budget_whole(0.20)          # type: ignore[call-arg]
    with pytest.raises(TypeError):
        contract.mlp_prune_macs(480)         # type: ignore[call-arg]
    with pytest.raises(TypeError):
        contract.rank_for_macs("mlp", 1)     # type: ignore[call-arg]
