"""MAC accounting (contract rule 4). Expected numbers are the ones in section 0 of the
implementation plan and in AGENTS.md, for Qwen2.5-0.5B."""

import pytest
import torch.nn as nn

from evohybrid import macs
from evohybrid.adapters import adapter_for


@pytest.fixture
def a(real_config):
    return adapter_for(real_config)


def test_per_linear_numbers_from_the_contract(a):
    s = a.linear_shapes()
    assert macs.linear_macs(*s["q"]) == 802_816
    assert macs.linear_macs(*s["k"]) == macs.linear_macs(*s["v"]) == 114_688
    assert macs.linear_macs(*s["o"]) == 802_816
    assert macs.linear_macs(*s["gate"]) == macs.linear_macs(*s["up"]) == macs.linear_macs(*s["down"]) == 4_358_144


def test_section0_table(a):
    assert macs.attention_block_macs(a) == 1_835_008
    assert macs.compressible_block_macs(a, "attn") == 1_605_632
    assert macs.attention_block_macs(a) - macs.compressible_block_macs(a, "attn") == 229_376
    assert macs.mlp_block_macs(a) == 13_074_432
    assert macs.attention_block_macs(a) + macs.mlp_block_macs(a) == 14_909_440
    assert macs.whole_model_macs(a, include_lm_head=False) == 357_826_560
    assert macs.lm_head_macs(a) == 136_134_656
    assert macs.whole_model_macs(a, include_lm_head=True) == 493_961_216
    assert macs.compressible_macs(a) == 352_321_536


@pytest.mark.parametrize("target, with_head, without_head", [
    (0.10, 0.140, 0.102), (0.20, 0.280, 0.203), (0.30, 0.421, 0.305), (0.40, 0.561, 0.406)])
def test_required_cut_table(a, target, with_head, without_head):
    assert macs.required_compressible_cut(a, target, include_lm_head=True) == pytest.approx(with_head, abs=5e-4)
    assert macs.required_compressible_cut(a, target, include_lm_head=False) == pytest.approx(without_head, abs=5e-4)


def test_one_head_is_6_25_percent_of_the_attention_block(a):
    dense = macs.attention_block_macs(a)
    one = dense - macs.attention_block_macs(a, heads_removed=1)
    assert one == 114_688 == 2 * 64 * 896
    assert one / dense == pytest.approx(0.0625)
    # every head costs the same; k/v stay even with all heads removed
    assert macs.attention_block_macs(a, heads_removed=14) == 229_376


def test_mlp_group_of_32_channels(a):
    dense = macs.mlp_block_macs(a)
    assert dense - macs.mlp_block_macs(a, channels_removed=32) == 86_016
    assert a.intermediate // 32 == 152
    # pruning credits gate, up and down: 480 channels (15 groups) is 9.87% of the block
    assert 1 - macs.mlp_block_macs(a, channels_removed=480) / dense == pytest.approx(480 / 4864)
    assert 480 / 4864 == pytest.approx(0.0987, abs=1e-4)


def test_svd_costs(a):
    assert macs.svd_macs(896, 896, 100) == 100 * 1792
    assert macs.attention_block_macs(a, q_rank=100, o_rank=50) == 150 * 1792 + 229_376
    # one int -> same rank for gate, up and down
    assert macs.mlp_block_macs(a, ranks=200) == 3 * 200 * (4864 + 896)
    assert macs.mlp_block_macs(a, ranks={"gate": 10, "up": 20, "down": 30}) == 60 * (4864 + 896)
    # the contract's rank formula r = int((1 - f) m n / (m + n)) never exceeds the MAC fraction
    for f in (0.1, 0.3, 0.5, 0.9):
        r = int((1 - f) * 896 * 4864 / (896 + 4864))
        assert macs.svd_macs(4864, 896, r) <= (1 - f) * 4864 * 896


def test_invalid_inputs_raise(a):
    with pytest.raises(ValueError):
        macs.svd_macs(10, 20, 11)
    with pytest.raises(ValueError):
        macs.attention_block_macs(a, heads_removed=15)
    with pytest.raises(ValueError):
        macs.attention_block_macs(a, heads_removed=1, q_rank=10)
    with pytest.raises(ValueError):
        macs.mlp_block_macs(a, channels_removed=32, ranks=10)
    with pytest.raises(KeyError):
        macs.mlp_block_macs(a, ranks={"gate": 10})
    with pytest.raises(KeyError):
        macs.whole_model_macs(a, {"L24.mlp": 0})
    with pytest.raises(ValueError):
        macs.budget_macs(a, 1.0)


def test_whole_model_with_compressed_blocks(a):
    names = macs.block_names(a)
    assert len(names) == 48 and names[:3] == ["L0.attn", "L0.mlp", "L1.attn"]
    alloc = {"L0.attn": macs.attention_block_macs(a, heads_removed=2),
             "L5.mlp": macs.mlp_block_macs(a, channels_removed=480)}
    saved = 2 * 114_688 + 480 * 3 * 896
    assert macs.whole_model_macs(a, alloc) == 493_961_216 - saved
    assert macs.whole_model_macs(a, alloc, include_lm_head=False) == 357_826_560 - saved


def test_budget_is_never_above_target(a):
    for target in (0.1, 0.2, 0.3, 0.4):
        for head in (True, False):
            base = macs.whole_model_macs(a, include_lm_head=head)
            b = macs.budget_macs(a, target, include_lm_head=head)
            assert b <= base * (1 - target) < b + 1
            assert macs.reduction(b, base) >= target - 1e-12


def test_dense_total_equals_every_linear_in_a_real_model(tiny_model):
    """The accounting covers exactly the model's nn.Linear layers (embedding excluded)."""
    a = adapter_for(tiny_model)
    total = sum(m.in_features * m.out_features for m in tiny_model.modules() if isinstance(m, nn.Linear))
    assert macs.whole_model_macs(a, include_lm_head=True) == total
    head = tiny_model.lm_head
    assert macs.whole_model_macs(a, include_lm_head=False) == total - head.in_features * head.out_features
