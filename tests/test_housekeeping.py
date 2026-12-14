"""Housekeeping bundle (V12, V19, E16, C57, B10): the arithmetic each fix claims.

Four of the five items are code, and each one is a property Chapter 3 states
wrongly or not at all, so each gets a test that fails on the old behaviour:

* V12 — KL and PPL are normalised by the same token count.
* V19 — the dense-vs-dense residual is named for what it is (`dense_roundoff`).
* E16 — elitism is strict with a 1e-12 margin: a tie (or a sub-margin gain) does
  not replace the parent, in both the flat and the staged search.
* C57 — `ladder.svd.min_rank` is a real floor on every solved SVD rank, and a
  floor above the SVD capacity is a configuration error.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from evohybrid import contract
from evohybrid.algorithm import evolve, evolve_staged
from evohybrid.config import ConfigError, load_config
from evohybrid.evaluate import evaluate_test

from test_staged_search import problem

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs" / "qwen05_smoke.json"
PROBE_CONFIG = ROOT / "configs" / "qwen05_probe.json"


# --------------------------------------------------------------------------- V12
class _Logits:
    def __init__(self, logits):
        self.logits = logits


class _StubModel(nn.Module):
    """Returns two fixed sets of logits, switched by the stub compressor."""

    def __init__(self, dense: torch.Tensor, compressed: torch.Tensor):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.dense, self.compressed = dense, compressed
        self.stub_compressing = False

    def forward(self, input_ids, use_cache=False):
        src = self.compressed if self.stub_compressing else self.dense
        return _Logits(src.expand(input_ids.shape[0], -1, -1).contiguous())


class _StubCompressor:
    def __init__(self, model: _StubModel):
        self.model = model

    def set_dense(self):
        self.model.stub_compressing = False

    def apply(self, entries, db):
        self.model.stub_compressing = True


def test_kl_and_ppl_are_normalised_by_the_same_token_count():
    """KL sums over the T-1 scored positions, exactly like PPL (V12)."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    dense = torch.randn(1, 4, 3, generator=gen)
    compressed = torch.randn(1, 4, 3, generator=gen)
    ids = torch.randint(0, 3, (2, 4), generator=gen)
    model = _StubModel(dense, compressed)
    out = evaluate_test(model, _StubCompressor(model), [], ids, db=None,
                        context_len=4, batch_size=2)

    lp_d = torch.log_softmax(dense.expand(2, 4, 3), dim=-1)
    lp_c = torch.log_softmax(compressed.expand(2, 4, 3), dim=-1)
    n_scored = 2 * 3  # two windows, T-1 next-token predictions each
    assert out["n_tokens"] == n_scored

    kl_scored = torch.nn.functional.kl_div(lp_c[:, :-1], lp_d[:, :-1],
                                           reduction="sum", log_target=True).item()
    assert out["kl"] == pytest.approx(kl_scored / n_scored, rel=1e-6, abs=1e-9)

    # the old normalisation (sum over all T positions, divide by T-1) is a
    # different number, so this test can fail
    kl_old = torch.nn.functional.kl_div(lp_c, lp_d, reduction="sum",
                                        log_target=True).item() / n_scored
    assert abs(out["kl"] - kl_old) > 1e-6

    ce = torch.nn.functional.cross_entropy(lp_c[:, :-1].reshape(-1, 3),
                                          ids[:, 1:].reshape(-1), reduction="sum").item()
    assert out["ppl"] == pytest.approx(np.exp(ce / n_scored), rel=1e-6)


def test_per_window_kl_and_nll_are_persisted_and_aggregate():
    """W2/G1.2: the paired estimator needs the per-window vectors."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    dense = torch.randn(1, 4, 5, generator=gen)
    compressed = torch.randn(1, 4, 5, generator=gen)
    ids = torch.randint(0, 5, (3, 4), generator=gen)
    model = _StubModel(dense, compressed)
    out = evaluate_test(model, _StubCompressor(model), [], ids, db=None,
                        context_len=4, batch_size=2)

    assert out["n_windows"] == 3
    assert len(out["window_kl"]) == len(out["window_nll"]) == \
        len(out["window_dense_nll"]) == len(out["window_tokens"]) == 3
    assert out["window_tokens"] == [3, 3, 3]
    assert sum(out["window_tokens"]) == out["n_tokens"]
    # equal windows: the mean of the per-window means is the aggregate
    assert sum(out["window_kl"]) / 3 == pytest.approx(out["kl"], rel=1e-6, abs=1e-9)
    assert sum(out["window_nll"]) / 3 == pytest.approx(np.log(out["ppl"]), rel=1e-6)
    assert sum(out["window_dense_nll"]) / 3 == pytest.approx(np.log(out["dense_ppl"]), rel=1e-6)




def test_chunked_kl_matches_a_single_reduction():
    """KL is summed in 256-position chunks; the number must not change."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    dense = torch.randn(1, 300, 4, generator=gen)
    compressed = torch.randn(1, 300, 4, generator=gen)
    ids = torch.randint(0, 4, (1, 300), generator=gen)
    model = _StubModel(dense, compressed)
    out = evaluate_test(model, _StubCompressor(model), [], ids, db=None,
                        context_len=300, batch_size=1)
    lp_d = torch.log_softmax(dense, dim=-1)
    lp_c = torch.log_softmax(compressed, dim=-1)
    token_kl = torch.nn.functional.kl_div(lp_c[:, :-1], lp_d[:, :-1],
                                          reduction="sum", log_target=True).item() / 299
    assert out["kl"] == pytest.approx(token_kl, rel=1e-6, abs=1e-9)
    assert len(out["window_kl"]) == 1

# --------------------------------------------------------------------------- E16
def test_elitism_keeps_the_parent_on_an_exact_tie():
    p = problem()
    initial = p.init_chromosome(rng=np.random.default_rng([0, 0x1F17]))
    res = evolve(p, lambda entries: 1.0, generations=6, lam=4, seed=0, initial=initial)
    assert res.best.rungs.tolist() == initial.rungs.tolist()
    assert res.best.ops.tolist() == initial.ops.tolist()
    assert set(res.history) == {1.0}


def test_elitism_ignores_a_gain_below_the_margin():
    """A child better by less than 1e-12 does not replace the parent (E16)."""
    p = problem()
    initial = p.init_chromosome(rng=np.random.default_rng([0, 0x1F17]))

    def fit(entries):
        return 1.0 + 1e-13 * float(sum(int(e.rung) for e in entries))

    flat = evolve(p, fit, generations=6, lam=4, seed=0, initial=initial)
    staged = evolve_staged(p, [fit], [], generations=6, lam=4, seed=0, initial=initial)
    for res in (flat, staged["result"]):
        assert res.best.rungs.tolist() == initial.rungs.tolist()
        assert res.best.ops.tolist() == initial.ops.tolist()


# --------------------------------------------------------------------------- C57
def test_min_rank_is_a_floor_on_every_solved_rank():
    cfg = load_config(PROBE_CONFIG)
    assert cfg.svd_min_rank == 8

    def solved(c):
        return {b: [int(r) for r in c.svd_ranks(b)[1:] if r is not None]
                for b in ("attention", "mlp")}

    base = solved(cfg)
    for block_type, ranks in base.items():
        assert all(r >= cfg.svd_min_rank for r in ranks)

    raised = copy.deepcopy(cfg.raw)
    raised["build"]["ladder"]["svd"]["min_rank"] = 200
    floored = solved(load_config(raised))
    for block_type in ("attention", "mlp"):
        assert all(r >= 200 for r in floored[block_type])
    # the floor binds only where the solved rank is below it: the deepest
    # attention rung at 0.5B solves to 64, rung 1 stays at 416
    assert min(floored["attention"]) == 200
    assert floored["attention"][0] == base["attention"][0] == 416
    assert min(base["attention"]) == 64


def test_min_rank_above_the_svd_capacity_is_a_config_error():
    raw = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    raw["build"]["ladder"]["svd"]["min_rank"] = 10 ** 6
    with pytest.raises(ConfigError) as exc:
        load_config(raw)
    assert "min_rank" in str(exc.value)
    assert contract.svd_max_rank("attention", contract.QWEN25_05B) == 448
    assert contract.svd_max_rank("mlp", contract.QWEN25_05B) == 756
