"""Regression tests for audit C1: the MLP covariance space.

``layer_input`` (the ``q_proj`` input) and ``mlp_input`` (the
``post_attention_layernorm`` output, i.e. the ``gate_proj`` input) are both 896
wide, so whitening or scoring ``gate``/``up`` with the wrong one is silent: only
the traces reveal it (11.3 vs 368.1 on Qwen2.5-0.5B L00).
"""

from types import SimpleNamespace

import pytest
import torch

from evohybrid import contract
from evohybrid.adapters.base import BlockSpec
from evohybrid.database import build_attention_block, build_mlp_block, damped_hessian, whitened_svd_factors


def _spd(n: int, scale: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=g, dtype=torch.float64)
    return (a @ a.t() / n + torch.eye(n, dtype=torch.float64)) * scale


def _rng(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _dims(hidden: int, inter: int, q_heads: int = 2, head_dim: int | None = None):
    return contract.ModelDims(hidden=hidden, intermediate=inter, vocab=32, layers=2,
                              q_heads=q_heads, kv_heads=1,
                              head_dim=head_dim or hidden // q_heads)


def _mlp_layer(hidden: int, inter: int, seed: int):
    g = _rng(seed)
    return SimpleNamespace(mlp=SimpleNamespace(
        gate_proj=SimpleNamespace(weight=torch.randn(inter, hidden, generator=g)),
        up_proj=SimpleNamespace(weight=torch.randn(inter, hidden, generator=g)),
        down_proj=SimpleNamespace(weight=torch.randn(hidden, inter, generator=g)),
    ))


def _attention_layer(width: int, seed: int):
    g = _rng(seed)
    return SimpleNamespace(self_attn=SimpleNamespace(
        q_proj=SimpleNamespace(weight=torch.randn(width, width, generator=g),
                               bias=torch.randn(width, generator=g)),
        o_proj=SimpleNamespace(weight=torch.randn(width, width, generator=g)),
    ))


# ---------------------------------------------------------------------------
# gate/up must be whitened with the MLP input, not the attention input
# ---------------------------------------------------------------------------

def test_mlp_svd_factors_use_mlp_input_covariance():
    hidden, inter, damp = 32, 64, 0.01
    dims = _dims(hidden, inter)
    layer = _mlp_layer(hidden, inter, seed=0)
    block = BlockSpec("L00.mlp", "mlp", ("gate_proj", "up_proj", "down_proj"),
                      dims.mlp_block, layer=0)

    # Two distinct 896-wide-scale spaces, as measured on the real model.
    H_mlp = _spd(hidden, 368.0 / 896, seed=0)
    H_att = _spd(hidden, 11.3 / 896, seed=1)
    H_int = _spd(inter, 1.0, seed=2)
    cov = {"L00.mlp_input": H_mlp, "L00.layer_input": H_att, "L00.intermediate": H_int}

    cfg = SimpleNamespace(mlp_rungs=[0, 32], svd_ranks=lambda kind, dims=None: [32, 16])
    entries, tensors = build_mlp_block(block, layer, cov, cfg, torch.float32, damp, dims)

    rmax = 32
    for name in ("gate_proj", "up_proj"):
        W = getattr(layer.mlp, name).weight.detach().float()
        A, B = whitened_svd_factors(W, damped_hessian(H_mlp, damp))
        assert torch.allclose(tensors[f"svd.{name}.A"].float(), A[:, :rmax].float(), atol=1e-5)
        assert torch.allclose(tensors[f"svd.{name}.B"].float(), B[:rmax].float(), atol=1e-5)
        # ... and not the old attention-input factors.
        A_old, B_old = whitened_svd_factors(W, damped_hessian(H_att, damp))
        assert not torch.allclose(tensors[f"svd.{name}.A"].float(), A_old[:, :rmax].float(),
                                  atol=1e-5)
        assert not torch.allclose(tensors[f"svd.{name}.B"].float(), B_old[:rmax].float(),
                                  atol=1e-5)

    # down is fed by the intermediate space and must be unaffected.
    W = layer.mlp.down_proj.weight.detach().float()
    A, B = whitened_svd_factors(W, damped_hessian(H_int, damp))
    assert torch.allclose(tensors["svd.down_proj.A"].float(), A[:, :rmax].float(), atol=1e-5)

    # Whitened-SVD error must equal the discarded singular energy in the true
    # space.  The stored per-matrix error field was retired on 2026-12-13 along
    # with the analytic proxy; the identity is checked directly against the
    # stored factors, which is what the contract test has always been about.
    for name in ("gate_proj", "up_proj", "down_proj"):
        W = getattr(layer.mlp, name).weight.detach().double()
        Hd = damped_hessian(H_mlp if name != "down_proj" else H_int, damp).double()
        L = torch.linalg.cholesky(((Hd + Hd.t()) * 0.5))
        sigma = torch.linalg.svdvals(W @ L)
        discarded = float(sigma[16:].pow(2).sum() / sigma.pow(2).sum())
        A = tensors[f"svd.{name}.A"].double()
        B = tensors[f"svd.{name}.B"].double()
        residual = (W - A[:, :16] @ B[:16]) @ L
        observed = float(residual.pow(2).sum() / (W @ L).pow(2).sum())
        assert observed == pytest.approx(discarded, rel=1e-4, abs=1e-9), name


def test_mlp_builder_rejects_missing_mlp_input_covariance():
    """A covariance dict without ``mlp_input`` must not fall back to ``layer_input``."""
    hidden, inter = 32, 64
    dims = _dims(hidden, inter)
    layer = _mlp_layer(hidden, inter, seed=0)
    block = BlockSpec("L00.mlp", "mlp", ("gate_proj", "up_proj", "down_proj"),
                      dims.mlp_block, layer=0)
    cov = {"L00.layer_input": _spd(hidden, 1.0, 0), "L00.intermediate": _spd(inter, 1.0, 1)}
    cfg = SimpleNamespace(mlp_rungs=[0, 32], svd_ranks=lambda kind, dims=None: [32, 16])
    with pytest.raises(KeyError):
        build_mlp_block(block, layer, cov, cfg, torch.float32, 0.01, dims)


def test_attention_block_ignores_mlp_input_covariance():
    """Changing ``mlp_input`` must not move a single attention candidate."""
    width = 64
    dims = _dims(width, 64, q_heads=2, head_dim=32)
    layer = _attention_layer(width, seed=0)
    block = BlockSpec("L00.attention", "attention", ("q_proj", "o_proj"),
                      dims.attention_block, layer=0)
    H_lin, H_o, H_mlp = _spd(width, 1.0, 0), _spd(width, 2.0, 1), _spd(width, 3.0, 2)
    base = {"L00.layer_input": H_lin, "L00.o_input": H_o}
    cfg = SimpleNamespace(attention_rungs=[0], svd_ranks=lambda kind, dims=None: [0, 16])

    e1, t1 = build_attention_block(block, layer, {**base, "L00.mlp_input": H_mlp},
                                   cfg, torch.float32, 0.01, dims)
    e2, t2 = build_attention_block(block, layer, {**base, "L00.mlp_input": _spd(width, 4.0, 9)},
                                   cfg, torch.float32, 0.01, dims)
    assert [(e.operator, e.rung, e.actual_macs) for e in e1] == \
           [(e.operator, e.rung, e.actual_macs) for e in e2]
    for k in t1:
        assert torch.equal(t1[k], t2[k])


# ---------------------------------------------------------------------------
# Real checkpoint: the collected mlp_input covariance is the MLP input
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_collected_mlp_input_is_the_post_attention_norm_output():
    from evohybrid.adapters import qwen as qm
    from evohybrid.config import load_config

    cfg = load_config("configs/qwen05_smoke.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"],
                              cfg.model.get("revision"))
    except OSError as exc:  # checkpoint not cached and no network
        pytest.skip(f"checkpoint unavailable: {exc}")
    tokenizer = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    adapter = qm.Qwen2Adapter(model, cfg)

    ids = tokenizer("The quick brown fox jumps over the lazy dog. " * 64,
                    return_tensors="pt")["input_ids"][0][: 2 * 128].view(2, 128).long()
    cov = adapter.collect_covariances(ids, device=device)
    for layer in (0, 11, 23):
        H = cov[f"L{layer:02d}.mlp_input"]
        assert tuple(H.shape) == (896, 896)
        assert torch.isfinite(H).all()
        assert torch.allclose(H, H.t(), atol=1e-6 * float(H.abs().max()))
        d = torch.linalg.eigvalsh(H.double())
        assert float(d.min()) >= -1e-4 * float(d.max())

    # Reference: Gram of the post_attention_layernorm output.
    ref = {layer: torch.zeros(896, 896, dtype=torch.float64, device=device)
           for layer in adapter.layers}
    seen = {layer: 0 for layer in adapter.layers}
    handles = []

    def hook(layer):
        def fn(_m, _args, output):
            x = output.detach().reshape(-1, 896).double()
            ref[layer] += x.t() @ x
            seen[layer] += x.shape[0]
        return fn

    for layer in adapter.layers:
        handles.append(model.model.layers[layer].post_attention_layernorm
                       .register_forward_hook(hook(layer)))
    try:
        with torch.no_grad():
            model.model(input_ids=ids.to(device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    for layer in (0, 11, 23):
        got = cov[f"L{layer:02d}.mlp_input"].double()
        expected = ref[layer] / seen[layer]
        assert torch.allclose(got, expected.cpu(), atol=1e-6 * float(expected.abs().max())), layer

    # Traces: the audit measured tr H[q_in] = 11.30 and tr H[gate_in] = 368.11
    # for L00.  The new space must reproduce the latter, not the former.
    tr_mlp = float(cov["L00.mlp_input"].double().diagonal().sum())
    tr_att = float(cov["L00.layer_input"].double().diagonal().sum())
    assert 0.5 * 368.11 <= tr_mlp <= 2.0 * 368.11, tr_mlp
    assert tr_mlp / tr_att > 5.0, (tr_mlp, tr_att)
