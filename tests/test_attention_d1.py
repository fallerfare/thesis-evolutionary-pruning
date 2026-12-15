"""D1 attention gates, runnable on any registered Qwen2.5 geometry.

Set ``EVOHYBRID_TEST_MODEL`` / ``EVOHYBRID_TEST_CONFIG`` to run the same gates on
another checkpoint (the default pair is the 0.5B smoke setup).  Every expected
quantity is derived from ``adapter.dims``; nothing here assumes 14 heads or 64
columns.

Tolerances are measured, not guessed (probe_d1_*, 2026-12-12, RTX 4060,
torch 2.15, transformers 5.23):

* Structural control: the same two code paths in float64 give bitwise-equal
  logits and a block output within 1e-15, so the head removal / ``o``-column
  zeroing identity is exact and any real gathering defect would show up here.
* bf16 rounding: with one head removed, 0 of 28,672 layer-0 block-output
  elements differ on a benign draw; the worst of 20 draws moves 279 elements by
  at most 6.1e-5 absolute on a 0.371-scale output (median: exactly 0).  The
  cause is the attention kernel's shape (11 vs 14 heads), not the projections:
  the q projection and an isolated o_proj with 896 zero-padded vs 704 kept
  columns are bitwise identical.
* Amplification: a single 1-ulp flip in the layer-0 block output becomes up to
  1.09 in the final logits after 23 layers, so an absolute 1e-5 gate on logits
  sits below the bf16 noise floor of the end-to-end comparison -- it can only
  pass for some inputs (measured 0-3 failures per 40 random draws).
* Negative controls: mis-routing every retained head to KV head 0 moves 99.9% of
  the block output by 7.1e-2..8.3e-2 (logits by 17-18); mis-routing a *single*
  head moves 19% of the block output.  The 1e-3 block-output bound is therefore
  16x above the rounding floor and >=70x below the smallest structural signal.

The input ids are seeded: the earlier version drew them unseeded, which is why
the same gate failed intermittently.
"""

import os

import pytest
import torch
from transformers import DynamicCache

from evohybrid.adapters import qwen as qm
from evohybrid.adapters.base import BlockEntry
from evohybrid.config import load_config

pytestmark = pytest.mark.slow

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = os.environ.get("EVOHYBRID_TEST_MODEL", "Qwen/Qwen2.5-0.5B")
CONFIG = os.environ.get("EVOHYBRID_TEST_CONFIG", "configs/qwen05_smoke.json")
IDS_SEED = 0

# Measured bounds, see the module docstring.
MAX_BLOCK_ABS_DIFF = 1e-3
MAX_LOGIT_ABS_DIFF = 4.0


class PayloadDB:
    def __init__(self, payload):
        self.payload_data = payload

    def payload(self, block, operator, rung):
        return self.payload_data


@pytest.fixture(scope="module")
def env():
    model = qm.load_model(MODEL_ID, DEVICE, "bfloat16")
    cfg = load_config(CONFIG)
    adapter = qm.Qwen2Adapter(model, cfg)
    g = torch.Generator(device=DEVICE).manual_seed(IDS_SEED)
    ids = torch.randint(0, 1000, (2, 16), generator=g, device=DEVICE)
    with torch.no_grad():
        dense = model(input_ids=ids, use_cache=False).logits.float()
    compressor = qm.Qwen2BlockCompressor(model, adapter)
    dense_entries = [BlockEntry(b.name, b.block_type, "dense", 0, b.dense_macs, b.dense_macs, {})
                     for b in adapter.blocks]
    return {"model": model, "adapter": adapter, "compressor": compressor, "ids": ids,
            "dense": dense, "dense_entries": dense_entries, "cfg": cfg}


def _block_output(env, ids, cache=None):
    """Layer-0 attention block output plus the logits, in one forward."""
    attn = env["model"].model.layers[0].self_attn      # after any compressor swap
    buf = {}

    def hook(_mod, _args, out):
        buf.setdefault("y", (out if torch.is_tensor(out) else out[0]).detach().float())

    handle = attn.register_forward_hook(hook)
    try:
        with torch.no_grad():
            if cache is None:
                logits = env["model"](input_ids=ids, use_cache=False).logits.float()
            else:
                logits = env["model"](input_ids=ids, use_cache=True,
                                      past_key_values=cache).logits.float()
    finally:
        handle.remove()
    return buf["y"], logits


def _payload(env, removed):
    model, adapter = env["model"], env["adapter"]
    dims, hd = adapter.dims, adapter.dims.head_dim
    attn = model.model.layers[0].self_attn
    kept = [h for h in range(dims.q_heads) if h not in removed]
    cols = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in kept]).to(DEVICE)
    return kept, {
        "heads": kept,
        "q_weight": attn.q_proj.weight.detach()[cols],
        "q_bias": attn.q_proj.bias.detach()[cols],
        "o_weight": attn.o_proj.weight.detach()[:, cols],
        "query_to_kv": [h // (dims.q_heads // dims.kv_heads) for h in kept],
    }


def _apply(env, removed, kept_payload):
    from evohybrid import contract

    adapter = env["adapter"]
    attn = env["model"].model.layers[0].self_attn
    idx = next(i for i, b in enumerate(adapter.blocks) if b.name == "L00.attention")
    entries = list(env["dense_entries"])
    entries[idx] = BlockEntry("L00.attention", "attention", "prune", 1,
                              contract.attention_prune_macs(len(removed), adapter.dims),
                              adapter.blocks[idx].dense_macs, {"heads_removed": len(removed)})
    env["compressor"].apply(entries, PayloadDB(kept_payload))
    return attn


def _each_kv_group_still_has_a_head(env, removed):
    dims = env["adapter"].dims
    group = dims.q_heads // dims.kv_heads
    kept = [h for h in range(dims.q_heads) if h not in removed]
    return {h // group for h in kept} == set(range(dims.kv_heads))


def test_dense_round_trip(env):
    env["compressor"].set_dense()
    with torch.no_grad():
        logits = env["model"](input_ids=env["ids"], use_cache=False).logits.float()
    assert torch.equal(logits, env["dense"])


@pytest.mark.parametrize("removed", [
    [3], [3, 10], [0, 1, 7, 8], [2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 7, 8],
])
def test_uneven_pruned_equivalence(env, removed):
    dims, hd = env["adapter"].dims, env["adapter"].dims.head_dim
    if not _each_kv_group_still_has_a_head(env, removed):
        pytest.skip("this removal leaves a KV group without a query head")
    kept, payload = _payload(env, removed)
    assert len(kept) == dims.q_heads - len(removed)
    # Dense-shaped reference: zero the removed heads' o columns.
    attn = env["model"].model.layers[0].self_attn
    orig = attn.o_proj.weight.detach().clone()
    env["compressor"].set_dense()
    with torch.no_grad():
        for h in removed:
            attn.o_proj.weight[:, h * hd:(h + 1) * hd] = 0
        ref_y, ref = _block_output(env, env["ids"])
        attn.o_proj.weight.copy_(orig)
    _apply(env, removed, payload)
    got_y, got = _block_output(env, env["ids"])
    # The claim is about the block: removing a head == zeroing its o columns.
    # Asserted there, where the rounding floor is 6.1e-5 and a wrong mapping
    # moves >=7.1e-2 (module docstring).
    block_diff = float((got_y - ref_y).abs().max())
    assert block_diff <= MAX_BLOCK_ABS_DIFF, f"layer-0 block output moved {block_diff:.3e}"
    # End-to-end: coarse only, because 23 further bf16 layers amplify a 1-ulp
    # block flip to ~1e0 in the logits.
    assert torch.allclose(got, ref, atol=MAX_LOGIT_ABS_DIFF, rtol=0)


def test_mapping_and_projection_integrity(env):
    from evohybrid import contract

    dims, hd = env["adapter"].dims, env["adapter"].dims.head_dim
    removed = [3, 10]
    kept, payload = _payload(env, removed)
    group = dims.q_heads // dims.kv_heads
    assert payload["query_to_kv"] == [h // group for h in kept]
    assert payload["q_weight"].shape[0] == payload["o_weight"].shape[1] == len(kept) * hd
    assert payload["q_bias"].shape[0] == len(kept) * hd
    # MACs recomputed from the executable shapes.
    q = payload["q_weight"].shape[0] * dims.hidden
    o = dims.hidden * payload["o_weight"].shape[1]
    k = v = dims.kv_heads * hd * dims.hidden
    assert q + o + k + v == contract.attention_prune_macs(len(removed), dims)


def test_kv_cache_equivalence(env):
    """Prefill + decode through the cache, against the zeroed-column reference.

    Measured 0/10 input draws at exactly 0.0 difference on every step, so the
    1e-4 bound is a real bound here (unlike the 16-token uneven gate, which hits
    the attention kernel's bf16 rounding regime -- see the module docstring).
    The block-output assertion is added for the same reason as there: it is the
    quantity the head-removal claim is about.
    """
    hd = env["adapter"].dims.head_dim
    removed = [3]
    kept, payload = _payload(env, removed)
    attn = env["model"].model.layers[0].self_attn
    orig = attn.o_proj.weight.detach().clone()
    env["compressor"].set_dense()
    with torch.no_grad():
        for h in removed:
            attn.o_proj.weight[:, h * hd:(h + 1) * hd] = 0
        ref_cache = DynamicCache()
        ry0, ref0 = _block_output(env, env["ids"][:, :8], cache=ref_cache)
        ry1, ref1 = _block_output(env, env["ids"][:, 8:9], cache=ref_cache)
        ry2, ref2 = _block_output(env, env["ids"][:, 9:10], cache=ref_cache)
        attn.o_proj.weight.copy_(orig)
    _apply(env, removed, payload)
    cache = DynamicCache()
    got0, logits0 = _block_output(env, env["ids"][:, :8], cache=cache)
    got1, logits1 = _block_output(env, env["ids"][:, 8:9], cache=cache)
    got2, logits2 = _block_output(env, env["ids"][:, 9:10], cache=cache)
    for got, ref in ((got0, ry0), (got1, ry1), (got2, ry2)):
        assert float((got - ref).abs().max()) <= MAX_BLOCK_ABS_DIFF
    for got, ref in ((logits0, ref0), (logits1, ref1), (logits2, ref2)):
        assert torch.allclose(got, ref, atol=1e-4, rtol=0)
