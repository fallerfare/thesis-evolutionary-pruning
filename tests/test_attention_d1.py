import pytest
import torch
from transformers import DynamicCache

from evohybrid import contract
from evohybrid.adapters import qwen as qm
from evohybrid.adapters.base import BlockEntry
from evohybrid.config import load_config

pytestmark = pytest.mark.slow

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "Qwen/Qwen2.5-0.5B"


class PayloadDB:
    def __init__(self, payload):
        self.payload_data = payload

    def payload(self, block, operator, rung):
        return self.payload_data


@pytest.fixture(scope="module")
def env():
    model = qm.load_model(MODEL_ID, DEVICE, "bfloat16")
    cfg = load_config("configs/qwen05_smoke.json")
    adapter = qm.Qwen2Adapter(model, cfg)
    ids = torch.randint(0, 1000, (2, 16), device=DEVICE)
    with torch.no_grad():
        dense = model(input_ids=ids, use_cache=False).logits.float()
    compressor = qm.Qwen2BlockCompressor(model, adapter)
    dense_entries = [BlockEntry(b.name, b.block_type, "dense", 0, b.dense_macs, b.dense_macs, {})
                     for b in adapter.blocks]
    return {"model": model, "adapter": adapter, "compressor": compressor, "ids": ids,
            "dense": dense, "dense_entries": dense_entries, "cfg": cfg}


def _payload(env, removed):
    model, adapter = env["model"], env["adapter"]
    attn = model.model.layers[0].self_attn
    kept = [h for h in range(adapter.dims.q_heads) if h not in removed]
    cols = torch.cat([torch.arange(h * adapter.dims.head_dim, (h + 1) * adapter.dims.head_dim)
                      for h in kept]).to(DEVICE)
    return kept, {
        "heads": kept,
        "q_weight": attn.q_proj.weight.detach()[cols],
        "q_bias": attn.q_proj.bias.detach()[cols],
        "o_weight": attn.o_proj.weight.detach()[:, cols],
        "query_to_kv": [h // (adapter.dims.q_heads // adapter.dims.kv_heads) for h in kept],
    }


def _apply(env, removed, kept_payload):
    adapter = env["adapter"]
    attn = env["model"].model.layers[0].self_attn
    idx = next(i for i, b in enumerate(adapter.blocks) if b.name == "L00.attention")
    entries = list(env["dense_entries"])
    entries[idx] = BlockEntry("L00.attention", "attention", "prune", 1,
                              contract.attention_prune_macs(len(removed)),
                              adapter.blocks[idx].dense_macs, {"heads_removed": len(removed)})
    env["compressor"].apply(entries, PayloadDB(kept_payload))
    return attn


def test_dense_round_trip(env):
    env["compressor"].set_dense()
    with torch.no_grad():
        logits = env["model"](input_ids=env["ids"], use_cache=False).logits.float()
    assert torch.equal(logits, env["dense"])


@pytest.mark.parametrize("removed", [
    [3], [3, 10], [0, 1, 7, 8], [2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 7, 8],
])
def test_uneven_pruned_equivalence(env, removed):
    kept, payload = _payload(env, removed)
    assert len(kept) == 14 - len(removed)
    assert {h // 7 for h in kept} == {0, 1}
    # Dense-shaped reference: zero the removed heads' o columns.
    attn = env["model"].model.layers[0].self_attn
    orig = attn.o_proj.weight.detach().clone()
    env["compressor"].set_dense()
    with torch.no_grad():
        for h in removed:
            attn.o_proj.weight[:, h * 64:(h + 1) * 64] = 0
        ref = env["model"](input_ids=env["ids"], use_cache=False).logits.float()
        attn.o_proj.weight.copy_(orig)
    _apply(env, removed, payload)
    with torch.no_grad():
        got = env["model"](input_ids=env["ids"], use_cache=False).logits.float()
    assert torch.allclose(got, ref, atol=1e-5, rtol=0)


def test_mapping_and_projection_integrity(env):
    removed = [3, 10]
    kept, payload = _payload(env, removed)
    assert payload["query_to_kv"] == [h // 7 for h in kept]
    assert payload["q_weight"].shape[0] == payload["o_weight"].shape[1] == len(kept) * 64
    assert payload["q_bias"].shape[0] == len(kept) * 64
    # MACs recomputed from the executable shapes.
    q = payload["q_weight"].shape[0] * 896
    o = 896 * payload["o_weight"].shape[1]
    k = v = 128 * 896
    assert q + o + k + v == contract.attention_prune_macs(len(removed))


def test_kv_cache_equivalence(env):
    removed = [3]
    kept, payload = _payload(env, removed)
    attn = env["model"].model.layers[0].self_attn
    orig = attn.o_proj.weight.detach().clone()
    env["compressor"].set_dense()
    with torch.no_grad():
        for h in removed:
            attn.o_proj.weight[:, h * 64:(h + 1) * 64] = 0
        ref_cache = DynamicCache()
        ref0 = env["model"](input_ids=env["ids"][:, :8], use_cache=True,
                            past_key_values=ref_cache).logits.float()
        ref1 = env["model"](input_ids=env["ids"][:, 8:9], use_cache=True,
                            past_key_values=ref_cache).logits.float()
        ref2 = env["model"](input_ids=env["ids"][:, 9:10], use_cache=True,
                            past_key_values=ref_cache).logits.float()
        attn.o_proj.weight.copy_(orig)
    _apply(env, removed, payload)
    with torch.no_grad():
        cache = DynamicCache()
        got0 = env["model"](input_ids=env["ids"][:, :8], use_cache=True,
                            past_key_values=cache).logits.float()
        got1 = env["model"](input_ids=env["ids"][:, 8:9], use_cache=True,
                            past_key_values=cache).logits.float()
        got2 = env["model"](input_ids=env["ids"][:, 9:10], use_cache=True,
                            past_key_values=cache).logits.float()
    for got, ref in ((got0, ref0), (got1, ref1), (got2, ref2)):
        assert torch.allclose(got, ref, atol=1e-4, rtol=0)
