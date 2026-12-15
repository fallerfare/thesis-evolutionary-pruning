"""Does `test_kv_cache_equivalence` have the same numerical floor?

Same two paths as the uneven-head gate, but staged through a DynamicCache
(prefill 8 tokens, then token-by-token decode).  Reports the max absolute logit
difference per step over several input draws, so the 1e-4 gate can be judged on
measurement rather than on the fact that it has not failed yet.

    .venv/Scripts/python.exe docs/audit/probes/probe_d1_cache_tolerance.py
"""
import sys
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from evohybrid import contract                       # noqa: E402
from evohybrid.adapters import qwen as qm            # noqa: E402
from evohybrid.adapters.base import BlockEntry       # noqa: E402
from evohybrid.config import load_config             # noqa: E402

CFG = ROOT / "configs/qwen05_smoke.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
REMOVED = [3]
N_DRAWS = 10

cfg = load_config(CFG)
model = qm.load_model(cfg.model["id"], DEVICE, cfg.model["dtype"], cfg.model.get("revision"))
adapter = qm.Qwen2Adapter(model, cfg)
dims, hd = adapter.dims, adapter.dims.head_dim
comp = qm.Qwen2BlockCompressor(model, adapter)
dense_entries = [BlockEntry(b.name, b.block_type, "dense", 0, b.dense_macs, b.dense_macs, {})
                 for b in adapter.blocks]
idx = next(i for i, b in enumerate(adapter.blocks) if b.name == "L00.attention")


class PayloadDB:
    def __init__(self, payload):
        self.payload_data = payload

    def payload(self, block, operator, rung):
        return self.payload_data


def payload_for(removed):
    attn = model.model.layers[0].self_attn
    kept = [h for h in range(dims.q_heads) if h not in removed]
    cols = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in kept]).to(DEVICE)
    return {"heads": kept,
            "q_weight": attn.q_proj.weight.detach()[cols],
            "q_bias": attn.q_proj.bias.detach()[cols],
            "o_weight": attn.o_proj.weight.detach()[:, cols],
            "query_to_kv": [h // (dims.q_heads // dims.kv_heads) for h in kept]}


def set_mode(prune, removed):
    attn = model.model.layers[0].self_attn
    if prune:
        entries = list(dense_entries)
        entries[idx] = BlockEntry("L00.attention", "attention", "prune", 1,
                                  contract.attention_prune_macs(len(removed), dims),
                                  adapter.blocks[idx].dense_macs,
                                  {"heads_removed": len(removed)})
        comp.apply(entries, PayloadDB(payload_for(removed)))
        return None
    comp.set_dense()
    w = attn.o_proj.weight.detach().clone()
    for h in removed:
        attn.o_proj.weight[:, h * hd:(h + 1) * hd] = 0
    return w


def steps(ids):
    cache = DynamicCache()
    out = []
    with torch.no_grad():
        out.append(model(input_ids=ids[:, :8], use_cache=True, past_key_values=cache).logits)
        out.append(model(input_ids=ids[:, 8:9], use_cache=True, past_key_values=cache).logits)
        out.append(model(input_ids=ids[:, 9:10], use_cache=True, past_key_values=cache).logits)
    return out


print(f"device {DEVICE} | removed {REMOVED} | gate tolerance 1e-4 | {N_DRAWS} input draws")
rows = []
for draw in range(N_DRAWS):
    ids = torch.randint(0, 1000, (2, 16), device=DEVICE)
    w = set_mode(False, REMOVED)
    ref = steps(ids)
    model.model.layers[0].self_attn.o_proj.weight.copy_(w)
    set_mode(True, REMOVED)
    got = steps(ids)
    d = [float((a.float() - b.float()).abs().max()) for a, b in zip(got, ref)]
    rows.append(d)
    print(f"  draw {draw:2d}: prefill {d[0]:9.3e}  decode1 {d[1]:9.3e}  decode2 {d[2]:9.3e}"
          f"   {'FAIL' if max(d) > 1e-4 else 'ok'}")

worst = [max(r[i] for r in rows) for i in range(3)]
fails = sum(1 for r in rows if max(r) > 1e-4)
print(f"\nworst per step: prefill {worst[0]:.3e}  decode1 {worst[1]:.3e}  decode2 {worst[2]:.3e}")
print(f"draws failing the 1e-4 gate: {fails}/{N_DRAWS}")
