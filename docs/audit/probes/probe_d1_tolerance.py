"""D1 tolerance investigation: is `test_uneven_pruned_equivalence` flaky because of
floating-point rounding, or because of a query->KV gathering defect?

No implementation file is touched.  This script rebuilds the test's two paths
(zeroed ``o`` columns vs the pruned ``SearchedAttention``) and measures

  1. exact structural agreement in float64 (mapping/masking error, if any);
  2. the bf16 discrepancy distribution and the max over the whole logits tensor;
  3. in-process determinism (same computation twice, bitwise);
  4. the failure rate of the test's own gate over independent random inputs.

Run:
    .venv/Scripts/python.exe docs/audit/probes/probe_d1_tolerance.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from evohybrid import contract                       # noqa: E402
from evohybrid.adapters import qwen as qm            # noqa: E402
from evohybrid.adapters.base import BlockEntry       # noqa: E402
from evohybrid.config import load_config             # noqa: E402

CFG = ROOT / "configs/qwen05_smoke.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
REMOVALS = [[3], [3, 10], [0, 1, 7, 8], [2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 7, 8]]
N_RANDOM_TRIALS = 40          # how many independent input draws the gate sees
ATOL = 1e-5                   # the gate under investigation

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
    return kept, {
        "heads": kept,
        "q_weight": attn.q_proj.weight.detach()[cols],
        "q_bias": attn.q_proj.bias.detach()[cols],
        "o_weight": attn.o_proj.weight.detach()[:, cols],
        "query_to_kv": [h // (dims.q_heads // dims.kv_heads) for h in kept],
    }


def maybe_swap(removed, prune):
    """Either the pruned path or the zeroed-columns reference, one block only."""
    attn = model.model.layers[0].self_attn
    if prune:
        kept, payload = payload_for(removed)
        entries = list(dense_entries)
        entries[idx] = BlockEntry("L00.attention", "attention", "prune", 1,
                                  contract.attention_prune_macs(len(removed), dims),
                                  adapter.blocks[idx].dense_macs,
                                  {"heads_removed": len(removed)})
        comp.apply(entries, PayloadDB(payload))
        return None
    comp.set_dense()
    w = attn.o_proj.weight.detach().clone()
    for h in removed:
        attn.o_proj.weight[:, h * hd:(h + 1) * hd] = 0
    return w


def run(ids, prune, capture_block=False):
    buf = {}
    attn = model.model.layers[0].self_attn
    h = attn.register_forward_hook(
        lambda _m, _a, o: buf.setdefault("y", (o[0] if not torch.is_tensor(o) else o).detach()))
    try:
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits.float()
    finally:
        h.remove()
    return logits, buf.get("y")


def stats(a, b):
    d = (a - b).abs()
    return {"max": float(d.max()), "mean": float(d.mean()),
            "p999": float(d.flatten().kthvalue(max(1, int(0.999 * d.numel()))).values),
            "over_atol": int((d > ATOL).sum()), "n": int(d.numel()),
            "scale": float(b.abs().max())}


def each_kv_group_has_a_head(removed):
    group = dims.q_heads // dims.kv_heads
    kept = [h for h in range(dims.q_heads) if h not in removed]
    return {h // group for h in kept} == set(range(dims.kv_heads))


print(f"device {DEVICE} | dtype {next(model.parameters()).dtype} | heads {dims.q_heads}"
      f"/{dims.kv_heads} | atol {ATOL:g}")

# ---------------------------------------------------------------- determinism
g = torch.Generator(device=DEVICE).manual_seed(0)
ids = torch.randint(0, 1000, (2, 16), generator=g, device=DEVICE)
w = maybe_swap([3], prune=False)
ref_a, _ = run(ids, False)
ref_b, _ = run(ids, False)
model.model.layers[0].self_attn.o_proj.weight.copy_(w)
maybe_swap([3], prune=True)
got_a, _ = run(ids, True)
got_b, _ = run(ids, True)
print(f"\n[determinism, same process] ref bitwise equal: {torch.equal(ref_a, ref_b)} | "
      f"pruned bitwise equal: {torch.equal(got_a, got_b)}")
print(f"[seed 0] max |diff| = {stats(got_a, ref_a)['max']:.3e}")

# ---------------------------------------------------------------- float64 control
# Same code paths, same masks, only the arithmetic precision changes.  A structural
# defect (wrong KV gather, wrong head order) survives fp64; rounding does not.
model64 = qm.load_model(cfg.model["id"], DEVICE, "bfloat16", cfg.model.get("revision"))
model64 = model64.to(torch.float64)
adapter64 = qm.Qwen2Adapter(model64, cfg)
comp64 = qm.Qwen2BlockCompressor(model64, adapter64)
dense64 = [BlockEntry(b.name, b.block_type, "dense", 0, b.dense_macs, b.dense_macs, {})
           for b in adapter64.blocks]


def payload64(removed):
    attn = model64.model.layers[0].self_attn
    kept = [h for h in range(dims.q_heads) if h not in removed]
    cols = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in kept]).to(DEVICE)
    return {"heads": kept,
            "q_weight": attn.q_proj.weight.detach()[cols],
            "q_bias": attn.q_proj.bias.detach()[cols],
            "o_weight": attn.o_proj.weight.detach()[:, cols],
            "query_to_kv": [h // (dims.q_heads // dims.kv_heads) for h in kept]}


def run64(ids, prune, removed):
    attn = model64.model.layers[0].self_attn
    if prune:
        entries = list(dense64)
        entries[idx] = BlockEntry("L00.attention", "attention", "prune", 1,
                                  contract.attention_prune_macs(len(removed), dims),
                                  adapter64.blocks[idx].dense_macs,
                                  {"heads_removed": len(removed)})
        comp64.apply(entries, PayloadDB(payload64(removed)))
    else:
        comp64.set_dense()
        w = attn.o_proj.weight.detach().clone()
        for h in removed:
            attn.o_proj.weight[:, h * hd:(h + 1) * hd] = 0
    # `apply` swaps the module object, so the hook goes on after the swap.
    attn = model64.model.layers[0].self_attn
    buf = {}
    hok = attn.register_forward_hook(
        lambda _m, _a, o: buf.setdefault("y", (o[0] if not torch.is_tensor(o) else o).detach()))
    try:
        with torch.no_grad():
            logits = model64(input_ids=ids, use_cache=False).logits.double()
    finally:
        hok.remove()
    if not prune:
        model64.model.layers[0].self_attn.o_proj.weight.copy_(w)
    return logits, buf["y"]


print("\n[float64 control] same paths, model and weights in float64")
print(f"{'removed':34s} {'fp64 max|dlogits|':>18s} {'fp64 max rel':>14s} {'fp64 max|dblock|':>18s}")
for removed in REMOVALS:
    if not each_kv_group_has_a_head(removed):
        continue
    ref64, yref = run64(ids, False, removed)
    got64, ygot = run64(ids, True, removed)
    d = (got64 - ref64).abs()
    rel = float(d.max() / ref64.abs().max())
    db = float((ygot - yref).abs().max())
    print(f"{str(removed):34s} {float(d.max()):18.3e} {rel:14.3e} {db:18.3e}")

# ---------------------------------------------------------------- bf16 table
print("\n[bf16, seed 0] test gate inputs")
print(f"{'removed':34s} {'max|dlogits|':>13s} {'p99.9':>10s} {'mean':>10s} "
      f"{'over atol':>10s} {'max|logit|':>11s}")
for removed in REMOVALS:
    if not each_kv_group_has_a_head(removed):
        continue
    wref = maybe_swap(removed, prune=False)
    ref, _ = run(ids, False)
    model.model.layers[0].self_attn.o_proj.weight.copy_(wref)
    maybe_swap(removed, prune=True)
    got, _ = run(ids, True)
    s = stats(got, ref)
    print(f"{str(removed):34s} {s['max']:13.3e} {s['p999']:10.3e} {s['mean']:10.3e} "
          f"{s['over_atol']:10d} {s['scale']:11.2f}")

# ---------------------------------------------------------------- failure rate
print(f"\n[gate failure rate] {N_RANDOM_TRIALS} independent unseeded input draws (2x16 tokens)")
print(f"{'removed':34s} {'fails':>7s} {'max max|d|':>12s} {'median max|d|':>15s}")
for removed in REMOVALS:
    if not each_kv_group_has_a_head(removed):
        continue
    worst, fails, maxima = 0.0, 0, []
    for _ in range(N_RANDOM_TRIALS):
        ids_r = torch.randint(0, 1000, (2, 16), device=DEVICE)
        wref = maybe_swap(removed, prune=False)
        ref, _ = run(ids_r, False)
        model.model.layers[0].self_attn.o_proj.weight.copy_(wref)
        maybe_swap(removed, prune=True)
        got, _ = run(ids_r, True)
        m = float((got - ref).abs().max())
        maxima.append(m)
        fails += m > ATOL
        worst = max(worst, m)
    maxima.sort()
    print(f"{str(removed):34s} {fails:7d} {worst:12.3e} {maxima[len(maxima) // 2]:15.3e}")
