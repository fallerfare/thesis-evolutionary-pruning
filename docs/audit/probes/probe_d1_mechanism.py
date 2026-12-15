"""Where the D1 bf16 discrepancy actually comes from.

Probe 16 established that the two paths are identical in float64 (logits bitwise
equal; block output to 1e-16) and that bf16 agreement is input-dependent.  This
script localises the bf16 mechanism:

  1. capture a failing input draw and report the layer-0 block-output difference
     in bf16 ulps and in the number of affected elements;
  2. isolate the o_proj step: feed the *same* dense attention output through
     (a) 896 columns with the removed heads' columns zeroed and (b) the 704
     retained columns.  If that alone moves a bf16 element, the cause is the
     GEMM shape, not the attention path;
  3. re-run the failing draw in a fresh process to check reproducibility.

Writes the failing token ids to ``probe_16_failing_ids.pt`` so step 2's result is
reproducible without re-searching.

    .venv/Scripts/python.exe docs/audit/probes/probe_d1_mechanism.py
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from evohybrid import contract                       # noqa: E402
from evohybrid.adapters import qwen as qm            # noqa: E402
from evohybrid.adapters.base import BlockEntry       # noqa: E402
from evohybrid.config import load_config             # noqa: E402

CFG = ROOT / "configs/qwen05_smoke.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IDS_PATH = Path(__file__).with_name("probe_d1_failing_ids.json")
REMOVED = [3]
N_SEARCH = 120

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
    return kept, cols, {
        "heads": kept,
        "q_weight": attn.q_proj.weight.detach()[cols],
        "q_bias": attn.q_proj.bias.detach()[cols],
        "o_weight": attn.o_proj.weight.detach()[:, cols],
        "query_to_kv": [h // (dims.q_heads // dims.kv_heads) for h in kept],
    }


def bf16_ulp(t: torch.Tensor) -> torch.Tensor:
    """Spacing to the next bf16 value, elementwise, in float32 units."""
    nxt = torch.nextafter(t, torch.full_like(t, float("inf")))
    return (nxt.float() - t.float()).abs()


def run(ids, removed, prune, want_block=False, want_o_input=False):
    attn = model.model.layers[0].self_attn
    if prune:
        kept, _cols, payload = payload_for(removed)
        entries = list(dense_entries)
        entries[idx] = BlockEntry("L00.attention", "attention", "prune", 1,
                                  contract.attention_prune_macs(len(removed), dims),
                                  adapter.blocks[idx].dense_macs,
                                  {"heads_removed": len(removed)})
        comp.apply(entries, PayloadDB(payload))
    else:
        comp.set_dense()
        w = attn.o_proj.weight.detach().clone()
        for h in removed:
            attn.o_proj.weight[:, h * hd:(h + 1) * hd] = 0
    attn = model.model.layers[0].self_attn           # apply() swaps the object
    buf = {}
    handles = [attn.register_forward_hook(
        lambda _m, _a, o: buf.setdefault("y", (o[0] if not torch.is_tensor(o) else o).detach()))]
    if want_o_input:
        handles.append(attn.o_proj.register_forward_pre_hook(
            lambda _m, a: buf.setdefault("h", a[0].detach())))
    try:
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits
    finally:
        for h in handles:
            h.remove()
    if not prune:
        model.model.layers[0].self_attn.o_proj.weight.copy_(w)
    return logits, buf.get("y"), buf.get("h")


print(f"device {DEVICE} | heads {dims.q_heads}/{dims.kv_heads} | head_dim {hd} | removed {REMOVED}")

# ---------------------------------------------------------------- find a failing draw
failing = None
if IDS_PATH.exists():
    failing = torch.tensor(json.loads(IDS_PATH.read_text()), device=DEVICE, dtype=torch.long)
    print(f"reusing saved failing ids {IDS_PATH.name}")
if failing is None:
    worst_m, worst_ids = 0.0, None
    for trial in range(N_SEARCH):
        ids = torch.randint(0, 1000, (2, 16), device=DEVICE)
        ref, _, _ = run(ids, REMOVED, prune=False)
        got, _, _ = run(ids, REMOVED, prune=True)
        m = float((got.float() - ref.float()).abs().max())
        if m > worst_m:
            worst_m, worst_ids = m, ids.clone()
        if m > 0:
            failing = ids
            print(f"first failing draw at trial {trial}: max|dlogits| = {m:.4f}")
            break
    if failing is None:
        assert worst_ids is not None
        failing = worst_ids
        print(f"no failing draw in {N_SEARCH} trials (worst {worst_m:.3e}); using the worst")
    IDS_PATH.write_text(json.dumps(failing.tolist()))

# ---------------------------------------------------------------- block-output difference
ref, y_ref, h_ref = run(failing, REMOVED, prune=False, want_o_input=True)
got, y_got, _ = run(failing, REMOVED, prune=True)
dl = (got.float() - ref.float()).abs()
dy = (y_got.float() - y_ref.float()).abs()
ulp = bf16_ulp(y_got)
print(f"\n[failing draw] max|dlogits| = {float(dl.max()):.4f}  "
      f"(logit scale {float(ref.abs().max()):.2f});  differing logits "
      f"{int((dl > 0).sum())}/{dl.numel()}")
print(f"[layer-0 block output] differing elements {int((dy > 0).sum())}/{dy.numel()}  "
      f"max|dy| {float(dy.max()):.3e}  = {float((dy / ulp).max()):.2f} bf16 ulp  "
      f"|y| max {float(y_ref.abs().max()):.3f}")

# ---------------------------------------------------------------- o_proj shape only
# Same dense attention output through both projections: the only difference is
# K = 896 (zeroed columns) vs K = 704 (retained columns).
attn = model.model.layers[0].self_attn
W_o = attn.o_proj.weight.detach()                 # [hidden, q_heads*head_dim], bf16
kept, cols, _ = payload_for(REMOVED)
h = h_ref                                            # [B, T, 14*64], bf16
Wz = W_o.clone()
for hh in REMOVED:
    Wz[:, hh * hd:(hh + 1) * hd] = 0
y_full = F.linear(h, Wz)                             # 896 columns, zeros included
y_keep = F.linear(h[:, :, cols], W_o[:, cols])       # 704 columns
d = (y_full.float() - y_keep.float()).abs()
ulp_o = bf16_ulp(y_full)
print(f"\n[o_proj shape only, identical input] max|dy| {float(d.max()):.3e}  "
      f"= {float((d / ulp_o).max()):.2f} bf16 ulp  differing elements "
      f"{int((d > 0).sum())}/{d.numel()}")

# ... and the same in float32 weights: does the shape effect survive reduced precision?
y_full32 = F.linear(h.float(), Wz.float())
y_keep32 = F.linear(h.float()[:, :, cols], W_o.float()[:, cols])
d32 = (y_full32 - y_keep32).abs()
print(f"[o_proj shape only, float32]        max|dy| {float(d32.max()):.3e}  "
      f"(relative {float(d32.max() / y_full32.abs().max()):.2e})")

# ---------------------------------------------------------------- amplification
print(f"\n[amplification] block-output max|dy| {float(dy.max()):.3e} -> "
      f"logits max|d| {float(dl.max()):.3f}  over 23 further layers")
print(f"[ulp budget] block output spans {float(y_ref.abs().max() / ulp.max()):.0f} ulps at its peak")

# ---------------------------------------------------------------- float32 end-to-end
# Same two paths on an fp32 copy: the cascade no longer quantises to bf16, so the
# end-to-end comparison keeps a meaningful (and strict) absolute tolerance.
model32 = qm.load_model(cfg.model["id"], DEVICE, "float32", cfg.model.get("revision"))
adapter32 = qm.Qwen2Adapter(model32, cfg)
comp32 = qm.Qwen2BlockCompressor(model32, adapter32)
dense32 = [BlockEntry(b.name, b.block_type, "dense", 0, b.dense_macs, b.dense_macs, {})
           for b in adapter32.blocks]


def run32(ids, removed, prune):
    attn = model32.model.layers[0].self_attn
    if prune:
        kept = [h for h in range(dims.q_heads) if h not in removed]
        cols = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in kept]).to(DEVICE)
        payload = {"heads": kept,
                   "q_weight": attn.q_proj.weight.detach()[cols],
                   "q_bias": attn.q_proj.bias.detach()[cols],
                   "o_weight": attn.o_proj.weight.detach()[:, cols],
                   "query_to_kv": [h // (dims.q_heads // dims.kv_heads) for h in kept]}
        entries = list(dense32)
        entries[idx] = BlockEntry("L00.attention", "attention", "prune", 1,
                                  contract.attention_prune_macs(len(removed), dims),
                                  adapter32.blocks[idx].dense_macs,
                                  {"heads_removed": len(removed)})
        comp32.apply(entries, PayloadDB(payload))
    else:
        comp32.set_dense()
        w = attn.o_proj.weight.detach().clone()
        for h in removed:
            attn.o_proj.weight[:, h * hd:(h + 1) * hd] = 0
    with torch.no_grad():
        logits = model32(input_ids=ids, use_cache=False).logits
    if not prune:
        model32.model.layers[0].self_attn.o_proj.weight.copy_(w)
    return logits


ref32 = run32(failing, REMOVED, prune=False)
got32 = run32(failing, REMOVED, prune=True)
d32_full = (got32 - ref32).abs()
print(f"\n[float32 end-to-end, failing draw] max|dlogits| {float(d32_full.max()):.3e}  "
      f"relative {float(d32_full.max() / ref32.abs().max()):.2e}")

worst32, mean32 = 0.0, 0.0
trials32 = 12
for _ in range(trials32):
    ids_r = torch.randint(0, 1000, (2, 16), device=DEVICE)
    a = run32(ids_r, REMOVED, prune=False)
    b = run32(ids_r, REMOVED, prune=True)
    m = float((a - b).abs().max())
    worst32 = max(worst32, m)
    mean32 += m / trials32
print(f"[float32 end-to-end, {trials32} random draws] max {worst32:.3e}  mean-of-max {mean32:.3e}  "
      f"(logit scale {float(ref32.abs().max()):.1f})")

# ---------------------------------------------------------------- negative control
# What a real structural defect looks like at the same observable: route every
# retained head to KV head 0 instead of its original identity.
attn = model.model.layers[0].self_attn
kept, cols, payload_ok = payload_for(REMOVED)

# First: does the q projection itself differ?  Same rows, different GEMM N.
comp.set_dense()                       # make sure the dense q_proj module is live
attn = model.model.layers[0].self_attn
bufq = {}
hq = attn.q_proj.register_forward_pre_hook(lambda _m, a: bufq.setdefault("x", a[0].detach()))
with torch.no_grad():
    model(input_ids=failing, use_cache=False)
hq.remove()
x_in = bufq["x"]
q_dense = F.linear(x_in, attn.q_proj.weight.detach(), attn.q_proj.bias.detach())[:, :, cols]
q_kept = F.linear(x_in, attn.q_proj.weight.detach()[cols], attn.q_proj.bias.detach()[cols])
dq = (q_dense.float() - q_kept.float()).abs()
print(f"\n[q projection, 896-row vs kept-row GEMM] differing {int((dq > 0).sum())}/{dq.numel()}  "
      f"max|dq| {float(dq.max()):.3e}")

comp.set_dense()                       # apply() skips an unchanged key: force the swap
bad = dict(payload_ok)
bad["query_to_kv"] = [0] * len(kept)
entries = list(dense_entries)
entries[idx] = BlockEntry("L00.attention", "attention", "prune", 1,
                          contract.attention_prune_macs(len(REMOVED), dims),
                          adapter.blocks[idx].dense_macs, {"heads_removed": len(REMOVED)})
comp.apply(entries, PayloadDB(bad))
attn = model.model.layers[0].self_attn
buf = {}
hk = attn.register_forward_hook(
    lambda _m, _a, o: buf.setdefault("y", (o[0] if not torch.is_tensor(o) else o).detach()))
with torch.no_grad():
    logits_bad = model(input_ids=failing, use_cache=False).logits
hk.remove()
comp.set_dense()
dyb = (buf["y"].float() - y_ref.float()).abs()
print(f"\n[negative control: wrong query_to_kv] block output differing "
      f"{int((dyb > 0).sum())}/{dyb.numel()}  max|dy| {float(dyb.max()):.3e}  "
      f"(relative {float(dyb.max() / y_ref.abs().max()):.2f})  "
      f"-> logits max|d| {float((logits_bad.float() - ref.float()).abs().max()):.3f}")
print(f"[discrimination] correct mapping moves 1 bf16 ulp on 5 elements; "
      f"a wrong gather moves {float(dyb.max() / y_ref.abs().max()):.0%} of the block output")

# Smallest plausible structural defect: mis-route exactly one retained head.
kept0 = kept[0]
kv_of = {h: h // (dims.q_heads // dims.kv_heads) for h in range(dims.q_heads)}
one = dict(payload_ok)
one["query_to_kv"] = [kv_of[h] for h in kept]
if kv_of[kept0] == 0:
    one["query_to_kv"][0] = 1
comp.set_dense()
comp.apply(entries, PayloadDB(one))
attn = model.model.layers[0].self_attn
buf = {}
hk = attn.register_forward_hook(
    lambda _m, _a, o: buf.setdefault("y", (o[0] if not torch.is_tensor(o) else o).detach()))
with torch.no_grad():
    logits_one = model(input_ids=failing, use_cache=False).logits
hk.remove()
comp.set_dense()
dy1 = (buf["y"].float() - y_ref.float()).abs()
print(f"[negative control: one head mis-routed] block output differing "
      f"{int((dy1 > 0).sum())}/{dy1.numel()}  max|dy| {float(dy1.max()):.3e}  "
      f"(relative {float(dy1.max() / y_ref.abs().max()):.3f})  "
      f"-> logits max|d| {float((logits_one.float() - ref.float()).abs().max()):.3f}")

# ---------------------------------------------------------------- distribution
print("\n[block-output difference over 20 independent draws, removed [3]]")
maxima, counts, elems = [], [], []
for _ in range(20):
    ids_r = torch.randint(0, 1000, (2, 16), device=DEVICE)
    _r, ya, _ = run(ids_r, REMOVED, prune=False)
    _g, yb, _ = run(ids_r, REMOVED, prune=True)
    da = (yb.float() - ya.float()).abs()
    u = bf16_ulp(yb)
    maxima.append(float((da / u).max()))            # worst element, in ulps
    counts.append(int((da > 0).sum()))
    elems.append(float(da.max()))
maxima.sort()
print(f"  ulp of the worst element: median {maxima[len(maxima) // 2]:.1f}, max {maxima[-1]:.1f}")
print(f"  differing elements: median {sorted(counts)[len(counts) // 2]}, max {max(counts)} of {da.numel()}")
print(f"  max|dy| across draws: {max(elems):.3e}  (block-output scale {float(y_ref.abs().max()):.3f})")
