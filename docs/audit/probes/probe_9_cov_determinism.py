"""Compare the refactored covariance accumulation with the pre-refactor one.

The refactor moved the Gram accumulators from (persistent, GPU) to (CPU, fed by
a reused GPU scratch that is zeroed per layer).  This probe quantifies whether
that changes the stored numbers and by how much.
"""
import json

import torch

from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase

cfg = load_config("configs/qwen05_smoke.json")
model = qm.load_model(cfg.model["id"], "cuda", cfg.model["dtype"])
adapter = qm.Qwen2Adapter(model, cfg)
splits = HybridDatabase("outputs/databases/qwen05_smoke_v2").load_calibration()
ids = splits["cov"]
LAYERS = [0, 3, 11]
WIDTHS = {"layer_input": adapter.dims.hidden, "mlp_input": adapter.dims.hidden,
          "o_input": adapter.dims.hidden, "intermediate": adapter.dims.intermediate}


def old_style(batch_size=8):
    """Verbatim pre-refactor accumulation: persistent GPU buffers."""
    out, counts = {}, {}
    for l in LAYERS:
        for s, w in WIDTHS.items():
            out[f"L{l:02d}.{s}"] = torch.zeros(w, w, dtype=torch.float32, device="cuda")
            counts[f"L{l:02d}.{s}"] = 0

    def hook(key, width):
        def fn(_m, args):
            x = args[0].detach().reshape(-1, width).float()
            out[key].addmm_(x.t(), x)
            counts[key] += x.shape[0]
        return fn

    handles = []
    for l in LAYERS:
        layer = model.model.layers[l]
        handles.append(layer.self_attn.q_proj.register_forward_pre_hook(hook(f"L{l:02d}.layer_input", adapter.dims.hidden)))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(hook(f"L{l:02d}.o_input", adapter.dims.hidden)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook(f"L{l:02d}.intermediate", adapter.dims.intermediate)))
        handles.append(layer.mlp.gate_proj.register_forward_pre_hook(hook(f"L{l:02d}.mlp_input", adapter.dims.hidden)))
    with torch.no_grad():
        for i in range(0, ids.shape[0], batch_size):
            model.model(input_ids=ids[i:i + batch_size].to("cuda").long(), use_cache=False)
    for h in handles:
        h.remove()
    return {k: (v / max(counts[k], 1)).cpu() for k, v in out.items()}


a = adapter.collect_covariances(ids, device="cuda", layers=LAYERS)
b = adapter.collect_covariances(ids, device="cuda", layers=LAYERS)
o = old_style()

print("new-vs-new bitwise identical:", all(torch.equal(a[k], b[k]) for k in a))
worst = 0.0
for k in sorted(a):
    d = (a[k].double() - o[k].double()).abs()
    scale = o[k].double().abs().max().item()
    rel = (d.max() / scale).item() if scale else 0.0
    worst = max(worst, rel)
    if k.endswith("L00.other") or k in ("L00.layer_input", "L00.intermediate"):
        print(f"  {k:22s} max|Δ| {d.max().item():.3e}  scale {scale:.3e}  rel {rel:.3e}")
print(f"worst relative difference over {len(a)} matrices: {worst:.3e}")

# Downstream: does the difference change the stored SVD factors' bytes?
l0 = "L00.intermediate"
H_new, H_old = a[l0].double(), o[l0].double()
print("H equal bitwise:", torch.equal(a[l0], o[l0]))

man = json.load(open("outputs/databases/qwen05_smoke_v2/manifest.json"))
for blk in ("L00.mlp", "L00.attention", "L03.mlp"):
    ents = {(e["operator"], e["rung"]): e for e in
            next(b for b in man["blocks"] if b["name"] == blk)["entries"]}
    print(f"  {blk}: prune@1 {ents[('prune', 1)].get('block_error')}  "
          f"svd@1 {ents[('svd', 1)].get('block_error')}")
print("ARCHIVAL: the analytic proxy is retired; block_error is None until "
      "`database annotate` runs. HANDOFF's 4.72% / 11.46% figures describe that "
      "withdrawn quantity.")
