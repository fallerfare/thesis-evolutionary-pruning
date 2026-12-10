"""Localise the old-vs-new stored-tensor difference.

Run the *same* block build twice in one process: once with the covariances
resident on the GPU (pre-refactor layout) and once with them on the CPU
(post-refactor layout), and compare the produced tensors bitwise.
"""
import torch

from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config
from evohybrid.database import HybridDatabase, build_mlp_block

cfg = load_config("configs/qwen05_smoke.json")
model = qm.load_model(cfg.model["id"], "cuda", cfg.model["dtype"])
adapter = qm.Qwen2Adapter(model, cfg)
db = HybridDatabase("outputs/databases/qwen05_smoke_v2")
splits = db.load_calibration()
print("stored calibration checksums:", db.manifest["splits"]["checksums"])

cov = adapter.collect_covariances(splits["cov"], device="cuda", layers=[0])
diag = adapter.collect_covariances(splits["diag"], device="cuda", layers=[0])
cov_gpu = {k: v.to("cuda") for k, v in cov.items()}
diag_gpu = {k: v.to("cuda") for k, v in diag.items()}

block = adapter.blocks[1]          # L00.mlp
assert block.name == "L00.mlp", block.name
layer = model.model.layers[0]
args = (cfg, torch.bfloat16, float(cfg.calibration["damp"]), adapter.dims)

e_cpu, t_cpu = build_mlp_block(block, layer, cov, diag, *args)
e_gpu, t_gpu = build_mlp_block(block, layer, cov_gpu, diag_gpu, *args)

print("keys equal:", set(t_cpu) == set(t_gpu))
for k in sorted(t_cpu):
    a, b = t_cpu[k], t_gpu[k]
    if a.dtype in (torch.int32, torch.int64):
        print(f"  {k:24s} index equal {torch.equal(a, b)}")
    else:
        print(f"  {k:24s} bitwise {torch.equal(a, b)}  max|Δ| {(a.double() - b.double()).abs().max():.3e}")
print("proxy errors identical:",
      [(e.operator, e.rung, e.proxy_error) for e in e_cpu] ==
      [(e.operator, e.rung, e.proxy_error) for e in e_gpu])
print("stored errors:", [(e.operator, e.rung, round(e.proxy_error, 6)) for e in e_cpu])

from evohybrid.database import damped_hessian
for key in ("mlp_input", "intermediate"):
    hc = damped_hessian(cov[f"L00.{key}"])
    hg = damped_hessian(cov_gpu[f"L00.{key}"])
    rel = (hc - hg.cpu()).abs().max().item() / hc.abs().max().item()
    print(f"  damped_hessian[{key}] cpu-vs-gpu bitwise {torch.equal(hc, hg.cpu())} rel {rel:.3e}")

rank = 682
for name in ("gate_proj", "up_proj", "down_proj"):
    A1, B1 = t_cpu[f"svd.{name}.A"].float(), t_cpu[f"svd.{name}.B"].float()
    A2, B2 = t_gpu[f"svd.{name}.A"].float(), t_gpu[f"svd.{name}.B"].float()
    dA, dB = (A1 - A2).abs(), (B1 - B2).abs()
    fra = (A1 != A2).float().mean().item()
    frb = (B1 != B2).float().mean().item()
    p1, p2 = A1[:, :rank] @ B1[:rank], A2[:, :rank] @ B2[:rank]
    relp = ((p1 - p2).norm() / p1.norm()).item()
    print(f"  {name}: differing elements A {fra:.2%} B {frb:.2%} | "
          f"max|Δ|/max|B| {(dB.max() / B1.abs().max()):.2e} | "
          f"||Δ(A@B)||/||A@B|| {relp:.2e}")
