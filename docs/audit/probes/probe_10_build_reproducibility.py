"""Does the database build reproduce its own tensors bit for bit?

Compares a module file saved before an unchanged rebuild with the rebuilt one,
and isolates the float64 SVD/cholesky used by the builders.
"""
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from evohybrid.database import damped_hessian, whitened_svd_factors

RUN_A = Path(os.environ["LOCALAPPDATA"]) / "hermes" / "cache" / "scratch" / "runA"
NEW = Path("outputs/databases/qwen05_smoke_v2/modules")

for name in ("L00.mlp", "L03.mlp", "L00.attention"):
    a = load_file(str(RUN_A / f"{name}.safetensors"))
    b = load_file(str(NEW / f"{name}.safetensors"))
    print(f"\n{name}: keys {'equal' if set(a) == set(b) else 'DIFFER'}")
    worst = 0.0
    for k in sorted(a):
        if a[k].dtype in (torch.int32, torch.int64):
            same = torch.equal(a[k], b[k])
            print(f"  {k:26s} index {'equal' if same else 'DIFFER'}")
            continue
        da, db = a[k].double(), b[k].double()
        diff = (da - db).abs().max().item()
        scale = da.abs().max().item() or 1.0
        rel = diff / scale
        worst = max(worst, rel)
        print(f"  {k:26s} max|Δ| {diff:.3e}  rel {rel:.3e}  bitwise {torch.equal(a[k], b[k])}")
    print(f"  worst relative difference: {worst:.3e}")

print("\n== isolated float64 SVD / cholesky determinism ==")
g = torch.Generator(device="cuda").manual_seed(0)
W = torch.randn(512, 256, generator=g, device="cuda")
A = torch.randn(256, 256, generator=g, device="cuda")
H = damped_hessian(A @ A.t() / 256 + torch.eye(256, device="cuda"))
f1 = whitened_svd_factors(W, H)
f2 = whitened_svd_factors(W, H)
print("  whitened_svd_factors run twice bitwise equal:",
      all(torch.equal(x, y) for x, y in zip(f1, f2)))
L1 = torch.linalg.cholesky(H)
L2 = torch.linalg.cholesky(H)
print("  cholesky run twice bitwise equal:", torch.equal(L1, L2))
