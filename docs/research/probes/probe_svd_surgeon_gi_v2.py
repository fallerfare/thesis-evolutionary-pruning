"""Is SVD-Surgeon's singular-value compensation identically zero under the shared G=I
(layer-wise reconstruction) objective?

Claim: for L(W) = 1/2 tr((W-Wh) Hx (W-Wy)^T) the weight Hessian is I_m (x) Hx, so the projected
Hessian is H~_pq = (u_p^T u_q)(v_p^T Hx v_q). With U orthonormal this is diagonal, so the
off-diagonal block H~_SC vanishes and SVD-Surgeon's update (Eq. 15) is exactly zero.

Checks, all on a whitened SVD-LLM decomposition:
  (a) finite-difference Hessian in sigma is diagonal;
  (b) closed-form H~ agrees with the finite-difference one in the quadratic (Taylor) sense;
  (c) Eq. (15) update under G=I is zero;
  (d) control: add output-side (loss-like) coupling and the same update becomes non-zero.
"""
import torch

torch.manual_seed(0)
m, n = 64, 48
scale = torch.logspace(0, -3, n, dtype=torch.float64)
X = torch.randn(4000, n, dtype=torch.float64) * scale
Hx = X.t() @ X / X.shape[0]
W = torch.randn(m, n, dtype=torch.float64) * 0.1

S = torch.linalg.cholesky((Hx + Hx.t()) / 2)
Uw, Sig, Vt = torch.linalg.svd(W @ S, full_matrices=False)
V = torch.linalg.solve_triangular(S, Vt, upper=False, left=False).t()
r = Sig.numel()
print(f"rank {r}  cond(Hx) {torch.linalg.cond(Hx).item():.2e}  "
      f"||U^T U - I|| {float((Uw.t() @ Uw - torch.eye(r, dtype=torch.float64)).abs().max()):.2e}")

def recon(sig):
    return (Uw * sig) @ V.t()

def loss(sig):
    D = W - recon(sig)
    return 0.5 * float(((D @ Hx) * D).sum())

# closed form: diagonal of (V^T Hx V) because diag(U^T U) = 1
Hcf = torch.diag(torch.diag(V.t() @ Hx @ V)).clone()
print(f"closed-form diag: mean {Hcf.diagonal().mean():.6f}  spread "
      f"{(Hcf.diagonal().max() - Hcf.diagonal().min()):.2e}   (whitening forces ~1)")

# (a)+(b) quadratic-form consistency, then finite-difference off-diagonal mass
delta = torch.randn(r, dtype=torch.float64)
delta = delta / delta.norm() * 1e-3 * Sig.norm()
pred = 0.5 * float(delta @ Hcf @ delta)
actual = 0.5 * (loss(Sig + delta) + loss(Sig - delta)) - loss(Sig)
print(f"(b) Taylor check: predicted {pred:.12e}  actual {actual:.12e}  "
      f"rel err {abs(pred - actual) / max(abs(actual), 1e-300):.2e}")

eps = 1e-4 * Sig.norm()
Hfd = torch.zeros(r, r, dtype=torch.float64)
for i in range(r):
    for j in range(i, r):
        def f(a, b):
            s = Sig.clone(); s[i] += a; s[j] += b; return loss(s)
        v = (f(eps, eps) - f(eps, -eps) - f(-eps, eps) + f(-eps, -eps)) / (4 * eps * eps)
        Hfd[i, j] = Hfd[j, i] = v
off = Hfd - torch.diag(torch.diag(Hfd))
print(f"(a) finite-difference off-diagonal mass ||H~_off||_F/||H~||_F = "
      f"{float(off.norm() / Hfd.norm()):.3e}")

# (c) Eq. (15) under G = I, discarding the smallest 40%
keep = int(0.6 * r)
Si, Ci = torch.arange(keep), torch.arange(keep, r)
dS = torch.linalg.solve(Hfd[Si][:, Si], Hfd[Si][:, Ci] @ Sig[Ci])
print(f"(c) G=I update: ||dSigma|| / ||sigma_S|| = {float(dS.norm() / Sig[Si].norm()):.3e}")

# (d) control: output-side coupling at the same scale as the diagonal
Gh = torch.randn(r, r, dtype=torch.float64)
Hloss = Hfd + (Gh @ Gh.t() / r) * float(Hfd.diagonal().mean())
dS2 = torch.linalg.solve(Hloss[Si][:, Si], Hloss[Si][:, Ci] @ Sig[Ci])
print(f"(d) with output-side curvature: ||dSigma||/||sigma_S|| = {float(dS2.norm() / Sig[Si].norm()):.3e}")
