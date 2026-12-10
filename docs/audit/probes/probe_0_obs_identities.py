"""OBS fidelity checks 1 and 3 through the repo's own routine.

check 1  group_size=1 must reproduce Hassibi & Stork Eq. (5) to ~1e-15.
check 3  the downdated inverse must equal a from-scratch re-inversion of H[keep][:,keep]
         after several removals, and the greedy removal order must match.

Verdict is printed, not assumed. Two covariances are tested: a realistic heavy-tailed
activation covariance (cond ~1e5) and a controlled cond-10 matrix.
"""
import sys, torch
sys.path.insert(0, r"C:/Users/joshua/vsjycode/thesis-evolutionary-pruning/src")
from evohybrid.database import obs_group_snapshots

torch.manual_seed(0)
n, m, GS = 64, 12, 8


def heavy_tailed(cond=1e5, N=4000):
    scale = torch.logspace(0, -torch.log10(torch.tensor(cond)).item(), n)
    X = torch.randn(N, n) * scale
    return X.t() @ X / N


def controlled(cond=1e1):
    sv = torch.logspace(0, -torch.log10(torch.tensor(cond)).item(), n, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    H = (Q * sv) @ Q.t()
    return (H + H.t()) / 2


def run(H, W, gs, steps, mode):
    """mode='scratch' re-inverts H[keep][:,keep]; mode='downdate' mirrors database.py."""
    keep = list(range(n))
    Wk = W.clone()
    Hinv = torch.linalg.inv(H.double())
    order, snaps = [], {}
    for step in range(1, steps + 1):
        Hb_inv = torch.linalg.inv(H.double()[keep][:, keep]) if mode == "scratch" else Hinv
        best, best_s = None, float("inf")
        for g in range(len(keep) // gs):
            s = g * gs
            P = Hb_inv[s:s + gs, s:s + gs]
            Wg = Wk[:, s:s + gs]
            val = float(torch.trace(Wg @ torch.linalg.inv(P) @ Wg.t()))
            if val < best_s:
                best, best_s = g, val
        s = best * gs
        P = Hb_inv[s:s + gs, s:s + gs]
        P_inv = torch.linalg.inv(P)
        mask = torch.ones(len(keep), dtype=torch.bool)
        mask[s:s + gs] = False
        Q = Hb_inv[s:s + gs, :][:, mask]
        Wk = Wk[:, mask] - Wk[:, s:s + gs] @ P_inv @ Q
        order.append((step, best, [keep[i] for i in range(len(keep)) if not mask[i]]))
        keep = [k for k, mk in zip(keep, mask.tolist()) if mk]
        snaps[step] = (list(keep), Wk.clone())
        if mode == "downdate":
            Hinv = (Hb_inv[mask][:, mask] - Q.t() @ P_inv @ Q)
            Hinv = (Hinv + Hinv.t()) / 2
    return snaps, order


def check1(H, W):
    Hinv = torch.linalg.inv(H.double())
    keep, Wnew = obs_group_snapshots(W, H, 1, [1])[1]
    keep = keep.sort().values
    q = int((~torch.isin(torch.arange(n), keep)).nonzero()[0])
    Wref = W.double()[:, keep] + (-W.double()[:, q].unsqueeze(1)
                                  * (Hinv[q, keep] / Hinv[q, q]).unsqueeze(0))
    return float((Wnew.double() - Wref).abs().max())


ok = True
for name, H in (("heavy-tailed cond~1e5", heavy_tailed()), ("controlled cond 1e1", controlled(1e1))):
    W = torch.randn(m, n, dtype=torch.float64) * 0.05
    d1 = check1(H, W)
    code = obs_group_snapshots(W, H, GS, [GS, 2 * GS, 3 * GS])
    scr, ord_s = run(H, W, GS, 3, "scratch")
    dwn, ord_d = run(H, W, GS, 3, "downdate")
    bad_delta = max(float((code[k * GS][1] - scr[k][1]).abs().max()) for k in (1, 2, 3))
    bad_dn = max(float((dwn[k][1] - scr[k][1]).abs().max()) for k in (1, 2, 3))
    same = [s for s, _, _ in ord_s] == [s for s, _, _ in ord_d] and \
           [r for _, _, r in ord_s] == [r for _, _, r in ord_d]
    print(f"[{name}] cond(H)={torch.linalg.cond(H).item():.2e}")
    print(f"   check1 group_size=1 vs Eq.5   max|dW| = {d1:.3e}")
    print(f"   check3 code vs re-invert      max|dW| = {bad_delta:.3e}   order identical={same}")
    print(f"   check3 downdate vs re-invert  max|dW| = {bad_dn:.3e}")
    ok &= d1 < 1e-14 and bad_delta < 1e-14 and bad_dn < 1e-14 and same

print("RESULT:", "PASS" if ok else "FAIL")
