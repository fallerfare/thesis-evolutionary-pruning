import torch

from evohybrid.database import obs_group_snapshots, whitened_svd_factors


def _spd(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=g, dtype=torch.float64)
    return a @ a.t() / n + torch.eye(n, dtype=torch.float64) * 0.1


def test_obs_group_equals_least_squares_compensation():
    torch.manual_seed(0)
    n, out, group = 12, 5, 4
    H = _spd(n)
    W = torch.randn(out, n, dtype=torch.float64)
    keep, Wk = obs_group_snapshots(W, H, group, [group])[group]
    kept = keep.tolist()
    removed = [i for i in range(n) if i not in kept]
    delta = W[:, removed] @ H[removed][:, kept] @ torch.linalg.inv(H[kept][:, kept])
    expected = W[:, kept] + delta
    assert torch.allclose(Wk, expected, atol=1e-10)


def test_obs_snapshot_is_not_a_slice_of_a_deeper_snapshot():
    n, out, group = 16, 3, 4
    H = _spd(n)
    W = torch.randn(out, n, dtype=torch.float64)
    snaps = obs_group_snapshots(W, H, group, [group, 2 * group])
    k1, w1 = snaps[group]
    k2, w2 = snaps[2 * group]
    assert set(k2.tolist()).issubset(set(k1.tolist()))
    # w2's columns are not w1 selected to k2: a rung stores its own compensated weights.
    idx = [k1.tolist().index(int(i)) for i in k2.tolist()]
    assert not torch.allclose(w2, w1[:, idx], atol=1e-8)


def test_whitened_svd_discarded_singular_values():
    torch.manual_seed(0)
    m, n, r = 7, 9, 4
    H = _spd(n, seed=1)
    W = torch.randn(m, n, dtype=torch.float64)
    A, B = whitened_svd_factors(W, H)
    L = torch.linalg.cholesky(H)
    _, S, _ = torch.linalg.svd(W @ L, full_matrices=False)
    residual = torch.linalg.norm((W - A[:, :r] @ B[:r]) @ L) ** 2
    assert torch.isclose(residual, (S[r:] ** 2).sum(), rtol=1e-10)


def test_whitened_svd_full_rank_is_exact():
    torch.manual_seed(2)
    H = _spd(6, seed=3)
    W = torch.randn(5, 6, dtype=torch.float64)
    A, B = whitened_svd_factors(W, H)
    assert torch.allclose(A @ B, W, atol=1e-10)


def test_mlp_gate_up_removal_equals_zeroed_down_columns():
    torch.manual_seed(0)
    hidden, inter = 8, 12
    gate = torch.randn(inter, hidden)
    up = torch.randn(inter, hidden)
    down = torch.randn(hidden, inter)
    x = torch.randn(2, hidden)
    removed = [2, 5, 7]
    keep = [i for i in range(inter) if i not in removed]

    def block(g, u, d):
        return d @ (torch.nn.functional.silu(g @ x.t()) * (u @ x.t()))

    dense = block(gate, up, down)
    down_zero = down.clone()
    down_zero[:, removed] = 0
    zeroed = block(gate, up, down_zero)
    compact = block(gate[keep], up[keep], down[:, keep])
    assert torch.allclose(compact, zeroed, atol=1e-6)
    assert not torch.allclose(compact, dense, atol=1e-3)
