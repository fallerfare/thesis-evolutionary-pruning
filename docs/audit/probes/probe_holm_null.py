"""Synthetic check of a proposed component test. No model or test data used."""
import numpy as np


def check(rho, length, trials=2000, draws=10000, n=146):
    """Stationary Gaussian AR(1) paired differences with a true zero mean."""
    rng = np.random.default_rng(365)
    x = rng.standard_normal((trials, n))
    x[:, 1:] *= np.sqrt(1 - rho**2)
    for i in range(1, n):
        x[:, i] += rho * x[:, i-1]
    # Sum circular blocks via cumulative sums. Shorten only the last block.
    cs = np.pad(np.cumsum(np.tile(x, (1, 2)), axis=1), ((0, 0), (1, 0)))
    hits = []
    for start in range(0, trials, 50):
        batch = cs[start:start+50]
        total = np.zeros((len(batch), draws))
        rows = np.arange(len(batch))[:, None]
        for j in range(0, n, length):
            k = rng.integers(n, size=total.shape)
            total += batch[rows, k + min(length, n-j)] - batch[rows, k]
        observed = batch[:, n, None]
        # Center bootstrap means at the boundary null. Double the lower tail.
        p = 2 * (1 + (total - observed <= observed).sum(axis=1)) / (draws + 1)
        ci_pass = np.quantile(total, .975, axis=1) < 0
        hits.extend(zip(p <= .05, p <= .05/3, ci_pass, ci_pass & (p <= .05/3)))
    return np.mean(hits, axis=0)


if __name__ == "__main__":
    print("rho length p<=.05 p<=.05/3 CI_pass both_at_first_Holm_step")
    for rho in (0, .5):
        for length in (5, 10):
            print(rho, length, check(rho, length))
