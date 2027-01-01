"""Independent vectorised implementation of the paper's Eqs. (4)-(8) and of the static experiment."""
import numpy as np


def local_estimate(n, t, b):
    """Eqs. (4) and (5) with b = w; n black readings out of t."""
    n, t, b = np.broadcast_arrays(np.asarray(n, float), np.asarray(t, float), np.asarray(b, float))
    q = (2 * b - 1) ** 2
    low, high = n <= (1 - b) * t, n >= b * t
    mid = ~(low | high)
    x = np.where(low, 0.0, 1.0)
    x[mid] = (n[mid] / t[mid] + b[mid] - 1) / (2 * b[mid] - 1)
    m = np.where(low, t - n, n)                       # by symmetry of Eq. (5) for b = w
    alpha = q * (t * b**2 - 2 * m * b + m) / (b * (b - 1)) ** 2
    alpha[mid] = q[mid] * t[mid] ** 3 / (n[mid] * (t[mid] - n[mid]))
    return x, alpha


def informed(x_hat, alpha, adj, period):
    """Eqs. (6)-(8); arrays are robots x steps, neighbours' values refreshed every `period` steps."""
    steps = x_hat.shape[1]
    beta = adj @ alpha[:, period - 1::period]
    num = adj @ (alpha * x_hat)[:, period - 1::period]
    last = np.arange(1, steps + 1) // period           # number of rounds done after each step
    beta = np.hstack([np.zeros((len(adj), 1)), beta])[:, last]
    num = np.hstack([np.zeros((len(adj), 1)), num])[:, last]
    return (alpha * x_hat + num) / (alpha + beta), alpha + beta


def convergence(x, delta):
    """First index K with |x_K - x_k| < delta for every k >= K, for each row of x."""
    hi = np.maximum.accumulate(x[..., ::-1], axis=-1)[..., ::-1]
    lo = np.minimum.accumulate(x[..., ::-1], axis=-1)[..., ::-1]
    return np.argmax((hi - x < delta) & (x - lo < delta), axis=-1)


def adjacency(kind, n, rng):
    adj = np.zeros((n, n))
    if kind == "full":
        return np.ones((n, n)) - np.eye(n)
    if kind in ("ring", "line"):
        i = np.arange(n - 1)
        adj[i, i + 1] = 1
        if kind == "ring":
            adj[n - 1, 0] = 1
    else:                                               # Barabasi-Albert tree (one link per new robot)
        ends = [0, 1]
        adj[0, 1] = 1
        for new in range(2, n):
            old = ends[rng.integers(len(ends))]
            adj[old, new] = 1
            ends += [old, new]
    return adj + adj.T


def trial(kind, n, steps, period, fill, acc, rng):
    """One trial of the static experiment; returns local and informed estimates with the t = 0 value 0.5."""
    b = rng.uniform(0.525, 0.975, (n, 1)) if acc is None else np.full((n, 1), acc)
    tile = rng.random((n, steps)) < fill
    reading = tile ^ (rng.random((n, steps)) >= b)
    x_hat, alpha = local_estimate(np.cumsum(reading, 1), np.arange(1, steps + 1), b)
    x, _ = informed(x_hat, alpha, adjacency(kind, n, rng), period)
    start = np.full((n, 1), 0.5)
    return np.hstack([start, x_hat]), np.hstack([start, x])
