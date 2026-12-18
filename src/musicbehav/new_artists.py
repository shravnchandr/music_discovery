"""E09: brand-new artists. Hide some artists' plays, then predict their listeners from sound alone.

Which artists are hidden depends only on their ID and a fixed seed, never on what happened to them. Scorers here
fit `gpu_models.recommend_new_artists`: each takes a batch of user rows and returns a score per candidate row.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import torch

from .fresh import is_final

HIDE_SEED, HALF_SEED = 20261218, 20261219  # fixed before any E09 code ran; never change them
HIDE_SHARE = 0.25


def hidden_artists(artist_ids: np.ndarray, eligible: np.ndarray, share: float = HIDE_SHARE) -> np.ndarray:
    """True for eligible artists whose ID hashes into the hidden `share`."""
    return np.asarray(eligible, bool) & is_final(artist_ids, seed=HIDE_SEED, share=share)


def test_half(artist_ids: np.ndarray) -> np.ndarray:
    """True for test artists, False for tuning artists. Only meaningful for hidden ones."""
    return is_final(artist_ids, seed=HALF_SEED, share=0.5)


def hash_values(ids: np.ndarray, seed: int) -> np.ndarray:
    """A number in [0, 1) for each ID, fixed by the ID and the seed alone (the hash behind `fresh.is_final`)."""
    with np.errstate(over="ignore"):
        z = np.asarray(ids).astype(np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / 2.0**53


def unit(V: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1; zero rows stay zero."""
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return np.where(n > 0, V / np.maximum(n, 1e-12), 0).astype(np.float32)


def fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float, weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted ridge regression of `Y` on `X` with an unpenalised intercept. Returns (W, b): predict `X @ W + b`."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    w = np.ones(len(X)) if weight is None else np.asarray(weight, np.float64)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative and not all zero")
    w = w / w.sum()
    mx, my = w @ X, w @ Y
    Xc, Yc = X - mx, Y - my
    W = np.linalg.solve(Xc.T @ (Xc * w[:, None]) * len(X) + alpha * np.eye(X.shape[1]), Xc.T @ (Yc * w[:, None]) * len(X))
    return W.astype(np.float32), (my - mx @ W).astype(np.float32)


def fit_mlp(
    X: np.ndarray, Y: np.ndarray, weight: np.ndarray | None = None, *, hidden: int = 256, epochs: int = 200,
    patience: int = 10, lr: float = 1e-3, seed: int = 0, device: str = "cpu",
) -> Callable[[np.ndarray], np.ndarray]:
    """A two-layer network from `X` to `Y`, weighted mean squared error, stopped early on a tenth of the rows.

    The held-out tenth is chosen by row position through a seeded hash, so it is the same in every run.
    """
    gen = torch.Generator().manual_seed(seed)
    hold = is_final(np.arange(len(X)), seed=seed + 7, share=0.1)
    w = np.ones(len(X)) if weight is None else np.asarray(weight, np.float64)
    t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)
    Xt, Yt, Wt = t(X), t(Y), t(w / w[~hold].mean())
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, Y.shape[1]))
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * (0.05 if p.dim() == 2 else 0.0))
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    fit, val = torch.as_tensor(np.flatnonzero(~hold), device=device), torch.as_tensor(np.flatnonzero(hold), device=device)
    loss = lambda rows: ((net(Xt[rows]) - Yt[rows]).pow(2).sum(dim=1) * Wt[rows]).mean()
    best, best_state, wait = float("inf"), None, 0
    for _ in range(epochs):
        net.train()
        for chunk in torch.randperm(fit.numel(), generator=gen).to(device).split(1024):
            opt.zero_grad()
            loss(fit[chunk]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            now = loss(val).item()
        if now < best - 1e-7:
            best, best_state, wait = now, [p.detach().clone() for p in net.parameters()], 0
        else:
            wait += 1
            if wait >= patience:
                break
    with torch.no_grad():
        for p, q in zip(net.parameters(), best_state):
            p.copy_(q)
    net.eval()

    def predict(Z: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net(t(Z)).cpu().numpy()

    return predict


def factor_scorer(V: np.ndarray, device: str) -> Callable[[sp.csr_matrix], torch.Tensor]:
    """Scores candidate rows `V` for users given as rows of factors (a sparse matrix holding dense factors).

    Users whose factors are all zero, such as those with no plays left after hiding, score `-inf`.
    """
    VT = torch.from_numpy(np.asarray(V, np.float32)).to(device).T

    def score(U: sp.csr_matrix) -> torch.Tensor:
        u = torch.from_numpy(U.toarray().astype(np.float32)).to(device)
        return (u @ VT).masked_fill(~u.any(dim=1, keepdim=True), float("-inf"))

    return score


def constant_scorer(values: np.ndarray, device: str) -> Callable[[sp.csr_matrix], torch.Tensor]:
    """The same score for every user, such as an artist's size."""
    v = torch.from_numpy(np.asarray(values, np.float32)).to(device)
    return lambda X: v.expand(X.shape[0], -1).clone()


def random_scorer(n: int, device: str, seed: int = 0) -> Callable[[sp.csr_matrix], torch.Tensor]:
    """Random scores, the same for a given sequence of batches."""
    gen = torch.Generator().manual_seed(seed)
    return lambda X: torch.rand((X.shape[0], n), generator=gen).to(device)
