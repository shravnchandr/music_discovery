"""E10: mixing new artists with known ones, on one score scale or with a fixed number of places.

Each user has two ranked lists, known artists and new ones, each with its scores. With one scale, a new artist's
score is multiplied by `c` and both lists are merged; with fixed places, the first `m` new artists and the first
`K - m` known ones are taken. The scale `c` is found from scores alone, never from outcomes.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import torch


def top_scores(
    score: Callable[[sp.csr_matrix], torch.Tensor],
    users: sp.csr_matrix,
    known: sp.csr_matrix,
    cols: np.ndarray,
    k: int,
    *,
    batch: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Each user's top `k` of the artists `cols`, leaving out those in `known`, with their scores.

    `score` returns one score per entry of `cols`, which are artist columns of `known` (each at most once). Returns
    artist columns and scores, best first; places with nothing left are -1 and `-inf`.
    """
    cols = np.asarray(cols, dtype=np.int64)
    assert np.unique(cols).size == cols.size
    pos = np.full(known.shape[1], -1, dtype=np.int64)
    pos[cols] = np.arange(cols.size)
    width = min(k, cols.size)
    ids = np.full((users.shape[0], k), -1, dtype=np.int64)
    vals = np.full((users.shape[0], k), -np.inf, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, users.shape[0], batch):
            sc = score(users[s : s + batch]).float()
            had = known[s : s + batch].tocoo()
            p = pos[had.col]
            ok = p >= 0
            if ok.any():
                sc[torch.from_numpy(had.row[ok].astype(np.int64)).to(sc.device), torch.from_numpy(p[ok]).to(sc.device)] = float("-inf")
            v, at = torch.topk(sc, width, dim=1)
            v, at = v.cpu().numpy(), at.cpu().numpy()
            ids[s : s + batch, :width] = np.where(np.isfinite(v), cols[at], -1)
            vals[s : s + batch, :width] = v
    return ids, vals


def new_in_top(known_vals: np.ndarray, new_vals: np.ndarray, c: float, k: int) -> np.ndarray:
    """How many new artists each user's merged top `k` holds when new scores are multiplied by `c` (> 0).

    Both score arrays are sorted best first and at least `k` wide. The `j`-th new artist gets in exactly when it
    beats the known artist at place `k - j + 1`; ties go to the known artist.
    """
    assert c > 0
    kv, nv = known_vals[:, :k], new_vals[:, :k]
    with np.errstate(invalid="ignore", over="ignore"):
        return (c * nv > kv[:, ::-1]).sum(axis=1)


def scale_for_share(known_vals: np.ndarray, new_vals: np.ndarray, share: float, k: int, *, iterations: int = 200) -> tuple[float, float]:
    """The scale at which new artists take on average `share` of the first `k` places, and the share it gives.

    Searched on a log scale. Counts are steps, so the share found is the closest reachable one.
    """
    lo, hi = -12.0, 12.0
    best = (np.inf, 1.0, 0.0)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        got = new_in_top(known_vals, new_vals, 10.0**mid, k).mean() / k
        best = min(best, (abs(got - share), 10.0**mid, got))
        if got < share:
            lo = mid
        else:
            hi = mid
    return best[1], best[2]


def merge(known_ids: np.ndarray, new_ids: np.ndarray, counts: np.ndarray, k: int) -> np.ndarray:
    """Lists of `k`: each user's first `counts` new artists, then their first `k - counts` known ones."""
    counts = np.broadcast_to(np.asarray(counts), (known_ids.shape[0],))
    j = np.arange(k)
    take_new = j[None, :] < counts[:, None]
    from_known = np.clip(j[None, :] - counts[:, None], 0, known_ids.shape[1] - 1)
    from_new = np.clip(j, 0, new_ids.shape[1] - 1)[None, :].repeat(known_ids.shape[0], 0)
    return np.where(take_new, np.take_along_axis(new_ids, from_new, 1), np.take_along_axis(known_ids, from_known, 1))
