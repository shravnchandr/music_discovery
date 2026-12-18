"""E08: artists who sound like a listener's recent favourites, from Yambda's audio embeddings.

Each listener is several separate tracks, not one average. Each artist is one vector (the average of their tracks)
or a few (their most completed tracks), never every track: otherwise an artist with 200 tracks would get 200 chances
to match. Only tracks passed in are used, so the caller decides what was known before the date.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import torch


def artist_vectors(
    owner: np.ndarray, vectors: np.ndarray, completers: np.ndarray, top: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """One row per artist (`top=None`, the normalised average) or up to `top` rows, their most completed tracks.

    `owner` gives each track's artist column, or -1 to skip it. Returns (artist of each row, unit vectors).
    """
    keep = np.flatnonzero(owner >= 0)
    keep = keep[np.lexsort((keep, -completers[keep], owner[keep]))]
    who = owner[keep]
    start = np.flatnonzero(np.r_[True, who[1:] != who[:-1]]) if keep.size else keep
    if top is not None:
        place = np.arange(keep.size) - np.repeat(start, np.diff(np.r_[start, keep.size]))
        keep = keep[place < top]
        return owner[keep], vectors[keep].astype(np.float32)
    total = np.add.reduceat(vectors[keep].astype(np.float32), start, axis=0)
    return who[start], total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-9)


def favourite_tracks(recent: sp.csr_matrix, owner: np.ndarray, n: int = 10) -> sp.csr_matrix:
    """Each user's `n` most played tracks in `recent`, at most one per artist; tracks with `owner` -1 are skipped."""
    rows, cols = [], []
    for u in range(recent.shape[0]):
        lo, hi = recent.indptr[u], recent.indptr[u + 1]
        at = recent.indices[lo:hi]
        at = at[np.lexsort((at, -recent.data[lo:hi]))]
        at = at[owner[at] >= 0]
        _, first = np.unique(owner[at], return_index=True)
        pick = at[np.sort(first)[:n]]
        rows.append(np.full(pick.size, u))
        cols.append(pick)
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(r.size, dtype=np.float32), (r, c)), shape=recent.shape)


def closeness(rows: torch.Tensor, sample: torch.Tensor, k: int = 10, chunk: int = 100_000) -> torch.Tensor:
    """Each row's average similarity to its `k` nearest vectors in `sample`. High for sounds that are close to everything."""
    k = min(k, sample.shape[0])
    return torch.cat([(rows[s : s + chunk] @ sample.T).topk(k, dim=1).values.mean(dim=1) for s in range(0, rows.shape[0], chunk)])


def audio_scorer(
    track_vectors: np.ndarray, rows: np.ndarray, device: str, hub: np.ndarray | None = None
) -> Callable[[sp.csr_matrix], torch.Tensor]:
    """Scores every row of `rows` by its best match among a user's favourite tracks (see `favourite_tracks`).

    With `hub`, a sample of other listeners' favourite vectors, similarities are corrected for sounds that are close to
    everything (cross-domain similarity local scaling): 2 * cosine, minus how close each side is to its neighbours.
    Users with no favourites score `-inf`.
    """
    R = torch.from_numpy(rows).to(device)
    crowded = None if hub is None else closeness(R, torch.from_numpy(hub.astype(np.float32)).to(device))

    def score(favourites: sp.csr_matrix) -> torch.Tensor:
        out = torch.full((favourites.shape[0], R.shape[0]), float("-inf"), device=device)
        if favourites.nnz == 0:
            return out
        Q = torch.from_numpy(track_vectors[favourites.indices].astype(np.float32)).to(device)
        sims = Q @ R.T
        if crowded is not None:
            own = sims.topk(min(10, sims.shape[1]), dim=1).values.mean(dim=1, keepdim=True)
            sims.mul_(2).sub_(own).sub_(crowded)  # in place: this is over 1 GB at full size
        for u in range(favourites.shape[0]):
            lo, hi = favourites.indptr[u], favourites.indptr[u + 1]
            if hi > lo:
                out[u] = sims[lo:hi].amax(dim=0)
        return out

    return score
