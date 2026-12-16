"""E08: lists of 20 new artists, the simple ways to build them, and how many loved discoveries they contain.

Lists are arrays of artist columns, best first, with -1 for an empty place. Every function is per user and leaves
the choice of candidate artists to the caller.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from .skips import COMPLETE_PCT

K = 20


def sampled_artists(listens: pl.DataFrame, uids: np.ndarray, artists: np.ndarray, t0: int, k: int = K) -> np.ndarray:
    """Artists each user started before `t0` but never completed, latest start first.

    A start is a 1-49% play, recommended or organic. `listens` has `artist_id`; `uids` and `artists` are sorted.
    """
    out = np.full((len(uids), k), -1, dtype=np.int64)
    ratio = pl.col("played_ratio_pct")
    rows = (
        listens.filter((pl.col("timestamp") < t0) & pl.col("artist_id").is_in(artists.tolist()) & (ratio >= 1))
        .join(pl.DataFrame({"uid": pl.Series(uids, dtype=listens.schema["uid"])}), on="uid", how="semi")
        .group_by("uid", "artist_id")
        .agg(best=ratio.max(), last=pl.col("timestamp").max())
        .filter(pl.col("best") < COMPLETE_PCT)
        .sort(["uid", "last", "artist_id"], descending=[False, True, False])
        .with_columns(place=pl.int_range(pl.len()).over("uid"))
        .filter(pl.col("place") < k)
    )
    at = np.searchsorted(uids, rows["uid"].to_numpy()), rows["place"].to_numpy()
    out[at] = np.searchsorted(artists, rows["artist_id"].to_numpy())
    return out


def fill(lists: np.ndarray, known: sp.csr_matrix, order: np.ndarray) -> np.ndarray:
    """Fill empty places with the first artists in `order` the user does not know and that are not listed yet."""
    out = lists.copy()
    for r in np.flatnonzero((lists < 0).any(axis=1)):
        have = out[r][out[r] >= 0]
        skip = np.concatenate([known.indices[known.indptr[r] : known.indptr[r + 1]], have])
        head = order[: skip.size + out.shape[1]]
        extra = head[~np.isin(head, skip)][: out.shape[1] - have.size]
        out[r] = -1
        out[r, : have.size + extra.size] = np.concatenate([have, extra])
    return out


def with_quota(lists: np.ndarray, smaller_lists: np.ndarray, smaller: np.ndarray, quota: int) -> np.ndarray:
    """Give smaller artists at least `quota` places, replacing the lowest-ranked larger artists.

    `smaller_lists` holds each user's best smaller artists by the same model. Both inputs are full lists.
    Lists that already have enough smaller artists are unchanged. Order within a changed list has no meaning.
    """
    if (lists < 0).any() or (smaller_lists[:, :quota] < 0).any():
        raise ValueError("Fill the lists first")
    small = smaller[lists]
    need = small.sum(axis=1) < quota
    larger_first = np.take_along_axis(lists, np.argsort(small, axis=1, kind="stable"), axis=1)
    out = lists.copy()
    out[need] = np.hstack([larger_first[need, : lists.shape[1] - quota], smaller_lists[need, :quota]])
    return out


def found(lists: np.ndarray, rows: np.ndarray, cols: np.ndarray, n_artists: int) -> np.ndarray:
    """True for each place holding one of the user's targets. Targets are (`rows`, `cols`) pairs."""
    keys = np.asarray(rows, dtype=np.int64) * n_artists + cols
    return np.isin(np.arange(len(lists))[:, None] * n_artists + lists, keys) & (lists >= 0)
