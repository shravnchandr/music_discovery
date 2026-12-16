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


def sampled_history(listens: pl.DataFrame, uids: np.ndarray, artists: np.ndarray, t0: int) -> pl.DataFrame:
    """Artists each user started before `t0` but never completed, latest start first within a user.

    A start is a 1-49% play, recommended or organic. `listens` has `artist_id`; `uids` and `artists` are sorted.
    Returns `uid`, `artist_id`, `last` (time of the latest start), `organic` (whether that start was) and `starts`.
    """
    ratio, time = pl.col("played_ratio_pct"), pl.col("timestamp")
    return (
        listens.filter((time < t0) & pl.col("artist_id").is_in(artists.tolist()) & (ratio >= 1))
        .join(pl.DataFrame({"uid": pl.Series(uids, dtype=listens.schema["uid"])}), on="uid", how="semi")
        .group_by("uid", "artist_id")
        .agg(
            best=ratio.max(), last=time.max(), organic=pl.col("is_organic").filter(time == time.max()).max() == 1, starts=pl.len()
        )
        .filter(pl.col("best") < COMPLETE_PCT)
        .drop("best")
        .sort(["uid", "last", "artist_id"], descending=[False, True, False])
    )


def sampled_artists(listens: pl.DataFrame, uids: np.ndarray, artists: np.ndarray, t0: int, k: int = K) -> np.ndarray:
    """Each user's `k` most recently sampled artists; see `sampled_history`."""
    out = np.full((len(uids), k), -1, dtype=np.int64)
    rows = sampled_history(listens, uids, artists, t0).with_columns(place=pl.int_range(pl.len()).over("uid")).filter(pl.col("place") < k)
    at = np.searchsorted(uids, rows["uid"].to_numpy()), rows["place"].to_numpy()
    out[at] = np.searchsorted(artists, rows["artist_id"].to_numpy())
    return out


def mix(first: np.ndarray, second: np.ndarray, n_first: int) -> np.ndarray:
    """The first `n_first` artists of one list, then the best of the other that are not already there.

    Empty places in `first` go to `second`, so a user who has sampled few artists gets more from the model.
    """
    out = np.full_like(first, -1)
    for r in range(len(first)):
        a = first[r, :n_first][first[r, :n_first] >= 0]
        b = second[r][(second[r] >= 0) & ~np.isin(second[r], a)]
        both = np.concatenate([a, b])[: out.shape[1]]
        out[r, : both.size] = both
    return out


def take_turns(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """One list from two, taking the best remaining artist from each in turn, without repeats.

    Any first part of the result is a fair share of both, which is not true of `mix`.
    """
    n, k = first.shape
    both = np.empty((n, 2 * k), dtype=np.int64)
    both[:, ::2], both[:, 1::2] = first, second
    order = np.argsort(both, axis=1, kind="stable")
    ranked = np.take_along_axis(both, order, axis=1)
    again = np.zeros_like(both, dtype=bool)
    np.put_along_axis(again, order[:, 1:], ranked[:, 1:] == ranked[:, :-1], axis=1)
    drop = again | (both < 0)
    keep = np.argsort(drop, axis=1, kind="stable")[:, :k]
    return np.where(np.take_along_axis(drop, keep, axis=1), -1, np.take_along_axis(both, keep, axis=1))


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


def listed(lists: np.ndarray, rows: np.ndarray, cols: np.ndarray, n_artists: int) -> np.ndarray:
    """For each target (`rows`, `cols`), whether that artist is in that user's list."""
    places = (np.arange(len(lists))[:, None] * n_artists + lists)[lists >= 0]
    return np.isin(np.asarray(rows, dtype=np.int64) * n_artists + cols, places)


def rank_in(lists: np.ndarray, rows: np.ndarray, cols: np.ndarray, n_artists: int) -> np.ndarray:
    """Each target's place in that user's list, counted from 0, or -1 if it is not there."""
    keys = (np.arange(len(lists))[:, None] * n_artists + lists).ravel()
    keys[lists.ravel() < 0] = -1
    order = np.argsort(keys)
    want = np.asarray(rows, dtype=np.int64) * n_artists + cols
    at = np.minimum(np.searchsorted(keys, want, sorter=order), keys.size - 1)
    return np.where(keys[order[at]] == want, order[at] % lists.shape[1], -1)
