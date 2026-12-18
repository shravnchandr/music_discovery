"""E08: a ranking model that chooses 20 new artists from several sources of candidates.

Everything about one date lives in a `World`: models, artist sizes and sounds, all built from plays before that date.
Training rows come from an earlier `World` than the one used for testing, so nothing is learned from the test period.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

from .discovery import DAY, RECENT_DAYS
from .skips import COMPLETE_PCT

N_WIDE, N_SMALL, N_TAIL, N_SAMPLED = 500, 1_000, 500, 200

BASE = (
    "als", "als_rank", "als_gap", "knn", "knn_rank", "audio_best", "audio_top3",
    "listeners", "trend", "completers", "organic_share", "smaller",
    "user_artists", "user_plays", "user_recent", "user_smaller",
)  # fmt: skip
OTHERS = ("completion_share",)  # how often other listeners complete the artist
WHEN = ("sampled", "days_since")
DETAILS = ("last_organic", "starts", "organic_starts", "best_ratio", "mean_ratio", "starts_7d", "tracks")
FEATURES = (*BASE, *OTHERS, *WHEN, *DETAILS)


@dataclass
class World:
    """What was known at `t0`. Arrays over artists follow `artists` (sorted IDs)."""

    t0: int
    artists: np.ndarray
    smaller: np.ndarray
    about: np.ndarray  # listeners, trend, completers, organic_share, completion_share
    als: Callable[[sp.csr_matrix], torch.Tensor]  # from recent plays per artist, 7-day half-life
    knn: Callable[[sp.csr_matrix], torch.Tensor]  # from recent plays per artist, 1-day half-life
    sound: np.ndarray  # one unit vector per artist, zeros if there is no audio
    track_sound: np.ndarray  # one unit vector per track, for favourites
    device: str


@dataclass
class Rows:
    """One row per user and candidate, sorted by user then artist. `core` is False for artists only there as sampled."""

    user: np.ndarray
    artist: np.ndarray
    X: np.ndarray
    core: np.ndarray


def artist_table(multi_event: pl.LazyFrame, artist_map: pl.DataFrame, t0: int) -> pl.DataFrame:
    """Per artist over the 28 days before `t0`: listeners, the change from the 28 days before that, and play shares."""
    t = pl.col("timestamp").cast(pl.Int64)
    now = t >= t0 - RECENT_DAYS * DAY
    return (
        multi_event.filter(
            (pl.col("event_type") == "listen") & (t < t0) & (t >= t0 - 2 * RECENT_DAYS * DAY) & (pl.col("played_ratio_pct") >= 1)
        )
        .select("uid", "item_id", "is_organic", "played_ratio_pct", now=now)
        .join(artist_map.lazy(), on="item_id")
        .group_by("artist_id")
        .agg(
            listeners=pl.col("uid").filter("now").n_unique().cast(pl.Int64),
            before=pl.col("uid").filter(~pl.col("now")).n_unique().cast(pl.Int64),
            organic_share=(pl.col("is_organic") == 1).filter("now").mean(),
            completion_share=(pl.col("played_ratio_pct") >= COMPLETE_PCT).filter("now").mean(),
        )
        .with_columns(trend=(pl.col("listeners") + 1).log() - (pl.col("before") + 1).log())
        .sort("artist_id")
        .collect()
    )


def sampled_details(listens: pl.DataFrame, uids: np.ndarray, artists: np.ndarray, t0: int) -> pl.DataFrame:
    """Like `artist_lists.sampled_history`, with more about how the user sampled each artist."""
    ratio, time, organic = pl.col("played_ratio_pct"), pl.col("timestamp").cast(pl.Int64), pl.col("is_organic") == 1
    return (
        listens.filter((time < t0) & (ratio >= 1))
        .join(pl.DataFrame({"artist_id": pl.Series(artists, dtype=listens.schema["artist_id"])}), on="artist_id", how="semi")
        .join(pl.DataFrame({"uid": pl.Series(uids, dtype=listens.schema["uid"])}), on="uid", how="semi")
        .group_by("uid", "artist_id")
        .agg(
            last=time.max(), best_ratio=ratio.max(), mean_ratio=ratio.mean(), starts=pl.len(), organic_starts=organic.sum(),
            last_organic=organic.filter(time == time.max()).max(), starts_7d=(time >= t0 - 7 * DAY).sum(),
            tracks=pl.col("item_id").n_unique(),
        )  # fmt: skip
        .filter(pl.col("best_ratio") < COMPLETE_PCT)
        .with_columns(days_since=(t0 - pl.col("last")) / DAY, sampled=pl.lit(1.0))
        .sort(["uid", "last", "artist_id"], descending=[False, True, False])
    )


def candidates(
    w: World,
    recent7: sp.csr_matrix,
    recent1: sp.csr_matrix,
    plays: sp.csr_matrix,
    known: sp.csr_matrix,
    favourites: sp.csr_matrix,
    details: pl.DataFrame,
    uids: np.ndarray,
    *,
    batch: int = 128,
) -> Rows:
    """Candidates and their features for `uids` (sorted), one row of each matrix per user.

    Sources: ALS's first 500 over all artists and first 1,000 smaller ones, KNN's first 500 smaller ones, and the 200
    most recently sampled. Artists the user has completed are left out. Missing values are NaN.
    """
    n, dev = w.artists.size, w.device
    small = torch.from_numpy(w.smaller).to(dev)
    sound = torch.from_numpy(w.sound).to(dev)
    silent = ~sound.any(dim=1)
    d_user = np.searchsorted(uids, details["uid"].to_numpy())
    d_artist = np.searchsorted(w.artists, details["artist_id"].to_numpy())
    place = details.select(pl.int_range(pl.len()).over("uid")).to_series().to_numpy()
    own = np.column_stack([details[c].cast(pl.Float32).to_numpy() for c in (*WHEN, *DETAILS)]) if details.height else np.zeros((0, 9), np.float32)
    total, close = np.asarray(plays.sum(axis=1)).ravel(), np.asarray(recent7.sum(axis=1)).ravel()
    about_user = np.column_stack(
        [np.log1p(known.getnnz(axis=1)), np.log1p(total), np.log1p(close), (plays @ w.smaller.astype(np.float32)) / np.maximum(total, 1)]
    ).astype(np.float32)
    about = np.column_stack([np.log1p(w.about[:, 0]), w.about[:, 1], np.log1p(w.about[:, 2]), w.about[:, 3]]).astype(np.float32)

    def first(scores: torch.Tensor, k: int, member: torch.Tensor) -> None:
        value, at = scores.topk(min(k, n), dim=1)
        r, c = torch.nonzero(torch.isfinite(value), as_tuple=True)
        member[r, at[r, c]] = True

    def rank(scores: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(scores, dim=1, descending=True, stable=True)
        out = torch.empty_like(order)
        out.scatter_(1, order, torch.arange(n, device=dev).expand_as(order))
        return torch.log1p(out.float()).masked_fill(~torch.isfinite(scores), float("nan"))

    users, cols, blocks, cores = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(uids), batch):
            e = min(s + batch, len(uids))
            had = known[s:e].tocoo()
            had = torch.from_numpy(had.row.astype(np.int64)).to(dev), torch.from_numpy(had.col.astype(np.int64)).to(dev)
            als, knn = w.als(recent7[s:e]), w.knn(recent1[s:e])
            als[had], knn[had] = float("-inf"), float("-inf")
            core = torch.zeros((e - s, n), dtype=torch.bool, device=dev)
            first(als, N_WIDE, core)
            first(als.masked_fill(~small, float("-inf")), N_SMALL, core)
            first(knn.masked_fill(~small, float("-inf")), N_TAIL, core)
            member = core.clone()
            pick = (d_user >= s) & (d_user < e) & (place < N_SAMPLED)
            member[torch.from_numpy(d_user[pick] - s).to(dev), torch.from_numpy(d_artist[pick]).to(dev)] = True
            member[had] = False
            at = torch.nonzero(member, as_tuple=True)

            heard = torch.full((e - s, n), float("nan"), device=dev)
            near = heard.clone()
            fav = favourites[s:e]
            sims = torch.from_numpy(w.track_sound[fav.indices].astype(np.float32)).to(dev) @ sound.T
            for u in range(e - s):
                mine = sims[fav.indptr[u] : fav.indptr[u + 1]]
                if mine.shape[0]:
                    t = mine.topk(min(3, mine.shape[0]), dim=0).values
                    heard[u], near[u] = t[0], t.mean(dim=0)
            heard[:, silent], near[:, silent] = float("nan"), float("nan")
            model = [als, rank(als), als - als.amax(dim=1, keepdim=True), knn, rank(knn), heard, near]
            blocks.append(torch.stack([torch.where(torch.isinf(m[at]), torch.nan, m[at]) for m in model], dim=1).cpu().numpy())
            cores.append(core[at].cpu().numpy())
            users.append(at[0].cpu().numpy() + s)
            cols.append(at[1].cpu().numpy())
    user, artist = np.concatenate(users), np.concatenate(cols)
    X = np.full((user.size, len(FEATURES)), np.nan, dtype=np.float32)
    X[:, :7] = np.concatenate(blocks)
    X[:, 7:11] = about[artist]
    X[:, 11] = w.smaller[artist]
    X[:, 12:16] = about_user[user]
    X[:, 16] = w.about[artist, 4]
    X[:, FEATURES.index("sampled")] = 0
    if d_user.size:
        keys = d_user * n + d_artist
        order = np.argsort(keys)
        want = user * n + artist
        hit = np.minimum(np.searchsorted(keys, want, sorter=order), keys.size - 1)
        ok = keys[order[hit]] == want
        X[np.ix_(ok, range(17, len(FEATURES)))] = own[order[hit[ok]]]
    return Rows(user, artist, X, np.concatenate(cores))


def shuffle_details(rows: Rows, rng: np.random.Generator) -> np.ndarray:
    """`X` with each user's sampling details swapped between the artists they sampled. Dates stay in place."""
    X = rows.X.copy()
    at = np.flatnonzero(X[:, FEATURES.index("sampled")] == 1)
    mixed = at[np.lexsort((rng.random(at.size), rows.user[at]))]
    cols = [FEATURES.index(c) for c in DETAILS]
    X[np.ix_(at, cols)] = rows.X[np.ix_(mixed, cols)]
    return X


def training_sample(user: np.ndarray, y: np.ndarray, n_negatives: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Rows to train on: every loved artist and up to `n_negatives` random others per user who has one.

    Returns row positions and weights. Each user's weights are 1 / their loved artists, as in per-user Recall.
    """
    loved = np.bincount(user, y, minlength=user.max() + 1)
    order = np.lexsort((rng.random(user.size), y, user))  # within a user: others first, in random order
    start = np.searchsorted(user[order], user[order])
    place = np.arange(user.size) - start
    keep = order[((place < n_negatives) | (y[order] == 1)) & (loved[user[order]] > 0)]
    keep.sort()
    return keep, (1.0 / loved[user[keep]]).astype(np.float32)


def top_lists(user: np.ndarray, artist: np.ndarray, score: np.ndarray, n_users: int, k: int = 20) -> np.ndarray:
    """Each user's `k` highest-scoring artists, best first; -1 for empty places. Ties go to the lower artist column."""
    order = np.lexsort((artist, -score, user))
    place = np.arange(user.size) - np.searchsorted(user[order], user[order])
    keep = place < k
    out = np.full((n_users, k), -1, dtype=np.int64)
    out[user[order][keep], place[keep]] = artist[order][keep]
    return out
