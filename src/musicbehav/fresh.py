"""E08: fresh Yambda-5B users, for choosing between models and for the final test.

Models are fitted on the 500M users. Fresh users are only scored, from their own plays before the date.
Both files use the same user and track IDs, and the 500M users are part of the 5B file, so they are dropped by ID.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import scipy.sparse as sp

from .benchmark import MIN_DECAY_WEIGHT
from .discovery import DAY, HISTORY_DAYS
from .skips import COMPLETE_PCT

SPLIT_SEED = 20261215  # fixed before any fresh user's plays were read; never change it
FINAL_SHARE = 0.6
EVENT_COLUMNS = ["uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "event_type"]


def is_final(uids: np.ndarray, seed: int = SPLIT_SEED, share: float = FINAL_SHARE) -> np.ndarray:
    """True for final-test users, False for validation users.

    The group depends only on the user's ID and the seed, through a SplitMix64 hash. It is the same in every run
    and for any subset of users, and does not follow ID order or spacing (the 500M users are every tenth ID).
    """
    with np.errstate(over="ignore"):
        z = np.asarray(uids).astype(np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / 2.0**53 < share


class UserFile:
    """An event file sorted by `uid`, read one range of users at a time.

    Polars cannot open the 5B file at all: it has 4.79 billion rows, over Polars' limit of 2^32 - 1 per file.
    """

    def __init__(self, source: str | Path | BinaryIO):
        self._file = pq.ParquetFile(source, read_dictionary=["event_type"])
        meta = self._file.metadata
        at = self._file.schema_arrow.get_field_index("uid")
        stats = [meta.row_group(r).column(at).statistics for r in range(meta.num_row_groups)]
        self._first, self._last = np.array([s.min for s in stats]), np.array([s.max for s in stats])
        if (self._first[1:] < self._last[:-1]).any():
            raise ValueError("File is not sorted by uid")

    def user_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """Every user ID and their row counts. Reads only `uid`."""
        ids, counts = [], []
        for r in range(self._first.size):
            u, n = np.unique(self._file.read_row_group(r, columns=["uid"])["uid"].to_numpy(), return_counts=True)
            ids.append(u)
            counts.append(n)
        uids, at = np.unique(np.concatenate(ids), return_inverse=True)
        return uids, np.bincount(at, weights=np.concatenate(counts)).astype(np.int64)

    def users(self, first: int, last: int, columns: list[str] | None = None) -> pl.LazyFrame:
        """All events of users `first` to `last`, both included, in file order."""
        groups = np.flatnonzero((self._last >= first) & (self._first <= last))
        table = self._file.read_row_groups(groups.tolist(), columns=columns or EVENT_COLUMNS)
        return pl.from_arrow(table).lazy().filter(pl.col("uid").is_between(first, last))


def modelled_items(multi_event: pl.LazyFrame, t0: int, min_users: int = 5) -> np.ndarray:
    """Sorted IDs of tracks completed by at least `min_users` users before `t0`."""
    return (
        multi_event.filter(
            (pl.col("event_type") == "listen") & (pl.col("timestamp") < t0) & (pl.col("played_ratio_pct") >= COMPLETE_PCT)
        )
        .select("uid", "item_id")
        .unique()
        .group_by("item_id")
        .len()
        .filter(pl.col("len") >= min_users)
        .sort("item_id")
        .collect()["item_id"]
        .to_numpy()
    )


@dataclass
class Profiles:
    """Completed plays before the date, one row per user. Columns follow the `items` and `artists` passed in."""

    uids: np.ndarray
    plays: sp.csr_matrix  # completed plays per track
    recent: dict[float, sp.csr_matrix]  # the same by half-life: each play counts half as much every that many days
    known: sp.csr_matrix  # 1 for artists with a completed play, whether or not that track is modelled
    artist_plays: sp.csr_matrix  # completed plays per artist, over all their tracks
    artist_recent: dict[float, sp.csr_matrix]  # the same by half-life


def read_profiles(
    multi_event: pl.LazyFrame,
    uids: np.ndarray,
    t0: int,
    items: np.ndarray,
    artists: np.ndarray,
    artist_map: pl.DataFrame,
    *,
    half_lives: tuple[float, ...],
    history_days: float = HISTORY_DAYS,
) -> Profiles:
    """Profiles of those `uids` with at least `history_days` of history, from their listens before `t0` only.

    `uids`, `items` and `artists` are sorted; `artist_map` has one artist per track.
    """
    uids = np.asarray(uids)
    want = pl.DataFrame({"uid": pl.Series(uids, dtype=multi_event.collect_schema()["uid"])})
    ev = (
        multi_event.filter(
            (pl.col("event_type") == "listen") & (pl.col("timestamp") < t0) & pl.col("uid").is_between(int(uids[0]), int(uids[-1]))
        )
        .select("uid", "item_id", "timestamp", "played_ratio_pct")
        .collect()
        .join(want, on="uid", how="semi")
        .with_columns(pl.col("timestamp").cast(pl.Int64))
    )
    users = ev.group_by("uid").agg(pl.col("timestamp").min()).filter(pl.col("timestamp") <= t0 - history_days * DAY)["uid"].sort()
    age = (pl.col("timestamp") - t0) * (np.log(2.0) / DAY)
    pairs = (
        ev.filter(pl.col("played_ratio_pct") >= COMPLETE_PCT)
        .join(users.to_frame(), on="uid", how="semi")
        .with_columns((age / h).exp().clip(lower_bound=MIN_DECAY_WEIGHT).alias(f"w{h}") for h in half_lives)
        .group_by("uid", "item_id")
        .agg(pl.len().alias("plays"), *(pl.col(f"w{h}").sum() for h in half_lives))
        .join(artist_map, on="item_id", how="left")
        .sort("uid", "item_id")
    )
    ids = users.to_numpy()
    weights = ["plays", *(f"w{h}" for h in half_lives)]
    by_artist = pairs.drop_nulls("artist_id").group_by("uid", "artist_id").agg(pl.col(weights).sum()).sort("uid", "artist_id")

    def place(values: np.ndarray, into: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at = np.minimum(np.searchsorted(into, values), into.size - 1)
        return at, into[at] == values

    def matrices(rows: pl.DataFrame, key: str, into: np.ndarray) -> list[sp.csr_matrix]:
        row = np.searchsorted(ids, rows["uid"].to_numpy())
        at, ok = place(rows[key].to_numpy(), into)
        shape = (ids.size, into.size)
        return [sp.csr_matrix((rows[w].to_numpy()[ok].astype(np.float32), (row[ok], at[ok])), shape=shape) for w in weights]

    plays, *recent = matrices(pairs, "item_id", items)
    artist_plays, *artist_recent = matrices(by_artist, "artist_id", artists)
    known = artist_plays.copy()
    known.data[:] = 1.0
    return Profiles(ids, plays, dict(zip(half_lives, recent)), known, artist_plays, dict(zip(half_lives, artist_recent)))
