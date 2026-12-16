"""E08: loved discoveries of new artists, and how many come from smaller artists.

A discovery is a user's first organic completion of an artist they had not completed before `t0`. It is loved
if the user comes back organically on later days. Days are 24-hour bins counted from the discovery itself,
because Yambda's clock has an undisclosed origin. Everything here is a count; nothing is modelled.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from .skips import COMPLETE_PCT

DAY = 86400
HISTORY_DAYS = 30  # history a user needs before t0
WINDOW_DAYS = 14  # discoveries are collected for this long from t0
FOLLOW_DAYS = 30  # each discovery is followed for this long
RECENT_DAYS = 28  # artist size is measured over this long before t0
SPAN_DAYS = WINDOW_DAYS + FOLLOW_DAYS
SIZE_EDGES = (1, 5, 20, 100, 1000)
SIZE_LABELS = ("0", "1-4", "5-19", "20-99", "100-999", "1000+")


def cutoffs(t_max: int) -> dict[str, int]:
    """Three dates `SPAN_DAYS` apart: outcomes of one end where the next begins, and the last ends at `t_max`."""
    return {name: t_max - k * SPAN_DAYS * DAY for name, k in (("train", 3), ("validation", 2), ("final", 1))}


@dataclass
class Counts:
    """`artists` and `tracks` have one row per discovery; the other two describe the catalogue before `t0`."""

    artists: pl.DataFrame
    tracks: pl.DataFrame
    artist_stats: pl.DataFrame  # artist_id, listeners, plays (28 days before t0), tracks_heard
    item_stats: pl.DataFrame  # item_id, artist_id, completers (all users, any time before t0)
    users: pl.DataFrame  # eligible users: uid, history_days
    unmapped: int  # organic completions in the window on tracks with no known artist


def _return_days(org: pl.DataFrame, first: pl.DataFrame, key: str) -> pl.DataFrame:
    """Distinct 24-hour bins 1..29 after each row's `t1` that hold an organic completion of `key`."""
    return (
        org.select("uid", key, "timestamp")
        .join(first.select("uid", key, "t1"), on=["uid", key])
        .with_columns(day=(pl.col("timestamp") - pl.col("t1")) // DAY)
        .filter(pl.col("day").is_between(1, FOLLOW_DAYS - 1))
        .group_by("uid", key)
        .agg(return_days=pl.col("day").n_unique())
    )


def find_discoveries(listens: pl.DataFrame, t0: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, int]:
    """Discoveries of complete users' `listens` (uid, item_id, artist_id, timestamp, is_organic, played_ratio_pct).

    Returns artist-level discoveries, track-level ones, the eligible users, and the unmapped count.
    """
    ev = listens.filter(pl.col("timestamp") < t0 + SPAN_DAYS * DAY).with_columns(pl.col("timestamp").cast(pl.Int64))
    ev = ev.sort("uid", "timestamp", maintain_order=True)
    past = ev.filter(pl.col("timestamp") < t0)
    users = (
        past.group_by("uid")
        .agg(history_days=(t0 - pl.col("timestamp").min()) / DAY)
        .filter(pl.col("history_days") >= HISTORY_DAYS)
        .sort("uid")
    )
    complete = pl.col("played_ratio_pct") >= COMPLETE_PCT
    org = ev.filter((pl.col("timestamp") >= t0) & complete & (pl.col("is_organic") == 1)).join(users, on="uid", how="semi")
    in_window = pl.col("timestamp") < t0 + WINDOW_DAYS * DAY
    unmapped = org.filter(in_window & pl.col("artist_id").is_null()).height
    known = past.filter(complete & pl.col("artist_id").is_not_null()).select("uid", "artist_id").unique()
    org = (
        org.filter(pl.col("artist_id").is_not_null())
        .join(known, on=["uid", "artist_id"], how="anti")
        .sort("uid", "timestamp", "item_id")
    )
    # Plays that were at least started; a 0% play may never have been heard
    started = ev.filter((pl.col("played_ratio_pct") >= 1) & pl.col("artist_id").is_not_null())

    def build(key: str) -> pl.DataFrame:
        first = (
            org.group_by("uid", key, maintain_order=True)
            .agg(t1=pl.col("timestamp").first(), **({"item_id": pl.col("item_id").first()} if key == "artist_id" else {"artist_id": pl.col("artist_id").first()}))
            .filter(pl.col("t1") < t0 + WINDOW_DAYS * DAY)
        )
        before = (
            started.select("uid", key, "timestamp", "is_organic")
            .join(first.select("uid", key, "t1"), on=["uid", key])
            .filter(pl.col("timestamp") < pl.col("t1"))
            .group_by("uid", key)
            .agg(
                feed_before=(pl.col("is_organic") == 0).any(),
                heard_before_t0=(pl.col("timestamp") < t0).any(),
            )
        )
        return (
            first.join(_return_days(org, first, key), on=["uid", key], how="left")
            .join(before, on=["uid", key], how="left")
            .with_columns(
                pl.col("return_days").fill_null(0), pl.col("feed_before").fill_null(False), pl.col("heard_before_t0").fill_null(False)
            )
            .join(users, on="uid", how="left")
            .select("uid", "artist_id", "item_id", "t1", "return_days", "feed_before", "heard_before_t0", "history_days")
            .sort("uid", "artist_id", "item_id")
        )

    return build("artist_id"), build("item_id"), users, unmapped


def _catalogue(listens: pl.DataFrame, t0: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per-artist and per-track user counts before `t0`. Additive over shards of complete users."""
    past = listens.filter(pl.col("timestamp") < t0)
    recent = past.filter((pl.col("timestamp") >= t0 - RECENT_DAYS * DAY) & (pl.col("played_ratio_pct") >= 1))
    complete = pl.col("played_ratio_pct") >= COMPLETE_PCT
    artists = (
        recent.filter(pl.col("artist_id").is_not_null())
        .group_by("artist_id")
        .agg(listeners=pl.col("uid").n_unique().cast(pl.Int64), plays=complete.sum().cast(pl.Int64))
    )
    items = past.group_by("item_id").agg(
        artist_id=pl.col("artist_id").first(), completers=pl.col("uid").filter(complete).n_unique().cast(pl.Int64)
    )
    return artists, items


def count_discoveries(
    multi_event: pl.LazyFrame,
    artist_map: pl.LazyFrame,
    dates: dict[str, int],
    *,
    n_shards: int = 1,
    on_shard: Callable[[int, int], None] | None = None,
) -> dict[str, Counts]:
    """Counts for every date in `dates`, reading each shard of users once and no event past the last follow-up."""
    stop = max(dates.values()) + SPAN_DAYS * DAY
    lf = multi_event.filter((pl.col("event_type") == "listen") & (pl.col("timestamp") < stop)).select(
        "uid", "item_id", "timestamp", "is_organic", "played_ratio_pct"
    )
    am = primary_artist(artist_map)
    parts: dict[str, list[tuple]] = {d: [] for d in dates}
    # Files are sorted by uid, so ranges let Parquet skip most of the file for each shard
    uids = multi_event.select(pl.col("uid").unique()).collect()["uid"].sort().to_numpy()
    chunks = [c for c in np.array_split(uids, n_shards) if c.size]
    for shard, chunk in enumerate(chunks):
        ev = lf.filter(pl.col("uid").is_between(chunk[0], chunk[-1])).collect().join(am, on="item_id", how="left", maintain_order="left")
        for d, t0 in dates.items():
            parts[d].append((*find_discoveries(ev, t0), *_catalogue(ev, t0)))
        del ev
        gc.collect()
        if on_shard is not None:
            on_shard(shard + 1, len(chunks))

    out = {}
    for d, rows in parts.items():
        artists, tracks, users, unmapped, a_stats, i_stats = zip(*rows)
        items = pl.concat(i_stats).group_by("item_id").agg(pl.col("artist_id").first(), pl.col("completers").sum()).sort("item_id")
        heard = items.drop_nulls("artist_id").group_by("artist_id").agg(tracks_heard=pl.len().cast(pl.Int64))
        stats = (
            heard.join(pl.concat(a_stats).group_by("artist_id").agg(pl.all().sum()), on="artist_id", how="left")
            .with_columns(pl.col("listeners", "plays").fill_null(0))
            .select("artist_id", "listeners", "plays", "tracks_heard")
            .sort("artist_id")
        )
        out[d] = Counts(
            pl.concat(artists).sort("uid", "artist_id"), pl.concat(tracks).sort("uid", "item_id"), stats, items,
            pl.concat(users).sort("uid"), sum(unmapped),
        )  # fmt: skip
    return out


def primary_artist(artist_map: pl.LazyFrame) -> pl.DataFrame:
    """One artist per track: the lowest ID if a track has several."""
    am = artist_map.select("item_id", "artist_id").collect().sort("item_id", "artist_id")
    return am.unique("item_id", keep="first", maintain_order=True)


def size_cutoff(artist_stats: pl.DataFrame, share: float) -> int:
    """Listener count `L` such that artists with at least `L` listeners hold at least `share` of recent plays.

    Artists with fewer than `L` listeners are "smaller". Using a count keeps equal-sized artists together.
    """
    by = artist_stats.group_by("listeners").agg(pl.col("plays").sum()).sort("listeners", descending=True)
    held = by["plays"].cum_sum().to_numpy()
    if held.size == 0 or held[-1] == 0:
        return 0
    return int(by["listeners"][int(np.searchsorted(held, share * held[-1] - 1e-9))])


def describe(rows: pl.DataFrame, c: Counts, cutoff: int, embedded: np.ndarray, *, min_users: int = 5) -> pl.DataFrame:
    """Attach artist size and reachability to discoveries. `item_id` is the track the discovery started with.

    `reach` says what a model fitted at `t0` could do with that track: `modelled` (enough completions),
    `audio only` (logged before `t0` and has an embedding), `no audio`, or `not in the log yet`. Logged means
    any listen event by any user, including a 0% play: it shows the track existed, which is what rules out a leak.
    `artist_reach` says the same for the best of the artist's tracks, which is what matters when finding the
    artist is the goal: an artist is `audio only` if none of their tracks is modelled but one has an embedding.
    """
    items = with_audio(c.item_stats, embedded)
    artists = (
        items.drop_nulls("artist_id")
        .group_by("artist_id")
        .agg(_best=pl.col("completers").max(), _audio=pl.col("embedded").any())
    )

    def reach(completers: str, audio: str) -> pl.Expr:
        return (
            pl.when(pl.col(completers) >= min_users)
            .then(pl.lit("modelled"))
            .when(pl.col(completers).is_null())
            .then(pl.lit("not in the log yet"))
            .when(pl.col(audio))
            .then(pl.lit("audio only"))
            .otherwise(pl.lit("no audio"))
        )

    return (
        rows.join(c.artist_stats.select("artist_id", "listeners"), on="artist_id", how="left")
        .join(items.drop("artist_id"), on="item_id", how="left")
        .join(artists, on="artist_id", how="left")
        .with_columns(pl.col("listeners").fill_null(0))
        .with_columns(
            smaller=pl.col("listeners") < cutoff,
            size=size_label(pl.col("listeners")),
            reach=reach("completers", "embedded"),
            artist_reach=reach("_best", "_audio"),
        )
        .drop("_best", "_audio")
    )


def with_audio(items: pl.DataFrame, embedded: np.ndarray) -> pl.DataFrame:
    """Add an `embedded` flag to rows with an `item_id`."""
    ids = pl.DataFrame({"item_id": pl.Series(np.unique(embedded), dtype=items.schema["item_id"])})
    return items.join(ids.with_columns(embedded=pl.lit(True)), on="item_id", how="left", maintain_order="left").with_columns(
        pl.col("embedded").fill_null(False)
    )


def size_label(listeners: pl.Expr) -> pl.Expr:
    return listeners.cut([e - 0.5 for e in SIZE_EDGES], labels=list(SIZE_LABELS)).cast(pl.String)


def smallest_gain(n_users: float, recall: float, *, churn: float = 1.5) -> float:
    """Rough smallest relative Recall gain found with 80% power at the 5% level, one target per user.

    `churn` is the share of users whose hit changes between two models, as a multiple of `recall`. It is an
    assumption, so this is a planning figure only.
    """
    return 2.8 * np.sqrt(churn * recall / n_users) / recall if n_users > 0 else float("inf")


def users_needed(gain: float, recall: float, *, churn: float = 1.5) -> float:
    """Users with a target needed to find a relative `gain`: the inverse of `smallest_gain`."""
    return 2.8**2 * churn / (recall * gain**2)


def embedded_item_ids() -> np.ndarray:
    """IDs of all tracks with an audio embedding, read without downloading the vectors (13.8 GB).

    The file's own statistics show no missing vectors in any row group (checked 2026-12-15).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    from .data import HF_REPO

    with HfFileSystem().open(f"datasets/{HF_REPO}/embeddings.parquet", "rb") as f:
        pf = pq.ParquetFile(f)
        return np.unique(pf.read(columns=["item_id"])["item_id"].to_numpy())
