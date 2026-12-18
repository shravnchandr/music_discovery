"""Controlled skip disentanglement, satiation density, gap dose-response, and audio context.

All Yambda timestamps are in **seconds** (binned to 5 s) marking **when playback ended**.
All history features (`prior_*`, `recent_7d_plays`, `prev_comp_item`, warm-up centroids)
are strictly causal (past-only). All observation windows enforce a **per-user** warm-up
so late-starting users' existing favourites are not mislabelled as unseen.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .evaluate import paired_user_ci, ratio_of_ratios_ci, user_mean_ci, user_ratio_ci

COMPLETE_PCT = 50  # Standard Yambda positive-listen threshold (played_ratio_pct >= 50)


def prepare_listens(
    multi_event: pl.DataFrame | pl.LazyFrame,
    artist_map: pl.DataFrame | pl.LazyFrame | None = None,
    *,
    session_gap_sec: int = 1800,
) -> pl.DataFrame:
    """Extract listen events with sessions, dwell seconds, and strictly causal prior history.

    Guarantees:
    - Timestamps are in seconds.
    - Sorted stably by `(uid, timestamp)`.
    - Joining `artist_map` never duplicates rows (keeps one artist per `item_id`).
    - All `prior_*`, `prev_*`, and `user_first_ts` fields are causally safe (or user start time).
    """
    lf = multi_event.lazy() if isinstance(multi_event, pl.DataFrame) else multi_event
    listens = (
        lf.filter(pl.col("event_type") == "listen")
        .select(
            "uid",
            "item_id",
            "timestamp",
            "is_organic",
            "played_ratio_pct",
            "track_length_seconds",
        )
        .with_row_index("_orig_row")
    )

    if artist_map is not None:
        am = artist_map.lazy() if isinstance(artist_map, pl.DataFrame) else artist_map
        am = am.select("item_id", "artist_id").unique(subset=["item_id"], keep="first")
        listens = listens.join(am, on="item_id", how="left")

    # Sort AFTER the join by (uid, timestamp, _orig_row) so Polars' parallel hash-join
    # cannot scramble either timestamp order OR file order among same-timestamp ties!
    listens = listens.sort(["uid", "timestamp", "_orig_row"]).drop("_orig_row")

    is_comp = (pl.col("played_ratio_pct") >= COMPLETE_PCT).cast(pl.UInt32)

    df = (
        listens.with_columns(
            is_complete=is_comp,
            dwell_seconds=(
                pl.col("track_length_seconds").cast(pl.Float32)
                * pl.col("played_ratio_pct").clip(lower_bound=0).cast(pl.Float32)
                / 100.0
            ),
            user_first_ts=pl.col("timestamp").min().over("uid"),
            dt_prev_sec=(
                pl.col("timestamp").cast(pl.Int64) - pl.col("timestamp").shift(1).over("uid").cast(pl.Int64)
            ),
        )
        .with_columns(
            session_id=(
                (pl.col("dt_prev_sec").is_null() | (pl.col("dt_prev_sec") > session_gap_sec))
                .cast(pl.UInt32)
                .cum_sum()
                .over("uid")
            ),
            prior_exposures=pl.int_range(0, pl.len(), dtype=pl.UInt32).over(["uid", "item_id"]),
            prior_completions=(pl.col("is_complete").cum_sum().over(["uid", "item_id"]) - pl.col("is_complete")),
            prev_item_ratio=pl.col("played_ratio_pct").shift(1).over(["uid", "item_id"]),
            dt_since_item_sec=(
                pl.col("timestamp").cast(pl.Int64)
                - pl.col("timestamp").shift(1).over(["uid", "item_id"]).cast(pl.Int64)
            ),
        )
        .with_columns(
            pos_in_session=pl.int_range(0, pl.len(), dtype=pl.UInt32).over(["uid", "session_id"]),
            first_play_is_organic=pl.col("is_organic").first().over(["uid", "item_id"]),
            prev_item_session_id=pl.col("session_id").shift(1).over(["uid", "item_id"]),
            # Strictly causal previous completed track within the SAME session
            prev_comp_item_in_session=(
                pl.when(pl.col("is_complete") == 1)
                .then(pl.col("item_id"))
                .otherwise(None)
                .forward_fill()
                .shift(1)
                .over(["uid", "session_id"])
            ),
        )
    )

    if artist_map is not None:
        df = df.with_columns(
            prior_artist_completions=(
                pl.when(pl.col("artist_id").is_not_null())
                .then(pl.col("is_complete").cum_sum().over(["uid", "artist_id"]) - pl.col("is_complete"))
                .otherwise(None)
            ),
            prev_comp_artist_in_session=(
                pl.when(pl.col("is_complete") == 1)
                .then(pl.col("artist_id"))
                .otherwise(None)
                .forward_fill()
                .shift(1)
                .over(["uid", "session_id"])
            ),
        ).with_columns(
            same_artist_as_prev_comp=(
                pl.when(pl.col("artist_id").is_not_null() & pl.col("prev_comp_artist_in_session").is_not_null())
                .then((pl.col("artist_id") == pl.col("prev_comp_artist_in_session")).cast(pl.UInt8))
                .otherwise(None)
            )
        )

    return df.collect()


def add_recent_item_plays(
    listens: pl.DataFrame,
    *,
    window_sec: int = 7 * 86400,
    col_name: str = "recent_7d_plays",
) -> pl.DataFrame:
    """Add strictly causal count of prior interactions with the same `(uid, item_id)` in `[t - window_sec, t)`.

    Computed in O(N) via one backward `join_asof`: if the latest event with `ts <= t - window_sec - 1`
    had `prior_exposures = m`, then `m + 1` exposures occurred strictly before the window, so
    `prior_exposures - (m + 1)` occurred inside `[t - window_sec, t)` (or all `prior_exposures` if none).
    """
    left = listens.with_columns(
        _row_id=pl.int_range(0, pl.len(), dtype=pl.UInt32),
        _win_lo=(pl.col("timestamp").cast(pl.Int64) - window_sec - 1),
    ).sort("_win_lo")

    right = (
        listens.select(
            "uid",
            "item_id",
            _r_ts=pl.col("timestamp").cast(pl.Int64),
            _r_prior=pl.col("prior_exposures"),
        )
        # Keep the last exposure if multiple events share an exact timestamp
        .group_by(["uid", "item_id", "_r_ts"])
        .agg(pl.col("_r_prior").max())
        .sort("_r_ts")
    )

    joined = left.join_asof(
        right,
        left_on="_win_lo",
        right_on="_r_ts",
        by=["uid", "item_id"],
        strategy="backward",
        check_sortedness=False,
    )

    before_win = pl.when(pl.col("_r_prior").is_not_null()).then(pl.col("_r_prior") + 1).otherwise(0)
    return (
        joined.with_columns(
            (pl.col("prior_exposures").cast(pl.Int32) - before_win.cast(pl.Int32))
            .clip(lower_bound=0)
            .cast(pl.UInt16)
            .alias(col_name)
        )
        .sort("_row_id")
        .drop(["_row_id", "_win_lo", "_r_ts", "_r_prior"])
    )


def add_recent_item_completions(
    listens: pl.DataFrame,
    *,
    window_sec: int = 7 * 86400,
    col_name: str = "recent_7d_completions",
) -> pl.DataFrame:
    """Strictly causal count of prior COMPLETED plays (`played_ratio_pct >= 50`) of `(uid, item_id)` in `[t - window_sec, t)`.

    Unlike `add_recent_item_plays`, excludes prior skips so clustering of repeated skips
    cannot masquerade as completion-driven satiation.
    """
    left = listens.with_columns(
        _row_id=pl.int_range(0, pl.len(), dtype=pl.UInt32),
        _win_lo=(pl.col("timestamp").cast(pl.Int64) - window_sec - 1),
    ).sort("_win_lo")

    right = (
        listens.filter(pl.col("is_complete") == 1)
        .select(
            "uid",
            "item_id",
            _r_ts=pl.col("timestamp").cast(pl.Int64),
            _r_cum_comp=(pl.col("prior_completions") + 1),
        )
        .group_by(["uid", "item_id", "_r_ts"])
        .agg(pl.col("_r_cum_comp").max())
        .sort("_r_ts")
    )

    joined = left.join_asof(
        right,
        left_on="_win_lo",
        right_on="_r_ts",
        by=["uid", "item_id"],
        strategy="backward",
        check_sortedness=False,
    )

    before_win = pl.col("_r_cum_comp").fill_null(0)
    return (
        joined.with_columns(
            (pl.col("prior_completions").cast(pl.Int32) - before_win.cast(pl.Int32))
            .clip(lower_bound=0)
            .cast(pl.UInt16)
            .alias(col_name)
        )
        .sort("_row_id")
        .drop(["_row_id", "_win_lo", "_r_ts", "_r_cum_comp"])
    )


def causal_active_dislikers(
    listens: pl.DataFrame,
    multi_event: pl.DataFrame | pl.LazyFrame,
    *,
    per_user_warmup_sec: int = 30 * 86400,
    min_warmup_dislikes: int = 2,
) -> np.ndarray:
    """Return user IDs who emitted >= `min_warmup_dislikes` strictly during their own warm-up period.

    Avoids future leakage from defining active dislikers using dislikes in the evaluation window.
    """
    lf = multi_event.lazy() if isinstance(multi_event, pl.DataFrame) else multi_event
    u_first = listens.group_by("uid").agg(user_first_ts=pl.col("timestamp").min().cast(pl.Int64))
    warm_dis = (
        lf.filter(pl.col("event_type") == "dislike")
        .select("uid", _ts=pl.col("timestamp").cast(pl.Int64))
        .collect()
        .join(u_first, on="uid", how="inner")
        .filter(pl.col("_ts") < (pl.col("user_first_ts") + per_user_warmup_sec))
        .group_by("uid")
        .len()
        .filter(pl.col("len") >= min_warmup_dislikes)
    )
    return warm_dis["uid"].to_numpy()


def attach_future_outcomes(
    listens: pl.DataFrame,
    multi_event: pl.DataFrame | pl.LazyFrame,
    *,
    per_user_warmup_sec: int = 30 * 86400,
    horizon_sec: int = 30 * 86400,
    min_return_gap_sec: int = 3600,
    dislike_window_sec: int = 1800,
    obs_start: int | None = None,
    obs_end: int | None = None,
) -> pl.DataFrame:
    """Attach right-censoring-free future outcomes using a **per-user** warm-up window.

    Keeps listen events satisfying:
    - `timestamp >= user_first_ts + per_user_warmup_sec` (each user has >= 30d of own history), and
    - `timestamp <= t_max - horizon_sec` (uniform forward lookahead, zero right-censoring).
    Optional `obs_start`/`obs_end` further bound the observation window.
    """
    lf = multi_event.lazy() if isinstance(multi_event, pl.DataFrame) else multi_event
    t_max = int(listens["timestamp"].max()) if obs_end is None else obs_end + horizon_sec
    hi_cut = obs_end if obs_end is not None else (t_max - horizon_sec)

    filt = (pl.col("timestamp").cast(pl.Int64) >= (pl.col("user_first_ts").cast(pl.Int64) + per_user_warmup_sec)) & (
        pl.col("timestamp").cast(pl.Int64) <= hi_cut
    )
    if obs_start is not None:
        filt = filt & (pl.col("timestamp").cast(pl.Int64) >= obs_start)

    obs = (
        listens.filter(filt)
        .with_columns(
            _ts_i64=pl.col("timestamp").cast(pl.Int64),
            _ts_after_gap=(pl.col("timestamp").cast(pl.Int64) + min_return_gap_sec),
        )
        .sort("_ts_i64")
    )

    dislikes = (
        lf.filter(pl.col("event_type") == "dislike")
        .select("uid", "item_id", _dis_ts=pl.col("timestamp").cast(pl.Int64))
        .sort("_dis_ts")
        .collect()
    )
    obs = obs.join_asof(
        dislikes,
        left_on="_ts_i64",
        right_on="_dis_ts",
        by=["uid", "item_id"],
        strategy="forward",
        check_sortedness=False,
    )

    comps = (
        listens.filter(pl.col("is_complete") == 1)
        .select("uid", "item_id", _comp_ts=pl.col("timestamp").cast(pl.Int64))
        .sort("_comp_ts")
    )
    obs_gap = obs.sort("_ts_after_gap").join_asof(
        comps,
        left_on="_ts_after_gap",
        right_on="_comp_ts",
        by=["uid", "item_id"],
        strategy="forward",
        check_sortedness=False,
    )

    org_comps = (
        listens.filter((pl.col("is_complete") == 1) & (pl.col("is_organic") == 1))
        .select("uid", "item_id", _org_comp_ts=pl.col("timestamp").cast(pl.Int64))
        .sort("_org_comp_ts")
    )
    obs_gap = obs_gap.join_asof(
        org_comps,
        left_on="_ts_after_gap",
        right_on="_org_comp_ts",
        by=["uid", "item_id"],
        strategy="forward",
        check_sortedness=False,
    )

    has_artist = "artist_id" in obs_gap.columns
    if has_artist:
        art_comps = (
            listens.filter((pl.col("is_complete") == 1) & pl.col("artist_id").is_not_null())
            .select("uid", "artist_id", _art_comp_ts=pl.col("timestamp").cast(pl.Int64))
            .sort("_art_comp_ts")
        )
        obs_gap = obs_gap.join_asof(
            art_comps,
            left_on="_ts_after_gap",
            right_on="_art_comp_ts",
            by=["uid", "artist_id"],
            strategy="forward",
            check_sortedness=False,
        )

    exprs = [
        (pl.col("_dis_ts").is_not_null() & ((pl.col("_dis_ts") - pl.col("_ts_i64")) <= dislike_window_sec))
        .cast(pl.UInt8)
        .alias("dislike_near"),
        (pl.col("_dis_ts").is_not_null() & ((pl.col("_dis_ts") - pl.col("_ts_i64")) <= horizon_sec))
        .cast(pl.UInt8)
        .alias("dislike_horizon"),
        (pl.col("_comp_ts").is_not_null() & ((pl.col("_comp_ts") - pl.col("_ts_i64")) <= horizon_sec))
        .cast(pl.UInt8)
        .alias("future_complete"),
        (pl.col("_org_comp_ts").is_not_null() & ((pl.col("_org_comp_ts") - pl.col("_ts_i64")) <= horizon_sec))
        .cast(pl.UInt8)
        .alias("future_organic_complete"),
    ]
    drop_cols = ["_ts_i64", "_ts_after_gap", "_dis_ts", "_comp_ts", "_org_comp_ts"]
    if has_artist:
        exprs.append(
            pl.when(pl.col("artist_id").is_not_null())
            .then(
                (pl.col("_art_comp_ts").is_not_null() & ((pl.col("_art_comp_ts") - pl.col("_ts_i64")) <= horizon_sec))
                .cast(pl.UInt8)
            )
            .otherwise(None)
            .alias("future_artist_complete")
        )
        drop_cols.append("_art_comp_ts")

    return obs_gap.with_columns(exprs).drop(drop_cols)


def add_skip_buckets(df: pl.DataFrame) -> pl.DataFrame:
    """Add interpretable familiarity, dwell, and ratio buckets.

    Uses `"0 (unseen)"` rather than `"novel"` because users may know tracks prior to the log.
    """
    ratio = pl.col("played_ratio_pct")
    dwell = pl.col("dwell_seconds")
    pc = pl.col("prior_completions")

    prior_bin = (
        pl.when(pc == 0)
        .then(pl.lit("0 (unseen)"))
        .when(pc <= 2)
        .then(pl.lit("1-2"))
        .when(pc <= 9)
        .then(pl.lit("3-9"))
        .otherwise(pl.lit("10+"))
    )

    dwell_bin = (
        pl.when(dwell < 5.0)
        .then(pl.lit("00-05s"))
        .when(dwell < 15.0)
        .then(pl.lit("05-15s"))
        .when(dwell < 30.0)
        .then(pl.lit("15-30s"))
        .when(dwell < 60.0)
        .then(pl.lit("30-60s"))
        .otherwise(pl.lit("60s+"))
    )

    ratio_bin = (
        pl.when(ratio == 0)
        .then(pl.lit("00% (zero)"))
        .when(ratio < 10)
        .then(pl.lit("01-09%"))
        .when(ratio < 25)
        .then(pl.lit("10-24%"))
        .when(ratio < 50)
        .then(pl.lit("25-49%"))
        .when(ratio < 90)
        .then(pl.lit("50-89%"))
        .when(ratio <= 100)
        .then(pl.lit("90-100%"))
        .otherwise(pl.lit(">100% (rewound)"))
    )

    skip_zero_split = (
        pl.when(ratio == 0)
        .then(pl.lit("0% (zero)"))
        .when(ratio < COMPLETE_PCT)
        .then(pl.lit("1-49% (skip)"))
        .otherwise(pl.lit("50%+ (complete)"))
    )

    return df.with_columns(
        is_skip=(ratio < COMPLETE_PCT).cast(pl.UInt8),
        prior_bin=prior_bin,
        dwell_bin=dwell_bin,
        ratio_bin=ratio_bin,
        skip_zero_split=skip_zero_split,
    )


def attach_session_audio_features(
    obs: pl.DataFrame,
    listens: pl.DataFrame,
    emb_ids: np.ndarray,
    emb_vecs: np.ndarray,
    *,
    per_user_warmup_sec: int = 30 * 86400,
    batch_size: int = 1_000_000,
) -> pl.DataFrame:
    """Attach strictly causal acoustic similarities using L2-normalized item audio embeddings:

    - `cos_sess`: cosine similarity between current track and the immediately preceding
      **completed** track in the same session (`prev_comp_item_in_session`).
    - `cos_long`: cosine similarity between current track and the user's **warm-up taste
      centroid** (L2-normalized mean of completed tracks during `[user_first_ts, user_first_ts + warmup)`).
      Strictly past-only for every event in `obs`!
    - `acoustic_shift`: `cos_sess - cos_long` (positive = matches current session vibe more than
      general taste; negative = matches general taste more than current session vibe).
    """
    emb_ids = np.asarray(emb_ids, dtype=np.uint32)
    vecs = np.asarray(emb_vecs, dtype=np.float32)
    dim = vecs.shape[1]

    def lookup_pos(arr: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(emb_ids, arr)
        ok = (pos < emb_ids.size) & (emb_ids[np.minimum(pos, max(emb_ids.size - 1, 0))] == arr)
        return np.where(ok, pos, -1)

    # 1. Build per-user warm-up centroids strictly from plays < user_first_ts + warmup
    warm = listens.filter(
        (pl.col("is_complete") == 1)
        & (pl.col("timestamp").cast(pl.Int64) < (pl.col("user_first_ts").cast(pl.Int64) + per_user_warmup_sec))
    ).select("uid", "item_id")

    warm_uids = warm["uid"].to_numpy()
    warm_items = warm["item_id"].to_numpy().astype(np.uint32)
    warm_pos = lookup_pos(warm_items)
    valid_w = warm_pos >= 0
    warm_uids, warm_pos = warm_uids[valid_w], warm_pos[valid_w]

    uniq_uids, inv_u = np.unique(warm_uids, return_inverse=True)
    centroids = np.zeros((uniq_uids.size, dim), dtype=np.float32)
    # Chunked np.add.at to keep RAM tiny
    for start in range(0, warm_pos.size, batch_size):
        stop = min(start + batch_size, warm_pos.size)
        np.add.at(centroids, inv_u[start:stop], vecs[warm_pos[start:stop]])
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    has_c = (norms.ravel() > 1e-8)
    centroids[has_c] /= norms[has_c]

    # 2. Score obs in batches
    n = obs.height
    cos_sess = np.full(n, np.nan, dtype=np.float32)
    cos_long = np.full(n, np.nan, dtype=np.float32)

    cur_items = obs["item_id"].to_numpy().astype(np.uint32)
    prev_series = obs["prev_comp_item_in_session"]
    prev_valid_mask = prev_series.is_not_null().to_numpy()
    prev_items = prev_series.fill_null(0).to_numpy().astype(np.uint32)
    obs_uids = obs["uid"].to_numpy()

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        p_cur = lookup_pos(cur_items[start:stop])
        ok_cur = p_cur >= 0

        # cos_sess
        p_prev = lookup_pos(prev_items[start:stop])
        ok_sess = ok_cur & prev_valid_mask[start:stop] & (p_prev >= 0)
        if ok_sess.any():
            v1 = vecs[p_cur[ok_sess]]
            v2 = vecs[p_prev[ok_sess]]
            cos_sess[start:stop][ok_sess] = np.einsum("ij,ij->i", v1, v2)

        # cos_long
        if uniq_uids.size > 0:
            u_slice = obs_uids[start:stop]
            u_pos = np.searchsorted(uniq_uids, u_slice)
            ok_u = (
                ok_cur
                & (u_pos < uniq_uids.size)
                & (uniq_uids[np.minimum(u_pos, uniq_uids.size - 1)] == u_slice)
            )
            if ok_u.any():
                u_idx = u_pos[ok_u]
                ok_c = has_c[u_idx]
                if ok_c.any():
                    idx_local = np.flatnonzero(ok_u)[ok_c]
                    v_item = vecs[p_cur[idx_local]]
                    v_cent = centroids[u_idx[ok_c]]
                    cos_long[start:stop][idx_local] = np.einsum("ij,ij->i", v_item, v_cent)

    return obs.with_columns(
        cos_sess=pl.Series(cos_sess, dtype=pl.Float32),
        cos_long=pl.Series(cos_long, dtype=pl.Float32),
        acoustic_shift=pl.Series(cos_sess - cos_long, dtype=pl.Float32),
    )


def skip_vs_complete_table(
    df: pl.DataFrame,
    group_cols: str | list[str],
    outcome: str,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> pl.DataFrame:
    """Compare skip (`<50%`) vs completed (`>=50%`) outcomes WITHIN each stratum.

    Reports BOTH:
    - Event-pooled rates and skip/complete ratio (user-clustered bootstrap 95% CI), AND
    - Equal-weight per-user rates and paired within-user difference `skip - complete`
      over users who have both skips and completions in that stratum (`paired_user_ci`).
    """
    gcols = [group_cols] if isinstance(group_cols, str) else list(group_cols)
    is_skip_col = (pl.col("played_ratio_pct") < COMPLETE_PCT).cast(pl.UInt8)

    per_user = (
        df.with_columns(_is_skip=is_skip_col, _y=pl.col(outcome).cast(pl.Float64))
        .group_by([*gcols, "uid"])
        .agg(
            n_skip=(pl.col("_is_skip") == 1).sum().cast(pl.Float64),
            sum_skip=pl.when(pl.col("_is_skip") == 1).then(pl.col("_y")).otherwise(0.0).sum(),
            n_comp=(pl.col("_is_skip") == 0).sum().cast(pl.Float64),
            sum_comp=pl.when(pl.col("_is_skip") == 0).then(pl.col("_y")).otherwise(0.0).sum(),
        )
    )

    groups = per_user.select(gcols).unique().sort(gcols)
    rows = []
    for gvals in groups.iter_rows():
        filt = pl.lit(True)
        row: dict[str, object] = {}
        for col, val in zip(gcols, gvals):
            filt = filt & (pl.col(col) == val)
            row[col] = val
        sub = per_user.filter(filt)
        ns = sub["n_skip"].to_numpy()
        ss = sub["sum_skip"].to_numpy()
        nc = sub["n_comp"].to_numpy()
        sc = sub["sum_comp"].to_numpy()

        row["n_skip_events"] = int(ns.sum())
        row["n_comp_events"] = int(nc.sum())

        ps, ps_lo, ps_hi = user_ratio_ci(ss, ns, n_boot=n_boot, seed=seed)
        pc, pc_lo, pc_hi = user_ratio_ci(sc, nc, n_boot=n_boot, seed=seed + 1)
        rr, rr_lo, rr_hi = ratio_of_ratios_ci(ss, ns, sc, nc, n_boot=n_boot, seed=seed + 2)

        # Equal-weight per-user rates (paired over users with BOTH skips and completions)
        both = (ns > 0) & (nc > 0)
        u_skip = np.where(ns > 0, ss / np.maximum(ns, 1.0), np.nan)
        u_comp = np.where(nc > 0, sc / np.maximum(nc, 1.0), np.nan)
        us, us_lo, us_hi = user_mean_ci(u_skip[both], n_boot=n_boot, seed=seed + 3)
        uc, uc_lo, uc_hi = user_mean_ci(u_comp[both], n_boot=n_boot, seed=seed + 4)
        pd, pd_lo, pd_hi = paired_user_ci(u_skip[both], u_comp[both], n_boot=n_boot, seed=seed + 5)

        row.update(
            {
                "n_paired_users": int(both.sum()),
                "pooled_comp": pc,
                "pooled_comp_lo": pc_lo,
                "pooled_comp_hi": pc_hi,
                "pooled_skip": ps,
                "pooled_skip_lo": ps_lo,
                "pooled_skip_hi": ps_hi,
                "pooled_ratio": rr,
                "pooled_ratio_lo": rr_lo,
                "pooled_ratio_hi": rr_hi,
                "user_comp": uc,
                "user_skip": us,
                "user_paired_diff": pd,
                "user_paired_diff_lo": pd_lo,
                "user_paired_diff_hi": pd_hi,
                "user_ratio": (us / uc) if (np.isfinite(us) and np.isfinite(uc) and uc > 0) else float("nan"),
            }
        )
        rows.append(row)
    return pl.DataFrame(rows)


def paired_strata_table(
    df: pl.DataFrame,
    group_cols: str | list[str],
    stratum_col: str,
    ref_stratum: str,
    value_col: str,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> pl.DataFrame:
    """Summarize `value_col` across `stratum_col` within each `group_cols`, with BOTH:
    - Event-pooled mean (user-clustered 95% CI), AND
    - Equal-weight per-user mean + paired within-user difference vs. `ref_stratum`.
    """
    gcols = [group_cols] if isinstance(group_cols, str) else list(group_cols)
    per_user = (
        df.group_by([*gcols, stratum_col, "uid"])
        .agg(
            n=pl.len().cast(pl.Float64),
            s=pl.col(value_col).cast(pl.Float64).sum(),
        )
        .with_columns(u_mean=pl.col("s") / pl.col("n"))
    )

    groups = per_user.select(gcols).unique().sort(gcols) if gcols else pl.DataFrame({"_dummy": [0]})
    strata = sorted(per_user[stratum_col].unique().to_list())
    rows = []

    for gvals in groups.iter_rows():
        g_filt = pl.lit(True)
        g_dict: dict[str, object] = {}
        if gcols:
            for col, val in zip(gcols, gvals):
                g_filt = g_filt & (pl.col(col) == val)
                g_dict[col] = val
        sub_g = per_user.filter(g_filt)
        ref_df = sub_g.filter(pl.col(stratum_col) == ref_stratum).select("uid", ref_mean=pl.col("u_mean"))

        for st in strata:
            sub = sub_g.filter(pl.col(stratum_col) == st)
            if sub.height == 0:
                continue
            den = sub["n"].to_numpy()
            num = sub["s"].to_numpy()
            pm, pm_lo, pm_hi = user_ratio_ci(num, den, n_boot=n_boot, seed=seed)
            um, um_lo, um_hi = user_mean_ci(sub["u_mean"].to_numpy(), n_boot=n_boot, seed=seed + 1)

            if st == ref_stratum:
                pd, pd_lo, pd_hi, n_pair = 0.0, 0.0, 0.0, int(sub.height)
            else:
                paired = sub.select("uid", "u_mean").join(ref_df, on="uid", how="inner")
                n_pair = int(paired.height)
                pd, pd_lo, pd_hi = paired_user_ci(
                    paired["u_mean"].to_numpy(), paired["ref_mean"].to_numpy(), n_boot=n_boot, seed=seed + 2
                )

            rows.append(
                {
                    **g_dict,
                    stratum_col: st,
                    "n_events": int(den.sum()),
                    "n_users": int(sub.height),
                    "n_paired_vs_ref": n_pair,
                    "pooled_mean": pm,
                    "pooled_lo": pm_lo,
                    "pooled_hi": pm_hi,
                    "user_mean": um,
                    "user_lo": um_lo,
                    "user_hi": um_hi,
                    "paired_diff_vs_ref": pd,
                    "paired_diff_lo": pd_lo,
                    "paired_diff_hi": pd_hi,
                }
            )
    return pl.DataFrame(rows)


def outcome_table(
    df: pl.DataFrame,
    group_cols: str | list[str],
    outcomes: list[str],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> pl.DataFrame:
    """Summarize outcomes by group with BOTH event-pooled and equal-weight per-user 95% CIs."""
    gcols = [group_cols] if isinstance(group_cols, str) else list(group_cols)
    agg_exprs = [pl.len().alias("_n")] + [pl.col(c).cast(pl.Float64).sum().alias(f"_sum_{c}") for c in outcomes]
    per_user = df.group_by([*gcols, "uid"]).agg(agg_exprs)

    groups = per_user.select(gcols).unique().sort(gcols)
    rows = []
    for gvals in groups.iter_rows():
        filt = pl.lit(True)
        row: dict[str, object] = {}
        for col, val in zip(gcols, gvals):
            filt = filt & (pl.col(col) == val)
            row[col] = val
        sub = per_user.filter(filt)
        den = sub["_n"].to_numpy().astype(np.float64)
        row["n_events"] = int(den.sum())
        row["n_users"] = int(sub.height)
        for i, c in enumerate(outcomes):
            num = sub[f"_sum_{c}"].to_numpy()
            pt, lo, hi = user_ratio_ci(num, den, n_boot=n_boot, seed=seed + i * 31)
            um, ulo, uhi = user_mean_ci(num / den, n_boot=n_boot, seed=seed + i * 31 + 7)
            row[c] = pt
            row[f"{c}_lo"] = lo
            row[f"{c}_hi"] = hi
            row[f"{c}_user_mean"] = um
            row[f"{c}_user_lo"] = ulo
            row[f"{c}_user_hi"] = uhi
        rows.append(row)
    return pl.DataFrame(rows)
