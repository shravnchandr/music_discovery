import numpy as np
import polars as pl
import pytest

from music_discovery import data, evaluate, skips


def test_verify_timestamps_seconds():
    sec_ts = np.arange(0, 300 * 86400 + 5, 5, dtype=np.int64)[:5000]
    info = data.verify_timestamps_seconds(sec_ts)
    assert info["diff_gcd"] == 5

    # 1-second or 5s-tick indices (gcd=1) must fail the assertion
    bad_ts = np.array([0, 1, 2, 10, 15], dtype=np.int64)
    with pytest.raises(AssertionError):
        data.verify_timestamps_seconds(bad_ts)


def test_bootstrap_estimators():
    pt, lo, hi = evaluate.user_ratio_ci(np.array([2, 4, 6]), np.array([10, 20, 30]), n_boot=200)
    assert abs(pt - 0.2) < 1e-9 and abs(lo - 0.2) < 1e-9 and abs(hi - 0.2) < 1e-9

    a = np.linspace(0.5, 0.7, 50)
    b = a - 0.1
    diff, dlo, dhi = evaluate.paired_user_ci(a, b, n_boot=500)
    assert abs(diff - 0.1) < 1e-9 and dlo > 0.09 and dhi < 0.11

    # ratio_of_ratios: (0.2 / 0.4) = 0.5 identically across users
    rr, rlo, rhi = evaluate.ratio_of_ratios_ci(
        np.array([2, 4, 6]), np.array([10, 20, 30]), np.array([4, 8, 12]), np.array([10, 20, 30]), n_boot=200
    )
    assert abs(rr - 0.5) < 1e-9 and abs(rlo - 0.5) < 1e-9 and abs(rhi - 0.5) < 1e-9


def test_per_user_warmup_excludes_late_starters_initial_window():
    # User 1 starts at day 0; User 2 starts at day 50; dataset ends at day 120.
    # With per_user_warmup = 30d and horizon = 30d:
    # - User 1 obs window: [day 30, day 90]
    # - User 2 obs window: [day 80, day 90] (day 60 play MUST be excluded!)
    rows = [
        (1, 10, 0 * 86400, 1, 100, 200, "listen"),
        (1, 10, 40 * 86400, 1, 100, 200, "listen"),
        (1, 10, 120 * 86400, 1, 100, 200, "listen"),
        (2, 20, 50 * 86400, 1, 100, 200, "listen"),
        (2, 20, 60 * 86400, 1, 100, 200, "listen"),  # only 10d after user 2 start -> MUST be excluded
        (2, 20, 85 * 86400, 1, 100, 200, "listen"),  # 35d after user 2 start -> included
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "uid": pl.UInt32,
            "item_id": pl.UInt32,
            "timestamp": pl.UInt32,
            "is_organic": pl.UInt8,
            "played_ratio_pct": pl.UInt16,
            "track_length_seconds": pl.UInt32,
            "event_type": pl.Utf8,
        },
        orient="row",
    )
    listens = skips.prepare_listens(df)
    obs = skips.attach_future_outcomes(listens, df, per_user_warmup_sec=30 * 86400, horizon_sec=30 * 86400)
    u2_ts = obs.filter(pl.col("uid") == 2)["timestamp"].to_list()
    assert u2_ts == [85 * 86400]


def test_add_recent_item_plays_exact():
    # Plays of (u=1, item=5) on days: 0, 2, 5, 8, 20 (window = 7 days)
    # Expected prior plays in [t - 7d, t):
    # day 0  -> 0
    # day 2  -> 1 (day 0)
    # day 5  -> 2 (day 0, day 2)
    # day 8  -> 2 (day 2, day 5; day 0 is 8d ago -> outside!)
    # day 20 -> 0 (latest was day 8 -> 12d ago -> outside!)
    rows = [(1, 5, d * 86400, 1, 100, 200, "listen") for d in (0, 2, 5, 8, 20)]
    df = pl.DataFrame(
        rows,
        schema={
            "uid": pl.UInt32,
            "item_id": pl.UInt32,
            "timestamp": pl.UInt32,
            "is_organic": pl.UInt8,
            "played_ratio_pct": pl.UInt16,
            "track_length_seconds": pl.UInt32,
            "event_type": pl.Utf8,
        },
        orient="row",
    )
    listens = skips.prepare_listens(df)
    out = skips.add_recent_item_plays(listens, window_sec=7 * 86400)
    assert out["recent_7d_plays"].to_list() == [0, 1, 2, 2, 0]


def test_add_recent_item_completions_excludes_skips():
    # Plays of (u=1, item=5):
    # day 0: complete (100)  -> recent_7d_comp = 0
    # day 2: SKIP (10)       -> recent_7d_comp = 1 (day 0)
    # day 3: complete (100)  -> recent_7d_comp = 1 (day 0 only; day 2 skip excluded!)
    # day 8: complete (100)  -> recent_7d_comp = 1 (day 3 only; day 0 is 8d ago!)
    # day 9: complete (100)  -> recent_7d_comp = 2 (day 3, day 8)
    rows = [
        (1, 5, 0 * 86400, 1, 100, 200, "listen"),
        (1, 5, 2 * 86400, 1, 10, 200, "listen"),
        (1, 5, 3 * 86400, 1, 100, 200, "listen"),
        (1, 5, 8 * 86400, 1, 100, 200, "listen"),
        (1, 5, 9 * 86400, 1, 100, 200, "listen"),
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "uid": pl.UInt32,
            "item_id": pl.UInt32,
            "timestamp": pl.UInt32,
            "is_organic": pl.UInt8,
            "played_ratio_pct": pl.UInt16,
            "track_length_seconds": pl.UInt32,
            "event_type": pl.Utf8,
        },
        orient="row",
    )
    listens = skips.prepare_listens(df)
    out = skips.add_recent_item_completions(listens, window_sec=7 * 86400)
    assert out["recent_7d_completions"].to_list() == [0, 1, 1, 1, 2]


def test_same_artist_and_causal_dislikers():
    # Artist 10 owns items 1, 2; Artist 20 owns item 3.
    amap = pl.DataFrame({"artist_id": [10, 10, 20], "item_id": [1, 2, 3]}, schema={"artist_id": pl.UInt32, "item_id": pl.UInt32})
    rows = [
        # User 1: 2 dislikes in warm-up (< day 30) -> included
        (1, 1, 0, 0, 100, 200, "listen"),
        (1, 2, 200, 0, 10, 200, "listen"),   # same artist as prev comp (item 1 -> artist 10)
        (1, 3, 250, 0, 10, 200, "listen"),   # diff artist from prev comp (still item 1 -> artist 10!)
        (1, 2, 210, 0, None, None, "dislike"),
        (1, 3, 260, 0, None, None, "dislike"),
        # User 2: 2 dislikes AFTER day 30 only -> MUST be excluded from causal active dislikers!
        (2, 1, 0, 0, 100, 200, "listen"),
        (2, 2, 40 * 86400, 0, None, None, "dislike"),
        (2, 3, 41 * 86400, 0, None, None, "dislike"),
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "uid": pl.UInt32,
            "item_id": pl.UInt32,
            "timestamp": pl.UInt32,
            "is_organic": pl.UInt8,
            "played_ratio_pct": pl.UInt16,
            "track_length_seconds": pl.UInt32,
            "event_type": pl.Utf8,
        },
        orient="row",
    )
    listens = skips.prepare_listens(df, amap)
    u1 = listens.filter(pl.col("uid") == 1)
    assert u1["same_artist_as_prev_comp"].to_list() == [None, 1, 0]
    act = skips.causal_active_dislikers(listens, df, per_user_warmup_sec=30 * 86400, min_warmup_dislikes=2)
    assert act.tolist() == [1]


def test_prepare_listens_strictly_nondecreasing_per_user():
    events, amap, _ = data.make_synthetic_yambda(n_users=40, n_items=120, days=90, seed=5)
    listens = skips.prepare_listens(events, amap)
    diffs = listens["dt_prev_sec"].drop_nulls()
    assert (diffs >= 0).all()


def test_prepare_listens_preserves_file_order_on_timestamp_ties():
    # Many same-timestamp listens across interleaved users and items joined against a larger artist_map:
    # the relative order of items within identical (uid, timestamp) MUST match input file order exactly.
    amap = pl.DataFrame(
        {"artist_id": np.arange(500, dtype=np.uint32) % 30, "item_id": np.arange(500, dtype=np.uint32)}
    )
    # Reverse item order within timestamp=100 for u=1 so hash-join or item_id sort would corrupt it
    tie_items = [450, 12, 399, 5, 280, 1, 499, 77, 23, 410]
    rows = [(1, it, 100, 0, 100 if k == 0 else 10, 200, "listen") for k, it in enumerate(tie_items)]
    # Add noise rows for other users at same timestamp to exercise parallel hash join
    for u in range(2, 50):
        for it in (u * 3, u * 5 + 1, u * 7 + 2):
            rows.append((u, it % 500, 100, 0, 100, 200, "listen"))
    df = pl.DataFrame(
        rows,
        schema={
            "uid": pl.UInt32,
            "item_id": pl.UInt32,
            "timestamp": pl.UInt32,
            "is_organic": pl.UInt8,
            "played_ratio_pct": pl.UInt16,
            "track_length_seconds": pl.UInt32,
            "event_type": pl.Utf8,
        },
        orient="row",
    )
    listens = skips.prepare_listens(df, amap)
    u1 = listens.filter(pl.col("uid") == 1)
    assert u1["item_id"].to_list() == tie_items
    assert u1["pos_in_session"].to_list() == list(range(len(tie_items)))
    # First item (450) was completed, rest skipped -> prev_comp_item_in_session must be 450 for all subsequent ties
    assert u1["prev_comp_item_in_session"].to_list() == [None] + [450] * (len(tie_items) - 1)


def test_session_audio_features_exact_and_causal():
    # Three tracks with exact orthogonal/parallel unit vectors in R^3:
    # item 0: [1, 0, 0]  (warm-up taste!)
    # item 1: [0, 1, 0]  (session opener, orthogonal to warm-up!)
    # item 2: [0, 1, 0]  (same vibe as session opener -> cos_sess = 1.0, cos_long = 0.0, shift = +1.0)
    # item 3: [1, 0, 0]  (matches warm-up taste, orthogonal to session -> cos_sess = 0.0, cos_long = 1.0, shift = -1.0)
    emb_ids = np.array([0, 1, 2, 3], dtype=np.uint32)
    emb_vecs = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0]],
        dtype=np.float32,
    )
    rows = [
        # Warm-up (day 0): complete item 0 -> user centroid = [1, 0, 0]
        (1, 0, 0, 1, 100, 200, "listen"),
        # Observation session on day 40 (after 30d warm-up):
        # Play 1: complete item 1 (no prior completed track in session -> cos_sess = NaN, cos_long = 0)
        (1, 1, 40 * 86400 + 0, 0, 100, 200, "listen"),
        # Play 2 (200s later, same session): skip item 2 -> prev_comp is item 1 -> cos_sess = 1, cos_long = 0
        (1, 2, 40 * 86400 + 200, 0, 10, 200, "listen"),
        # Play 3 (220s later, same session): skip item 3 -> prev_comp is STILL item 1 (item 2 was skipped!) -> cos_sess = 0, cos_long = 1
        (1, 3, 40 * 86400 + 220, 0, 10, 200, "listen"),
        # Future anchor on day 80 so day 40 is inside [30d, t_max - 30d]
        (1, 0, 80 * 86400, 1, 100, 200, "listen"),
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "uid": pl.UInt32,
            "item_id": pl.UInt32,
            "timestamp": pl.UInt32,
            "is_organic": pl.UInt8,
            "played_ratio_pct": pl.UInt16,
            "track_length_seconds": pl.UInt32,
            "event_type": pl.Utf8,
        },
        orient="row",
    )
    listens = skips.prepare_listens(df)
    obs = skips.attach_future_outcomes(listens, df, per_user_warmup_sec=30 * 86400, horizon_sec=30 * 86400)
    obs = skips.attach_session_audio_features(obs, listens, emb_ids, emb_vecs, per_user_warmup_sec=30 * 86400)
    by_item = {r["item_id"]: r for r in obs.to_dicts()}

    assert np.isnan(by_item[1]["cos_sess"])
    assert abs(by_item[1]["cos_long"] - 0.0) < 1e-6

    assert abs(by_item[2]["cos_sess"] - 1.0) < 1e-6
    assert abs(by_item[2]["cos_long"] - 0.0) < 1e-6
    assert abs(by_item[2]["acoustic_shift"] - 1.0) < 1e-6

    assert abs(by_item[3]["cos_sess"] - 0.0) < 1e-6
    assert abs(by_item[3]["cos_long"] - 1.0) < 1e-6
    assert abs(by_item[3]["acoustic_shift"] - (-1.0)) < 1e-6


def test_controlled_tables_run_end_to_end_on_synthetic():
    events, amap, (eids, evecs) = data.make_synthetic_yambda(n_users=40, n_items=120, days=180, seed=3)
    listens = skips.prepare_listens(events, amap)
    listens = skips.add_recent_item_plays(listens, window_sec=7 * 86400)
    obs = skips.attach_future_outcomes(listens, events, per_user_warmup_sec=30 * 86400, horizon_sec=30 * 86400)
    obs = skips.add_skip_buckets(obs)
    obs = skips.attach_session_audio_features(obs, listens, eids, evecs, per_user_warmup_sec=30 * 86400)

    tbl = skips.skip_vs_complete_table(obs, ["is_organic", "prior_bin"], "future_organic_complete", n_boot=100)
    assert tbl.height >= 4
    assert "user_paired_diff" in tbl.columns and "pooled_ratio" in tbl.columns

    # Paired strata check on recent_7d_plays
    dens = obs.with_columns(
        dens_bin=pl.when(pl.col("recent_7d_plays") == 0)
        .then(pl.lit("0"))
        .when(pl.col("recent_7d_plays") == 1)
        .then(pl.lit("1"))
        .otherwise(pl.lit("2+"))
    )
    dtbl = skips.paired_strata_table(dens, ["is_organic"], "dens_bin", "0", "played_ratio_pct", n_boot=100)
    assert dtbl.height >= 4
    assert "paired_diff_vs_ref" in dtbl.columns
