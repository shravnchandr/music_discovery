import numpy as np
import polars as pl

from music_discovery import benchmark, provenance, skips


def test_audit_track_a_provenance_exact_pools():
    # Artist 10 owns items 1, 2; Artist 20 owns item 3; Artist 30 owns item 4.
    amap = pl.DataFrame(
        {"artist_id": [10, 10, 20, 30], "item_id": [1, 2, 3, 4]},
        schema={"artist_id": pl.UInt32, "item_id": pl.UInt32},
    )
    # Train (< day 40 - 1800s):
    # - User 1 completes item 1 organically (so Artist 10 is known)
    # - User 1 skips item 3 via rec (played_ratio_pct = 20, so item 3 is rec-seeded & pool 3)
    # Eval ([day 40, day 54]):
    # - User 1 organically completes:
    #   * item 2 (new track by known artist 10 -> pool 2, NOT rec-seeded)
    #   * item 3 (heard-but-never-completed via rec skip -> pool 3, rec-seeded track & artist!)
    #   * item 4 (completely new artist 30 -> pool 1, clean)
    rows = [
        (1, 1, 10 * 86400, 1, 100, 200, "listen"),
        (1, 3, 20 * 86400, 0, 20, 200, "listen"),
        (1, 2, 42 * 86400, 1, 100, 200, "listen"),
        (1, 3, 43 * 86400, 1, 100, 200, "listen"),
        (1, 4, 44 * 86400, 1, 100, 200, "listen"),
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
    sp = benchmark.make_temporal_split(df, eval_start=40 * 86400, eval_end=54 * 86400, gap_sec=1800, name="test")
    tbl = provenance.audit_track_a_provenance(df, amap, sp, n_boot=100)
    by_m = {r["metric"]: r["pooled_share"] for r in tbl.to_dicts()}

    # 3 targets total: item 2 (pool2), item 3 (pool3, rec-seeded), item 4 (pool1)
    assert abs(by_m["had_rec_track_any"] - 1 / 3) < 1e-9
    assert abs(by_m["had_rec_track_skip"] - 1 / 3) < 1e-9
    assert abs(by_m["had_rec_track_zero"] - 0.0) < 1e-9
    assert abs(by_m["pool1_new_artist"] - 1 / 3) < 1e-9
    assert abs(by_m["pool2_known_artist_new_track"] - 1 / 3) < 1e-9
    assert abs(by_m["pool3_heard_track"] - 1 / 3) < 1e-9


def test_skip_burst_features_and_within_cell_test_exact():
    # Session 1 (t=0..500): [complete, SKIP(t=100, isolated), complete, complete, complete, SKIP(t=400), SKIP(t=420), SKIP(t=440)]
    # Session 2 (t=10000, new session >1800s): separate so shifts MUST NOT cross sessions!
    rows = [
        (1, 1, 0, 0, 100, 200, "listen"),
        (1, 2, 100, 0, 20, 200, "listen"),   # isolated: prev=0, next=0 in ±3? wait t=400 is +4 away! -> nbr_pm3 = 0
        (1, 3, 200, 0, 100, 200, "listen"),
        (1, 4, 300, 0, 100, 200, "listen"),
        (1, 5, 350, 0, 100, 200, "listen"),
        (1, 6, 400, 0, 20, 200, "listen"),   # burst: +1 and +2 are skips -> nbr_pm3 = 2, prev_m3 = 0
        (1, 7, 420, 0, 20, 200, "listen"),   # burst: -1 and +1 are skips -> nbr_pm3 = 2, prev_m3 = 1
        (1, 8, 440, 0, 20, 200, "listen"),   # burst: -2 and -1 are skips -> nbr_pm3 = 2, prev_m3 = 2
        # New session (gap > 1800s): MUST NOT see skips from session 1!
        (1, 9, 10000, 0, 20, 200, "listen"), # isolated: nbr_pm3 = 0, prev_m3 = 0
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
    listens = skips.prepare_listens(df, session_gap_sec=1800)
    b = provenance.add_skip_burst_features(listens)
    by_item = {r["item_id"]: r for r in b.to_dicts()}

    assert by_item[2]["nbr_skips_pm3"] == 0 and by_item[2]["burst_pm3"] == "isolated (0)"
    assert by_item[6]["nbr_skips_pm3"] == 2 and by_item[6]["burst_pm3"] == "burst (2+)"
    assert by_item[8]["prev_skips_m3"] == 2 and by_item[8]["burst_causal"] == "burst (2+)"
    # Session boundary respected: item 9 has 0 neighbors from session 1
    assert by_item[9]["nbr_skips_pm3"] == 0 and by_item[9]["prev_skips_m3"] == 0

    # Exact within-cell burst vs isolated check
    obs = b.with_columns(
        prior_bin=pl.lit("0 (unseen)"),
        dwell_bin=pl.lit("15-30s"),
        future_organic_complete=pl.when(pl.col("item_id").is_in([6, 7, 8])).then(1).otherwise(0).cast(pl.UInt8),
    )
    res = provenance.within_cell_burst_vs_isolated(obs, burst_col="burst_pm3", n_boot=50)
    assert res.height == 1
    assert abs(res["user_diff_burst_minus_iso"][0] - 1.0) < 1e-9


def test_audit_is_organic_and_zero_pct():
    rows = [
        (1, 1, 0, 1, 100, 200, "listen"),
        (1, 2, 100, 1, 0, 200, "listen"),
        (1, 3, 105, 1, 100, 200, "listen"),
        (1, 4, 200, 0, 0, 200, "listen"),
        (1, 5, 205, 0, 100, 200, "listen"),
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
    z_sum, z_tbl = provenance.audit_zero_pct(listens)
    assert z_sum["n_zero"] == 2
    assert abs(z_sum["non_organic_share"] - 0.5) < 1e-9
    assert z_tbl.height >= 2

    org_stats = provenance.audit_is_organic(listens)
    assert org_stats["n_within_session_pairs"] == 4
    assert org_stats["within_session_lag1_corr"] > 0
