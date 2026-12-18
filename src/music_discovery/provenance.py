"""Provenance audits (C1), 0% & is_organic audits, and burst-vs-isolated skip tests (I1)."""

from __future__ import annotations

import numpy as np
import polars as pl

from .benchmark import Split
from .evaluate import paired_user_ci, user_mean_ci, user_ratio_ci
from .skips import COMPLETE_PCT


def audit_track_a_provenance(
    multi_event: pl.DataFrame,
    artist_map: pl.DataFrame,
    split: Split,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> pl.DataFrame:
    """Audit pre-eval provenance of Track A (Never-Completed Organic Discovery) targets.

    For every `(uid, item_id)` target in `split.eval_org_new` (over `split.users_org_new`),
    checks strictly prior training listens (`timestamp < split.train_end`) for:
    - same-track rec-driven plays (`0%` vs `1–49%` skips),
    - same-track organic plays (`0–49%`),
    - same-artist prior rec plays and any prior artist completions,
    - exact D2 three-pool decomposition (new artist / known artist new track / heard track).
    """
    coo = split.eval_org_new[split.users_org_new].tocoo()
    target_uids = split.user_ids[split.users_org_new[coo.row]]
    target_items = split.item_ids[coo.col]
    am = artist_map.select("item_id", "artist_id").unique(subset=["item_id"], keep="first")

    targets = (
        pl.DataFrame({"uid": target_uids, "item_id": target_items})
        .join(am, on="item_id", how="left")
    )

    tr_listens = (
        multi_event.filter((pl.col("event_type") == "listen") & (pl.col("timestamp") < split.train_end))
        .select("uid", "item_id", "is_organic", "played_ratio_pct")
        .join(am, on="item_id", how="left")
    )

    # Prior track-level exposures in training (for targets, none are >=50% by definition of Track A)
    tr_track = tr_listens.group_by(["uid", "item_id"]).agg(
        had_rec_track_any=(pl.col("is_organic") == 0).any().cast(pl.UInt8),
        had_rec_track_zero=((pl.col("is_organic") == 0) & (pl.col("played_ratio_pct") == 0)).any().cast(pl.UInt8),
        had_rec_track_skip=(
            (pl.col("is_organic") == 0)
            & (pl.col("played_ratio_pct") >= 1)
            & (pl.col("played_ratio_pct") < COMPLETE_PCT)
        )
        .any()
        .cast(pl.UInt8),
        had_org_track_any=(pl.col("is_organic") == 1).any().cast(pl.UInt8),
    )

    # Prior artist-level exposures/completions in training
    tr_artist = (
        tr_listens.filter(pl.col("artist_id").is_not_null())
        .group_by(["uid", "artist_id"])
        .agg(
            had_rec_artist_any=(pl.col("is_organic") == 0).any().cast(pl.UInt8),
            had_rec_artist_comp=((pl.col("is_organic") == 0) & (pl.col("played_ratio_pct") >= COMPLETE_PCT))
            .any()
            .cast(pl.UInt8),
            had_any_artist_comp=(pl.col("played_ratio_pct") >= COMPLETE_PCT).any().cast(pl.UInt8),
        )
    )

    enriched = (
        targets.join(tr_track, on=["uid", "item_id"], how="left")
        .join(tr_artist, on=["uid", "artist_id"], how="left")
        .with_columns(
            pl.col(
                "had_rec_track_any",
                "had_rec_track_zero",
                "had_rec_track_skip",
                "had_org_track_any",
                "had_rec_artist_any",
                "had_rec_artist_comp",
                "had_any_artist_comp",
            ).fill_null(0)
        )
        .with_columns(
            pool3_heard_track=((pl.col("had_rec_track_any") == 1) | (pl.col("had_org_track_any") == 1)).cast(pl.UInt8),
        )
        .with_columns(
            pool2_known_artist_new_track=(
                (pl.col("pool3_heard_track") == 0) & (pl.col("had_any_artist_comp") == 1)
            ).cast(pl.UInt8),
            pool1_new_artist=((pl.col("pool3_heard_track") == 0) & (pl.col("had_any_artist_comp") == 0)).cast(pl.UInt8),
            rec_seeded_track_or_artist=(
                (pl.col("had_rec_track_any") == 1) | (pl.col("had_rec_artist_any") == 1)
            ).cast(pl.UInt8),
        )
    )

    flags = [
        "had_rec_track_any",
        "had_rec_track_zero",
        "had_rec_track_skip",
        "had_org_track_any",
        "had_rec_artist_any",
        "had_rec_artist_comp",
        "rec_seeded_track_or_artist",
        "pool3_heard_track",
        "pool2_known_artist_new_track",
        "pool1_new_artist",
    ]
    per_u = enriched.group_by("uid").agg(
        [pl.len().cast(pl.Float64).alias("_n")] + [pl.col(f).cast(pl.Float64).sum().alias(f) for f in flags]
    )
    den = per_u["_n"].to_numpy()
    rows = []
    for i, f in enumerate(flags):
        num = per_u[f].to_numpy()
        p_pt, p_lo, p_hi = user_ratio_ci(num, den, n_boot=n_boot, seed=seed + i * 11)
        u_pt, u_lo, u_hi = user_mean_ci(num / den, n_boot=n_boot, seed=seed + i * 11 + 3)
        rows.append(
            {
                "split": split.name,
                "metric": f,
                "n_targets": int(den.sum()),
                "n_users": int(per_u.height),
                "pooled_share": p_pt,
                "pooled_lo": p_lo,
                "pooled_hi": p_hi,
                "user_mean_share": u_pt,
                "user_lo": u_lo,
                "user_hi": u_hi,
            }
        )
    return pl.DataFrame(rows)


def audit_zero_pct(listens: pl.DataFrame) -> tuple[dict[str, float], pl.DataFrame]:
    """Audit `played_ratio_pct == 0` events: source split and within-session gap to next event."""
    z = listens.filter(pl.col("played_ratio_pct") == 0)
    summary = {
        "n_zero": int(z.height),
        "share_of_listens": float(z.height / max(1, listens.height)),
        "non_organic_share": float((z["is_organic"] == 0).mean()) if z.height else float("nan"),
        "organic_share": float((z["is_organic"] == 1).mean()) if z.height else float("nan"),
    }

    with_next = listens.with_columns(
        dt_next_sec=(
            pl.col("timestamp").shift(-1).over(["uid", "session_id"]).cast(pl.Int64)
            - pl.col("timestamp").cast(pl.Int64)
        ),
        bucket=pl.when(pl.col("played_ratio_pct") == 0)
        .then(pl.lit("0: 0%"))
        .when(pl.col("played_ratio_pct") <= 4)
        .then(pl.lit("1: 1-4%"))
        .when(pl.col("played_ratio_pct") < COMPLETE_PCT)
        .then(pl.lit("2: 5-49%"))
        .otherwise(pl.lit("3: 50%+")),
    ).filter(pl.col("dt_next_sec").is_not_null())

    gap_tbl = (
        with_next.group_by(["is_organic", "bucket"])
        .agg(
            n=pl.len(),
            eq_0s=(pl.col("dt_next_sec") == 0).mean(),
            le_5s=(pl.col("dt_next_sec") <= 5).mean(),
            le_15s=(pl.col("dt_next_sec") <= 15).mean(),
            p25_sec=pl.col("dt_next_sec").quantile(0.25),
            p50_sec=pl.col("dt_next_sec").median(),
            p75_sec=pl.col("dt_next_sec").quantile(0.75),
            p90_sec=pl.col("dt_next_sec").quantile(0.90),
        )
        .sort(["is_organic", "bucket"])
    )
    return summary, gap_tbl


def audit_is_organic(listens: pl.DataFrame) -> dict[str, float]:
    """Audit within-session persistence (lag-1 autocorrelation & transitions) and user-level mix."""
    pairs = (
        listens.select(
            "uid",
            "session_id",
            cur=pl.col("is_organic").cast(pl.Float64),
            prev=pl.col("is_organic").shift(1).over(["uid", "session_id"]).cast(pl.Float64),
        )
        .filter(pl.col("prev").is_not_null())
    )
    n = pairs.height
    if n == 0:
        return {}
    # Exact lag-1 Pearson correlation
    stats = pairs.select(
        mean_x=pl.col("prev").mean(),
        mean_y=pl.col("cur").mean(),
        var_x=pl.col("prev").var(ddof=0),
        var_y=pl.col("cur").var(ddof=0),
        cov_xy=((pl.col("prev") - pl.col("prev").mean()) * (pl.col("cur") - pl.col("cur").mean())).mean(),
        p_org_given_org=pl.col("cur").filter(pl.col("prev") == 1.0).mean(),
        p_org_given_rec=pl.col("cur").filter(pl.col("prev") == 0.0).mean(),
    ).row(0, named=True)
    lag1_corr = float(stats["cov_xy"] / np.sqrt(max(1e-12, stats["var_x"] * stats["var_y"])))

    u_org = listens.group_by("uid").agg(org_share=pl.col("is_organic").mean())["org_share"]
    return {
        "n_within_session_pairs": int(n),
        "within_session_lag1_corr": lag1_corr,
        "P(org_t=1 | org_{t-1}=1)": float(stats["p_org_given_org"]),
        "P(org_t=1 | org_{t-1}=0)": float(stats["p_org_given_rec"]),
        "user_org_p10": float(u_org.quantile(0.10)),
        "user_org_p50": float(u_org.median()),
        "user_org_p90": float(u_org.quantile(0.90)),
        "users_lt5pct_org": float((u_org < 0.05).mean()),
        "users_gt95pct_org": float((u_org > 0.95).mean()),
    }


def add_skip_burst_features(listens: pl.DataFrame) -> pl.DataFrame:
    """Attach within-session skip-burst counts: symmetric `±3` (I1) and strictly causal `−3..−1`."""
    is_sk = (pl.col("played_ratio_pct") < COMPLETE_PCT).cast(pl.UInt8)
    over_cols = ["uid", "session_id"]

    df = listens.with_columns(_sk=is_sk).with_columns(
        prev_skips_m3=(
            pl.col("_sk").shift(1).over(over_cols).fill_null(0)
            + pl.col("_sk").shift(2).over(over_cols).fill_null(0)
            + pl.col("_sk").shift(3).over(over_cols).fill_null(0)
        ).cast(pl.UInt8),
        next_skips_p3=(
            pl.col("_sk").shift(-1).over(over_cols).fill_null(0)
            + pl.col("_sk").shift(-2).over(over_cols).fill_null(0)
            + pl.col("_sk").shift(-3).over(over_cols).fill_null(0)
        ).cast(pl.UInt8),
    )

    return df.with_columns(
        nbr_skips_pm3=(pl.col("prev_skips_m3") + pl.col("next_skips_p3")).cast(pl.UInt8),
    ).with_columns(
        burst_pm3=pl.when(pl.col("nbr_skips_pm3") == 0)
        .then(pl.lit("isolated (0)"))
        .when(pl.col("nbr_skips_pm3") == 1)
        .then(pl.lit("single (1)"))
        .otherwise(pl.lit("burst (2+)")),
        burst_causal=pl.when(pl.col("prev_skips_m3") == 0)
        .then(pl.lit("isolated (0)"))
        .when(pl.col("prev_skips_m3") == 1)
        .then(pl.lit("single (1)"))
        .otherwise(pl.lit("burst (2+)")),
    ).drop(["_sk", "next_skips_p3"])


def within_cell_burst_vs_isolated(
    obs: pl.DataFrame,
    *,
    burst_col: str = "burst_pm3",
    cell_cols: tuple[str, ...] = ("prior_bin", "dwell_bin"),
    outcome: str = "future_organic_complete",
    n_boot: int = 1000,
    seed: int = 0,
) -> pl.DataFrame:
    """Non-parametric within-user, within-cell paired test of `burst (2+)` minus `isolated (0)` skips.

    Restricts to `1 <= played_ratio_pct < 50` (excluding `0%` plays). Inside each `(is_organic, uid, *cell_cols)`,
    computes `mean(burst) - mean(isolated)` whenever the user has both >=1 burst and >=1 isolated skip in that
    exact cell, averages across cells per user using harmonic-mean precision weights `2*nb*ni/(nb+ni)`,
    and bootstraps over users (`user_mean_ci` and precision-weighted `user_ratio_ci`).
    """
    sub = obs.filter(
        (pl.col("played_ratio_pct") >= 1)
        & (pl.col("played_ratio_pct") < COMPLETE_PCT)
        & pl.col(burst_col).is_in(["isolated (0)", "burst (2+)"])
    )

    per_uc = (
        sub.with_columns(
            _b=(pl.col(burst_col) == "burst (2+)").cast(pl.UInt8),
            _y=pl.col(outcome).cast(pl.Float64),
        )
        .group_by(["is_organic", "uid", *cell_cols])
        .agg(
            nb=(pl.col("_b") == 1).sum().cast(pl.Float64),
            sb=pl.when(pl.col("_b") == 1).then(pl.col("_y")).otherwise(0.0).sum(),
            ni=(pl.col("_b") == 0).sum().cast(pl.Float64),
            si=pl.when(pl.col("_b") == 0).then(pl.col("_y")).otherwise(0.0).sum(),
        )
        .filter((pl.col("nb") > 0) & (pl.col("ni") > 0))
        .with_columns(
            mb=pl.col("sb") / pl.col("nb"),
            mi=pl.col("si") / pl.col("ni"),
            w=(2.0 * pl.col("nb") * pl.col("ni")) / (pl.col("nb") + pl.col("ni")),
        )
        .with_columns(diff=pl.col("mb") - pl.col("mi"))
    )

    rows = []
    for org in (0, 1):
        g = per_uc.filter(pl.col("is_organic") == org)
        if g.height == 0:
            continue
        per_u = g.group_by("uid").agg(
            n_cells=pl.len(),
            w_sum=pl.col("w").sum(),
            w_diff=(pl.col("w") * pl.col("diff")).sum(),
            w_mb=(pl.col("w") * pl.col("mb")).sum(),
            w_mi=(pl.col("w") * pl.col("mi")).sum(),
        ).with_columns(
            u_diff=pl.col("w_diff") / pl.col("w_sum"),
            u_mb=pl.col("w_mb") / pl.col("w_sum"),
            u_mi=pl.col("w_mi") / pl.col("w_sum"),
        )
        um, ulo, uhi = user_mean_ci(per_u["u_diff"].to_numpy(), n_boot=n_boot, seed=seed + org * 17)
        pm, plo, phi = user_ratio_ci(
            per_u["w_diff"].to_numpy(), per_u["w_sum"].to_numpy(), n_boot=n_boot, seed=seed + org * 17 + 5
        )
        mb_mean = float(per_u["u_mb"].mean())
        mi_mean = float(per_u["u_mi"].mean())
        rows.append(
            {
                "is_organic": org,
                "burst_def": burst_col,
                "n_paired_users": int(per_u.height),
                "n_user_cells": int(g.height),
                "user_isolated": mi_mean,
                "user_burst": mb_mean,
                "user_diff_burst_minus_iso": um,
                "user_diff_lo": ulo,
                "user_diff_hi": uhi,
                "pooled_diff_burst_minus_iso": pm,
                "pooled_diff_lo": plo,
                "pooled_diff_hi": phi,
            }
        )
    return pl.DataFrame(rows)
