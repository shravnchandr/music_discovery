"""E07 Q1: sharded replication of E02 Test A (skip vs. completion, 30-day organic return) on Yambda-500M.

E02's own functions (`prepare_listens`, `attach_future_outcomes`, `add_skip_buckets`) run unchanged on
each shard of complete users. Only per-user counts leave a shard, which is all the per-user estimates need.
"""

from __future__ import annotations

import gc
from collections.abc import Callable

import numpy as np
import polars as pl

from . import skips
from .evaluate import paired_user_ci, ratio_of_ratios_ci

HORIZON_SEC = 30 * 86400
PRIOR_BINS = ("0 (unseen)", "1-2", "3-9", "10+")
OUTCOMES = ("future_organic_complete", "future_complete")
SKIP_CLASSES = {"lt50": ("zero", "s1_49"), "1_49": ("s1_49",)}
SCALES = ("diff", "log_ratio", "log_or")


def return_user_stats(obs: pl.DataFrame) -> pl.DataFrame:
    """Per-user event and return counts by source, familiarity and play class (`zero`, `s1_49`, `comp`)."""
    ratio = pl.col("played_ratio_pct")
    classes = {
        "zero": ratio == 0,
        "s1_49": (ratio >= 1) & (ratio < skips.COMPLETE_PCT),
        "comp": ratio >= skips.COMPLETE_PCT,
    }
    aggs = [m.sum().cast(pl.Int64).alias(f"n_{c}") for c, m in classes.items()]
    aggs += [
        (m & (pl.col(y) == 1)).sum().cast(pl.Int64).alias(f"{y}__{c}") for y in OUTCOMES for c, m in classes.items()
    ]
    return obs.group_by("is_organic", "prior_bin", "uid").agg(aggs)


def sharded_return_stats(
    multi_event: pl.LazyFrame | pl.DataFrame,
    uids: np.ndarray,
    *,
    t_stop: int | None = None,
    n_shards: int = 1,
    on_shard: Callable[[int, int], None] | None = None,
) -> pl.DataFrame:
    """Run E02's Test A pipeline over `uids` in shards of complete users and return per-user counts.

    `t_stop` drops every event at or after that time before anything is computed, so neither anchors nor
    outcomes can use it. The last anchor time is fixed from the whole log, never from a shard's own last
    event; otherwise each shard would use a different observation window.
    """
    lf = multi_event.lazy().select(
        "uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "track_length_seconds", "event_type"
    )
    if t_stop is not None:
        lf = lf.filter(pl.col("timestamp") < t_stop)
    uids = np.sort(np.asarray(uids))
    t_last = int(
        lf.filter((pl.col("event_type") == "listen") & pl.col("uid").is_between(uids[0], uids[-1]))
        .select(pl.col("timestamp").max())
        .collect()
        .item()
    )
    parts = []
    chunks = [c for c in np.array_split(uids, n_shards) if c.size]
    for s, chunk in enumerate(chunks):
        keep = pl.DataFrame({"uid": pl.Series(chunk, dtype=pl.UInt32)})
        ev = (
            lf.filter(pl.col("uid").is_between(chunk[0], chunk[-1]))
            .collect()
            .join(keep, on="uid", how="semi", maintain_order="left")
        )
        obs = skips.add_skip_buckets(
            skips.attach_future_outcomes(
                skips.prepare_listens(ev), ev, horizon_sec=HORIZON_SEC, obs_end=t_last - HORIZON_SEC
            )
        )
        parts.append(return_user_stats(obs))
        del ev, obs
        gc.collect()
        if on_shard is not None:
            on_shard(s + 1, len(chunks))
    return pl.concat(parts).sort("is_organic", "prior_bin", "uid")


def _cell(stats: pl.DataFrame, org: int, prior: str, outcome: str, skip: str) -> pl.DataFrame:
    """One source x familiarity cell: per-user skip and completion counts, for users with both."""
    cls = SKIP_CLASSES[skip]
    return (
        stats.filter((pl.col("is_organic") == org) & (pl.col("prior_bin") == prior))
        .select(
            "uid",
            n_skip=pl.sum_horizontal(f"n_{c}" for c in cls),
            y_skip=pl.sum_horizontal(f"{outcome}__{c}" for c in cls),
            n_comp="n_comp",
            y_comp=f"{outcome}__comp",
        )
        .sort("uid")
    )


def _rates(cell: pl.DataFrame) -> pl.DataFrame:
    return cell.filter((pl.col("n_skip") > 0) & (pl.col("n_comp") > 0)).select(
        "uid", skip=pl.col("y_skip") / pl.col("n_skip"), comp=pl.col("y_comp") / pl.col("n_comp")
    )


def _boot_means(x: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Column means under a user-level bootstrap; row 0 holds the point estimates."""
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    out = np.empty((n_boot + 1, x.shape[1]))
    out[0] = x.mean(axis=0)
    for b in range(1, n_boot + 1):
        out[b] = np.bincount(rng.integers(0, n, n), minlength=n) @ x / n
    return out


def _effects(skip: np.ndarray, comp: np.ndarray) -> dict[str, np.ndarray]:
    """Skip-vs-completion effect of two mean rates on each scale (all are 0 when the rates are equal)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "diff": skip - comp,
            "log_ratio": np.log(skip / comp),
            "log_or": np.log(skip / (1 - skip)) - np.log(comp / (1 - comp)),
        }


def _ci(boots: np.ndarray) -> tuple[float, float, float]:
    """Point estimate and percentile 95% CI; undefined (NaN) if any resample is undefined."""
    if not np.isfinite(boots).all():
        return float(boots[0]), float("nan"), float("nan")
    return float(boots[0]), float(np.quantile(boots[1:], 0.025)), float(np.quantile(boots[1:], 0.975))


def return_table(
    stats: pl.DataFrame,
    outcome: str = "future_organic_complete",
    skip: str = "lt50",
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> pl.DataFrame:
    """Skip vs. completion per source and familiarity: paired gap, ratio, odds ratio and pooled ratio."""
    rows = []
    for org in (0, 1):
        for prior in PRIOR_BINS:
            cell = _cell(stats, org, prior, outcome, skip)
            r = _rates(cell)
            if r.is_empty():
                continue
            s, c = r["skip"].to_numpy(), r["comp"].to_numpy()
            m = _boot_means(np.column_stack([s, c]), n_boot, seed)
            e = _effects(m[:, 0], m[:, 1])
            ratio, odds = (tuple(np.exp(_ci(e[k]))) for k in ("log_ratio", "log_or"))
            gap = paired_user_ci(s, c, n_boot=n_boot, seed=seed)
            pooled = ratio_of_ratios_ci(
                *(cell[k].to_numpy() for k in ("y_skip", "n_skip", "y_comp", "n_comp")), n_boot=n_boot, seed=seed
            )
            row = {
                "is_organic": org,
                "prior_bin": prior,
                "n_skip_events": int(cell["n_skip"].sum()),
                "n_comp_events": int(cell["n_comp"].sum()),
                "n_paired_users": r.height,
                "user_comp": float(c.mean()),
                "user_skip": float(s.mean()),
            }
            for name, est in (("gap", gap), ("ratio", ratio), ("odds_ratio", odds), ("pooled_ratio", pooled)):
                row |= {name: float(est[0]), f"{name}_lo": float(est[1]), f"{name}_hi": float(est[2])}
            rows.append(row)
    return pl.DataFrame(rows)


def _joint_means(
    stats: pl.DataFrame, cells: list[tuple[int, str]], outcome: str, skip: str, n_boot: int, seed: int
) -> tuple[int, list[dict[str, np.ndarray]]]:
    """Effects for several cells over the SAME users (those with skips and completions in every cell)."""
    joined = None
    for j, (org, prior) in enumerate(cells):
        r = _rates(_cell(stats, org, prior, outcome, skip)).rename({"skip": f"s{j}", "comp": f"c{j}"})
        joined = r if joined is None else joined.join(r, on="uid", how="inner")
    joined = joined.sort("uid")
    if joined.is_empty():
        return 0, []
    x = joined.select(f"{k}{j}" for j in range(len(cells)) for k in "sc").to_numpy()
    m = _boot_means(x, n_boot, seed)
    return joined.height, [_effects(m[:, 2 * j], m[:, 2 * j + 1]) for j in range(len(cells))]


def source_contrast_table(
    stats: pl.DataFrame,
    outcome: str = "future_organic_complete",
    skip: str = "lt50",
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> pl.DataFrame:
    """Organic minus recommended skip effect on all three scales, over the same users.

    One row per familiarity bin, plus `"change: unseen -> 10+"`, which compares how much the effect moves
    with familiarity in each source. `all_scales_agree` applies E07's rule: a source difference is
    claimed only if every scale's 95% CI excludes 0 in the same direction.
    """
    first, last = PRIOR_BINS[0], PRIOR_BINS[-1]
    specs = [(p, [(1, p), (0, p)], (1, -1)) for p in PRIOR_BINS]
    specs.append((f"change: {first} -> {last}", [(1, last), (1, first), (0, last), (0, first)], (1, -1, -1, 1)))
    rows = []
    for label, cells, signs in specs:
        n, eff = _joint_means(stats, cells, outcome, skip, n_boot, seed)
        if not n:
            continue
        row: dict[str, object] = {"contrast": label, "n_users": n}
        directions = set()
        for k in SCALES:
            pt, lo, hi = _ci(sum(sg * e[k] for sg, e in zip(signs, eff)))
            row |= {k: pt, f"{k}_lo": lo, f"{k}_hi": hi}
            directions.add(1 if lo > 0 else -1 if hi < 0 else 0)
        row["all_scales_agree"] = directions in ({1}, {-1})
        rows.append(row)
    return pl.DataFrame(rows)
