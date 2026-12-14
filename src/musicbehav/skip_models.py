"""Streaming E06a skip-aware matrices, ACT-R profiles, D2 three-pool offsets, and C1/Pool stratifications.

Built to run memory-safely on Yambda-500M (~480M rows) using sharded Polars lazy aggregations.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc

import numpy as np
import polars as pl
import scipy.sparse as sp

from .benchmark import MIN_DECAY_WEIGHT, Split, _csr_from_pairs
from .models import ItemKNN, weight_matrix
from .skips import COMPLETE_PCT


@dataclass(frozen=True)
class SkipWeightConfig:
    """Disentangled skip weight preset grounded in E02–E05 diagnostics.

    Weight assignment on `1–49%` skips (all strictly non-negative):
    - `rec (is_organic=0), unseen (0), dwell >= 15s`: `1.0`
    - `rec (0), unseen (0), 5s <= dwell < 15s` and `org (1), unseen (0), dwell >= 5s`: `w_mid`
    - `any source, unseen (0), dwell < 5s` and `any source, familiar (1+), any 1–49%`: `w_low`
    - `0%` zero-dwell plays: `w_zero` (`0.0` primary; ablation sets `w_zero = max(w_low, 0.1)`)
    """

    name: str
    w_mid: float
    w_low: float
    w_zero: float = 0.0


STANDARD_PRESETS: dict[str, SkipWeightConfig] = {
    "m05_l00": SkipWeightConfig("m05_l00", w_mid=0.5, w_low=0.0, w_zero=0.0),
    "m025_l00": SkipWeightConfig("m025_l00", w_mid=0.25, w_low=0.0, w_zero=0.0),
    "m025_l01": SkipWeightConfig("m025_l01", w_mid=0.25, w_low=0.1, w_zero=0.0),
    "m05_l01": SkipWeightConfig("m05_l01", w_mid=0.5, w_low=0.1, w_zero=0.0),
}


def wrmf_neg_weights(X_skip: sp.csr_matrix, alpha_neg: float, weighting: str = "log") -> sp.csr_matrix:
    """Convert raw/decayed skip matrix to WRMF-NR confidence excess `alpha_neg * weight(X_skip)` (`>= 0`).

    Matches `TorchALS`'s positive confidence transform `alpha * log1p(X_pos)` when `weighting="log"`.
    """
    if alpha_neg < 0.0:
        raise ValueError("alpha_neg must be non-negative for WRMF-NR")
    W = weight_matrix(X_skip, weighting).tocsr()
    if W.nnz:
        W.data *= np.float32(alpha_neg)
        W.eliminate_zeros()
    return W


def actr_profile_lazy(
    multi_event_lf: pl.LazyFrame,
    split: Split,
    *,
    d: float = 0.5,
    global_t_min: int = 0,
) -> sp.csr_matrix:
    """Build shifted ACT-R base-level activation profile `w_ui = B_ui - B_min` for `ItemKNN(raw_profile=True)`.

    Formula (Reiter-Haas et al. 2021; Tran et al. 2024; fixed `d = 0.5` a priori):
        B_ui = ln( sum_{e in comp(u, i)} max(train_end - t_e, 1.0)^(-d) )
        B_min = ln( max(train_end - global_t_min, 1.0)^(-d) ) - 1e-3

    The fixed global shift `B_min` is pinned in advance (never tuned, because adding a constant `c`
    shifts ItemKNN scores by `c * sum(S)`). Resulting weights are strictly positive and already
    log-scaled, so pass to `ItemKNN` with `raw_profile=True` (no second `log1p`).
    """
    b_min = float(np.log(max(float(split.train_end - global_t_min), 1.0) ** (-d))) - 1e-3
    agg = (
        multi_event_lf.filter(
            (pl.col("event_type") == "listen")
            & (pl.col("timestamp") < split.train_end)
            & (pl.col("played_ratio_pct") >= COMPLETE_PCT)
        )
        .with_columns(
            act=(
                (pl.lit(split.train_end, dtype=pl.Int64) - pl.col("timestamp").cast(pl.Int64))
                .clip(lower_bound=1)
                .cast(pl.Float64)
                .pow(-float(d))
            )
        )
        .group_by(["uid", "item_id"])
        .agg(act_sum=pl.col("act").sum())
        .with_columns(
            w=(pl.col("act_sum").log() - b_min).clip(lower_bound=1e-6).cast(pl.Float32)
        )
        .select("uid", "item_id", "w")
        .collect()
    )
    u = np.searchsorted(split.user_ids, agg["uid"].to_numpy()).astype(np.int32)
    i = np.searchsorted(split.item_ids, agg["item_id"].to_numpy()).astype(np.int32)
    return _csr_from_pairs(u, i, (split.n_users, split.n_items), data=agg["w"].to_numpy())


def skip_matrices_lazy(
    multi_event_lf: pl.LazyFrame,
    split: Split,
    *,
    half_life_days: float,
    presets: dict[str, SkipWeightConfig] | None = None,
    n_shards: int = 1,
    include_any_skip: bool = True,
) -> tuple[dict[str, sp.csr_matrix], dict[str, float]]:
    """Build decayed uniform & disentangled skip CSR matrices in a memory-safe sharded Polars pass.

    Operational rules (pinned in EXPERIMENTS.md commit `4c921e0`):
    - **Transform consistency:** Returned matrices hold decayed weighted skip sums (clamped per-event
      at `MIN_DECAY_WEIGHT = 1e-30` before float32 cast). Both `ItemKNN` (`recommend_sparse_signed`,
      `raw_profile=False`) and `WRMF-NR` (`wrmf_neg_weights`, `weighting="log"`) pass these matrices
      through the same `log1p` transform as positive plays (`W_pos` / `X_pos`).
    - **Dwell definition:** `dwell_sec = (played_ratio_pct / 100.0) * track_length_seconds` with
      non-overlapping buckets `< 5.0`, `[5.0, 15.0)`, and `>= 15.0`.
    - **Missing or zero track length:** Skips (`1–49%`) with `track_length_seconds IS NULL` or `<= 0`
      are dropped from disentangled columns (weight `0.0`), kept in `uniform` and `any_skip_1_49`,
      and counted in `diag["n_missing_len_skips"]`.
    - **Causal familiarity & 5s timestamp ties:** `is_familiar = (timestamp > first_comp_ts)`, where
      `first_comp_ts` is the earliest completion timestamp of `(uid, item_id)` strictly before
      `split.train_end`. Exact 5-second ties (`timestamp == first_comp_ts`) count as `unseen (0)`.
    - **Zero-dwell ablation:** Returned `"zero_only"` holds decayed `played_ratio_pct == 0` weights so
      the `w_zero = max(w_low, 0.1)` ablation is `mats[preset] + max(w_low, 0.1) * mats["zero_only"]`
      without re-scanning the dataset.
    - **Memory safety:** Evaluates ~6 weighted columns directly inside one `group_by(["uid", "item_id"])`
      per `uid % n_shards` shard (never materializing 16 per-cell columns).
    """
    preset_map = STANDARD_PRESETS if presets is None else presets
    decay = float(np.log(2.0) / (86400.0 * float(half_life_days)))
    n_shards = max(1, int(n_shards))
    shape = (split.n_users, split.n_items)

    base_tr = multi_event_lf.filter(
        (pl.col("event_type") == "listen") & (pl.col("timestamp") < split.train_end)
    ).select("uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "track_length_seconds")

    col_names = ["uniform", "zero_only", *preset_map.keys()]
    acc_u: dict[str, list[np.ndarray]] = {k: [] for k in [*col_names, "any_skip_1_49"]}
    acc_i: dict[str, list[np.ndarray]] = {k: [] for k in [*col_names, "any_skip_1_49"]}
    acc_v: dict[str, list[np.ndarray]] = {k: [] for k in col_names}

    tot_skip_1_49 = 0
    tot_skip_gt_001 = 0
    tot_zero = 0
    tot_zero_gt_001 = 0
    tot_missing_len = 0

    for shard in range(n_shards):
        tr_s = base_tr if n_shards == 1 else base_tr.filter((pl.col("uid") % n_shards) == shard)

        first_comp = (
            tr_s.filter(pl.col("played_ratio_pct") >= COMPLETE_PCT)
            .group_by(["uid", "item_id"])
            .agg(first_comp_ts=pl.col("timestamp").min())
        )

        sk_s = (
            tr_s.filter(pl.col("played_ratio_pct") < COMPLETE_PCT)
            .join(first_comp, on=["uid", "item_id"], how="left")
            .with_columns(
                dec=(
                    -(pl.lit(split.train_end, dtype=pl.Int64) - pl.col("timestamp").cast(pl.Int64))
                    .clip(lower_bound=0)
                    .cast(pl.Float64)
                    * decay
                )
                .exp()
                .clip(lower_bound=MIN_DECAY_WEIGHT)
                .cast(pl.Float32),
                is_zero=(pl.col("played_ratio_pct") == 0),
                is_1_49=(pl.col("played_ratio_pct") >= 1),
                has_len=pl.col("track_length_seconds").is_not_null() & (pl.col("track_length_seconds") > 0),
                # Exact 5s timestamp ties (timestamp == first_comp_ts) count as unseen (False)
                is_fam=(
                    pl.col("first_comp_ts").is_not_null()
                    & (pl.col("timestamp") > pl.col("first_comp_ts"))
                ),
                dwell_sec=(
                    (pl.col("played_ratio_pct").cast(pl.Float64) / 100.0)
                    * pl.col("track_length_seconds").fill_null(0).cast(pl.Float64)
                ),
            )
        )

        # Build per-event weighted expressions (~6 columns + 5 tiny diagnostic counts) in ONE scan per shard
        valid_skip = pl.col("is_1_49") & pl.col("has_len")
        is_unseen = ~pl.col("is_fam")
        is_rec = pl.col("is_organic") == 0
        is_org = pl.col("is_organic") == 1
        d_lt5 = pl.col("dwell_sec") < 5.0
        d_5_15 = (pl.col("dwell_sec") >= 5.0) & (pl.col("dwell_sec") < 15.0)
        d_ge15 = pl.col("dwell_sec") >= 15.0

        tier_hi = valid_skip & is_unseen & is_rec & d_ge15
        tier_mid = valid_skip & is_unseen & ((is_rec & d_5_15) | (is_org & (d_5_15 | d_ge15)))
        tier_low = valid_skip & (pl.col("is_fam") | (is_unseen & d_lt5))

        agg_exprs: list[pl.Expr] = [
            pl.when(pl.col("is_1_49")).then(pl.col("dec")).otherwise(0.0).sum().cast(pl.Float32).alias("uniform"),
            pl.when(pl.col("is_zero")).then(pl.col("dec")).otherwise(0.0).sum().cast(pl.Float32).alias("zero_only"),
            pl.col("is_1_49").any().alias("any_skip_1_49"),
            pl.col("is_1_49").sum().cast(pl.UInt32).alias("_n_1_49"),
            (pl.col("is_1_49") & (pl.col("dec") > 0.01)).sum().cast(pl.UInt32).alias("_n_1_49_gt001"),
            pl.col("is_zero").sum().cast(pl.UInt32).alias("_n_zero"),
            (pl.col("is_zero") & (pl.col("dec") > 0.01)).sum().cast(pl.UInt32).alias("_n_zero_gt001"),
            (pl.col("is_1_49") & (~pl.col("has_len"))).sum().cast(pl.UInt32).alias("_n_miss_len"),
        ]
        for pname, cfg in preset_map.items():
            w_ev = (
                pl.when(tier_hi)
                .then(pl.lit(1.0, dtype=pl.Float32))
                .when(tier_mid)
                .then(pl.lit(float(cfg.w_mid), dtype=pl.Float32))
                .when(tier_low)
                .then(pl.lit(float(cfg.w_low), dtype=pl.Float32))
                .when(pl.col("is_zero"))
                .then(pl.lit(float(cfg.w_zero), dtype=pl.Float32))
                .otherwise(pl.lit(0.0, dtype=pl.Float32))
            )
            agg_exprs.append((w_ev * pl.col("dec")).sum().cast(pl.Float32).alias(pname))

        agg = sk_s.group_by(["uid", "item_id"]).agg(agg_exprs).collect()
        if agg.height:
            tot_skip_1_49 += int(agg["_n_1_49"].sum())
            tot_skip_gt_001 += int(agg["_n_1_49_gt001"].sum())
            tot_zero += int(agg["_n_zero"].sum())
            tot_zero_gt_001 += int(agg["_n_zero_gt001"].sum())
            tot_missing_len += int(agg["_n_miss_len"].sum())

            u_idx = np.searchsorted(split.user_ids, agg["uid"].to_numpy()).astype(np.int32)
            i_idx = np.searchsorted(split.item_ids, agg["item_id"].to_numpy()).astype(np.int32)

            if include_any_skip:
                any_m = agg["any_skip_1_49"].to_numpy().astype(bool)
                if any_m.any():
                    acc_u["any_skip_1_49"].append(u_idx[any_m])
                    acc_i["any_skip_1_49"].append(i_idx[any_m])

            for cname in col_names:
                vals = agg[cname].to_numpy().astype(np.float32, copy=False)
                nz = vals > 0.0
                if nz.any():
                    acc_u[cname].append(u_idx[nz])
                    acc_i[cname].append(i_idx[nz])
                    acc_v[cname].append(vals[nz])
        del agg
        gc.collect()

    mats: dict[str, sp.csr_matrix] = {}
    if include_any_skip:
        au = acc_u.pop("any_skip_1_49")
        ai = acc_i.pop("any_skip_1_49")
        if au:
            mats["any_skip_1_49"] = _csr_from_pairs(np.concatenate(au), np.concatenate(ai), shape, binary=True)
        else:
            mats["any_skip_1_49"] = sp.csr_matrix(shape, dtype=np.float32)
        del au, ai

    for cname in col_names:
        au = acc_u.pop(cname)
        ai = acc_i.pop(cname)
        av = acc_v.pop(cname)
        if au:
            mats[cname] = _csr_from_pairs(
                np.concatenate(au),
                np.concatenate(ai),
                shape,
                data=np.concatenate(av),
            )
        else:
            mats[cname] = sp.csr_matrix(shape, dtype=np.float32)
        del au, ai, av
    gc.collect()

    diag = {
        "half_life_days": float(half_life_days),
        "n_skip_events_1_49": float(tot_skip_1_49),
        "share_skip_weight_gt_001": float(tot_skip_gt_001 / max(1, tot_skip_1_49)),
        "n_zero_events": float(tot_zero),
        "share_zero_weight_gt_001": float(tot_zero_gt_001 / max(1, tot_zero)),
        "n_missing_len_skips": float(tot_missing_len),
    }
    return mats, diag


@dataclass
class PoolContext:
    """Strictly causal (`< split.train_end`) candidate pool lookups and disjoint Track A target strata."""

    user_heard_tracks: sp.csr_matrix  # (n_users, n_items) binary: heard (0-49%) & never completed in train -> Pool 3
    user_known_artists: sp.csr_matrix  # (n_users, n_artists) binary: >=1 completion of artist in train -> Pool 2
    item_artist: np.ndarray  # int32[n_items]: dense artist index (-1 if unmapped)
    n_artists: int
    # Disjoint Track A eval target matrices (over `eval_users`)
    eval_pool1: sp.csr_matrix
    eval_pool2: sp.csr_matrix
    eval_pool3: sp.csr_matrix
    eval_clean: sp.csr_matrix
    eval_rec_seeded: sp.csr_matrix
    # Subset of `eval_users` having >=1 target in each stratum
    users_pool1: np.ndarray
    users_pool2: np.ndarray
    users_pool3: np.ndarray
    users_clean: np.ndarray
    users_rec_seeded: np.ndarray


def track_a_pools_lazy(
    multi_event_lf: pl.LazyFrame,
    artist_map_lf: pl.LazyFrame,
    split: Split,
    eval_users: np.ndarray,
    *,
    n_shards: int = 1,
) -> PoolContext:
    """Build causal Pool 1/2/3 lookups and disjoint C1/Pool target strata for `eval_users` on Yambda-500M.

    Matches `provenance.audit_track_a_provenance` identically:
    - Pool 3: track heard (0–49%) in training (`< split.train_end`) and never completed.
    - Pool 2: not Pool 3, AND artist had `>= 1` training completion (`>= 50%`).
    - Pool 1: all other candidates (new artist or unmapped artist).
    - C1 `rec_seeded`: prior rec listen (`is_organic == 0`) on the track OR on the track's artist.

    Uses `n_shards` UID-partitioned shards so Polars never builds a giant 62k-user `(uid, item_id)`
    hash table in RAM at once on 500M.
    """
    eval_users = np.asarray(eval_users, dtype=np.int32)
    n_shards = max(1, int(n_shards))
    shape = (split.n_users, split.n_items)

    # Deduplicated item -> artist map restricted to split.item_ids
    item_df = pl.DataFrame({"item_id": split.item_ids, "i": np.arange(split.n_items, dtype=np.int32)})
    am_df = (
        artist_map_lf.select("item_id", "artist_id")
        .unique(subset=["item_id"], keep="first")
        .collect()
    )
    am_split = item_df.join(am_df, on="item_id", how="inner")
    artist_ids = np.sort(am_split["artist_id"].unique().to_numpy())
    n_artists = int(artist_ids.size)
    item_artist = np.full(split.n_items, -1, dtype=np.int32)
    if am_split.height:
        a_dense = np.searchsorted(artist_ids, am_split["artist_id"].to_numpy()).astype(np.int32)
        item_artist[am_split["i"].to_numpy()] = a_dense
    am_join = pl.DataFrame(
        {"item_id": split.item_ids[item_artist >= 0], "a": item_artist[item_artist >= 0]}
    ).lazy()

    # Targets dataframe (compact: only ~1.5M eval target rows on 500M)
    coo = split.eval_org_new[eval_users].tocoo()
    tgt_u_dense = eval_users[coo.row].astype(np.int32)
    tgt_i_dense = coo.col.astype(np.int32)
    targets_all = pl.DataFrame(
        {
            "u": tgt_u_dense,
            "i": tgt_i_dense,
            "uid": split.user_ids[tgt_u_dense],
            "item_id": split.item_ids[tgt_i_dense],
            "a": item_artist[tgt_i_dense],
        }
    )

    eval_uids_arr = split.user_ids[eval_users]
    heard_u_parts: list[np.ndarray] = []
    heard_i_parts: list[np.ndarray] = []
    ka_u_parts: list[np.ndarray] = []
    ka_a_parts: list[np.ndarray] = []
    enriched_parts: list[pl.DataFrame] = []

    base_tr = multi_event_lf.filter(
        (pl.col("event_type") == "listen") & (pl.col("timestamp") < split.train_end)
    ).select("uid", "item_id", "is_organic", "played_ratio_pct")

    for shard in range(n_shards):
        if n_shards == 1:
            sh_uids = eval_uids_arr
            tgt_sh = targets_all
        else:
            sh_uids = eval_uids_arr[(eval_uids_arr % n_shards) == shard]
            tgt_sh = targets_all.filter((pl.col("uid") % n_shards) == shard)
        if sh_uids.size == 0:
            continue

        sh_uids_lf = pl.DataFrame({"uid": sh_uids}).lazy()
        tr_ev = base_tr.join(sh_uids_lf, on="uid", how="semi")

        # 1. Prior track-level listens (< train_end) for Pool 3 & C1 same-track rec flag
        tr_track = (
            tr_ev.group_by(["uid", "item_id"])
            .agg(
                had_comp=(pl.col("played_ratio_pct") >= COMPLETE_PCT).any(),
                had_rec_track=(pl.col("is_organic") == 0).any(),
            )
            .collect()
        )
        heard_only = tr_track.filter(~pl.col("had_comp"))
        if heard_only.height:
            heard_u_parts.append(np.searchsorted(split.user_ids, heard_only["uid"].to_numpy()).astype(np.int32))
            heard_i_parts.append(np.searchsorted(split.item_ids, heard_only["item_id"].to_numpy()).astype(np.int32))

        # 2. Prior artist-level completions & rec exposures (< train_end) for Pool 2 & C1
        tr_artist = (
            tr_ev.join(am_join, on="item_id", how="inner")
            .group_by(["uid", "a"])
            .agg(
                had_artist_comp=(pl.col("played_ratio_pct") >= COMPLETE_PCT).any(),
                had_rec_artist=(pl.col("is_organic") == 0).any(),
            )
            .collect()
        )
        known_art = tr_artist.filter(pl.col("had_artist_comp"))
        if known_art.height:
            ka_u_parts.append(np.searchsorted(split.user_ids, known_art["uid"].to_numpy()).astype(np.int32))
            ka_a_parts.append(known_art["a"].to_numpy().astype(np.int32))

        # 3. Enrich this shard's Track A targets immediately so tr_track can be freed!
        if tgt_sh.height:
            tr_track_flags = tr_track.select(
                "uid", "item_id", pl.lit(True).alias("had_track_any"), "had_rec_track"
            )
            tr_art_flags = tr_artist.select("uid", "a", "had_artist_comp", "had_rec_artist")
            enr = (
                tgt_sh.join(tr_track_flags, on=["uid", "item_id"], how="left")
                .join(tr_art_flags, on=["uid", "a"], how="left")
                .with_columns(
                    pl.col("had_track_any", "had_rec_track", "had_artist_comp", "had_rec_artist").fill_null(False)
                )
                .with_columns(
                    is_p3=pl.col("had_track_any"),
                    is_p2=(~pl.col("had_track_any")) & pl.col("had_artist_comp"),
                    is_p1=(~pl.col("had_track_any")) & (~pl.col("had_artist_comp")),
                    is_rec_seeded=pl.col("had_rec_track") | pl.col("had_rec_artist"),
                )
                .with_columns(is_clean=~pl.col("is_rec_seeded"))
                .select("u", "i", "is_p1", "is_p2", "is_p3", "is_clean", "is_rec_seeded")
            )
            enriched_parts.append(enr)

        del tr_track, heard_only, tr_artist, known_art
        gc.collect()

    user_heard_tracks = (
        _csr_from_pairs(np.concatenate(heard_u_parts), np.concatenate(heard_i_parts), shape, binary=True)
        if heard_u_parts
        else sp.csr_matrix(shape, dtype=np.float32)
    )
    user_known_artists = (
        _csr_from_pairs(np.concatenate(ka_u_parts), np.concatenate(ka_a_parts), (split.n_users, max(1, n_artists)), binary=True)
        if ka_u_parts
        else sp.csr_matrix((split.n_users, max(1, n_artists)), dtype=np.float32)
    )
    user_heard_tracks.sort_indices()
    user_known_artists.sort_indices()

    enriched = pl.concat(enriched_parts) if enriched_parts else pl.DataFrame(
        schema={"u": pl.Int32, "i": pl.Int32, "is_p1": pl.Boolean, "is_p2": pl.Boolean, "is_p3": pl.Boolean, "is_clean": pl.Boolean, "is_rec_seeded": pl.Boolean}
    )

    def make_stratum(col: str) -> tuple[sp.csr_matrix, np.ndarray]:
        sub = enriched.filter(pl.col(col))
        mat = _csr_from_pairs(sub["u"].to_numpy(), sub["i"].to_numpy(), shape, binary=True)
        u_has = eval_users[np.diff(mat.indptr)[eval_users] > 0]
        return mat, u_has

    eval_p1, u_p1 = make_stratum("is_p1")
    eval_p2, u_p2 = make_stratum("is_p2")
    eval_p3, u_p3 = make_stratum("is_p3")
    eval_clean, u_clean = make_stratum("is_clean")
    eval_rec, u_rec = make_stratum("is_rec_seeded")

    del enriched, enriched_parts, targets_all
    gc.collect()

    return PoolContext(
        user_heard_tracks=user_heard_tracks,
        user_known_artists=user_known_artists,
        item_artist=item_artist,
        n_artists=n_artists,
        eval_pool1=eval_p1,
        eval_pool2=eval_p2,
        eval_pool3=eval_p3,
        eval_clean=eval_clean,
        eval_rec_seeded=eval_rec,
        users_pool1=u_p1,
        users_pool2=u_p2,
        users_pool3=u_p3,
        users_clean=u_clean,
        users_rec_seeded=u_rec,
    )


@dataclass
class CandidateSet:
    """Per-user compact candidate pool (`top_c` base/skip-penalized items unioned with modelled Pool 3 tracks)."""

    users: np.ndarray  # int32[n_eval]
    indptr: np.ndarray  # int64[n_eval + 1]
    items: np.ndarray  # int32[total_cands]
    scores: np.ndarray  # float32[total_cands] (exact signed scores)
    pool_id: np.ndarray  # uint8[total_cands]: 1, 2, or 3
    sd_u: np.ndarray  # float32[n_eval]: SD over ALL scores in candidate set (fallback 1.0 if 0 or <2)
    n_items: int
    modelled_items: np.ndarray  # int32[m]
    exclude: sp.csr_matrix | None


def extract_itemknn_candidates(
    knn: ItemKNN,
    users: np.ndarray,
    *,
    pos_profile: sp.csr_matrix,
    pools: PoolContext,
    neg_profile: sp.csr_matrix | None = None,
    beta: float = 0.0,
    raw_profile: bool = False,
    exclude: sp.csr_matrix | None = None,
    top_c: int = 500,
    tie_seed: int = 0,
    batch: int = 512,
) -> CandidateSet:
    """Extract `top_c` non-excluded modelled items unioned with modelled Pool 3 tracks per user.

    Pool 2 (known artist, new track) is deliberately NOT unioned in—D2 offsets only reorder Pool 2
    items already in `top_c`, whereas Pool 3 is unioned so positive `delta_3` can promote heard tracks.
    `sd_u` is computed over ALL scores in the user's candidate set (signed scores included), with
    fallback `1.0` when `sd_u == 0` or `< 2` candidates.
    """
    users = np.asarray(users, dtype=np.int32)
    n_eval = users.size

    if raw_profile:
        W_pos = pos_profile.astype(np.float32, copy=False).tocsr()
        W_neg = None if (neg_profile is None or beta == 0.0) else neg_profile.astype(np.float32, copy=False).tocsr()
    else:
        W_pos = weight_matrix(pos_profile, knn.weighting).tocsr()
        W_neg = None if (neg_profile is None or beta == 0.0) else weight_matrix(neg_profile, knn.weighting).tocsr()
    beta_f = np.float32(beta)

    rng = np.random.default_rng(tie_seed)
    tie_order = rng.permutation(knn.n_items).astype(np.int32)
    tie_rank = np.empty(knn.n_items, dtype=np.int32)
    tie_rank[tie_order] = np.arange(knn.n_items, dtype=np.int32)

    is_mod = np.zeros(knn.n_items, dtype=bool)
    is_mod[knn.items] = True
    mod_tie_order = tie_order[is_mod[tie_order]]

    indptr = np.zeros(n_eval + 1, dtype=np.int64)
    sd_u = np.ones(n_eval, dtype=np.float32)
    all_items: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_pools: list[np.ndarray] = []

    heard = pools.user_heard_tracks
    known_art = pools.user_known_artists
    item_art = pools.item_artist

    for start in range(0, n_eval, batch):
        stop = min(start + batch, n_eval)
        ub = users[start:stop]
        B = (W_pos[ub] @ knn.S).tocsr()
        if W_neg is not None:
            B = (B - beta_f * (W_neg[ub] @ knn.S)).tocsr()
        # CRITICAL: SciPy CSR products/differences can leave column indices unsorted;
        # `np.searchsorted(cols, extra_p3)` below strictly requires sorted `cols`!
        B.sort_indices()
        ex = exclude[ub] if exclude is not None else None

        for r in range(len(ub)):
            u_idx = int(ub[r])
            lo, hi = B.indptr[r], B.indptr[r + 1]
            cols = B.indices[lo:hi]
            vals = B.data[lo:hi]

            ex_cols = ex.indices[ex.indptr[r] : ex.indptr[r + 1]] if ex is not None else np.empty(0, dtype=np.int32)
            if cols.size and ex_cols.size:
                pos = np.searchsorted(ex_cols, cols)
                is_ex = (pos < ex_cols.size) & (ex_cols[np.minimum(pos, ex_cols.size - 1)] == cols)
                cols = cols[~is_ex]
                vals = vals[~is_ex]

            if cols.size:
                pos_m = vals > 0.0
                neg_m = vals < 0.0
                p_cols, p_vals = cols[pos_m], vals[pos_m]
                n_cols, n_vals = cols[neg_m], vals[neg_m]
            else:
                p_cols = n_cols = np.empty(0, dtype=np.int32)
                p_vals = n_vals = np.empty(0, dtype=np.float32)

            # Pick up to `top_c` items in exact positive -> zero -> negative order
            if p_cols.size >= top_c:
                if p_cols.size > top_c:
                    thr = -np.partition(-p_vals, top_c - 1)[top_c - 1]
                    above_m = p_vals > thr
                    a_c, a_v = p_cols[above_m], p_vals[above_m]
                    if a_c.size:
                        ord_a = np.lexsort((tie_rank[a_c], -a_v))
                        a_c, a_v = a_c[ord_a], a_v[ord_a]
                    need = top_c - a_c.size
                    if need > 0:
                        t_c = p_cols[p_vals == thr]
                        if t_c.size > need:
                            t_c = t_c[np.argpartition(tie_rank[t_c], need - 1)[:need]]
                        t_c = t_c[np.argsort(tie_rank[t_c])]
                        c_items = np.concatenate([a_c, t_c])[:top_c]
                        c_scores = np.concatenate([a_v, np.full(t_c.size, thr, dtype=np.float32)])[:top_c]
                    else:
                        c_items, c_scores = a_c[:top_c], a_v[:top_c]
                else:
                    ord_p = np.lexsort((tie_rank[p_cols], -p_vals))
                    c_items, c_scores = p_cols[ord_p], p_vals[ord_p]
            else:
                ic_parts: list[np.ndarray] = []
                sc_parts: list[np.ndarray] = []
                if p_cols.size:
                    ord_p = np.lexsort((tie_rank[p_cols], -p_vals))
                    ic_parts.append(p_cols[ord_p])
                    sc_parts.append(p_vals[ord_p])
                need = top_c - p_cols.size
                blocked_z = set(p_cols.tolist())
                if ex_cols.size:
                    blocked_z.update(ex_cols.tolist())
                if n_cols.size:
                    blocked_z.update(n_cols.tolist())
                z_fill = np.empty(need, dtype=np.int32)
                filled = 0
                for item in mod_tie_order:
                    iv = int(item)
                    if iv not in blocked_z:
                        z_fill[filled] = iv
                        filled += 1
                        if filled == need:
                            break
                if filled:
                    ic_parts.append(z_fill[:filled])
                    sc_parts.append(np.zeros(filled, dtype=np.float32))
                need -= filled
                if need > 0 and n_cols.size:
                    if n_cols.size > need:
                        thr = -np.partition(-n_vals, need - 1)[need - 1]
                        above_m = n_vals > thr
                        a_c, a_v = n_cols[above_m], n_vals[above_m]
                        if a_c.size:
                            ord_a = np.lexsort((tie_rank[a_c], -a_v))
                            a_c, a_v = a_c[ord_a], a_v[ord_a]
                        rem = need - a_c.size
                        if rem > 0:
                            t_c = n_cols[n_vals == thr]
                            if t_c.size > rem:
                                t_c = t_c[np.argpartition(tie_rank[t_c], rem - 1)[:rem]]
                            t_c = t_c[np.argsort(tie_rank[t_c])]
                            ic_parts.append(np.concatenate([a_c, t_c])[:need])
                            sc_parts.append(np.concatenate([a_v, np.full(t_c.size, thr, dtype=np.float32)])[:need])
                        else:
                            ic_parts.append(a_c[:need])
                            sc_parts.append(a_v[:need])
                    else:
                        ord_n = np.lexsort((tie_rank[n_cols], -n_vals))
                        ic_parts.append(n_cols[ord_n])
                        sc_parts.append(n_vals[ord_n])
                c_items = np.concatenate(ic_parts) if ic_parts else np.empty(0, dtype=np.int32)
                c_scores = np.concatenate(sc_parts) if sc_parts else np.empty(0, dtype=np.float32)

            # Union in all non-excluded modelled Pool 3 tracks for this user
            h_lo, h_hi = heard.indptr[u_idx], heard.indptr[u_idx + 1]
            p3_cols = heard.indices[h_lo:h_hi]
            if p3_cols.size:
                p3_cols = p3_cols[is_mod[p3_cols]]
                if p3_cols.size and ex_cols.size:
                    pos = np.searchsorted(ex_cols, p3_cols)
                    is_ex = (pos < ex_cols.size) & (ex_cols[np.minimum(pos, ex_cols.size - 1)] == p3_cols)
                    p3_cols = p3_cols[~is_ex]
                if p3_cols.size:
                    present = set(c_items.tolist())
                    extra_p3 = np.array([int(x) for x in p3_cols if int(x) not in present], dtype=np.int32)
                    if extra_p3.size:
                        # Lookup exact signed scores in sorted `cols` (0.0 if absent)
                        extra_sc = np.zeros(extra_p3.size, dtype=np.float32)
                        if cols.size:
                            pos = np.searchsorted(cols, extra_p3)
                            hit = (pos < cols.size) & (cols[np.minimum(pos, cols.size - 1)] == extra_p3)
                            if hit.any():
                                extra_sc[hit] = vals[pos[hit]]
                        c_items = np.concatenate([c_items, extra_p3])
                        c_scores = np.concatenate([c_scores, extra_sc])

            # Assign Pool IDs {1, 2, 3}
            c_pools = np.ones(c_items.size, dtype=np.uint8)
            if c_items.size:
                # Pool 2: artist has >= 1 training completion
                ka_lo, ka_hi = known_art.indptr[u_idx], known_art.indptr[u_idx + 1]
                ka_cols = known_art.indices[ka_lo:ka_hi]
                if ka_cols.size:
                    ca = item_art[c_items]
                    valid_a = ca >= 0
                    if valid_a.any():
                        pos = np.searchsorted(ka_cols, ca[valid_a])
                        hit = (pos < ka_cols.size) & (ka_cols[np.minimum(pos, ka_cols.size - 1)] == ca[valid_a])
                        is_p2 = np.zeros(c_items.size, dtype=bool)
                        is_p2[valid_a] = hit
                        c_pools[is_p2] = 2
                # Pool 3 overrides Pool 2 (matches provenance.py: heard track -> Pool 3)
                if p3_cols.size:
                    pos = np.searchsorted(p3_cols, c_items)
                    hit = (pos < p3_cols.size) & (p3_cols[np.minimum(pos, p3_cols.size - 1)] == c_items)
                    c_pools[hit] = 3

            if c_scores.size >= 2:
                sd = float(np.std(c_scores.astype(np.float64)))
                sd_u[start + r] = np.float32(sd) if sd > 0.0 else np.float32(1.0)
            else:
                sd_u[start + r] = np.float32(1.0)

            indptr[start + r + 1] = indptr[start + r] + c_items.size
            all_items.append(c_items)
            all_scores.append(c_scores)
            all_pools.append(c_pools)

    return CandidateSet(
        users=users,
        indptr=indptr,
        items=np.concatenate(all_items) if all_items else np.empty(0, dtype=np.int32),
        scores=np.concatenate(all_scores) if all_scores else np.empty(0, dtype=np.float32),
        pool_id=np.concatenate(all_pools) if all_pools else np.empty(0, dtype=np.uint8),
        sd_u=sd_u,
        n_items=knn.n_items,
        modelled_items=knn.items,
        exclude=exclude,
    )


def candidate_recall_ceiling(cands: CandidateSet, targets: sp.csr_matrix) -> float:
    """Equal-weight per-user Recall@|cand_u| ceiling of `cands` against `targets`."""
    recalls = np.zeros(cands.users.size, dtype=np.float64)
    for idx, u in enumerate(cands.users):
        t_lo, t_hi = targets.indptr[u], targets.indptr[u + 1]
        gt = targets.indices[t_lo:t_hi]
        if gt.size == 0:
            continue
        c_items = cands.items[cands.indptr[idx] : cands.indptr[idx + 1]]
        if c_items.size == 0:
            continue
        pos = np.searchsorted(gt, c_items)
        hits = int(((pos < gt.size) & (gt[np.minimum(pos, gt.size - 1)] == c_items)).sum())
        recalls[idx] = hits / float(gt.size)
    return float(recalls.mean())


def rerank_with_d2_offsets(
    cands: CandidateSet,
    *,
    delta2: float,
    delta3: float,
    k: int = 20,
    tie_seed: int = 0,
) -> np.ndarray:
    """Apply D2 three-pool additive offsets `(delta2 * sd_u, delta3 * sd_u)` and return top-`k`."""
    n_eval = cands.users.size
    out = np.empty((n_eval, k), dtype=np.int32)

    rng = np.random.default_rng(tie_seed)
    tie_order = rng.permutation(cands.n_items).astype(np.int32)
    tie_rank = np.empty(cands.n_items, dtype=np.int32)
    tie_rank[tie_order] = np.arange(cands.n_items, dtype=np.int32)

    is_mod = np.zeros(cands.n_items, dtype=bool)
    is_mod[cands.modelled_items] = True
    mod_tie_order = tie_order[is_mod[tie_order]]
    unmod_tie_order = tie_order[~is_mod[tie_order]]

    d2 = np.float32(delta2)
    d3 = np.float32(delta3)
    indptr = cands.indptr
    items = cands.items
    scores = cands.scores
    pools = cands.pool_id
    sd_u = cands.sd_u
    exclude = cands.exclude

    for idx in range(n_eval):
        lo, hi = int(indptr[idx]), int(indptr[idx + 1])
        c_it = items[lo:hi]
        c_sc = scores[lo:hi]
        c_pl = pools[lo:hi]
        sd = sd_u[idx]

        adj = c_sc.copy()
        if d2 != 0.0:
            adj[c_pl == 2] += d2 * sd
        if d3 != 0.0:
            adj[c_pl == 3] += d3 * sd

        if c_it.size >= k:
            if c_it.size > k:
                thr = -np.partition(-adj, k - 1)[k - 1]
                above_m = adj > thr
                above = c_it[above_m]
                if above.size:
                    above = above[np.lexsort((tie_rank[above], -adj[above_m]))]
                need = k - above.size
                if need > 0:
                    tied = c_it[adj == thr]
                    if tied.size > need:
                        tied = tied[np.argpartition(tie_rank[tied], need - 1)[:need]]
                    tied = tied[np.argsort(tie_rank[tied])]
                    chosen = np.concatenate([above, tied])[:k]
                else:
                    chosen = above[:k]
            else:
                chosen = c_it[np.lexsort((tie_rank[c_it], -adj))]
            out[idx] = chosen
        else:
            picked = c_it[np.lexsort((tie_rank[c_it], -adj))] if c_it.size else np.empty(0, dtype=np.int32)
            need = k - picked.size
            u_idx = int(cands.users[idx])
            blocked = set(picked.tolist())
            if exclude is not None:
                elo, ehi = exclude.indptr[u_idx], exclude.indptr[u_idx + 1]
                if elo < ehi:
                    blocked.update(exclude.indices[elo:ehi].tolist())
            fill = np.empty(need, dtype=np.int32)
            filled = 0
            for seq in (mod_tie_order, unmod_tie_order):
                for item in seq:
                    iv = int(item)
                    if iv not in blocked:
                        fill[filled] = iv
                        filled += 1
                        if filled == need:
                            break
                if filled == need:
                    break
            out[idx] = np.concatenate([picked, fill])[:k]
    return out
