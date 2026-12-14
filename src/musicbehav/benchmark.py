"""Leak-free temporal 3-way split, batched top-k recommendation, and per-user evaluation metrics.

All splits enforce a 30-minute (1,800 s) session-boundary buffer before the evaluation window
so no active listening session crosses train -> val/test. Item/user indices are dense sorted IDs
(never ordered by popularity), and top-k ties break by a seeded random permutation (`tie_seed`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl
import scipy.sparse as sp

from .skips import COMPLETE_PCT


@dataclass
class Split:
    name: str
    train_end: int
    eval_start: int
    eval_end: int
    n_users: int
    n_items: int
    user_ids: np.ndarray          # dense index -> original uid
    item_ids: np.ndarray          # dense index -> original item_id
    train_comp: sp.csr_matrix     # users x items completed play counts (< train_end)
    train_listens: pl.DataFrame | None  # optional dense-indexed listens (None in streaming 500M mode)
    eval_org_new: sp.csr_matrix   # Track A (PRIMARY): never-completed organic discoveries in eval
    eval_all_new: sp.csr_matrix   # Track A (secondary): never-completed all-source discoveries in eval
    eval_org_all: sp.csr_matrix   # Track B: all organic completions (incl. repeats) in eval
    eval_skips: sp.csr_matrix     # items skipped (1-49%) and never completed in eval (all sources)
    eval_dislikes: sp.csr_matrix  # items explicitly disliked in eval
    users_org_new: np.ndarray     # eval users with >=1 train completion and >=1 target in eval_org_new
    users_all_new: np.ndarray     # eval users with >=1 train completion and >=1 target in eval_all_new
    users_org_all: np.ndarray     # eval users with >=1 train completion and >=1 target in eval_org_all
    # Optional source-stratified eval matrices for exposure-conditioned skip diagnostics (E06+)
    eval_skips_org: sp.csr_matrix | None = None
    eval_skips_rec: sp.csr_matrix | None = None
    eval_comp_rec: sp.csr_matrix | None = None


def _csr_from_pairs(
    u: np.ndarray, i: np.ndarray, shape: tuple[int, int], data: np.ndarray | None = None, binary: bool = False
) -> sp.csr_matrix:
    if u.size == 0:
        return sp.csr_matrix(shape, dtype=np.float32)
    vals = np.ones(u.size, dtype=np.float32) if data is None else data.astype(np.float32, copy=False)
    mat = sp.csr_matrix((vals, (u, i)), shape=shape, dtype=np.float32)
    mat.sum_duplicates()
    if binary and mat.nnz:
        mat.data[:] = 1.0
    mat.eliminate_zeros()
    return mat


def make_temporal_split(
    multi_event: pl.DataFrame,
    *,
    eval_start: int,
    eval_end: int,
    gap_sec: int = 1800,
    name: str = "test",
) -> Split:
    """Build a dense-indexed temporal split with a `gap_sec` buffer before `eval_start`.

    Training uses events strictly before `train_end = eval_start - gap_sec`.
    Evaluation uses events in `[eval_start, eval_end]`.
    """
    train_end = eval_start - gap_sec
    sub = multi_event.filter(pl.col("timestamp") <= eval_end)

    # Sorted original IDs -> deterministic dense mapping (never popularity-ordered)
    user_ids = np.sort(sub["uid"].unique().to_numpy())
    item_ids = np.sort(sub["item_id"].unique().to_numpy())
    n_users, n_items = int(user_ids.size), int(item_ids.size)
    shape = (n_users, n_items)

    u_map = pl.DataFrame({"uid": user_ids, "u": np.arange(n_users, dtype=np.int32)})
    i_map = pl.DataFrame({"item_id": item_ids, "i": np.arange(n_items, dtype=np.int32)})

    # Training completed listens (< train_end)
    train_listens = (
        sub.filter(
            (pl.col("event_type") == "listen")
            & (pl.col("timestamp") < train_end)
            & (pl.col("played_ratio_pct") >= COMPLETE_PCT)
        )
        .select("uid", "item_id", "timestamp", "is_organic")
        .join(u_map, on="uid", how="inner")
        .join(i_map, on="item_id", how="inner")
        .select("u", "i", "timestamp", "is_organic")
    )
    train_comp = _csr_from_pairs(train_listens["u"].to_numpy(), train_listens["i"].to_numpy(), shape)
    train_bin = train_comp.copy()
    train_bin.data[:] = 1.0

    # Eval listens in [eval_start, eval_end]
    eval_ev = (
        sub.filter((pl.col("timestamp") >= eval_start) & (pl.col("timestamp") <= eval_end))
        .select("uid", "item_id", "is_organic", "played_ratio_pct", "event_type")
        .join(u_map, on="uid", how="inner")
        .join(i_map, on="item_id", how="inner")
    )

    ev_comp_all = eval_ev.filter((pl.col("event_type") == "listen") & (pl.col("played_ratio_pct") >= COMPLETE_PCT))
    ev_comp_org = ev_comp_all.filter(pl.col("is_organic") == 1)

    eval_all_all = _csr_from_pairs(ev_comp_all["u"].to_numpy(), ev_comp_all["i"].to_numpy(), shape, binary=True)
    eval_org_all = _csr_from_pairs(ev_comp_org["u"].to_numpy(), ev_comp_org["i"].to_numpy(), shape, binary=True)

    # Remove items already completed in training for Track A (unseen discovery)
    def unseen_only(mat: sp.csr_matrix) -> sp.csr_matrix:
        overlap = mat.multiply(train_bin)
        out = (mat - overlap).tocsr()
        out.eliminate_zeros()
        return out

    eval_org_new = unseen_only(eval_org_all)
    eval_all_new = unseen_only(eval_all_all)

    # Behavioral safety targets in eval: skipped (1-49%) and never completed in eval; explicit dislikes
    ev_skip = eval_ev.filter(
        (pl.col("event_type") == "listen") & (pl.col("played_ratio_pct") >= 1) & (pl.col("played_ratio_pct") < COMPLETE_PCT)
    )
    eval_skips_raw = _csr_from_pairs(ev_skip["u"].to_numpy(), ev_skip["i"].to_numpy(), shape, binary=True)
    eval_skips = (eval_skips_raw - eval_skips_raw.multiply(eval_all_all)).tocsr()
    eval_skips.eliminate_zeros()

    ev_dis = eval_ev.filter(pl.col("event_type") == "dislike")
    eval_dislikes = _csr_from_pairs(ev_dis["u"].to_numpy(), ev_dis["i"].to_numpy(), shape, binary=True)

    has_train = np.diff(train_comp.indptr) > 0
    users_org_new = np.flatnonzero(has_train & (np.diff(eval_org_new.indptr) > 0)).astype(np.int32)
    users_all_new = np.flatnonzero(has_train & (np.diff(eval_all_new.indptr) > 0)).astype(np.int32)
    users_org_all = np.flatnonzero(has_train & (np.diff(eval_org_all.indptr) > 0)).astype(np.int32)

    return Split(
        name=name,
        train_end=train_end,
        eval_start=eval_start,
        eval_end=eval_end,
        n_users=n_users,
        n_items=n_items,
        user_ids=user_ids,
        item_ids=item_ids,
        train_comp=train_comp,
        train_listens=train_listens,
        eval_org_new=eval_org_new,
        eval_all_new=eval_all_new,
        eval_org_all=eval_org_all,
        eval_skips=eval_skips,
        eval_dislikes=eval_dislikes,
        users_org_new=users_org_new,
        users_all_new=users_all_new,
        users_org_all=users_org_all,
    )


def standard_splits(
    multi_event: pl.DataFrame,
    *,
    window_days: int = 14,
    gap_sec: int = 1800,
) -> tuple[Split, Split]:
    """Return `(val_split, test_split)` using the last two `window_days` blocks with 30m session buffers."""
    t_max = int(multi_event["timestamp"].max())
    w = window_days * 86400
    test_start = t_max - w
    val_end = test_start - gap_sec - 1
    val_start = t_max - 2 * w

    val_split = make_temporal_split(multi_event, eval_start=val_start, eval_end=val_end, gap_sec=gap_sec, name="val")
    test_split = make_temporal_split(multi_event, eval_start=test_start, eval_end=t_max, gap_sec=gap_sec, name="test")
    return val_split, test_split


MIN_DECAY_WEIGHT = 1e-30


def decayed_profile(
    train_listens: pl.DataFrame,
    train_end: int,
    shape: tuple[int, int],
    half_life_days: float | None,
) -> sp.csr_matrix:
    """Build a users x items CSR of exponentially time-decayed completed play counts.

    Clamps per-event weights at `MIN_DECAY_WEIGHT` (1e-30, safely above float32 underflow at
    2^-149 ≈ 1.4e-45) so old plays at short half-lives (e.g. >149d at hl=1d) keep `p_ui = 1`
    with near-zero extra confidence and never drop out of `TorchALS`'s modelled-item set.
    """
    if half_life_days is None:
        return _csr_from_pairs(train_listens["u"].to_numpy(), train_listens["i"].to_numpy(), shape)
    age_days = np.maximum(0.0, (train_end - train_listens["timestamp"].to_numpy().astype(np.float64)) / 86400.0)
    w = np.maximum(np.exp(-np.log(2.0) * age_days / float(half_life_days)), MIN_DECAY_WEIGHT).astype(np.float32)
    return _csr_from_pairs(train_listens["u"].to_numpy(), train_listens["i"].to_numpy(), shape, data=w)


def recent_window_matrix(
    train_listens: pl.DataFrame,
    train_end: int,
    shape: tuple[int, int],
    window_days: int,
) -> sp.csr_matrix:
    """Build a users x items CSR of completed plays in `[train_end - window_days, train_end)`."""
    lo = train_end - window_days * 86400
    sub = train_listens.filter(pl.col("timestamp") >= lo)
    return _csr_from_pairs(sub["u"].to_numpy(), sub["i"].to_numpy(), shape)


def recommend(
    score_fn: Callable[[np.ndarray], np.ndarray],
    users: np.ndarray,
    k: int = 20,
    *,
    exclude: sp.csr_matrix | None = None,
    tie_seed: int = 0,
    batch: int = 128,
) -> np.ndarray:
    """Batched top-k recommendations with exact platform-independent seeded random tie-breaking."""
    users = np.asarray(users, dtype=np.int32)
    out = np.empty((users.size, k), dtype=np.int32)
    tie_order: np.ndarray | None = None
    tie_rank: np.ndarray | None = None

    for start in range(0, users.size, batch):
        stop = min(start + batch, users.size)
        ub = users[start:stop]
        scores = np.array(score_fn(ub), dtype=np.float32, copy=True)
        n_items = scores.shape[1]

        if tie_order is None:
            rng = np.random.default_rng(tie_seed)
            tie_order = rng.permutation(n_items).astype(np.int32)
            tie_rank = np.empty(n_items, dtype=np.int32)
            tie_rank[tie_order] = np.arange(n_items, dtype=np.int32)

        if exclude is not None:
            ex = exclude[ub]
            ex_rows = []
            for r in range(len(ub)):
                cols = ex.indices[ex.indptr[r] : ex.indptr[r + 1]]
                ex_rows.append(cols)
                if cols.size:
                    scores[r, cols] = -np.inf
        else:
            ex_rows = None

        # Exact k-th largest threshold per row
        neg = -scores
        thr = -np.partition(neg, k - 1, axis=1)[:, k - 1]

        for r in range(len(ub)):
            row = scores[r]
            t = thr[r]
            if np.isfinite(t):
                above = np.flatnonzero(row > t)
                if above.size:
                    order_a = np.lexsort((tie_rank[above], -row[above]))
                    above = above[order_a]
                need = k - above.size
                if need > 0:
                    tied = np.flatnonzero(row == t)
                    if tied.size > need:
                        pick_idx = np.argpartition(tie_rank[tied], need - 1)[:need]
                        tied = tied[pick_idx]
                    tied = tied[np.argsort(tie_rank[tied])]
                    chosen = np.concatenate([above, tied])[:k]
                else:
                    chosen = above[:k]
            else:
                # Fewer than k finite-scored items: take all finite items first, then fill ONLY
                # from non-excluded items by tie_rank (never pad with excluded items!).
                finite = np.flatnonzero(np.isfinite(row))
                if finite.size:
                    finite = finite[np.lexsort((tie_rank[finite], -row[finite]))]
                need = k - finite.size
                if need > 0:
                    blocked = np.zeros(n_items, dtype=bool)
                    blocked[finite] = True
                    if ex_rows is not None and ex_rows[r].size:
                        blocked[ex_rows[r]] = True
                    pool = np.flatnonzero(~blocked)
                    if pool.size > need:
                        pick_idx = np.argpartition(tie_rank[pool], need - 1)[:need]
                        pool = pool[pick_idx]
                    pool = pool[np.argsort(tie_rank[pool])]
                    chosen = np.concatenate([finite, pool])[:k]
                else:
                    chosen = finite[:k]
            out[start + r] = chosen

    return out


def per_user_metrics(
    recs: np.ndarray,
    users: np.ndarray,
    targets: sp.csr_matrix,
    *,
    skips_mat: sp.csr_matrix | None = None,
    dislikes_mat: sp.csr_matrix | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-user Recall@k (capped), NDCG@k, Hit@k, plus optional SkipHit@k and DislikeHit@k."""
    n, k = recs.shape
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    idcg_table = np.cumsum(discounts)

    recall = np.zeros(n, dtype=np.float64)
    ndcg = np.zeros(n, dtype=np.float64)
    hit = np.zeros(n, dtype=np.float64)
    skip_hit = np.zeros(n, dtype=np.float64) if skips_mat is not None else None
    dislike_hit = np.zeros(n, dtype=np.float64) if dislikes_mat is not None else None

    for idx, u in enumerate(users):
        lo, hi = targets.indptr[u], targets.indptr[u + 1]
        gt = targets.indices[lo:hi]
        m = gt.size
        if m == 0:
            continue
        r_items = recs[idx]
        # Fast membership via sorted CSR indices
        pos = np.searchsorted(gt, r_items)
        matched = (pos < m) & (gt[np.minimum(pos, m - 1)] == r_items)
        hits = int(matched.sum())
        if hits:
            hit[idx] = 1.0
            recall[idx] = hits / min(k, m)
            dcg = float(discounts[matched].sum())
            ndcg[idx] = dcg / float(idcg_table[min(k, m) - 1])

        if skip_hit is not None:
            slo, shi = skips_mat.indptr[u], skips_mat.indptr[u + 1]
            s_gt = skips_mat.indices[slo:shi]
            if s_gt.size:
                sp_pos = np.searchsorted(s_gt, r_items)
                if ((sp_pos < s_gt.size) & (s_gt[np.minimum(sp_pos, s_gt.size - 1)] == r_items)).any():
                    skip_hit[idx] = 1.0

        if dislike_hit is not None:
            dlo, dhi = dislikes_mat.indptr[u], dislikes_mat.indptr[u + 1]
            d_gt = dislikes_mat.indices[dlo:dhi]
            if d_gt.size:
                dp_pos = np.searchsorted(d_gt, r_items)
                if ((dp_pos < d_gt.size) & (d_gt[np.minimum(dp_pos, d_gt.size - 1)] == r_items)).any():
                    dislike_hit[idx] = 1.0

    res: dict[str, np.ndarray] = {"recall": recall, "ndcg": ndcg, "hit": hit}
    if skip_hit is not None:
        res["skip_hit"] = skip_hit
    if dislike_hit is not None:
        res["dislike_hit"] = dislike_hit
    return res


def exposure_conditioned_skip_metrics(
    recs: np.ndarray,
    users: np.ndarray,
    comp_mat: sp.csr_matrix,
    skip_mat: sp.csr_matrix,
) -> dict[str, np.ndarray]:
    """Descriptive exposure-conditioned skip diagnostics (per Gruson 2019: NOT unbiased!).

    Returns per-user arrays:
    - `overlap_rate`: fraction of the k recommended items that were played (completed OR skipped) in eval.
    - `cond_skip_rate`: among users with >=1 played recommended item, share skipped (`NaN` if 0 played).
    - `n_played`: count of recommended items played (completed + skipped) for each user.
    - `n_skipped`: count of recommended items skipped (without completion) for each user.
    """
    n, k = recs.shape
    n_comp = np.zeros(n, dtype=np.float64)
    n_skip = np.zeros(n, dtype=np.float64)

    for idx, u in enumerate(users):
        r_items = recs[idx]
        clo, chi = comp_mat.indptr[u], comp_mat.indptr[u + 1]
        c_gt = comp_mat.indices[clo:chi]
        if c_gt.size:
            pos = np.searchsorted(c_gt, r_items)
            n_comp[idx] = float(((pos < c_gt.size) & (c_gt[np.minimum(pos, c_gt.size - 1)] == r_items)).sum())

        slo, shi = skip_mat.indptr[u], skip_mat.indptr[u + 1]
        s_gt = skip_mat.indices[slo:shi]
        if s_gt.size:
            pos = np.searchsorted(s_gt, r_items)
            n_skip[idx] = float(((pos < s_gt.size) & (s_gt[np.minimum(pos, s_gt.size - 1)] == r_items)).sum())

    n_played = n_comp + n_skip
    overlap = n_played / float(k)
    cond_skip = np.where(n_played > 0, n_skip / np.maximum(n_played, 1.0), np.nan)
    return {
        "overlap_rate": overlap,
        "cond_skip_rate": cond_skip,
        "n_played": n_played,
        "n_skipped": n_skip,
    }


def make_temporal_split_lazy(
    multi_event_lf: pl.LazyFrame,
    *,
    eval_start: int,
    eval_end: int,
    gap_sec: int = 1800,
    name: str = "test",
) -> Split:
    """Memory-safe streaming temporal split for Yambda-500M (~480M rows).

    Aggregates training plays directly in Polars without materializing raw listen rows in RAM.
    Produces identical CSR matrices and eval user sets to `make_temporal_split`.
    """
    train_end = eval_start - gap_sec
    sub = multi_event_lf.filter(pl.col("timestamp") <= eval_end)

    user_ids = np.sort(sub.select("uid").unique().collect()["uid"].to_numpy())
    item_ids = np.sort(sub.select("item_id").unique().collect()["item_id"].to_numpy())
    n_users, n_items = int(user_ids.size), int(item_ids.size)
    shape = (n_users, n_items)

    def map_u(arr: np.ndarray) -> np.ndarray:
        return np.searchsorted(user_ids, arr).astype(np.int32)

    def map_i(arr: np.ndarray) -> np.ndarray:
        return np.searchsorted(item_ids, arr).astype(np.int32)

    # Stream-aggregate training completions into (uid, item_id, count)
    tr_agg = (
        sub.filter(
            (pl.col("event_type") == "listen")
            & (pl.col("timestamp") < train_end)
            & (pl.col("played_ratio_pct") >= COMPLETE_PCT)
        )
        .group_by(["uid", "item_id"])
        .agg(cnt=pl.len().cast(pl.Float32))
        .collect()
    )
    train_comp = _csr_from_pairs(
        map_u(tr_agg["uid"].to_numpy()),
        map_i(tr_agg["item_id"].to_numpy()),
        shape,
        data=tr_agg["cnt"].to_numpy(),
    )
    del tr_agg
    train_bin = train_comp.copy()
    if train_bin.nnz:
        train_bin.data[:] = 1.0

    # Eval window is only 14 days (~5% of rows) — safe to materialize compactly
    eval_ev = (
        sub.filter((pl.col("timestamp") >= eval_start) & (pl.col("timestamp") <= eval_end))
        .select("uid", "item_id", "is_organic", "played_ratio_pct", "event_type")
        .collect()
    )
    ev_u = map_u(eval_ev["uid"].to_numpy())
    ev_i = map_i(eval_ev["item_id"].to_numpy())
    eval_ev = eval_ev.with_columns(u=pl.Series(ev_u, dtype=pl.Int32), i=pl.Series(ev_i, dtype=pl.Int32))

    ev_comp_all = eval_ev.filter((pl.col("event_type") == "listen") & (pl.col("played_ratio_pct") >= COMPLETE_PCT))
    ev_comp_org = ev_comp_all.filter(pl.col("is_organic") == 1)
    ev_comp_rec = ev_comp_all.filter(pl.col("is_organic") == 0)

    eval_all_all = _csr_from_pairs(ev_comp_all["u"].to_numpy(), ev_comp_all["i"].to_numpy(), shape, binary=True)
    eval_org_all = _csr_from_pairs(ev_comp_org["u"].to_numpy(), ev_comp_org["i"].to_numpy(), shape, binary=True)
    eval_comp_rec = _csr_from_pairs(ev_comp_rec["u"].to_numpy(), ev_comp_rec["i"].to_numpy(), shape, binary=True)

    def unseen_only(mat: sp.csr_matrix) -> sp.csr_matrix:
        out = (mat - mat.multiply(train_bin)).tocsr()
        out.eliminate_zeros()
        return out

    eval_org_new = unseen_only(eval_org_all)
    eval_all_new = unseen_only(eval_all_all)

    ev_skip = eval_ev.filter(
        (pl.col("event_type") == "listen") & (pl.col("played_ratio_pct") >= 1) & (pl.col("played_ratio_pct") < COMPLETE_PCT)
    )
    eval_skips_raw = _csr_from_pairs(ev_skip["u"].to_numpy(), ev_skip["i"].to_numpy(), shape, binary=True)
    eval_skips = (eval_skips_raw - eval_skips_raw.multiply(eval_all_all)).tocsr()
    eval_skips.eliminate_zeros()

    ev_skip_org = ev_skip.filter(pl.col("is_organic") == 1)
    s_org_raw = _csr_from_pairs(ev_skip_org["u"].to_numpy(), ev_skip_org["i"].to_numpy(), shape, binary=True)
    eval_skips_org = (s_org_raw - s_org_raw.multiply(eval_org_all)).tocsr()
    eval_skips_org.eliminate_zeros()

    ev_skip_rec = ev_skip.filter(pl.col("is_organic") == 0)
    s_rec_raw = _csr_from_pairs(ev_skip_rec["u"].to_numpy(), ev_skip_rec["i"].to_numpy(), shape, binary=True)
    eval_skips_rec = (s_rec_raw - s_rec_raw.multiply(eval_comp_rec)).tocsr()
    eval_skips_rec.eliminate_zeros()

    ev_dis = eval_ev.filter(pl.col("event_type") == "dislike")
    eval_dislikes = _csr_from_pairs(ev_dis["u"].to_numpy(), ev_dis["i"].to_numpy(), shape, binary=True)

    has_train = np.diff(train_comp.indptr) > 0
    users_org_new = np.flatnonzero(has_train & (np.diff(eval_org_new.indptr) > 0)).astype(np.int32)
    users_all_new = np.flatnonzero(has_train & (np.diff(eval_all_new.indptr) > 0)).astype(np.int32)
    users_org_all = np.flatnonzero(has_train & (np.diff(eval_org_all.indptr) > 0)).astype(np.int32)

    return Split(
        name=name,
        train_end=train_end,
        eval_start=eval_start,
        eval_end=eval_end,
        n_users=n_users,
        n_items=n_items,
        user_ids=user_ids,
        item_ids=item_ids,
        train_comp=train_comp,
        train_listens=None,
        eval_org_new=eval_org_new,
        eval_all_new=eval_all_new,
        eval_org_all=eval_org_all,
        eval_skips=eval_skips,
        eval_dislikes=eval_dislikes,
        users_org_new=users_org_new,
        users_all_new=users_all_new,
        users_org_all=users_org_all,
        eval_skips_org=eval_skips_org,
        eval_skips_rec=eval_skips_rec,
        eval_comp_rec=eval_comp_rec,
    )


def standard_splits_lazy(
    multi_event_lf: pl.LazyFrame,
    *,
    window_days: int = 14,
    gap_sec: int = 1800,
) -> tuple[Split, Split]:
    """Streaming version of `standard_splits` for Yambda-500M."""
    t_max = int(multi_event_lf.select(pl.col("timestamp").max()).collect().item())
    w = window_days * 86400
    test_start = t_max - w
    val_end = test_start - gap_sec - 1
    val_start = t_max - 2 * w

    val_split = make_temporal_split_lazy(multi_event_lf, eval_start=val_start, eval_end=val_end, gap_sec=gap_sec, name="val")
    test_split = make_temporal_split_lazy(multi_event_lf, eval_start=test_start, eval_end=t_max, gap_sec=gap_sec, name="test")
    return val_split, test_split


def decayed_profile_lazy(
    multi_event_lf: pl.LazyFrame,
    split: Split,
    half_life_days: float | None,
) -> sp.csr_matrix:
    """Stream-aggregate exponentially time-decayed completed play counts for `split` without materializing raw rows.

    Clamps per-event weights at `MIN_DECAY_WEIGHT` (1e-30) before casting to float32 so plays older
    than ~149 days at `hl=1d` never underflow to 0 and never change the observed sparsity / modelled items.
    """
    if half_life_days is None:
        return split.train_comp
    decay = float(np.log(2.0) / (86400.0 * half_life_days))
    agg = (
        multi_event_lf.filter(
            (pl.col("event_type") == "listen")
            & (pl.col("timestamp") < split.train_end)
            & (pl.col("played_ratio_pct") >= COMPLETE_PCT)
        )
        .with_columns(
            w=(
                -(pl.lit(split.train_end, dtype=pl.Int64) - pl.col("timestamp").cast(pl.Int64))
                .clip(lower_bound=0)
                .cast(pl.Float64)
                * decay
            )
            .exp()
            .clip(lower_bound=MIN_DECAY_WEIGHT)
            .cast(pl.Float32)
        )
        .group_by(["uid", "item_id"])
        .agg(w=pl.col("w").sum())
        .collect()
    )
    u = np.searchsorted(split.user_ids, agg["uid"].to_numpy()).astype(np.int32)
    i = np.searchsorted(split.item_ids, agg["item_id"].to_numpy()).astype(np.int32)
    return _csr_from_pairs(u, i, (split.n_users, split.n_items), data=agg["w"].to_numpy())


def filter_eval_users(
    split: Split,
    eval_users: np.ndarray,
    exclude_uids: np.ndarray | set[int] | list[int],
) -> np.ndarray:
    """Exclude dense user indices whose original `uid` appears in `exclude_uids` (e.g., Yambda-50M users)."""
    eval_users = np.asarray(eval_users, dtype=np.int32)
    if eval_users.size == 0:
        return eval_users
    ex_arr = np.asarray(list(exclude_uids) if isinstance(exclude_uids, set) else exclude_uids, dtype=split.user_ids.dtype)
    if ex_arr.size == 0:
        return eval_users.copy()
    keep = ~np.isin(split.user_ids[eval_users], ex_arr)
    return eval_users[keep]


def recent_window_matrix_lazy(
    multi_event_lf: pl.LazyFrame,
    split: Split,
    window_days: int,
) -> sp.csr_matrix:
    """Stream-aggregate completed play counts in `[split.train_end - window_days, split.train_end)`."""
    lo = split.train_end - window_days * 86400
    agg = (
        multi_event_lf.filter(
            (pl.col("event_type") == "listen")
            & (pl.col("timestamp") >= lo)
            & (pl.col("timestamp") < split.train_end)
            & (pl.col("played_ratio_pct") >= COMPLETE_PCT)
        )
        .group_by(["uid", "item_id"])
        .agg(cnt=pl.len().cast(pl.Float32))
        .collect()
    )
    u = np.searchsorted(split.user_ids, agg["uid"].to_numpy()).astype(np.int32)
    i = np.searchsorted(split.item_ids, agg["item_id"].to_numpy()).astype(np.int32)
    return _csr_from_pairs(u, i, (split.n_users, split.n_items), data=agg["cnt"].to_numpy())
