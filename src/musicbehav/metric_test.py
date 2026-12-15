"""E07 metric test: do skip penalties separate completed from skipped tracks the user actually played?

Recall@20 compares played tracks with everything the user never heard. This scores only tracks the
recommender played in the evaluation window, so completions and skips are compared directly.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from .benchmark import Split
from .models import ItemKNN, weight_matrix
from .skip_models import PoolContext
from .skips import COMPLETE_PCT


def _lookup(mat: sp.csr_matrix, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Values of a CSR matrix at `(rows, cols)` (0 where nothing is stored)."""
    if rows.size == 0:
        return np.zeros(0, dtype=mat.dtype)
    return np.asarray(mat[np.array(rows), np.array(cols)]).ravel()  # copies: SciPy rejects read-only indices


def metric_pairs(split: Split, users: np.ndarray) -> pl.DataFrame:
    """Recommended `(user, track)` pairs in the evaluation window, for tracks never completed in training.

    `y = 1` if any recommended play was completed, `0` if it was only skipped at 1-49%. Tracks with only 0%
    plays are absent. Keeps users with a training completion and at least one track of each kind.
    """
    train = split.train_comp.copy()
    train.data[:] = 1.0
    parts = []
    for mat, y in ((split.eval_comp_rec, 1), (split.eval_skips_rec, 0)):
        new = (mat - mat.multiply(train)).tocsr()
        new.eliminate_zeros()
        coo = new.tocoo()
        parts.append(
            pl.DataFrame(
                {"u": coo.row.astype(np.int32), "i": coo.col.astype(np.int32), "y": np.full(coo.nnz, y, dtype=np.int8)}
            )
        )
    has_train = np.flatnonzero(np.diff(split.train_comp.indptr) > 0)
    keep = np.intersect1d(np.asarray(users), has_train).astype(np.int32)
    both = (pl.col("y").max().over("u") == 1) & (pl.col("y").min().over("u") == 0)
    return pl.concat(parts).filter(pl.col("u").is_in(keep.tolist())).filter(both).sort("u", "i")


def pair_pools(pairs: pl.DataFrame, knn: ItemKNN, pools: PoolContext) -> tuple[np.ndarray, np.ndarray]:
    """Pool (1 new artist, 2 known artist, 3 heard but never completed) and modelled flag for each pair."""
    u, i = pairs["u"].to_numpy(), pairs["i"].to_numpy()
    modelled = np.zeros(knn.n_items, dtype=bool)
    modelled[knn.items] = True
    artist = pools.item_artist[i]
    known = np.zeros(u.size, dtype=bool)
    ok = artist >= 0
    known[ok] = _lookup(pools.user_known_artists, u[ok], artist[ok]) > 0
    pool = np.where(_lookup(pools.user_heard_tracks, u, i) > 0, 3, np.where(known, 2, 1)).astype(np.uint8)
    return pool, modelled[i]


def score_pairs(
    pairs: pl.DataFrame,
    knn: ItemKNN,
    pos_profile: sp.csr_matrix,
    neg_profile: sp.csr_matrix | None = None,
    beta: float = 0.0,
    *,
    batch: int = 512,
) -> np.ndarray:
    """Signed ItemKNN score of each pair, computed as in `skip_models.extract_itemknn_candidates`."""
    W_pos = weight_matrix(pos_profile, knn.weighting).tocsr()
    W_neg = None if neg_profile is None or beta == 0.0 else weight_matrix(neg_profile, knn.weighting).tocsr()
    u, i = pairs["u"].to_numpy(), pairs["i"].to_numpy()
    users, row = np.unique(u, return_inverse=True)
    out = np.zeros(u.size, dtype=np.float32)
    for start in range(0, users.size, batch):
        ub = users[start : start + batch]
        B = (W_pos[ub] @ knn.S).tocsr()
        if W_neg is not None:
            B = (B - np.float32(beta) * (W_neg[ub] @ knn.S)).tocsr()
        B.sort_indices()
        m = np.flatnonzero((row >= start) & (row < start + batch))
        out[m] = _lookup(B, row[m] - start, i[m])
    return out


def apply_d2(
    raw: np.ndarray,
    pool: np.ndarray,
    modelled: np.ndarray,
    sd: np.ndarray,
    delta2: float,
    delta3: float,
) -> np.ndarray:
    """Add D2 offsets as `rerank_with_d2_offsets` does; unmodelled tracks rank last, tied with each other."""
    s = raw.astype(np.float32, copy=True)
    sd = sd.astype(np.float32, copy=False)
    for p, d in ((2, delta2), (3, delta3)):
        m = pool == p
        s[m] += np.float32(d) * sd[m]
    s[~modelled] = -np.inf
    return s


def item_skip_rate(
    multi_event: pl.LazyFrame, split: Split, *, prior_plays: float = 20.0
) -> tuple[np.ndarray, float]:
    """Per-track training skip rate, `1-49% / (1-49% + completed)`, shrunk towards the overall rate.

    Uses every user and source before `split.train_end`. `prior_plays` is the weight of the overall rate.
    """
    agg = (
        multi_event.filter(
            (pl.col("event_type") == "listen")
            & (pl.col("timestamp") < split.train_end)
            & (pl.col("played_ratio_pct") >= 1)
        )
        .group_by("item_id")
        .agg(n=pl.len(), s=(pl.col("played_ratio_pct") < COMPLETE_PCT).sum())
        .collect()
    )
    overall = float(agg["s"].sum() / agg["n"].sum())
    n = np.zeros(split.n_items)
    s = np.zeros(split.n_items)
    idx = np.searchsorted(split.item_ids, agg["item_id"].to_numpy())
    n[idx] = agg["n"].to_numpy()
    s[idx] = agg["s"].to_numpy()
    return (s + prior_plays * overall) / (n + prior_plays), overall


def within_user_auc(u: np.ndarray, y: np.ndarray, score: np.ndarray) -> pl.DataFrame:
    """Per-user AUC, P(completed track outscores skipped track), ties counting half. Sorted by `u`."""
    if np.isnan(score).any():
        raise ValueError("scores contain NaN")
    return (
        pl.DataFrame({"u": u, "y": np.asarray(y, dtype=np.int8), "s": score})
        .with_columns(r=pl.col("s").rank("average").over("u"))
        .group_by("u")
        .agg(
            n_comp=(pl.col("y") == 1).sum().cast(pl.Int64),
            n_skip=(pl.col("y") == 0).sum().cast(pl.Int64),
            r_comp=pl.col("r").filter(pl.col("y") == 1).sum(),
        )
        .filter((pl.col("n_comp") > 0) & (pl.col("n_skip") > 0))
        .with_columns(
            auc=(pl.col("r_comp") - pl.col("n_comp") * (pl.col("n_comp") + 1) / 2)
            / (pl.col("n_comp") * pl.col("n_skip"))
        )
        .select("u", "n_comp", "n_skip", "auc")
        .sort("u")
    )
