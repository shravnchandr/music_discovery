"""E07 Q2: 30-day organic return of matched tracks and their controls.

Matching lives in `matching.py` and never sees an outcome. Check `mismatches` before calling `returned_pairs`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.stats import rankdata

from .matching import Matches, balance
from .models import ItemKNN, weight_matrix
from .returns import _boot_means, _ci
from .skips import COMPLETE_PCT

DAY = 86400


def lock_record(m: Matches, caliper: float) -> dict[str, object]:
    """What a set of matches must reproduce: its fingerprint, and its counts at the locked caliper."""
    b, z = balance(m, caliper), balance(m, caliper, zero=True)
    return {
        "fingerprint": m.fingerprint(),
        "rows": int(m.item.size),
        "tracks": b["tracks"],
        "matched_pct": f"{100 * b['matched']:.1f}",
        "users": b["users"],
        "zero_tracks": z["tracks"],
        "zero_matched_pct": f"{100 * z['matched']:.1f}",
        "zero_users": z["users"],
    }


def mismatches(found: dict[str, dict], locked: dict[str, dict]) -> list[str]:
    """Every difference between two sets of lock records, including missing or extra ones."""
    out = [f"{k}: only in {'this run' if k in found else 'the lock'}" for k in sorted(found.keys() ^ locked.keys())]
    for k in sorted(found.keys() & locked.keys()):
        for f in sorted(found[k].keys() | locked[k].keys()):
            if found[k].get(f) != locked[k].get(f):
                out.append(f"{k}: {f} is {found[k].get(f)}, locked {locked[k].get(f)}")
    return out


def returned_pairs(
    multi_event: pl.LazyFrame, user_ids: np.ndarray, item_ids: np.ndarray, t0: int, days: int = 30
) -> np.ndarray:
    """Sorted keys `user * n_items + item` with an organic completion in `[t0, t0 + days)`."""
    df = (
        multi_event.filter(
            (pl.col("event_type") == "listen")
            & (pl.col("timestamp") >= t0)
            & (pl.col("timestamp") < t0 + days * DAY)
            & (pl.col("is_organic") == 1)
            & (pl.col("played_ratio_pct") >= COMPLETE_PCT)
        )
        .select("uid", "item_id")
        .unique()
        .collect()
    )
    uid, iid = df["uid"].to_numpy(), df["item_id"].to_numpy()
    u = np.minimum(np.searchsorted(user_ids, uid), user_ids.size - 1)
    i = np.minimum(np.searchsorted(item_ids, iid), item_ids.size - 1)
    ok = (user_ids[u] == uid) & (item_ids[i] == iid)
    return np.sort(u[ok].astype(np.int64) * item_ids.size + i[ok])


def log_ranks(
    train_comp: sp.csr_matrix, knn: ItemKNN, profile: sp.csr_matrix, user: np.ndarray, items: np.ndarray, batch: int = 256
) -> np.ndarray:
    """Log matching rank of each `items[row, :]` for `user[row]` (NaN for -1 or a zero score), as in `matching`.

    `user` must be sorted, as it is in `Matches`."""
    assert (np.diff(user) >= 0).all()
    W = weight_matrix(profile, knn.weighting).tocsr()
    out = np.full(items.shape, np.nan)
    rank = np.full(W.shape[1], np.nan)
    users, first = np.unique(user, return_index=True)
    ends = np.append(first, user.size)
    for start in range(0, users.size, batch):
        ub = users[start : start + batch]
        B = (W[ub] @ knn.S).tocsr()
        for r, u in enumerate(ub):
            cols, vals = B.indices[B.indptr[r] : B.indptr[r + 1]], B.data[B.indptr[r] : B.indptr[r + 1]]
            done = train_comp.indices[train_comp.indptr[u] : train_comp.indptr[u + 1]]
            ok = (vals > 0) & ~np.isin(cols, done)
            cols = cols[ok]
            rank[cols] = np.log(rankdata(-vals[ok]).astype(np.float64))
            rows = slice(ends[start + r], ends[start + r + 1])
            out[rows] = np.where(items[rows] >= 0, rank[items[rows]], np.nan)
            rank[cols] = np.nan
    return out


def with_variables(m: Matches, log_rank: np.ndarray, listeners: np.ndarray) -> Matches:
    """Put matching variables back on saved 2b matches, so `matching.balance` can be computed for any subset.

    `log_rank` has one column for the track, then one per control; `listeners` is per track in the catalogue.
    SDs are over all scored tracks in `m`, as in the matching. A control with no recomputed rank is dropped.
    (For 2a tracks the matching also subtracts the user's own skip from the listener count; not done here.)"""
    ll = np.log1p(listeners.astype(np.float64))
    scored = ~m.zero
    lost = scored[:, None] & (m.control >= 0) & np.isnan(log_rank[:, 1:])
    return replace(
        m,
        log_rank=log_rank[:, 0],
        log_listeners=ll[m.item],
        distance=np.where(lost, np.inf, m.distance),
        control_log_rank=log_rank[:, 1:],
        control_log_listeners=np.where(m.control >= 0, ll[np.maximum(m.control, 0)], np.nan),
        sd={
            "log_rank": float(np.nanstd(log_rank[scored, 0])) if scored.any() else 0.0,
            "log_listeners": float(ll[m.item[scored]].std()) if scored.any() else 0.0,
            "log_listeners_zero": float(ll[m.item[~scored]].std()) if (~scored).any() else 0.0,
        },
    )


def rows(m: Matches, keep: np.ndarray) -> Matches:
    """The matches of a subset of tracks, with the SDs of the full set."""
    return Matches(*(getattr(m, f.name)[keep] for f in fields(m) if f.name != "sd"), sd=m.sd)


def balance_status(b: dict[str, float]) -> str:
    """The rank split's rule: an imbalance blocks any conclusion, a low matched share limits it."""
    if not (abs(b["smd_log_rank"]) < 0.1 and abs(b["smd_log_listeners"]) < 0.1):  # also when undefined
        return "NO CONCLUSION (imbalance)"
    return "ok" if b["matched"] >= 0.5 else "MATCHED TRACKS ONLY"


@dataclass
class UserRates:
    """One entry per user with at least one matched track."""

    user: np.ndarray
    tracks: np.ndarray  # matched tracks
    track_rate: np.ndarray  # mean return of the user's matched tracks
    control_rate: np.ndarray  # mean, over the same tracks, of each track's mean control return


def user_rates(
    m: Matches, returned: np.ndarray, n_items: int, caliper: float, *, zero: bool = False, keep: np.ndarray | None = None
) -> UserRates:
    """Average controls within a track, then tracks within a user, using only controls within `caliper`.

    `keep` limits the tracks of interest (one flag per row of `m`)."""
    ok = (m.distance <= caliper * (1 + 1e-9)) & (m.control >= 0)
    hit = (m.zero == zero) & ok.any(axis=1)
    if keep is not None:
        hit &= keep
    ok, user = ok[hit], m.user[hit].astype(np.int64)

    def came_back(items: np.ndarray, u: np.ndarray) -> np.ndarray:
        if returned.size == 0:
            return np.zeros(items.shape, dtype=bool)
        key = u * n_items + items
        return returned[np.minimum(np.searchsorted(returned, key), returned.size - 1)] == key

    track = came_back(m.item[hit].astype(np.int64), user)
    control = came_back(m.control[hit].astype(np.int64), user[:, None]) & ok
    users, idx = np.unique(user, return_inverse=True)
    n = np.bincount(idx, minlength=users.size)
    return UserRates(
        users, n, np.bincount(idx, track, users.size) / n, np.bincount(idx, control.sum(1) / ok.sum(1), users.size) / n
    )


def compare(r: UserRates, *, n_boot: int = 2000, seed: int = 0) -> dict[str, float | tuple[float, float, float]]:
    """Mean rates over users, with their ratio and gap. Users are resampled and both means recomputed each time."""
    nan3 = (float("nan"),) * 3
    if r.user.size == 0:
        return {"users": 0, "tracks": 0, "track_rate": nan3[0], "control_rate": nan3[0], "ratio": nan3, "gap": nan3}
    boots = _boot_means(np.column_stack([r.track_rate, r.control_rate]), n_boot, seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = boots[:, 0] / boots[:, 1]
    return {
        "users": int(r.user.size),
        "tracks": int(r.tracks.sum()),
        "track_rate": float(boots[0, 0]),
        "control_rate": float(boots[0, 1]),
        "ratio": _ci(ratio),
        "gap": _ci(boots[:, 0] - boots[:, 1]),
    }


def verdict(ratio: tuple[float, float, float]) -> str:
    """E07 Q2's registered bands on the 95% CI of the ratio."""
    _, lo, hi = ratio
    if lo > 1.10:
        return "Better"
    if hi < 0.90:
        return "Worse"
    if lo >= 0.90 and hi <= 1.10:
        return "Practically the same"
    return "Inconclusive"


def final_verdict(primary: str, earlier: str) -> str:
    """The primary date decides, unless the earlier date gives the opposite sign."""
    return "No sign claimed (dates disagree)" if {primary, earlier} == {"Better", "Worse"} else primary
