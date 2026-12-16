"""E07 Q2: 30-day organic return of matched tracks and their controls.

Matching lives in `matching.py` and never sees an outcome. Check `mismatches` before calling `returned_pairs`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from .matching import Matches, balance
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


@dataclass
class UserRates:
    """One entry per user with at least one matched track."""

    user: np.ndarray
    tracks: np.ndarray  # matched tracks
    track_rate: np.ndarray  # mean return of the user's matched tracks
    control_rate: np.ndarray  # mean, over the same tracks, of each track's mean control return


def user_rates(m: Matches, returned: np.ndarray, n_items: int, caliper: float, *, zero: bool = False) -> UserRates:
    """Average controls within a track, then tracks within a user, using only controls within `caliper`."""
    ok = (m.distance <= caliper * (1 + 1e-9)) & (m.control >= 0)
    hit = (m.zero == zero) & ok.any(axis=1)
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
