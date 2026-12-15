"""E07 Q2: match skipped tracks, and neighbours of skipped tracks, to comparable unheard tracks.

This module never sees an outcome. `build_history` drops every event from `t0` onwards before anything is
computed, and nothing here returns whether a track was played later.
"""

from __future__ import annotations

import gc
import hashlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .benchmark import _csr_from_pairs, decayed_profile_lazy
from .models import ItemKNN, weight_matrix
from .skips import COMPLETE_PCT

DAY = 86400
WEEK = 7 * DAY
MAX_CONTROLS = 5
MAX_NEIGHBOURS = 50
CALIPERS = (0.2, 0.3)
SOURCES = ("recommended", "organic")
ANALYSES = ("2a", "2b", "2b vs completed neighbours")


@dataclass
class History:
    """Everything known before `t0`. Matrices are `n_users x n_items` with 1 where the flag holds."""

    split: SimpleNamespace  # the fields ItemKNN profiles need: train_end, ids, sizes, train_comp
    heard: sp.csr_matrix  # any listen, including 0% plays
    first_skip: dict[str, sp.csr_matrix]  # 2a group by source: first heard as a 1-49% skip that week, not completed
    week_skips: sp.csr_matrix  # any 1-49% skip that week, either source
    week_comps: dict[str, sp.csr_matrix]  # completed plays that week, by source
    listeners: np.ndarray  # distinct users with a 1%+ play in the 28 days before t0
    item_artist: np.ndarray  # dense artist index, -1 if unmapped
    users: np.ndarray  # eligible users with at least one 2a track


def build_history(
    multi_event: pl.LazyFrame,
    artist_map: pl.LazyFrame,
    t0: int,
    *,
    exclude_uids: np.ndarray,
    n_shards: int = 1,
) -> History:
    """Collect pre-`t0` histories. The model uses all users; `users` leaves out `exclude_uids`."""
    lf = multi_event.filter((pl.col("timestamp") < t0) & (pl.col("event_type") == "listen")).select(
        "uid", "item_id", "timestamp", "is_organic", "played_ratio_pct"
    )
    user_ids = np.sort(lf.select("uid").unique().collect()["uid"].to_numpy())
    item_ids = np.sort(lf.select("item_id").unique().collect()["item_id"].to_numpy())
    shape = (user_ids.size, item_ids.size)
    names = ["heard", "comp", "week_skips", *(f"{k} {s}" for k in ("first_skip", "week_comps") for s in SOURCES)]
    parts: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {k: [] for k in names}
    comp_counts = []
    first_ts = np.full(user_ids.size, np.iinfo(np.int64).max)
    key = ["uid", "item_id"]
    skip = (pl.col("played_ratio_pct") >= 1) & (pl.col("played_ratio_pct") < COMPLETE_PCT)
    comp = pl.col("played_ratio_pct") >= COMPLETE_PCT

    def add(name: str, df: pl.DataFrame) -> None:
        parts[name].append(
            (
                np.searchsorted(user_ids, df["uid"].to_numpy()).astype(np.int32),
                np.searchsorted(item_ids, df["item_id"].to_numpy()).astype(np.int32),
            )
        )

    for shard in range(n_shards):
        ev = lf.filter(pl.col("uid") % n_shards == shard).collect()
        start = ev.group_by("uid").agg(pl.col("timestamp").min())
        first_ts[np.searchsorted(user_ids, start["uid"].to_numpy())] = start["timestamp"].to_numpy()
        add("heard", ev.select(key).unique())
        counts = ev.filter(comp).group_by(key).agg(n=pl.len())
        add("comp", counts)
        comp_counts.append(counts["n"].to_numpy())

        week = ev.filter(pl.col("timestamp") >= t0 - WEEK)
        earlier = ev.filter(pl.col("timestamp") < t0 - WEEK).select(key).unique()
        add("week_skips", week.filter(skip).select(key).unique())
        # First listen in (timestamp, file order); any earlier listen rules the track out
        first = (
            week.sort(["uid", "timestamp"], maintain_order=True)
            .group_by(key, maintain_order=True)
            .agg(
                pl.col("is_organic").first(),
                pl.col("played_ratio_pct").first(),
                done=comp.any(),
            )
            .join(earlier, on=key, how="anti")
            .filter(skip & ~pl.col("done"))
        )
        for org, s in enumerate(SOURCES):
            add(f"first_skip {s}", first.filter(pl.col("is_organic") == org))
            add(f"week_comps {s}", week.filter(comp & (pl.col("is_organic") == org)).select(key).unique())
        del ev, week, earlier, first, counts
        gc.collect()

    def matrix(name: str, data: np.ndarray | None = None) -> sp.csr_matrix:
        chunks = parts.pop(name)
        u, i = (np.concatenate([c[j] for c in chunks]) for j in (0, 1))
        m = _csr_from_pairs(u, i, shape, data=data) if data is not None else _csr_from_pairs(u, i, shape, binary=True)
        m.sort_indices()
        return m

    train_comp = matrix("comp", np.concatenate(comp_counts).astype(np.float32))
    split = SimpleNamespace(
        train_end=t0, user_ids=user_ids, item_ids=item_ids, n_users=shape[0], n_items=shape[1], train_comp=train_comp
    )
    first_skip = {s: matrix(f"first_skip {s}") for s in SOURCES}

    aud = (
        lf.filter((pl.col("timestamp") >= t0 - 28 * DAY) & (pl.col("played_ratio_pct") >= 1))
        .group_by("item_id")
        .agg(n=pl.col("uid").n_unique())
        .collect()
    )
    listeners = np.zeros(shape[1], dtype=np.int64)
    listeners[np.searchsorted(item_ids, aud["item_id"].to_numpy())] = aud["n"].to_numpy()

    am = (
        artist_map.select("item_id", "artist_id")
        .unique(subset=["item_id"], keep="first")
        .collect()
        .filter(pl.col("item_id").is_in(item_ids.tolist()))
    )
    item_artist = np.full(shape[1], -1, dtype=np.int64)
    item_artist[np.searchsorted(item_ids, am["item_id"].to_numpy())] = np.unique(
        am["artist_id"].to_numpy(), return_inverse=True
    )[1]

    n_2a = sum(np.diff(m.indptr) for m in first_skip.values())
    ok = (first_ts <= t0 - 30 * DAY) & (n_2a > 0) & ~np.isin(user_ids, exclude_uids)
    return History(
        split=split,
        heard=matrix("heard"),
        first_skip=first_skip,
        week_skips=matrix("week_skips"),
        week_comps={s: matrix(f"week_comps {s}") for s in SOURCES},
        listeners=listeners,
        item_artist=item_artist,
        users=np.flatnonzero(ok).astype(np.int32),
    )


def rank_profile(multi_event: pl.LazyFrame, hist: History, *, before: int | None = None) -> sp.csr_matrix:
    """1-day half-life profile at `t0`; `before` drops later completions (the skip-week sensitivity check)."""
    stop = hist.split.train_end if before is None else min(before, hist.split.train_end)
    return decayed_profile_lazy(multi_event.filter(pl.col("timestamp") < stop), hist.split, 1.0)


def _row(m: sp.csr_matrix, r: int) -> np.ndarray:
    return m.indices[m.indptr[r] : m.indptr[r + 1]]


@dataclass
class _Group:
    items: np.ndarray
    log_rank: np.ndarray  # NaN where the score is zero
    log_listeners: np.ndarray
    known: np.ndarray


def _user_states(
    hist: History, knn: ItemKNN, profile: sp.csr_matrix, seed: int, batch: int
) -> Iterator[tuple[int, SimpleNamespace]]:
    """Yield, for each user, the candidate pool and the groups of interest with their matching variables."""
    W = weight_matrix(profile, knn.weighting).tocsr()
    S = knn.S
    n_items = hist.split.n_items
    modelled = np.zeros(n_items, dtype=bool)
    modelled[knn.items] = True
    log_listeners = np.log1p(hist.listeners.astype(np.float64))
    n_artists = int(hist.item_artist.max()) + 1
    log_rank = np.full(n_items, np.nan)

    def flag(*idx: np.ndarray) -> np.ndarray:
        out = np.zeros(n_items, dtype=bool)
        for x in idx:
            out[x] = True
        return out

    def neighbours(items: np.ndarray) -> np.ndarray:
        items = items[modelled[items]]
        return flag(*(S.indices[S.indptr[i] : S.indptr[i + 1]] for i in items))

    for start in range(0, hist.users.size, batch):
        ub = hist.users[start : start + batch]
        B = (W[ub] @ S).tocsr()
        for r, u in enumerate(ub):
            u = int(u)
            done = _row(hist.split.train_comp, u)
            cols, vals = B.indices[B.indptr[r] : B.indptr[r + 1]], B.data[B.indptr[r] : B.indptr[r + 1]]
            keep = (vals > 0) & ~np.isin(cols, done)
            cols = cols[keep]
            log_rank[cols] = np.log(rankdata(-vals[keep]).astype(np.float64))

            known_artist = np.zeros(n_artists + 1, dtype=bool)
            known_artist[hist.item_artist[done]] = True
            known_artist[-1] = False  # unmapped tracks (index -1) never count as known
            unheard = modelled.copy()
            unheard[_row(hist.heard, u)] = False

            def group(items: np.ndarray, own: int) -> _Group:
                # The user's own skip is one of a 2a track's recent listeners, so it is taken out
                ll = np.log1p(hist.listeners[items] - 1.0) if own else log_listeners[items]
                return _Group(items, log_rank[items].copy(), ll, known_artist[hist.item_artist[items]])

            rng = np.random.default_rng([seed, int(hist.split.user_ids[u])])
            near_skips = neighbours(_row(hist.week_skips, u))
            tasks = {}
            for s in SOURCES:
                first = _row(hist.first_skip[s], u)
                first = np.sort(first[modelled[first]])
                near_first = neighbours(first) & unheard
                near_done = neighbours(_row(hist.week_comps[s], u)) & unheard
                tasks[("2a", s)] = (group(first, 1), unheard)
                for name, mask, pool in (
                    ("2b", near_first, unheard & ~near_skips),
                    ("2b vs completed neighbours", near_first & ~near_done, near_done & ~near_first),
                ):
                    items = np.flatnonzero(mask)
                    if items.size > MAX_NEIGHBOURS:
                        items = np.sort(rng.choice(items, MAX_NEIGHBOURS, replace=False))
                    tasks[(name, s)] = (group(items, 0), pool)
            yield u, SimpleNamespace(
                tasks=tasks, log_rank=log_rank, log_listeners=log_listeners, known_artist=known_artist, scored=cols, rng=rng
            )
            log_rank[cols] = np.nan


def _nearest_zero(
    g: _Group,
    m: np.ndarray,
    pool: np.ndarray,
    st: SimpleNamespace,
    hist: History,
    by_count: tuple[np.ndarray, np.ndarray],
    sd: float,
    out_i: np.ndarray,
    out_d: np.ndarray,
) -> None:
    """Match zero-score tracks to zero-score pool tracks on listeners and known artist, random among ties."""
    order, starts = by_count
    widest = max(CALIPERS) * sd
    for j in m:
        x = g.log_listeners[j]
        lo = int(np.ceil(np.expm1(x - widest) - 1e-9))
        hi = int(np.floor(np.expm1(x + widest) + 1e-9))
        counts = np.arange(max(lo, 0), min(hi, starts.size - 2) + 1)
        dist = np.abs(np.log1p(counts) - x)
        found = 0
        for c in np.argsort(dist, kind="stable"):
            tie = order[starts[counts[c]] : starts[counts[c] + 1]]
            if tie.size == 0:
                continue
            offset = int(st.rng.integers(tie.size))  # start anywhere in the shuffled tie group
            for b in range(0, tie.size, 256):
                block = tie[(offset + np.arange(b, min(b + 256, tie.size))) % tie.size]
                good = pool[block] & np.isnan(st.log_rank[block])
                good &= st.known_artist[hist.item_artist[block]] == g.known[j]
                take = block[good][: MAX_CONTROLS - found]
                out_i[j, found : found + take.size] = take
                out_d[j, found : found + take.size] = dist[c] / sd if sd > 0 else 0.0
                found += take.size
                if found == MAX_CONTROLS:
                    break
            if found == MAX_CONTROLS:
                break


@dataclass
class Matches:
    """One row per track of interest. `control` holds up to 5 nearest controls (-1 = none) at the widest caliper;
    `distance` is the larger of the two standardised differences, so `distance <= c` gives caliper `c`."""

    user: np.ndarray
    item: np.ndarray
    zero: np.ndarray
    known: np.ndarray
    log_rank: np.ndarray
    log_listeners: np.ndarray
    control: np.ndarray
    distance: np.ndarray
    control_log_rank: np.ndarray
    control_log_listeners: np.ndarray
    sd: dict[str, float]

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for a in (self.user, self.item, self.control, np.round(self.distance, 9)):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]


def match_all(
    hist: History,
    knn: ItemKNN,
    profile: sp.csr_matrix,
    *,
    seed: int = 0,
    batch: int = 256,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[tuple[str, str], Matches]:
    """Match every analysis and source. The first pass sets caliper SDs, the second finds controls."""
    keys = [(a, s) for s in SOURCES for a in ANALYSES]
    n_users = hist.users.size

    def tick(stage: str, n: int) -> None:
        if progress is not None and (n % 5000 == 0 or n == n_users):
            progress(stage, n, n_users)

    values: dict[tuple[str, str], list[np.ndarray]] = {k: [] for k in keys}
    for n, (_, st) in enumerate(_user_states(hist, knn, profile, seed, batch), 1):
        for k in keys:
            g = st.tasks[k][0]
            values[k].append(np.column_stack([g.log_rank, g.log_listeners]))
        tick("scales", n)
    sds = {}
    for k in keys:
        v = np.concatenate(values.pop(k)) if n_users else np.empty((0, 2))
        z = np.isnan(v[:, 0])
        sds[k] = {
            "log_rank": float(v[~z, 0].std()) if (~z).any() else 0.0,
            "log_listeners": float(v[~z, 1].std()) if (~z).any() else 0.0,
            "log_listeners_zero": float(v[z, 1].std()) if z.any() else 0.0,
        }

    # Tracks grouped by listener count, shuffled within each count, for zero-score matching
    perm = np.random.default_rng(seed).permutation(knn.items)
    order = perm[np.argsort(hist.listeners[perm], kind="stable")]
    starts = np.searchsorted(hist.listeners[order], np.arange(int(hist.listeners.max()) + 2))
    by_count = (order, starts)

    rows: dict[tuple[str, str], list[tuple]] = {k: [] for k in keys}
    for n, (u, st) in enumerate(_user_states(hist, knn, profile, seed, batch), 1):
        for k in keys:
            g, pool = st.tasks[k]
            if g.items.size == 0:
                continue
            sd = sds[k]
            ctrl = np.full((g.items.size, MAX_CONTROLS), -1, dtype=np.int32)
            dist = np.full((g.items.size, MAX_CONTROLS), np.inf)
            zero = np.isnan(g.log_rank)
            scale = np.array([max(sd["log_rank"], 1e-12), max(sd["log_listeners"], 1e-12)])
            cand = np.sort(st.scored[pool[st.scored]])
            cand_known = st.known_artist[hist.item_artist[cand]]
            for kn in (False, True):
                m = np.flatnonzero(~zero & (g.known == kn))
                c = cand[cand_known == kn]
                if m.size and c.size:
                    tree = cKDTree(np.column_stack([st.log_rank[c], st.log_listeners[c]]) / scale, balanced_tree=False)
                    d, j = tree.query(
                        np.column_stack([g.log_rank[m], g.log_listeners[m]]) / scale,
                        k=np.arange(1, MAX_CONTROLS + 1),
                        p=np.inf,
                        distance_upper_bound=max(CALIPERS) * (1 + 1e-9),
                    )
                    hit = np.isfinite(d)
                    ctrl[m] = np.where(hit, c[np.minimum(j, c.size - 1)], -1)
                    dist[m] = d
            if zero.any():
                _nearest_zero(g, np.flatnonzero(zero), pool, st, hist, by_count, sd["log_listeners_zero"], ctrl, dist)
            safe = np.maximum(ctrl, 0)
            rows[k].append(
                (
                    np.full(g.items.size, u, dtype=np.int32), g.items.astype(np.int32), zero, g.known, g.log_rank,
                    g.log_listeners, ctrl, dist,
                    np.where(ctrl >= 0, st.log_rank[safe], np.nan), np.where(ctrl >= 0, st.log_listeners[safe], np.nan),
                )
            )  # fmt: skip
        tick("matching", n)

    empty = [np.empty(0, np.int32)] * 2 + [np.empty(0, bool)] * 2 + [np.empty(0)] * 2
    empty += [np.empty((0, MAX_CONTROLS), np.int32)] + [np.empty((0, MAX_CONTROLS))] * 3
    return {k: Matches(*(map(np.concatenate, zip(*rows[k])) if rows[k] else empty), sd=sds[k]) for k in keys}


def balance(m: Matches, caliper: float, *, zero: bool = False) -> dict[str, float]:
    """Share matched and standardised differences at `caliper`, for scored or zero-score tracks.

    Differences use the estimate's own weights (controls -> track -> user -> all users) and are divided by
    the SD over the whole group of interest. Known-artist status is matched exactly.
    """
    part = m.zero == zero
    ok = m.distance <= caliper * (1 + 1e-9)
    hit = part & ok.any(axis=1)
    out: dict[str, float] = {
        "tracks": int(part.sum()),
        "matched": float(hit.sum() / part.sum()) if part.any() else float("nan"),
        "matched_tracks": int(hit.sum()),
        "users": int(np.unique(m.user[hit]).size),
        "controls": float(ok[hit].sum(axis=1).mean()) if hit.any() else float("nan"),
    }
    pairs = [("log_listeners", m.log_listeners, m.control_log_listeners, "log_listeners_zero" if zero else "log_listeners")]
    if not zero:
        pairs.append(("log_rank", m.log_rank, m.control_log_rank, "log_rank"))
    for name, x, cx, sd in pairs:
        if not hit.any() or m.sd[sd] == 0:
            out[f"smd_{name}"] = 0.0 if hit.any() else float("nan")
            continue
        w = ok[hit]
        gap = x[hit] - np.where(w, cx[hit], 0.0).sum(axis=1) / w.sum(axis=1)
        _, idx = np.unique(m.user[hit], return_inverse=True)
        out[f"smd_{name}"] = float((np.bincount(idx, gap) / np.bincount(idx)).mean() / m.sd[sd])
    return out


def passes(b: dict[str, float]) -> bool:
    """E07's balance rule: at least half the tracks matched and every standardised difference below 0.1."""
    return b["matched"] >= 0.5 and abs(b["smd_log_rank"]) < 0.1 and abs(b["smd_log_listeners"]) < 0.1
