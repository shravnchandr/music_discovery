"""E07 Q2: match skipped tracks, and neighbours of skipped tracks, to comparable unheard tracks.

This module never sees an outcome. `build_history` drops every event from `t0` onwards before anything is
computed, and nothing here returns whether a track was played later.
"""

from __future__ import annotations

import gc
import hashlib
import multiprocessing as mp
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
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


@dataclass
class _Pool:
    mask: np.ndarray  # over all tracks; only valid until the next user
    items: np.ndarray | None = None  # the same tracks listed, for small pools


@dataclass
class _ByCount:
    """Modelled tracks grouped by listener count and shuffled within each count, for zero-score matching."""

    order: np.ndarray
    counts: np.ndarray  # listener counts that occur, ascending
    starts: np.ndarray  # where each count's tracks start in `order`, plus the end
    place: np.ndarray  # track -> position in `order`
    by_artist: np.ndarray  # modelled tracks sorted by artist
    artist_starts: np.ndarray


def _by_count(hist: History, items: np.ndarray, seed: int) -> _ByCount:
    perm = np.random.default_rng(seed).permutation(items)
    order = perm[np.argsort(hist.listeners[perm], kind="stable")]
    counts, starts = np.unique(hist.listeners[order], return_index=True)
    place = np.full(hist.split.n_items, -1, dtype=np.int64)
    place[order] = np.arange(order.size)
    mapped = items[hist.item_artist[items] >= 0]
    by_artist = mapped[np.argsort(hist.item_artist[mapped], kind="stable")]
    artist_starts = np.searchsorted(hist.item_artist[by_artist], np.arange(int(hist.item_artist.max()) + 2))
    return _ByCount(order, counts, np.append(starts, order.size), place, by_artist, artist_starts)


def _user_states(
    hist: History, knn: ItemKNN, W: sp.csr_matrix, seed: int, batch: int, users: np.ndarray
) -> Iterator[tuple[int, SimpleNamespace]]:
    """Yield, for each of `users`, the candidate pool and the groups of interest with their matching variables."""
    S = knn.S
    n_items = hist.split.n_items
    modelled = np.zeros(n_items, dtype=bool)
    modelled[knn.items] = True
    log_listeners = np.log1p(hist.listeners.astype(np.float64))
    n_artists = int(hist.item_artist.max()) + 1
    log_rank = np.full(n_items, np.nan)

    # Catalogue-length masks are allocated once; each user's entries are set, then put back after the yield
    unheard, clean = modelled.copy(), modelled.copy()
    near_done_only = {s: np.zeros(n_items, dtype=bool) for s in SOURCES}

    def neighbours(items: np.ndarray) -> np.ndarray:
        items = items[modelled[items]]
        if items.size == 0:
            return np.empty(0, dtype=S.indices.dtype)
        return np.unique(np.concatenate([S.indices[S.indptr[i] : S.indptr[i + 1]] for i in items]))

    for start in range(0, users.size, batch):
        ub = users[start : start + batch]
        B = (W[ub] @ S).tocsr()
        B.sort_indices()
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
            heard = _row(hist.heard, u)
            near_skips = neighbours(_row(hist.week_skips, u))
            unheard[heard] = False
            clean[heard] = False
            clean[near_skips] = False

            def group(items: np.ndarray, own: int) -> _Group:
                # The user's own skip is one of a 2a track's recent listeners, so it is taken out
                ll = np.log1p(hist.listeners[items] - 1.0) if own else log_listeners[items]
                return _Group(items, log_rank[items].copy(), ll, known_artist[hist.item_artist[items]])

            rng = np.random.default_rng([seed, int(hist.split.user_ids[u])])
            tasks = {}
            for s in SOURCES:
                first = _row(hist.first_skip[s], u)
                first = np.sort(first[modelled[first]])
                near_first = neighbours(first)
                near_first = near_first[unheard[near_first]]
                near_done = neighbours(_row(hist.week_comps[s], u))
                near_done = near_done[unheard[near_done]]
                done_only = near_done_only[s]
                done_only[near_done] = True
                first_only = near_first[~done_only[near_first]]
                done_only[near_first] = False
                tasks[("2a", s)] = (group(first, 1), _Pool(unheard))
                for name, items, pool in (
                    ("2b", near_first, _Pool(clean)),
                    ("2b vs completed neighbours", first_only, _Pool(done_only, near_done[done_only[near_done]])),
                ):
                    if items.size > MAX_NEIGHBOURS:
                        items = np.sort(rng.choice(items, MAX_NEIGHBOURS, replace=False))
                    tasks[(name, s)] = (group(items, 0), pool)
            yield u, SimpleNamespace(
                tasks=tasks, log_rank=log_rank, log_listeners=log_listeners, known_artist=known_artist, scored=cols, rng=rng
            )
            log_rank[cols] = np.nan
            unheard[heard] = modelled[heard]
            clean[heard] = modelled[heard]
            clean[near_skips] = modelled[near_skips]
            for s in SOURCES:
                near_done_only[s][tasks[("2b vs completed neighbours", s)][1].items] = False


def _take(chosen: np.ndarray, d: float, found: int, ids: np.ndarray, dists: np.ndarray) -> int:
    """Fill the next free control slots with `chosen`, all at distance `d`; return how many are now filled."""
    chosen = chosen[: MAX_CONTROLS - found]
    ids[found : found + chosen.size] = chosen
    dists[found : found + chosen.size] = d
    return found + chosen.size


def _nearest_zero(
    g: _Group,
    m: np.ndarray,
    pool: _Pool,
    st: SimpleNamespace,
    hist: History,
    by: _ByCount,
    sd: float,
    out_i: np.ndarray,
    out_d: np.ndarray,
) -> None:
    """Match zero-score tracks to zero-score pool tracks on listeners and known artist, random among ties.

    Counts are visited nearest first, starting at a random place in each count's shuffled tracks. Where few
    tracks are eligible (known artists, or a listed pool) they are looked up directly, because scanning for
    them can cover most of the catalogue. Both routes pick the same tracks and use the same random draws.
    """
    widest = max(CALIPERS) * sd
    listed: dict[bool, np.ndarray] = {}

    def eligible(x: np.ndarray, known: bool) -> np.ndarray:
        return pool.mask[x] & np.isnan(st.log_rank[x]) & (st.known_artist[hist.item_artist[x]] == known)

    def positions(known: bool) -> np.ndarray:
        if known not in listed:
            if pool.items is not None:
                x = pool.items
            else:
                spans = [by.by_artist[by.artist_starts[a] : by.artist_starts[a + 1]] for a in np.flatnonzero(st.known_artist)]
                x = np.concatenate(spans) if spans else np.empty(0, dtype=by.by_artist.dtype)
            listed[known] = np.sort(by.place[x[eligible(x, known)]])
        return listed[known]

    for j in m:
        x, known = g.log_listeners[j], bool(g.known[j])
        lo = int(np.ceil(np.expm1(x - widest) - 1e-9))
        hi = int(np.floor(np.expm1(x + widest) + 1e-9))
        c0, c1 = np.searchsorted(by.counts, [lo, hi + 1])
        dist = np.abs(np.log1p(by.counts[c0:c1]) - x)
        near = np.argsort(dist, kind="stable")
        dist = dist / sd if sd > 0 else np.zeros_like(dist)
        found = 0
        if known or pool.items is not None:
            pos = positions(known)
            edge = np.searchsorted(pos, by.starts[c0 : c1 + 1])
            n_ok = np.diff(edge)[near]
            visited = near[: int(np.searchsorted(np.cumsum(n_ok), MAX_CONTROLS)) + 1]
            # One draw for every count visited, whether or not it holds an eligible track
            offsets = st.rng.integers(np.diff(by.starts)[c0 + visited])
            for c, offset in zip(visited[n_ok[: visited.size] > 0], offsets[n_ok[: visited.size] > 0]):
                tie = pos[edge[c] : edge[c + 1]]
                cut = np.searchsorted(tie, by.starts[c0 + c] + offset)
                found = _take(by.order[np.concatenate([tie[cut:], tie[:cut]])], dist[c], found, out_i[j], out_d[j])
            continue
        for c in near:
            tie = by.order[by.starts[c0 + c] : by.starts[c0 + c + 1]]
            offset = int(st.rng.integers(tie.size))
            for b in range(0, tie.size, 256):
                block = tie[(offset + np.arange(b, min(b + 256, tie.size))) % tie.size]
                found = _take(block[eligible(block, known)], dist[c], found, out_i[j], out_d[j])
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


KEYS = [(a, s) for s in SOURCES for a in ANALYSES]
_JOB: tuple | None = None  # (hist, knn, W, seed, batch, sds, by_count), inherited by forked workers


def _scales_chunk(users: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
    """Matching variables of every group of interest, for the caliper SDs."""
    hist, knn, W, seed, batch, _, _ = _JOB
    values = {k: [np.empty((0, 2))] for k in KEYS}
    for _, st in _user_states(hist, knn, W, seed, batch, users):
        for k in KEYS:
            g = st.tasks[k][0]
            values[k].append(np.column_stack([g.log_rank, g.log_listeners]))
    return {k: np.concatenate(v) for k, v in values.items()}


def _match_chunk(users: np.ndarray) -> dict[tuple[str, str], list[tuple]]:
    """Nearest controls for every track of interest, one tuple of columns per user."""
    hist, knn, W, seed, batch, sds, by_count = _JOB
    rows: dict[tuple[str, str], list[tuple]] = {k: [] for k in KEYS}
    for u, st in _user_states(hist, knn, W, seed, batch, users):
        for k in KEYS:
            g, pool = st.tasks[k]
            if g.items.size == 0:
                continue
            sd = sds[k]
            ctrl = np.full((g.items.size, MAX_CONTROLS), -1, dtype=np.int32)
            dist = np.full((g.items.size, MAX_CONTROLS), np.inf)
            zero = np.isnan(g.log_rank)
            scale = np.array([max(sd["log_rank"], 1e-12), max(sd["log_listeners"], 1e-12)])
            cand = st.scored[pool.mask[st.scored]]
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
    return rows


def match_all(
    hist: History,
    knn: ItemKNN,
    profile: sp.csr_matrix,
    *,
    seed: int = 0,
    batch: int = 256,
    n_jobs: int = 1,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[tuple[str, str], Matches]:
    """Match every analysis and source. The first pass sets caliper SDs, the second finds controls.

    `n_jobs > 1` forks workers that share the matrices and only use NumPy and SciPy. Each user has their own
    random generator, so the result does not depend on `n_jobs` or `batch`.
    """
    global _JOB
    n_users = hist.users.size
    chunks = [hist.users[i : i + batch] for i in range(0, n_users, batch)]
    W = weight_matrix(profile, knn.weighting).tocsr()

    def run(stage: str, work: Callable) -> list:
        out, n = [], 0
        # Unlike mp.Pool, the executor raises if a worker is killed (e.g. out of memory) instead of hanging
        pool = ProcessPoolExecutor(n_jobs, mp_context=mp.get_context("fork")) if n_jobs > 1 else None
        try:
            for chunk, res in zip(chunks, pool.map(work, chunks) if pool else map(work, chunks)):
                out.append(res)
                n += chunk.size
                if progress is not None:
                    progress(stage, n, n_users)
        finally:
            if pool:
                pool.shutdown(cancel_futures=True)
        return out

    try:
        _JOB = (hist, knn, W, seed, batch, None, None)
        scales = run("scales", _scales_chunk)
        sds = {}
        for k in KEYS:
            v = np.concatenate([np.empty((0, 2)), *(c[k] for c in scales)])
            z = np.isnan(v[:, 0])
            sds[k] = {
                "log_rank": float(v[~z, 0].std()) if (~z).any() else 0.0,
                "log_listeners": float(v[~z, 1].std()) if (~z).any() else 0.0,
                "log_listeners_zero": float(v[z, 1].std()) if z.any() else 0.0,
            }
        del scales
        _JOB = (hist, knn, W, seed, batch, sds, _by_count(hist, knn.items, seed))
        chunk_rows = run("matching", _match_chunk)
    finally:
        _JOB = None

    empty = [np.empty(0, np.int32)] * 2 + [np.empty(0, bool)] * 2 + [np.empty(0)] * 2
    empty += [np.empty((0, MAX_CONTROLS), np.int32)] + [np.empty((0, MAX_CONTROLS))] * 3
    out = {}
    for k in KEYS:
        rows = [r for c in chunk_rows for r in c[k]]
        out[k] = Matches(*(map(np.concatenate, zip(*rows)) if rows else empty), sd=sds[k])
    return out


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
