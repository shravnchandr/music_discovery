import numpy as np
import polars as pl
import pytest

from music_discovery import data, matching, models

DAY = 86400


@pytest.fixture(scope="module")
def world():
    ev, am, _ = data.make_synthetic_yambda(n_users=90, n_items=1500, n_artists=60, days=140, seed=5)
    # Synthetic users replay a small catalogue, so add first-time plays in the skip week and some random history
    rng = np.random.default_rng(1)
    t0 = int(ev["timestamp"].max()) - 40 * DAY
    n = 9000
    extra = pl.DataFrame(
        {
            "uid": rng.integers(0, 90, n),
            "item_id": rng.choice(ev["item_id"].unique().sort().to_numpy(), n),
            "timestamp": (t0 - rng.integers(1, 60 * DAY, n)) // 5 * 5,
            "is_organic": rng.integers(0, 2, n),
            "played_ratio_pct": rng.choice([0, 20, 100], n, p=[0.1, 0.4, 0.5]),
            "event_type": ["listen"] * n,
        }
    )
    cols = extra.columns
    ev = pl.concat([ev.select(cols), extra.select(pl.col(c).cast(ev.schema[c]) for c in cols)])
    ev = ev.sort("uid", "timestamp", maintain_order=True)
    return ev, am, t0


def _run(ev, am, t0, n_shards=1, batch=256):
    h = matching.build_history(ev.lazy(), am.lazy(), t0, exclude_uids=np.arange(10), n_shards=n_shards)
    knn = models.ItemKNN(k=6, min_users=3, block=64).fit(h.split.train_comp)
    prof = matching.rank_profile(ev.lazy(), h)
    return h, knn, prof, matching.match_all(h, knn, prof, batch=batch)


@pytest.fixture(scope="module")
def result(world):
    return _run(*world)


def test_groups_match_brute_force(world, result):
    ev, am, t0 = world
    h, knn, _, res = result
    uid, iid = h.split.user_ids, h.split.item_ids
    modelled = set(iid[knn.items].tolist())
    start, first, done, wskip, listeners = {}, {}, set(), set(), {}
    for u, i, t, org, r, kind in ev.select(
        "uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "event_type"
    ).iter_rows():
        if kind != "listen" or t >= t0:
            continue
        start[u] = min(start.get(u, t), t)
        if (u, i) not in first or t < first[(u, i)][0]:
            first[(u, i)] = (t, org, r)
        if r >= 50:
            done.add((u, i))
        if t >= t0 - 7 * DAY and 1 <= r < 50:
            wskip.add((u, i))
        if t >= t0 - 28 * DAY and r >= 1:
            listeners.setdefault(i, set()).add(u)
    for org, s in enumerate(matching.SOURCES):
        want = {
            (u, i)
            for (u, i), (t, o, r) in first.items()
            if t >= t0 - 7 * DAY and o == org and 1 <= r < 50 and (u, i) not in done
            and u >= 10 and start[u] <= t0 - 30 * DAY and i in modelled
        }  # fmt: skip
        m = res[("2a", s)]
        got = set(zip(uid[m.user].tolist(), iid[m.item].tolist()))
        assert got == want and len(want) > 30
        for u, i, ll in zip(uid[m.user], iid[m.item], m.log_listeners):
            assert np.isclose(ll, np.log1p(len(listeners[i] - {u})))
    assert h.week_skips.nnz == len(wskip)


def test_controls_are_the_nearest_eligible_tracks(result):
    h, knn, prof, res = result
    W = models.weight_matrix(prof, "log")
    S = knn.S.toarray()
    heard, comp = h.heard.toarray() > 0, h.split.train_comp.toarray() > 0
    skips = h.week_skips.toarray() > 0
    modelled = np.isin(np.arange(h.split.n_items), knn.items)
    ll = np.log1p(h.listeners)
    n_scored = n_zero = 0
    for (name, s), m in res.items():
        near_done_by_user = (h.week_comps[s].toarray() > 0)
        own_first = h.first_skip[s].toarray() > 0
        for row in range(m.user.size):
            u, i = m.user[row], m.item[row]
            score = np.asarray(W[u] @ knn.S.toarray()).ravel()
            eligible = modelled & ~comp[u]
            pos = eligible & (score > 0)
            lr = np.full(score.size, np.nan)
            order = np.sort(-score[pos])
            lr[pos] = np.log([(np.searchsorted(order, -x) + 1 + np.searchsorted(order, -x, "right")) / 2 for x in score[pos]])
            known = np.isin(h.item_artist, h.item_artist[comp[u] & (h.item_artist >= 0)]) & (h.item_artist >= 0)
            near = lambda flags: (S[flags & modelled] > 0).any(axis=0)  # noqa: E731
            unheard = modelled & ~heard[u]
            near_first = near(own_first[u])
            if name == "2a":
                pool, ok = unheard, own_first[u, i]
            elif name == "2b":
                pool, ok = unheard & ~near(skips[u]), unheard[i] and near_first[i]
            else:
                nd = near(near_done_by_user[u])
                pool, ok = unheard & nd & ~near_first, unheard[i] and near_first[i] and not nd[i]
            assert ok
            zero = np.isnan(lr[i])
            assert zero == m.zero[row] and known[i] == m.known[row]
            c = np.flatnonzero(pool & (known == known[i]) & (np.isnan(lr) == zero))
            if zero:
                d = np.abs(ll[c] - m.log_listeners[row]) / m.sd["log_listeners_zero"]
            else:
                assert np.isclose(lr[i], m.log_rank[row])
                d = np.maximum(
                    np.abs(lr[c] - lr[i]) / m.sd["log_rank"], np.abs(ll[c] - m.log_listeners[row]) / m.sd["log_listeners"]
                )
            want = np.sort(d[d <= 0.3 + 1e-9])[:5]
            got = m.distance[row][np.isfinite(m.distance[row])]
            assert np.allclose(got, want)
            ctrl = m.control[row][m.control[row] >= 0]
            assert ctrl.size == want.size == np.unique(ctrl).size and set(ctrl) <= set(c)
            n_zero += zero and want.size > 0
            n_scored += (not zero) and want.size > 0
    assert n_scored > 100 and n_zero > 20


def test_nothing_after_t0_matters_and_shards_agree(world, result):
    ev, am, t0 = world
    base = {k: m.fingerprint() for k, m in result[3].items()}
    later = ev.with_columns(
        played_ratio_pct=pl.when(pl.col("timestamp") >= t0)
        .then(100 - pl.col("played_ratio_pct").clip(upper_bound=100))
        .otherwise(pl.col("played_ratio_pct"))
        .cast(ev.schema["played_ratio_pct"])
    )
    assert not later.equals(ev)
    assert {k: m.fingerprint() for k, m in _run(later, am, t0)[3].items()} == base
    assert {k: m.fingerprint() for k, m in _run(ev.filter(pl.col("timestamp") < t0), am, t0, 4, 7)[3].items()} == base


def test_parallel_matching_gives_the_same_matches(result):
    h, knn, prof, res = result
    par = matching.match_all(h, knn, prof, batch=11, n_jobs=2)
    assert {k: m.fingerprint() for k, m in par.items()} == {k: m.fingerprint() for k, m in res.items()}


def test_neighbour_cap_and_sensitivity_profile(world, result, monkeypatch):
    ev, am, t0 = world
    h, knn, prof, _ = result
    monkeypatch.setattr(matching, "MAX_NEIGHBOURS", 4)
    m = matching.match_all(h, knn, prof)[("2b", "recommended")]
    assert np.bincount(m.user).max() == 4
    alt = matching.rank_profile(ev.lazy(), h, before=t0 - 7 * DAY)
    cut = ev.filter((pl.col("event_type") == "listen") & (pl.col("timestamp") < t0 - 7 * DAY) & (pl.col("played_ratio_pct") >= 50))
    assert alt.nnz == cut.select("uid", "item_id").unique().height < prof.nnz


def test_balance_uses_the_estimate_weights():
    nan = np.nan
    m = matching.Matches(
        user=np.array([0, 0, 1, 1]), item=np.arange(4), zero=np.zeros(4, bool), known=np.zeros(4, bool),
        log_rank=np.array([1.0, 2.0, 3.0, 4.0]), log_listeners=np.zeros(4),
        control=np.array([[5, 6], [5, -1], [7, -1], [-1, -1]]),
        distance=np.array([[0.1, 0.25], [0.2, np.inf], [0.1, np.inf], [np.inf, np.inf]]),
        control_log_rank=np.array([[0.8, 0.4], [1.7, nan], [2.6, nan], [nan, nan]]),
        control_log_listeners=np.zeros((4, 2)),
        sd={"log_rank": 2.0, "log_listeners": 1.0, "log_listeners_zero": 1.0},
    )  # fmt: skip
    b = matching.balance(m, 0.2)
    assert b["matched"] == 0.75 and b["users"] == 2
    assert np.isclose(b["smd_log_rank"], np.mean([(0.2 + 0.3) / 2, 0.4]) / 2)
    b = matching.balance(m, 0.3)
    assert np.isclose(b["smd_log_rank"], np.mean([(0.4 + 0.3) / 2, 0.4]) / 2)
    assert not matching.passes(b)
