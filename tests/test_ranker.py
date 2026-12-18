import numpy as np
import polars as pl
import pytest

from music_discovery import artist_lists, audio_search, data, discovery, fresh, gpu_models, models, ranker

DAY = 86400
T0 = 110 * DAY
F = {n: i for i, n in enumerate(ranker.FEATURES)}


def _build(ev, am):
    amap = discovery.primary_artist(am.lazy())
    every = amap["artist_id"].unique().sort().to_numpy()
    items = amap["item_id"].sort().to_numpy()
    owner = np.searchsorted(every, amap.sort("item_id")["artist_id"].to_numpy())
    vec = np.random.default_rng(1).standard_normal((items.size, 128)).astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    p = fresh.read_profiles(ev.lazy(), np.arange(0, 100), T0, items, every, amap, half_lives=(1.0, 7.0, 30.0), history_days=0)
    ok = np.flatnonzero(p.artist_plays.getnnz(axis=0) >= 5)
    table = pl.DataFrame({"artist_id": every[ok]}).with_columns(pl.col("artist_id").cast(amap.schema["artist_id"])).join(
        ranker.artist_table(ev.lazy(), amap, T0), on="artist_id", how="left", maintain_order="left"
    )
    done = p.artist_plays[:, ok].getnnz(axis=0)
    about = np.column_stack([table["listeners"].fill_null(0), table["trend"].fill_null(0), done, table["organic_share"].fill_null(np.nan), table["completion_share"].fill_null(np.nan)])
    who, rows = audio_search.artist_vectors(owner, vec, np.zeros(items.size))
    als = gpu_models.TorchALS(factors=8, reg=10.0, iterations=4, min_users=1, device="cpu").fit(p.artist_recent[7.0][:, ok])
    knn = models.ItemKNN(k=10, min_users=1).fit(p.artist_plays[:, ok])
    sound = np.zeros((every.size, 128), np.float32)
    sound[who] = rows
    sound = sound[ok]
    sound[3] = 0
    w = ranker.World(T0, every[ok], about[:, 0] < 12, about, gpu_models.als_scorer(als), gpu_models.knn_scorer(knn, "cpu"), sound, vec, "cpu")
    return w, amap, items, owner, als, knn


@pytest.fixture(scope="module")
def made():
    ev, am, _ = data.make_synthetic_yambda(n_users=140, n_items=1800, n_artists=500, days=170, seed=7)
    ev = ev.sort("uid", "timestamp", maintain_order=True)
    w, amap, items, owner, als, knn = _build(ev, am)

    def rows(events):
        uids = np.arange(100, 140)
        p = fresh.read_profiles(events.lazy(), uids, T0, items, w.artists, amap, half_lives=(1.0, 7.0, 30.0))
        listens = events.filter(pl.col("event_type") == "listen").join(amap, on="item_id", how="left", maintain_order="left")
        details = ranker.sampled_details(listens, p.uids, w.artists, T0)
        fav = audio_search.favourite_tracks(p.recent[30.0], owner)
        return ranker.candidates(w, p.artist_recent[7.0], p.artist_recent[1.0], p.artist_plays, p.known, fav, details, p.uids, batch=7), p, details, listens, fav

    return ev, w, amap, als, knn, rows


def test_artist_table_matches_plain_loops(made):
    ev, w, amap, *_ = made
    artist = dict(amap.select("item_id", "artist_id").iter_rows())
    now, before = {}, {}
    for u, i, t, o, r, kind in ev.select("uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "event_type").iter_rows():
        if kind == "listen" and r >= 1 and T0 - 56 * DAY <= t < T0:
            (now if t >= T0 - 28 * DAY else before).setdefault(artist[i], []).append((u, o, r >= 50))
    for a, n, b, o, c, trend in ranker.artist_table(ev.lazy(), amap, T0).select("artist_id", "listeners", "before", "organic_share", "completion_share", "trend").iter_rows():
        x, y = now.get(a, []), before.get(a, [])
        assert n == len({u for u, *_ in x}) and b == len({u for u, *_ in y})
        assert np.isclose(trend, np.log((n + 1) / (b + 1)))
        assert (o is None and not x) or (np.isclose(o, np.mean([v[1] for v in x])) and np.isclose(c, np.mean([v[2] for v in x])))


def test_candidates_and_features_match_brute_force(made, monkeypatch):
    ev, w, _, als, knn, build = made
    for name, size in (("N_WIDE", 15), ("N_SMALL", 20), ("N_TAIL", 10), ("N_SAMPLED", 6)):
        monkeypatch.setattr(ranker, name, size)
    rows, p, details, listens, fav = build(ev)
    history = artist_lists.sampled_history(listens, p.uids, w.artists, T0)
    assert details.select("uid", "artist_id", "starts").equals(history.select("uid", "artist_id", "starts"))
    assert details["last_organic"].to_list() == history["organic"].to_list()
    s_als = als.fold_in(p.artist_recent[7.0]) @ als.item_factors.T
    s_knn = np.asarray(knn.score_with(p.artist_recent[1.0], np.arange(p.uids.size)))
    assert (np.diff(rows.user * w.artists.size + rows.artist) > 0).all()
    for u, uid in enumerate(p.uids):
        free = p.known[u].toarray()[0] == 0
        best = lambda s, ok, k: sorted(np.flatnonzero(ok), key=lambda a: -s[a])[:k]
        core = {*best(s_als[u], free, 15), *best(s_als[u], free & w.smaller, 20), *best(s_knn[u], free & w.smaller & (s_knn[u] > 0), 10)}
        mine = details.filter(pl.col("uid") == uid)
        sampled = np.searchsorted(w.artists, mine["artist_id"].to_numpy())
        at = rows.user == u
        assert set(rows.artist[at]) == core | set(sampled[:6])
        assert set(rows.artist[at & rows.core]) == core
        own = listens.filter((pl.col("uid") == uid) & (pl.col("timestamp") < T0) & (pl.col("played_ratio_pct") >= 1))
        for a, x in zip(rows.artist[at], rows.X[at]):
            assert np.isclose(x[F["als"]], s_als[u, a], atol=1e-4)
            assert np.isclose(x[F["als_rank"]], np.log1p((s_als[u][free] > s_als[u, a]).sum()), atol=0.35)  # float ties
            assert np.isnan(x[F["knn"]]) if s_knn[u, a] <= 0 else np.isclose(x[F["knn"]], s_knn[u, a], atol=1e-4)
            sims = np.sort(w.track_sound[fav[u].indices] @ w.sound[a])[::-1]
            assert np.isnan(x[F["audio_best"]]) if a == 3 else np.allclose([x[F["audio_best"]], x[F["audio_top3"]]], [sims[0], sims[:3].mean()], atol=1e-5)
            assert np.isclose(x[F["listeners"]], np.log1p(w.about[a, 0])) and x[F["smaller"]] == w.smaller[a]
            if a in sampled:
                e = own.filter(pl.col("artist_id") == w.artists[a])
                r, o, t = e["played_ratio_pct"].to_numpy(), e["is_organic"].to_numpy(), e["timestamp"].to_numpy().astype(int)
                want = [1, (T0 - t.max()) / DAY, o[t == t.max()].max(), r.size, o.sum(), r.max(), r.mean(), (t >= T0 - 7 * DAY).sum(), e["item_id"].n_unique()]
                assert np.allclose(x[[F[c] for c in (*ranker.WHEN, *ranker.DETAILS)]], want, rtol=1e-5)
            else:
                assert x[F["sampled"]] == 0 and np.isnan(x[[F[c] for c in (*ranker.WHEN[1:], *ranker.DETAILS)]]).all()


def test_later_plays_change_nothing(made):
    ev, *_, build = made
    a, b = build(ev)[0], build(ev.filter(pl.col("timestamp") < T0))[0]
    assert np.array_equal(a.user, b.user) and np.array_equal(a.artist, b.artist) and np.array_equal(a.X, b.X, equal_nan=True)


def test_shuffle_keeps_dates_and_each_users_details(made):
    ev, *_, build = made
    rows = build(ev)[0]
    X = ranker.shuffle_details(rows, np.random.default_rng(0))
    moved = [F[c] for c in ranker.DETAILS]
    still = [i for i in range(len(F)) if i not in moved]
    assert np.array_equal(X[:, still], rows.X[:, still], equal_nan=True) and not np.array_equal(X, rows.X, equal_nan=True)
    for u in np.unique(rows.user):
        at = (rows.user == u) & (rows.X[:, F["sampled"]] == 1)
        assert sorted(map(tuple, X[at][:, moved])) == sorted(map(tuple, rows.X[at][:, moved]))


def test_training_sample_and_lists():
    rng = np.random.default_rng(0)
    user = np.repeat(np.arange(30), rng.integers(5, 60, 30))
    y = (rng.random(user.size) < 0.05).astype(int)
    keep, weight = ranker.training_sample(user, y, 10, rng)
    assert np.unique(keep).size == keep.size
    for u in range(30):
        n, mine = y[user == u].sum(), keep[user[keep] == u]
        assert mine.size == (0 if n == 0 else n + min(10, (user == u).sum() - n)) and y[mine].sum() == (n if n else 0)
        assert np.allclose(weight[user[keep] == u], 1 / max(n, 1))
    artist = np.concatenate([np.sort(rng.permutation(99)[:n]) for n in np.bincount(user)])
    score = rng.integers(0, 8, user.size).astype(float)
    got = ranker.top_lists(user, artist, score, 31, k=12)
    for u in range(31):
        want = [a for _, a in sorted(zip(-score[user == u], artist[user == u]))][:12]
        assert got[u].tolist() == want + [-1] * (12 - len(want))
