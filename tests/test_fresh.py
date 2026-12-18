import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from music_discovery import data, discovery, fresh, gpu_models, models

DAY = 86400
T0 = 100 * DAY
PINNED = "0100100111111101110110100110011010111100"


@pytest.fixture(scope="module")
def world():
    ev, am, _ = data.make_synthetic_yambda(n_users=90, n_items=400, n_artists=120, days=160, seed=5)
    ev = ev.sort("uid", "timestamp", maintain_order=True)
    am = am.filter(pl.col("item_id") % 40 != 0)  # some tracks have no known artist
    amap = discovery.primary_artist(am.lazy())
    items = fresh.modelled_items(ev.lazy(), T0, 5)
    artists = amap.filter(pl.col("item_id").is_in(items.tolist()))["artist_id"].unique().sort().to_numpy()
    return ev, amap, items, artists


def test_split_is_fixed_and_ignores_id_patterns():
    uids = np.arange(1_000_000)
    f = fresh.is_final(uids)
    assert abs(f.mean() - 0.6) < 0.002
    for part in (f[:100_000], f[-100_000:], f[::10], f[1::2]):  # early, late, every tenth, odd
        assert abs(part.mean() - 0.6) < 0.006
    pick = np.random.default_rng(0).permutation(uids)[:5000]
    assert np.array_equal(fresh.is_final(pick.astype(np.uint32)), f[pick])
    assert abs((f == fresh.is_final(uids, seed=1)).mean() - 0.52) < 0.01
    # Pinned: changing the hash, seed or share would move users between the groups
    assert "".join("01"[int(x)] for x in fresh.is_final(np.arange(1, 41))) == PINNED


def test_user_file_across_row_groups(world, tmp_path):
    ev, amap, items, artists = world
    ev.write_parquet(tmp_path / "a.parquet", row_group_size=700)
    f = fresh.UserFile(tmp_path / "a.parquet")
    uids, n = f.user_rows()
    assert dict(zip(uids.tolist(), n.tolist())) == dict(ev.group_by("uid").len().iter_rows())
    for lo, hi in ((0, 0), (17, 41), (89, 89), (0, 89), (500, 600)):
        want = ev.filter(pl.col("uid").is_between(lo, hi)).select(fresh.EVENT_COLUMNS)
        assert f.users(lo, hi).with_columns(pl.col("event_type").cast(pl.String)).collect().equals(want)
    ids = np.arange(17, 42)
    a, b = (fresh.read_profiles(x, ids, T0, items, artists, amap, half_lives=(7.0,)) for x in (f.users(17, 41), ev.lazy()))
    assert np.array_equal(a.uids, b.uids) and (a.recent[7.0] != b.recent[7.0]).nnz == 0 and (a.known != b.known).nnz == 0
    ev.sort("timestamp").write_parquet(tmp_path / "b.parquet", row_group_size=700)
    with pytest.raises(ValueError):
        fresh.UserFile(tmp_path / "b.parquet")


def test_profiles_match_plain_loops_and_ignore_later_plays(world):
    ev, amap, items, artists = world
    artist = dict(amap.select("item_id", "artist_id").iter_rows())
    uids = np.arange(3, 88, 2)
    p = fresh.read_profiles(ev.lazy(), uids, T0, items, artists, amap, half_lives=(1.0, 7.0))
    done, recent, known, first, listeners = {}, {}, set(), {}, {}
    for u, i, t, r, kind in ev.select("uid", "item_id", "timestamp", "played_ratio_pct", "event_type").iter_rows():
        if kind != "listen" or t >= T0:
            continue
        first[u] = min(t, first.get(u, t))
        if r >= 50:
            listeners.setdefault(i, set()).add(u)
            done[u, i] = done.get((u, i), 0) + 1
            for h in (1.0, 7.0):
                recent[h, u, i] = recent.get((h, u, i), 0) + max(1e-30, 0.5 ** ((T0 - t) / DAY / h))
            known.add((u, artist.get(i)))
    assert items.tolist() == sorted(i for i, s in listeners.items() if len(s) >= 5)
    assert p.uids.tolist() == [u for u in uids if first.get(u, T0) <= T0 - 30 * DAY] and 0 < p.uids.size < uids.size
    for r, u in enumerate(p.uids):
        assert np.allclose(p.plays[r].toarray()[0], [done.get((u, i), 0) for i in items])
        for h in (1.0, 7.0):
            assert np.allclose(p.recent[h][r].toarray()[0], [recent.get((h, u, i), 0) for i in items], rtol=1e-5, atol=0)
        assert p.known[r].toarray()[0].astype(bool).tolist() == [(u, a) in known for a in artists]
        own = {k[1]: n for k, n in done.items() if k[0] == u}
        assert np.allclose(p.artist_plays[r].toarray()[0], [sum(n for i, n in own.items() if artist.get(i) == a) for a in artists])
        want = [sum(recent[7.0, u, i] for i in own if artist.get(i) == a) for a in artists]
        assert np.allclose(p.artist_recent[7.0][r].toarray()[0], want, rtol=1e-5, atol=0)
    q = fresh.read_profiles(ev.filter(pl.col("timestamp") < T0).lazy(), uids, T0, items, artists, amap, half_lives=(1.0, 7.0))
    assert (p.plays != q.plays).nnz == 0 and (p.recent[1.0] != q.recent[1.0]).nnz == 0 and np.array_equal(p.uids, q.uids)


def _matrices():
    rng = np.random.default_rng(4)
    return sp.csr_matrix(rng.poisson(0.4, (60, 45)).astype(np.float32)), sp.csr_matrix(rng.poisson(0.3, (25, 45)).astype(np.float32))


def test_fold_in_matches_the_exact_solution():
    X, new = _matrices()
    new = sp.vstack([new, sp.csr_matrix((1, 45), dtype=np.float32)]).tocsr()  # a user with no plays
    m = gpu_models.TorchALS(factors=8, alpha=5.0, reg=5.0, iterations=6, min_users=2, device="cpu").fit(X)
    U, V = m.fold_in(new), m.item_factors.astype(np.float64)
    for u in range(new.shape[0]):
        plays = new[u].toarray()[0][m.items]
        c = 5.0 * np.log1p(plays)
        want = np.linalg.solve(V.T @ V + 5.0 * np.eye(8) + (V.T * c) @ V, V.T @ ((1 + c) * (plays > 0)))
        assert np.allclose(U[u], want, atol=1e-4)
    assert not U[-1].any()


@pytest.mark.parametrize("kind", ["knn", "als"])
def test_new_artist_lists_match_brute_force(kind):
    X, new = _matrices()
    rng = np.random.default_rng(1)
    if kind == "knn":
        m = models.ItemKNN(k=6, min_users=2, block=10).fit(X)
        scorer, dense = gpu_models.knn_scorer(m, "cpu"), m.score_with(new, np.arange(25))[:, m.items]
        dense = np.where(dense > 0, dense, -np.inf)
    else:
        m = gpu_models.TorchALS(factors=8, alpha=5.0, reg=5.0, iterations=6, min_users=2, device="cpu").fit(X)
        scorer, dense = gpu_models.als_scorer(m), m.fold_in(new) @ m.item_factors.T
    artist_of = rng.integers(-1, 14, m.items.size)
    known = sp.csr_matrix((rng.random((25, 14)) < 0.4).astype(np.float32))
    got = gpu_models.recommend_new_artists(scorer, new, known, artist_of, k=8, batch=7)
    for u in range(25):
        best = {a: dense[u][artist_of == a].max(initial=-np.inf) for a in range(14) if known[u, a] == 0}
        want = sorted((v for v in best.values() if np.isfinite(v)), reverse=True)[:8]
        mine = [a for a in got[u] if a >= 0]
        assert len(set(mine)) == len(mine) == len(want) and np.allclose([best[a] for a in mine], want, atol=1e-5)
    assert (got == -1).any()
    within = np.arange(14) % 3 == 0
    again, inside = gpu_models.recommend_new_artists(scorer, new, known, artist_of, k=8, batch=7, within=within)
    assert np.array_equal(again, got)
    full = gpu_models.recommend_new_artists(scorer, new, known, artist_of, k=14, batch=7)
    for u in range(25):
        assert [a for a in inside[u] if a >= 0] == [a for a in full[u] if a >= 0 and within[a]][:8]
