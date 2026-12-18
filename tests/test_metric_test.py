import numpy as np
import polars as pl

from music_discovery import benchmark, data, metric_test, models, skip_models


def _setup():
    ev, am, _ = data.make_synthetic_yambda(n_users=80, n_items=200, n_artists=25, days=120, seed=11)
    val, _ = benchmark.standard_splits_lazy(ev.lazy())
    pairs = metric_test.metric_pairs(val, np.arange(val.n_users))
    users = np.unique(pairs["u"].to_numpy())
    pools = skip_models.track_a_pools_lazy(ev.lazy(), am.lazy(), val, users, n_shards=3)
    knn = models.ItemKNN(k=15, min_users=2, block=64).fit(val.train_comp)
    return ev, val, pairs, users, pools, knn


def test_pairs_match_brute_force():
    ev, val, pairs, _, _, _ = _setup()
    done, comp, skip = set(), set(), set()
    trained = set()
    for uid, iid, ts, org, ratio, kind in ev.select(
        "uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "event_type"
    ).iter_rows():
        if kind != "listen":
            continue
        if ts < val.train_end and ratio >= 50:
            done.add((uid, iid))
            trained.add(uid)
        if val.eval_start <= ts <= val.eval_end and org == 0:
            if ratio >= 50:
                comp.add((uid, iid))
            elif ratio >= 1:
                skip.add((uid, iid))
    comp -= done
    skip -= done | comp
    ok = {u for u, _ in comp} & {u for u, _ in skip} & trained
    want = {(u, i, 1) for u, i in comp if u in ok} | {(u, i, 0) for u, i in skip if u in ok}
    got = set(zip(val.user_ids[pairs["u"].to_numpy()].tolist(), val.item_ids[pairs["i"].to_numpy()].tolist(), pairs["y"]))
    assert len(want) > 50 and got == want and pairs.height == len(want)


def test_scores_and_pools_match_the_ranker():
    ev, val, pairs, users, pools, knn = _setup()
    pos = benchmark.decayed_profile_lazy(ev.lazy(), val, 1.0)
    neg = skip_models.skip_matrices_lazy(ev.lazy(), val, half_life_days=1.0)[0]["uniform"]
    pool, modelled = metric_test.pair_pools(pairs, knn, pools)
    for beta in (0.0, 1.0):
        c = skip_models.extract_itemknn_candidates(
            knn, users, pos_profile=pos, pools=pools, neg_profile=neg, beta=beta, exclude=val.train_comp, top_c=200
        )
        raw = metric_test.score_pairs(pairs, knn, pos, neg, beta, batch=7)
        ranker = {}
        for r, u in enumerate(users):
            for j in range(c.indptr[r], c.indptr[r + 1]):
                ranker[(int(u), int(c.items[j]))] = (c.scores[j], c.pool_id[j])
        n = 0
        for u, i, s, p, m in zip(pairs["u"], pairs["i"], raw, pool, modelled):
            if m:
                want_s, want_p = ranker[(u, i)]  # top_c covers every modelled track
                assert s == want_s and p == want_p
                n += 1
        assert n > 50 and np.unique(raw).size > 20


def test_d2_offsets_and_unmodelled_tracks():
    s = metric_test.apply_d2(
        np.array([1.0, 1.0, 1.0, 9.0]), np.array([1, 2, 3, 1]), np.array([True, True, True, False]),
        np.full(4, 2.0), 0.5, -0.5,
    )
    assert s.tolist() == [1.0, 2.0, 0.0, -np.inf]


def test_auc_matches_pair_counting_with_ties():
    rng = np.random.default_rng(0)
    u = np.repeat(np.arange(40), 12)
    y = rng.integers(0, 2, u.size)
    s = rng.integers(0, 5, u.size).astype(np.float32)
    s[s == 0] = -np.inf
    got = metric_test.within_user_auc(u, y, s)
    for uu, nc, ns, auc in got.iter_rows():
        a, b = s[(u == uu) & (y == 1)], s[(u == uu) & (y == 0)]
        wins = sum(1.0 if x > z else 0.5 if x == z else 0.0 for x in a for z in b)
        assert (nc, ns) == (a.size, b.size) and np.isclose(auc, wins / (a.size * b.size))


def test_item_skip_rate_uses_training_plays_only():
    ev, val, *_ = _setup()
    rate, overall = metric_test.item_skip_rate(ev.lazy(), val, prior_plays=20)
    tr = ev.filter(
        (pl.col("event_type") == "listen") & (pl.col("timestamp") < val.train_end) & (pl.col("played_ratio_pct") > 0)
    )
    assert np.isclose(overall, (tr["played_ratio_pct"] < 50).mean())
    for i in (0, 7, 50):
        r = tr.filter(pl.col("item_id") == int(val.item_ids[i]))["played_ratio_pct"]
        assert np.isclose(rate[i], ((r < 50).sum() + 20 * overall) / (len(r) + 20))
