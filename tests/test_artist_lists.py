import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from music_discovery import artist_lists as al
from music_discovery import data, discovery

T0 = 100 * 86400


def test_sampled_artists_match_plain_loops():
    ev, am, _ = data.make_synthetic_yambda(n_users=60, n_items=900, n_artists=300, days=130, seed=2)
    listens = ev.filter(pl.col("event_type") == "listen").join(discovery.primary_artist(am.lazy()), on="item_id", how="left")
    artists = np.array([a for a in range(300) if a % 7])
    uids = np.arange(1, 60, 2)
    best, last = {}, {}
    for u, a, t, r in listens.select("uid", "artist_id", "timestamp", "played_ratio_pct").iter_rows():
        if t < T0 and r >= 1:
            best[u, a] = max(r, best.get((u, a), 0))
            last[u, a] = max(t, last.get((u, a), 0))
    got = al.sampled_artists(listens, uids, artists, T0, k=5)
    for r, u in enumerate(uids):
        want = sorted((-last[k], k[1]) for k in best if k[0] == u and best[k] < 50 and k[1] % 7)[:5]
        assert [int(artists[a]) for a in got[r] if a >= 0] == [a for _, a in want]
    assert (got >= 0).any()
    rows = al.sampled_history(listens, uids, artists, T0)
    assert rows.height == sum(k[0] % 2 == 1 and k[1] % 7 > 0 and r < 50 for k, r in best.items())
    plays = listens.filter((pl.col("timestamp") < T0) & (pl.col("played_ratio_pct") >= 1))
    for u, a, t, organic, starts in rows.iter_rows():
        own = plays.filter((pl.col("uid") == u) & (pl.col("artist_id") == a))
        assert starts == own.height and t == last[u, a]
        assert organic == (own.filter(pl.col("timestamp") == t)["is_organic"].max() == 1)


def test_mix_takes_the_first_list_then_fills_without_repeats():
    a = np.array([[1, 2, 3, 4], [5, -1, -1, -1], [-1, -1, -1, -1]])
    b = np.array([[2, 9, 1, 8], [7, 5, 6, 0], [3, 2, -1, -1]])
    assert al.mix(a, b, 2).tolist() == [[1, 2, 9, 8], [5, 7, 6, 0], [3, 2, -1, -1]]
    assert al.mix(a, b, 0).tolist() == b.tolist()
    assert al.mix(a, b, 4)[0].tolist() == a[0].tolist()


def _lists(rng, n, width, known):
    """Random lists of 6 unknown artists, some with empty places at the end."""
    out = np.full((n, 6), -1)
    for r in range(n):
        free = rng.permutation(np.flatnonzero(known[r].toarray()[0] == 0))[: rng.integers(0, 7)]
        out[r, : free.size] = free
    return out


def test_fill_keeps_the_list_and_adds_unknown_artists_in_order():
    rng = np.random.default_rng(0)
    known = sp.csr_matrix((rng.random((40, 30)) < 0.4).astype(np.float32))
    lists, order = _lists(rng, 40, 30, known), rng.permutation(30)
    got = al.fill(lists, known, order)
    for r in range(40):
        have = [a for a in lists[r] if a >= 0]
        want = have + [a for a in order if known[r, a] == 0 and a not in have]
        assert got[r].tolist() == want[:6]
    short = al.fill(np.full((1, 6), -1), sp.csr_matrix((1, 30)), np.array([3, 4]))
    assert short[0].tolist() == [3, 4, -1, -1, -1, -1]


def test_quota_replaces_the_lowest_larger_artists():
    rng = np.random.default_rng(1)
    smaller = np.arange(40) % 4 == 0  # 10 smaller, 30 larger
    ranks = np.array([rng.permutation(40) for _ in range(50)])
    lists, small_lists = ranks[:, :6], np.array([r[smaller[r]][:6] for r in ranks])
    for q in (0, 2, 4, 6):
        got = al.with_quota(lists, small_lists, smaller, q)
        for r in range(50):
            n = max(q, int(smaller[lists[r]].sum()))
            want = [a for a in ranks[r] if smaller[a]][:n] + [a for a in ranks[r] if not smaller[a]][: 6 - n]
            assert sorted(got[r]) == sorted(want)
    with pytest.raises(ValueError):
        al.with_quota(np.full((1, 6), -1), small_lists[:1], smaller, 2)


def test_found_marks_only_own_targets():
    lists = np.array([[3, 1, -1], [1, 2, 0]])
    assert al.found(lists, np.array([0, 0, 1]), np.array([1, 4, 2]), 5).tolist() == [[False, True, False], [False, True, False]]
    assert al.listed(lists, np.array([0, 0, 1, 0]), np.array([1, 4, 2, 0]), 5).tolist() == [True, False, True, False]
    assert not al.listed(np.array([[0, 1], [-1, 2]]), np.array([0]), np.array([4]), 5).any()
    assert al.rank_in(lists, np.array([0, 0, 1, 0, 1]), np.array([1, 4, 2, 0, 4]), 5).tolist() == [1, -1, 1, -1, -1]
    # An empty place in row 1 must not match the last artist of row 0
    assert not al.found(np.array([[0, 1], [-1, 2]]), np.array([0]), np.array([4]), 5).any()


def test_take_turns_matches_a_plain_loop():
    rng = np.random.default_rng(3)
    a, b = (np.array([rng.permutation(15)[:8] for _ in range(40)]) for _ in range(2))
    a[rng.random(40) < 0.4, 5:] = -1
    b[rng.random(40) < 0.4, 2:] = -1
    got = al.take_turns(a, b)
    for r in range(40):
        want = []
        for x in np.stack([a[r], b[r]], axis=1).ravel():
            if x >= 0 and x not in want:
                want.append(int(x))
        assert got[r].tolist() == (want + [-1] * 8)[:8]
