import numpy as np
import scipy.sparse as sp

from music_discovery import mixing, new_artists


def test_top_scores_match_brute_force():
    rng = np.random.default_rng(0)
    U, V = rng.standard_normal((30, 8)), rng.standard_normal((50, 8))
    U[3] = 0  # no factors: nothing to rank
    cols = rng.permutation(120)[:50]
    known = sp.csr_matrix((rng.random((30, 120)) < 0.2).astype(np.float32))
    ids, vals = mixing.top_scores(new_artists.factor_scorer(V, "cpu"), sp.csr_matrix(U), known, cols, 10, batch=7)
    S = U @ V.T
    for u in range(30):
        if u == 3:
            assert (ids[u] == -1).all() and np.isneginf(vals[u]).all()
            continue
        free = known[u].toarray()[0, cols] == 0
        order = np.argsort(-np.where(free, S[u], -np.inf))[:10]
        assert np.array_equal(ids[u], cols[order])
        assert np.allclose(vals[u], S[u, order], atol=1e-5)


def test_top_scores_pad_when_few_artists():
    ids, vals = mixing.top_scores(new_artists.factor_scorer(np.eye(3), "cpu"), sp.csr_matrix(np.ones((2, 3))), sp.csr_matrix((2, 5)), np.array([4, 0, 2]), 5)
    assert (ids[:, 3:] == -1).all() and np.isneginf(vals[:, 3:]).all() and set(ids[0, :3]) == {0, 2, 4}


def test_new_in_top_matches_a_full_merge():
    rng = np.random.default_rng(1)
    k = 6
    kv = -np.sort(-rng.standard_normal((200, 8)), axis=1)
    nv = -np.sort(-np.abs(rng.standard_normal((200, 8))), axis=1)
    kv[:5, 4:] = -np.inf  # few known artists left
    nv[5:9, 2:] = -np.inf  # few new artists
    for c in (0.01, 0.3, 1.0, 4.0):
        got = mixing.new_in_top(kv, nv, c, k)
        for u in range(200):
            both = np.concatenate([kv[u, :k], c * nv[u, :k]])
            is_new = np.r_[np.zeros(k, bool), np.ones(k, bool)]
            order = np.lexsort((is_new, -both))[:k]  # ties go to known
            assert got[u] == (is_new[order] & np.isfinite(both[order])).sum()


def test_scale_for_share_hits_the_share():
    rng = np.random.default_rng(2)
    kv = -np.sort(-np.abs(rng.standard_normal((5000, 20))), axis=1)  # top scores of known artists are positive
    nv = -np.sort(-np.abs(rng.standard_normal((5000, 20))), axis=1) * 0.1
    for share in (0.05, 0.1, 0.2):
        c, got = mixing.scale_for_share(kv, nv, share, 20)
        assert abs(got - share) < 0.002
        assert abs(mixing.new_in_top(kv, nv, c, 20).mean() / 20 - got) < 1e-12


def test_merge_takes_new_then_known():
    known, new = np.arange(10, 16)[None].repeat(3, 0), np.arange(20, 26)[None].repeat(3, 0)
    out = mixing.merge(known, new, np.array([0, 2, 6]), 4)
    assert out.tolist() == [[10, 11, 12, 13], [20, 21, 10, 11], [20, 21, 22, 23]]
    assert mixing.merge(known, new, 1, 3).tolist() == [[20, 10, 11]] * 3
