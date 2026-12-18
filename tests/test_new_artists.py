import numpy as np
import scipy.sparse as sp
import torch

from music_discovery import fresh, gpu_models, new_artists


def test_hidden_artists_ignore_outcomes_and_keep_their_share():
    ids = np.arange(1, 200_001) * 7
    eligible = ids % 3 != 0
    hidden = new_artists.hidden_artists(ids, eligible)
    assert not hidden[~eligible].any()
    assert abs(hidden[eligible].mean() - new_artists.HIDE_SHARE) < 0.01
    # The same artist is hidden whatever else is passed in
    some = np.flatnonzero(eligible)[::5]
    assert np.array_equal(new_artists.hidden_artists(ids[some], np.ones(some.size, bool)), hidden[some])
    test = new_artists.test_half(ids[hidden])
    assert abs(test.mean() - 0.5) < 0.01
    # The halves are not the hidden draw again
    assert abs(new_artists.test_half(ids[eligible & ~hidden]).mean() - 0.5) < 0.01


def test_ridge_recovers_a_linear_map_and_leaves_the_intercept_alone():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2_000, 6))
    W, b = rng.standard_normal((6, 3)), np.array([5.0, -2.0, 0.5])
    Y = X @ W + b + 0.01 * rng.standard_normal((2_000, 3))
    W_hat, b_hat = new_artists.fit_ridge(X, Y, alpha=1e-6)
    assert np.allclose(W_hat, W, atol=1e-2) and np.allclose(b_hat, b, atol=1e-2)
    # A huge penalty removes the slopes but still predicts the (weighted) mean
    weight = rng.random(2_000)
    W_big, b_big = new_artists.fit_ridge(X, Y, alpha=1e12, weight=weight)
    assert np.abs(W_big).max() < 1e-6
    assert np.allclose(X @ W_big + b_big, (weight / weight.sum()) @ Y, atol=1e-4)


def test_ridge_weights_matter():
    X = np.array([[0.0], [1.0], [1.0]])
    Y = np.array([[0.0], [1.0], [3.0]])
    W1, b1 = new_artists.fit_ridge(X, Y, 1e-9)
    W2, b2 = new_artists.fit_ridge(X, Y, 1e-9, weight=np.array([1.0, 1.0, 0.0]))
    assert np.allclose(np.array([[1.0]]) @ W1 + b1, 2.0, atol=1e-6)
    assert np.allclose(np.array([[1.0]]) @ W2 + b2, 1.0, atol=1e-6)


def test_mlp_learns_what_ridge_cannot():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((3_000, 2)).astype(np.float32)
    Y = np.abs(X)  # not linear
    predict = new_artists.fit_mlp(X, Y, epochs=150, seed=0)
    W, b = new_artists.fit_ridge(X, Y, 1e-6)
    assert ((predict(X) - Y) ** 2).mean() < 0.5 * ((X @ W + b - Y) ** 2).mean()
    assert np.array_equal(predict(X[:5]), new_artists.fit_mlp(X, Y, epochs=150, seed=0)(X[:5]))


def test_scorers_rank_like_plain_arithmetic():
    rng = np.random.default_rng(2)
    U = rng.standard_normal((7, 4)).astype(np.float32)
    U[3] = 0
    V = rng.standard_normal((9, 4)).astype(np.float32)
    s = new_artists.factor_scorer(V, "cpu")(sp.csr_matrix(U)).numpy()
    ok = np.arange(7) != 3
    assert np.allclose(s[ok], (U @ V.T)[ok], atol=1e-5) and np.isneginf(s[3]).all()
    c = new_artists.constant_scorer(np.arange(9), "cpu")(sp.csr_matrix(U)).numpy()
    assert (c == np.arange(9)).all()
    a, b = (new_artists.random_scorer(9, "cpu", seed=3)(sp.csr_matrix(U)) for _ in range(2))
    assert torch.equal(a, b)


def test_scorers_work_with_the_list_builder():
    # Users are rows of factors; candidates are 5 rows belonging to artist columns 2, 4, 6, 6, 8 of 10
    U = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]], np.float32))
    V = np.array([[1, 0], [0.5, 0], [0, 1], [0.9, 0.9], [0, 0.2]], np.float32)
    owner = np.array([2, 4, 6, 6, 8])
    known = sp.csr_matrix(([1.0], ([1], [6])), shape=(2, 10))
    lists = gpu_models.recommend_new_artists(new_artists.factor_scorer(V, "cpu"), U, known, owner, k=3)
    assert lists[0].tolist() == [2, 6, 4]  # artist 6 counts once, by its best row
    assert lists[1][0] == 8 and set(lists[1][1:]) == {2, 4}  # 6 was completed by this user; 2 and 4 tie at zero
    assert np.allclose(new_artists.unit(V)[[0, 3]], [[1, 0], [0.70711, 0.70711]], atol=1e-5)


def test_hash_values_match_the_user_split():
    ids = np.arange(10_000) * 13 + 5
    for share in (0.1, 0.6):
        assert np.array_equal(new_artists.hash_values(ids, 99) < share, fresh.is_final(ids, seed=99, share=share))
