import numpy as np
import polars as pl
import scipy.sparse as sp

from music_discovery import benchmark, data, models


def test_temporal_split_buffer_and_unseen_isolation():
    events, _, _ = data.make_synthetic_yambda(n_users=40, n_items=100, days=90, seed=11)
    val_sp, test_sp = benchmark.standard_splits(events, window_days=14, gap_sec=1800)

    # Strict 30-min buffer before val and test windows
    assert val_sp.train_listens["timestamp"].max() < val_sp.eval_start - 1800
    assert test_sp.train_listens["timestamp"].max() < test_sp.eval_start - 1800
    assert val_sp.eval_end < test_sp.eval_start - 1800

    # Track A (eval_org_new) must have ZERO overlap with train_comp
    assert val_sp.eval_org_new.multiply(val_sp.train_comp).nnz == 0
    assert test_sp.eval_org_new.multiply(test_sp.train_comp).nnz == 0
    assert test_sp.eval_all_new.multiply(test_sp.train_comp).nnz == 0

    # Eval skips must not include items completed in the eval window
    assert test_sp.eval_skips.multiply(test_sp.eval_org_all).nnz == 0


def test_recommend_exact_random_tie_breaking():
    # All-zero scores for 50 items -> must NOT pick items 0..9; must match seeded permutation
    n_items = 50
    users = np.array([0, 1], dtype=np.int32)
    recs = benchmark.recommend(lambda u: np.zeros((len(u), n_items), dtype=np.float32), users, k=10, tie_seed=42)
    expected = np.random.default_rng(42).permutation(n_items)[:10]
    assert np.array_equal(recs[0], expected)
    assert np.array_equal(recs[1], expected)
    assert not np.array_equal(recs[0], np.arange(10))

    # Exclusion masks out items even when they have highest score
    scores = np.arange(n_items, dtype=np.float32)[None, :]
    ex = sp.csr_matrix(([1.0, 1.0], ([0, 0], [49, 48])), shape=(1, n_items))
    r_ex = benchmark.recommend(lambda u: scores, np.array([0]), k=3, exclude=ex)
    assert r_ex[0].tolist() == [47, 46, 45]

    # When fewer than k finite-scored items exist, must NEVER pad with excluded items!
    sparse_scores = np.full((1, 20), -np.inf, dtype=np.float32)
    sparse_scores[0, [2, 5]] = [10.0, 5.0]  # only 2 finite items
    ex_many = sp.csr_matrix((np.ones(8), (np.zeros(8, int), np.arange(10, 18))), shape=(1, 20))
    r_pad = benchmark.recommend(lambda u: sparse_scores, np.array([0]), k=6, exclude=ex_many, tie_seed=0)
    assert r_pad[0, :2].tolist() == [2, 5]
    assert set(r_pad[0].tolist()).isdisjoint(set(range(10, 18)))


def test_per_user_metrics_exact_math():
    # User 0 has targets {2, 5}; recs = [5, 1, 2, 9] -> hits at rank 1 (idx 0) and rank 3 (idx 2)
    # Capped recall@4 = 2 / min(4, 2) = 1.0
    # DCG = 1/log2(2) + 1/log2(4) = 1.0 + 0.5 = 1.5; IDCG(2) = 1/log2(2) + 1/log2(3)
    targets = sp.csr_matrix(([1, 1], ([0, 0], [2, 5])), shape=(2, 10))
    skips_m = sp.csr_matrix(([1], ([0], [9])), shape=(2, 10))
    dis_m = sp.csr_matrix(([1], ([1], [3])), shape=(2, 10))
    recs = np.array([[5, 1, 2, 9], [0, 3, 4, 6]], dtype=np.int32)
    m = benchmark.per_user_metrics(recs, np.array([0, 1]), targets, skips_mat=skips_m, dislikes_mat=dis_m)

    expected_ndcg0 = (1.0 + 0.5) / (1.0 + 1.0 / np.log2(3.0))
    assert abs(m["recall"][0] - 1.0) < 1e-9
    assert abs(m["ndcg"][0] - expected_ndcg0) < 1e-9
    assert m["hit"][0] == 1.0
    assert m["skip_hit"][0] == 1.0
    assert m["dislike_hit"][0] == 0.0
    assert m["dislike_hit"][1] == 0.0  # user 1 has 0 targets -> skipped in loop


def test_sparse_item_knn_matches_dense_cosine_and_masks():
    rng = np.random.default_rng(0)
    X_dense = rng.poisson(0.4, size=(40, 25)).astype(np.float32)
    X_dense[:, 24] = 0.0  # 0 listeners -> must be masked to -inf
    X_dense[:2, 23] = 1.0  # 2 listeners < min_users=5 -> must be masked to -inf
    X_dense[2:, 23] = 0.0
    X = sp.csr_matrix(X_dense)

    knn = models.ItemKNN(k=25, weighting="log", min_users=5, block=8).fit(X)
    scores = knn.score(np.array([0, 1, 2]))
    assert np.isneginf(scores[:, 24]).all()
    assert np.isneginf(scores[:, 23]).all()

    # Exact dense cosine verification on kept items
    W = np.log1p(X_dense[:, knn.items])
    Wn = W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-12)
    S_dense = Wn.T @ Wn
    np.fill_diagonal(S_dense, 0.0)
    expected = W[:3] @ S_dense
    assert np.allclose(scores[:, knn.items], expected, atol=1e-5)


def test_vectorized_cg_als_matches_exact_solve():
    rng = np.random.default_rng(7)
    X = sp.csr_matrix(rng.poisson(0.6, size=(35, 30)).astype(np.float32))
    factors, alpha, reg = 8, 2.0, 5.0

    # Fit with enough CG steps to match exact per-row np.linalg.solve tightly
    als_cg = models.ALS(factors=factors, alpha=alpha, reg=reg, iterations=6, cg_steps=12, min_users=2, seed=3).fit(X)

    # Exact reference solver with identical initialization
    listeners = np.asarray((X > 0).sum(axis=0)).ravel()
    items = np.flatnonzero(listeners >= 2)
    R = models.weight_matrix(X[:, items].tocsr(), "log")
    Rt = R.T.tocsr()
    r2 = np.random.default_rng(3)
    U = (r2.standard_normal((X.shape[0], factors)) * 0.01).astype(np.float32)
    V = (r2.standard_normal((items.size, factors)) * 0.01).astype(np.float32)

    def exact_step(M: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        YtY = Y.T.astype(np.float64) @ Y.astype(np.float64) + reg * np.eye(factors)
        out = np.zeros((M.shape[0], factors), dtype=np.float32)
        for u in range(M.shape[0]):
            lo, hi = M.indptr[u], M.indptr[u + 1]
            if lo == hi:
                continue
            idx, conf = M.indices[lo:hi], 1.0 + alpha * M.data[lo:hi]
            Yu = Y[idx].astype(np.float64)
            A = YtY + (Yu.T * (conf - 1.0)) @ Yu
            b = Yu.T @ conf
            out[u] = np.linalg.solve(A, b)
        return out

    for _ in range(6):
        U = exact_step(R, V)
        V = exact_step(Rt, U)

    s_cg = als_cg.score(np.arange(X.shape[0]))[:, items]
    s_ex = U @ V.T
    assert np.allclose(s_cg, s_ex, atol=1e-3)
