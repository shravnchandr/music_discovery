import numpy as np
import scipy.sparse as sp

from music_discovery import benchmark, data, gpu_models, models


def test_torch_als_matches_cpu_als_identically():
    """Required guardrail: verify PyTorch ALS matches CPU models.ALS with identical init."""
    rng = np.random.default_rng(12)
    X = sp.csr_matrix(rng.poisson(0.5, size=(45, 35)).astype(np.float32))
    # Ensure one empty user row to verify zero-row handling matches
    X = X.tolil()
    X[0, :] = 0.0
    X = X.tocsr()

    cpu = models.ALS(factors=16, alpha=3.0, reg=10.0, iterations=8, cg_steps=6, min_users=2, seed=5).fit(X)
    gpu = gpu_models.TorchALS(
        factors=16, alpha=3.0, reg=10.0, iterations=8, cg_steps=6, min_users=2, seed=5, device="cpu"
    ).fit(X)

    assert np.array_equal(cpu.items, gpu.items)
    assert np.allclose(cpu.user_factors, gpu.user_factors, atol=1e-4)
    assert np.allclose(cpu.item_factors, gpu.item_factors, atol=1e-4)
    s_cpu = cpu.score(np.arange(X.shape[0]))[:, cpu.items]
    s_gpu = gpu.score(np.arange(X.shape[0]))[:, gpu.items]
    assert np.allclose(s_cpu, s_gpu, atol=1e-4)


def test_torch_wrmf_nr_matches_exact_per_row_solve():
    """Verify WRMF-NR (p=0, c = 1 + w_neg on skipped items) matches exact per-row np.linalg.solve."""
    rng = np.random.default_rng(9)
    X_pos = sp.csr_matrix(rng.poisson(0.5, size=(30, 24)).astype(np.float32))
    X_neg = sp.csr_matrix((rng.random((30, 24)) < 0.25).astype(np.float32) * 2.5)

    factors, alpha, reg = 8, 2.0, 5.0
    m = gpu_models.TorchALS(
        factors=factors, alpha=alpha, reg=reg, iterations=6, cg_steps=16, min_users=2, seed=2, device="cpu"
    ).fit(X_pos, X_neg=X_neg)

    # Exact per-row solve reference on the exact same combined weights
    W_tot, W_rhs = gpu_models._build_combined_weights(X_pos, X_neg, alpha, "log", m.items)
    Wt_tot, Wt_rhs = W_tot.T.tocsr(), W_rhs.T.tocsr()

    r2 = np.random.default_rng(2)
    U = (r2.standard_normal((X_pos.shape[0], factors)) * 0.01).astype(np.float32)
    V = (r2.standard_normal((m.items.size, factors)) * 0.01).astype(np.float32)

    def exact_wrmf_step(M_tot: sp.csr_matrix, M_rhs: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        YtY = Y.T.astype(np.float64) @ Y.astype(np.float64) + reg * np.eye(factors)
        out = np.zeros((M_tot.shape[0], factors), dtype=np.float32)
        for u in range(M_tot.shape[0]):
            lo, hi = M_tot.indptr[u], M_tot.indptr[u + 1]
            if lo == hi:
                continue
            idx, w = M_tot.indices[lo:hi], M_tot.data[lo:hi].astype(np.float64)
            Yu = Y[idx].astype(np.float64)
            A = YtY + (Yu.T * w) @ Yu
            rlo, rhi = M_rhs.indptr[u], M_rhs.indptr[u + 1]
            if rlo < rhi:
                b = Y[M_rhs.indices[rlo:rhi]].astype(np.float64).T @ M_rhs.data[rlo:rhi].astype(np.float64)
            else:
                b = np.zeros(factors, dtype=np.float64)
            out[u] = np.linalg.solve(A, b)
        return out

    for _ in range(6):
        U = exact_wrmf_step(W_tot, W_rhs, V)
        V = exact_wrmf_step(Wt_tot, Wt_rhs, U)

    assert np.allclose(m.user_factors, U, atol=1e-3)
    assert np.allclose(m.item_factors, V, atol=1e-3)


def test_recommend_gpu_matches_cpu_recommend_incl_zero_user():
    rng = np.random.default_rng(4)
    X = sp.csr_matrix(rng.poisson(0.4, size=(30, 40)).astype(np.float32)).tolil()
    X[0, :] = 0.0  # zero-factor user
    X = X.tocsr()

    m = gpu_models.TorchALS(factors=8, alpha=2.0, reg=5.0, iterations=5, cg_steps=6, min_users=2, seed=1, device="cpu").fit(X)
    users = np.arange(30, dtype=np.int32)
    r_cpu = benchmark.recommend(m.score, users, k=10, exclude=X, tie_seed=7, batch=8)
    r_gpu = m.recommend_gpu(users, k=10, exclude=X, tie_seed=7, batch=8)
    assert np.array_equal(r_cpu, r_gpu)


def test_lazy_split_matches_eager_split_identically():
    events, _, _ = data.make_synthetic_yambda(n_users=40, n_items=100, days=90, seed=19)
    val_e, test_e = benchmark.standard_splits(events, window_days=14, gap_sec=1800)
    val_l, test_l = benchmark.standard_splits_lazy(events.lazy(), window_days=14, gap_sec=1800)

    for se, sl in ((val_e, val_l), (test_e, test_l)):
        assert np.array_equal(se.user_ids, sl.user_ids)
        assert np.array_equal(se.item_ids, sl.item_ids)
        assert (se.train_comp - sl.train_comp).nnz == 0
        assert (se.eval_org_new - sl.eval_org_new).nnz == 0
        assert (se.eval_all_new - sl.eval_all_new).nnz == 0
        assert (se.eval_org_all - sl.eval_org_all).nnz == 0
        assert (se.eval_skips - sl.eval_skips).nnz == 0
        assert (se.eval_dislikes - sl.eval_dislikes).nnz == 0
        assert np.array_equal(se.users_org_new, sl.users_org_new)

    # Decayed profile lazy == eager
    dp_e = benchmark.decayed_profile(test_e.train_listens, test_e.train_end, test_e.train_comp.shape, 7.0)
    dp_l = benchmark.decayed_profile_lazy(events.lazy(), test_l, 7.0)
    assert np.allclose(dp_e.toarray(), dp_l.toarray(), atol=1e-5)

    # Recent window lazy == eager
    rw_e = benchmark.recent_window_matrix(test_e.train_listens, test_e.train_end, test_e.train_comp.shape, 28)
    rw_l = benchmark.recent_window_matrix_lazy(events.lazy(), test_l, 28)
    assert (rw_e - rw_l).nnz == 0


def test_itemknn_recommend_sparse_and_pop_fast_match_dense_recommend():
    rng = np.random.default_rng(21)
    X = sp.csr_matrix(rng.poisson(0.35, size=(40, 50)).astype(np.float32)).tolil()
    X[:, 42:] = 0.0  # make last 8 items unmodelled (< min_users)
    X[0, :] = 0.0  # empty-profile user -> exercises tie-order fill among modelled items
    X[1, :38] = 1.0  # only 4 modelled + 8 unmodelled = 12 non-excluded items -> exercises unmodelled fallback for k=10
    X[1, 38:] = 0.0
    X = X.tocsr()
    prof = sp.csr_matrix(rng.poisson(0.25, size=(40, 50)).astype(np.float32)).tolil()
    prof[0, :] = 0.0
    prof = prof.tocsr()

    users = np.arange(40, dtype=np.int32)
    knn = models.ItemKNN(k=15, min_users=2, block=16).fit(X)
    r_dense = benchmark.recommend(knn.score, users, k=10, exclude=X, tie_seed=11, batch=12)
    r_sparse = knn.recommend_sparse(users, k=10, exclude=X, tie_seed=11, batch=12)
    assert np.array_equal(r_dense, r_sparse)

    r_prof_dense = benchmark.recommend(lambda u: knn.score_with(prof, u), users, k=10, exclude=X, tie_seed=13, batch=12)
    r_prof_sparse = knn.recommend_sparse(users, k=10, profile=prof, exclude=X, tie_seed=13, batch=12)
    assert np.array_equal(r_prof_dense, r_prof_sparse)

    pop = models.Popularity(by="users").fit(X)
    p_dense = benchmark.recommend(pop.score, users, k=10, exclude=X, tie_seed=17, batch=12)
    p_fast = pop.recommend_fast(users, k=10, exclude=X, tie_seed=17)
    assert np.array_equal(p_dense, p_fast)


def test_filter_eval_users_excludes_original_uids():
    events, _, _ = data.make_synthetic_yambda(n_users=25, n_items=60, days=70, seed=5)
    _, test_sp = benchmark.standard_splits_lazy(events.lazy(), window_days=14, gap_sec=1800)
    eval_u = test_sp.users_org_new
    assert eval_u.size > 4
    ex_uids = test_sp.user_ids[eval_u[:3]]
    kept = benchmark.filter_eval_users(test_sp, eval_u, ex_uids)
    assert kept.size == eval_u.size - 3
    assert np.array_equal(kept, eval_u[3:])
    assert not np.isin(test_sp.user_ids[kept], ex_uids).any()


def test_itemknn_exact_tie_breaking_is_deterministic():
    """Verify exact cosine ties at the k-th boundary break deterministically by item index for a fixed input order."""
    # Item 0 shares 2 users with item 1 (sim=1.0) and 1 user with items 2..7 (each has 2 users -> tied at sim=0.5)
    rows = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2]
    cols = [0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7]
    X = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(4, 8))

    knn_b2 = models.ItemKNN(k=3, weighting="binary", min_users=2, block=2).fit(X)
    knn_b8 = models.ItemKNN(k=3, weighting="binary", min_users=2, block=8).fit(X)
    # Row 0 must pick item 1 (sim=1.0) plus the two smallest-indexed tied neighbours: items 2 and 3
    assert np.array_equal(knn_b2.S[0].indices, np.array([1, 2, 3], dtype=np.int32))

    # Different block sizes on the same input order must produce bit-identical sparse similarity matrices
    assert np.array_equal(knn_b2.S.indptr, knn_b8.S.indptr)
    assert np.array_equal(knn_b2.S.indices, knn_b8.S.indices)
    assert np.array_equal(knn_b2.S.data, knn_b8.S.data)


def test_torch_als_chunking_invariance():
    """Verify GPU-resident edge chunking (chunk_nnz=17 vs 10_000) is invariant for ALS and WRMF-NR."""
    rng = np.random.default_rng(31)
    X_pos = sp.csr_matrix(rng.poisson(0.5, size=(32, 26)).astype(np.float32))
    X_neg = sp.csr_matrix((rng.random((32, 26)) < 0.25).astype(np.float32) * 1.5)

    for neg in (None, X_neg):
        m_big = gpu_models.TorchALS(
            factors=10, alpha=4.0, reg=10.0, iterations=6, cg_steps=5, min_users=2, seed=3, chunk_nnz=10_000, device="cpu"
        ).fit(X_pos, X_neg=neg)
        m_small = gpu_models.TorchALS(
            factors=10, alpha=4.0, reg=10.0, iterations=6, cg_steps=5, min_users=2, seed=3, chunk_nnz=17, device="cpu"
        ).fit(X_pos, X_neg=neg)
        assert np.allclose(m_big.user_factors, m_small.user_factors, atol=1e-5)
        assert np.allclose(m_big.item_factors, m_small.item_factors, atol=1e-5)


def test_itemknn_multiprocess_bit_identical():
    """Verify spawn+memmap multiprocess ItemKNN (n_jobs=2) is bit-identical to serial (n_jobs=1) even with exact ties."""
    rows = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2]
    cols = [0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7]
    X = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(4, 8))

    knn_s = models.ItemKNN(k=3, weighting="binary", min_users=2, block=2, n_jobs=1).fit(X)
    knn_p = models.ItemKNN(k=3, weighting="binary", min_users=2, block=2, n_jobs=2).fit(X)
    assert np.array_equal(knn_s.S.indptr, knn_p.S.indptr)
    assert np.array_equal(knn_s.S.indices, knn_p.S.indices)
    assert np.array_equal(knn_s.S.data, knn_p.S.data)


def test_decayed_profile_1d_preserves_old_plays_and_als_items():
    """Plays older than 150 days at hl=1d must not underflow to 0 or drop items from TorchALS."""
    import polars as pl

    # Item 99 is played ONLY 200 days before train_end (> 149d float32 underflow point for hl=1d)
    t_end = 250 * 86400
    rows = []
    # Users 0, 1, 2 play item 99 at day 50 (age = 200 days before train_end)
    for u in (0, 1, 2):
        rows.append((u, 99, 50 * 86400, 1, 100, 180, "listen"))
    # Users 0, 1, 2 also play recent items 10, 11 near train_end, plus an eval listen after train_end
    for u in (0, 1, 2):
        rows.append((u, 10, t_end - 86400, 1, 100, 180, "listen"))
        rows.append((u, 11, t_end - 2 * 86400, 1, 100, 180, "listen"))
        rows.append((u, 12, t_end + 3600, 1, 100, 180, "listen"))

    ev = pl.DataFrame(
        rows,
        schema={
            "uid": pl.UInt32,
            "item_id": pl.UInt32,
            "timestamp": pl.UInt32,
            "is_organic": pl.UInt8,
            "played_ratio_pct": pl.UInt16,
            "track_length_seconds": pl.UInt32,
            "event_type": pl.Utf8,
        },
        orient="row",
    )

    sp_e = benchmark.make_temporal_split(ev, eval_start=t_end + 1800, eval_end=t_end + 86400, gap_sec=1800, name="val")
    sp_l = benchmark.make_temporal_split_lazy(ev.lazy(), eval_start=t_end + 1800, eval_end=t_end + 86400, gap_sec=1800, name="val")

    dp_e = benchmark.decayed_profile(sp_e.train_listens, sp_e.train_end, sp_e.train_comp.shape, half_life_days=1.0)
    dp_l = benchmark.decayed_profile_lazy(ev.lazy(), sp_l, half_life_days=1.0)

    # Exact sparsity must match undecayed train_comp (old 200d plays survive at floor weight)
    assert dp_e.nnz == sp_e.train_comp.nnz
    assert dp_l.nnz == sp_l.train_comp.nnz
    assert np.allclose(dp_e.toarray(), dp_l.toarray(), atol=0.0, rtol=1e-6)

    col_99 = int(np.searchsorted(sp_l.item_ids, 99))
    for u in (0, 1, 2):
        val = float(dp_l[u, col_99])
        assert val > 0.0 and val <= 1e-29

    # TorchALS modelled item set and observed positive count must match undecayed train_comp identically
    als_none = gpu_models.TorchALS(factors=4, alpha=5.0, reg=10.0, iterations=3, min_users=2, seed=0, device="cpu").fit(sp_l.train_comp)
    als_1d = gpu_models.TorchALS(factors=4, alpha=5.0, reg=10.0, iterations=3, min_users=2, seed=0, device="cpu").fit(dp_l)
    assert np.array_equal(als_none.items, als_1d.items)
    assert col_99 in als_1d.items

    # Verify W_pos in _build_combined_weights preserves the 200d entries (p_ui = 1, near-zero extra confidence)
    w_tot, w_rhs = gpu_models._build_combined_weights(dp_l, None, 5.0, "log", als_1d.items)
    assert w_tot.nnz == sp_l.train_comp[:, als_1d.items].nnz
    assert w_rhs.nnz == sp_l.train_comp[:, als_1d.items].nnz
