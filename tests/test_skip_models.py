import numpy as np
import polars as pl
import scipy.sparse as sp

from music_discovery import benchmark, data, models, provenance, skip_models


def _make_df(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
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


def test_actr_profile_lazy_matches_formula_and_fixed_shift():
    """Verify exact ACT-R B_ui = ln(sum dt^-0.5) - B_min, positivity, and raw_profile=True (no double log1p)."""
    t_end = 200 * 86400
    ev = _make_df(
        [
            # User 0 completes item 10 twice (1d ago and 7d ago) and item 11 once (199d ago)
            (0, 10, t_end - 1 * 86400, 1, 100, 200, "listen"),
            (0, 10, t_end - 7 * 86400, 1, 100, 200, "listen"),
            (0, 11, t_end - 199 * 86400, 1, 100, 200, "listen"),
            # User 1 completes items 10 and 11 so both pass min_users=2
            (1, 10, t_end - 2 * 86400, 1, 100, 200, "listen"),
            (1, 11, t_end - 2 * 86400, 1, 100, 200, "listen"),
            # Eval event after buffer
            (0, 12, t_end + 3600, 1, 100, 200, "listen"),
        ]
    )
    sp_l = benchmark.make_temporal_split_lazy(ev.lazy(), eval_start=t_end + 1800, eval_end=t_end + 86400, gap_sec=1800)
    actr = skip_models.actr_profile_lazy(ev.lazy(), sp_l, d=0.5, global_t_min=0)

    b_min = float(np.log(float(t_end) ** (-0.5))) - 1e-3
    exp_10 = np.log((1 * 86400) ** (-0.5) + (7 * 86400) ** (-0.5)) - b_min
    exp_11 = np.log((199 * 86400) ** (-0.5)) - b_min

    c10 = int(np.searchsorted(sp_l.item_ids, 10))
    c11 = int(np.searchsorted(sp_l.item_ids, 11))
    assert np.isclose(actr[0, c10], exp_10, rtol=1e-5)
    assert np.isclose(actr[0, c11], exp_11, rtol=1e-5)
    assert actr.data.min() > 0.0

    # Verify ItemKNN(raw_profile=True) uses actr directly without a second log1p
    knn = models.ItemKNN(k=2, weighting="log", min_users=2).fit(sp_l.train_comp)
    s_raw = knn.score_with(actr, np.array([0], dtype=np.int32), raw_profile=True)
    s_manual = (actr[np.array([0])] @ knn.S).toarray()
    assert np.allclose(s_raw[0, knn.items], s_manual[0, knn.items], atol=1e-6)
    s_logged = knn.score_with(actr, np.array([0], dtype=np.int32), raw_profile=False)
    assert not np.allclose(s_raw[0, knn.items], s_logged[0, knn.items], atol=1e-3)


def test_skip_matrices_lazy_buckets_ties_decay_and_wzero():
    """Verify exact dwell bucket edges (4.99, 5.0, 14.99, 15.0), missing/0 lengths, 5s ties, >150d floor, and shards."""
    t_end = 250 * 86400
    t_recent = t_end - 86400  # age = 1d -> dec = 0.5 at hl=1d
    t_old = t_end - 200 * 86400  # age = 200d -> clamped to 1e-30 at hl=1d

    # Exact dwell edges:
    # item 1: rec unseen, dwell = 4.99s -> <5 (tier_low): ratio=1%, len=499 -> 4.99s
    # item 2: rec unseen, dwell = 5.00s -> [5,15) (tier_mid): ratio=5%, len=100 -> 5.00s
    # item 3: rec unseen, dwell = 14.99s -> [5,15) (tier_mid): ratio=1%, len=1499 -> 14.99s
    # item 4: rec unseen, dwell = 15.00s -> >=15 (tier_hi): ratio=15%, len=100 -> 15.00s
    # item 5: org unseen, dwell = 20.00s -> tier_mid: ratio=20%, len=100 -> 20.00s
    # item 6: rec familiar (completed earlier at t_recent - 100), dwell=20s -> tier_low
    # item 7: rec EXACT 5s TIE (completed at exact same timestamp t_recent), dwell=20s -> counts as UNSEEN -> tier_hi!
    # item 8: rec unseen, track_length_seconds = None -> kept in uniform & any_skip_1_49, dropped (0) from disentangled
    # item 9: rec unseen, track_length_seconds = 0    -> kept in uniform & any_skip_1_49, dropped (0) from disentangled
    # item 10: 0% zero-dwell -> only in zero_only (0 in uniform and presets with w_zero=0)
    # item 11: rec unseen, dwell=20s at 200d ago -> survives at floor 1e-30
    rows = [
        (0, 1, t_recent, 0, 1, 499, "listen"),
        (0, 2, t_recent, 0, 5, 100, "listen"),
        (0, 3, t_recent, 0, 1, 1499, "listen"),
        (0, 4, t_recent, 0, 15, 100, "listen"),
        (0, 5, t_recent, 1, 20, 100, "listen"),
        (0, 6, t_recent - 100, 1, 100, 100, "listen"),  # prior completion
        (0, 6, t_recent, 0, 20, 100, "listen"),        # familiar skip (timestamp > first_comp_ts)
        (0, 7, t_recent, 1, 100, 100, "listen"),       # completion at exact same timestamp
        (0, 7, t_recent, 0, 20, 100, "listen"),        # tie -> unseen (tier_hi)
        (0, 8, t_recent, 0, 20, None, "listen"),       # missing length
        (0, 9, t_recent, 0, 20, 0, "listen"),          # zero length
        (0, 10, t_recent, 0, 0, 200, "listen"),        # 0% play
        (0, 11, t_old, 0, 20, 100, "listen"),          # 200d old skip (>149d float32 underflow point)
        # User 1 completion + eval listens so split has multiple users
        (1, 1, t_recent, 1, 100, 200, "listen"),
        (0, 20, t_end + 3600, 1, 100, 200, "listen"),
    ]
    ev = _make_df(rows)
    sp_l = benchmark.make_temporal_split_lazy(ev.lazy(), eval_start=t_end + 1800, eval_end=t_end + 86400, gap_sec=1800)

    mats1, diag1 = skip_models.skip_matrices_lazy(ev.lazy(), sp_l, half_life_days=1.0, n_shards=1)
    mats3, diag3 = skip_models.skip_matrices_lazy(ev.lazy(), sp_l, half_life_days=1.0, n_shards=3)

    # Sharded vs unsharded must be bit-identical
    assert diag1 == diag3
    for k in mats1:
        assert np.array_equal(mats1[k].indptr, mats3[k].indptr)
        assert np.array_equal(mats1[k].indices, mats3[k].indices)
        assert np.array_equal(mats1[k].data, mats3[k].data)

    # Diagnostics check: 10 skips in 1-49% (items 1..9 and 11), 9 recent (>0.01) + 1 old (1e-30), 2 missing/0 len, 1 zero
    assert diag1["n_skip_events_1_49"] == 10.0
    assert diag1["n_missing_len_skips"] == 2.0
    assert diag1["n_zero_events"] == 1.0
    assert np.isclose(diag1["share_skip_weight_gt_001"], 9.0 / 10.0)

    def col(it: int) -> int:
        return int(np.searchsorted(sp_l.item_ids, it))

    # Preset m05_l01: w_hi=1.0, w_mid=0.5, w_low=0.1, w_zero=0.0; dec=0.5 at 1d ago
    M = mats1["m05_l01"]
    assert np.isclose(M[0, col(1)], 0.1 * 0.5)   # 4.99s -> <5 (w_low)
    assert np.isclose(M[0, col(2)], 0.5 * 0.5)   # 5.00s -> [5,15) (w_mid)
    assert np.isclose(M[0, col(3)], 0.5 * 0.5)   # 14.99s -> [5,15) (w_mid)
    assert np.isclose(M[0, col(4)], 1.0 * 0.5)   # 15.00s -> >=15 (w_hi)
    assert np.isclose(M[0, col(5)], 0.5 * 0.5)   # org >=15 -> w_mid
    assert np.isclose(M[0, col(6)], 0.1 * 0.5)   # familiar -> w_low
    assert np.isclose(M[0, col(7)], 1.0 * 0.5)   # 5s tie -> unseen -> w_hi
    assert M[0, col(8)] == 0.0                   # None length dropped from disentangled
    assert M[0, col(9)] == 0.0                   # 0 length dropped from disentangled
    assert M[0, col(10)] == 0.0                  # 0% play excluded when w_zero=0
    assert M[0, col(11)] > 0.0 and M[0, col(11)] <= 1e-29  # 200d old survives floor

    # Uniform keeps missing/0 length (items 8 & 9) and excludes 0% (item 10)
    U = mats1["uniform"]
    assert np.isclose(U[0, col(8)], 0.5)
    assert np.isclose(U[0, col(9)], 0.5)
    assert U[0, col(10)] == 0.0
    assert mats1["any_skip_1_49"][0, col(8)] == 1.0
    assert mats1["any_skip_1_49"][0, col(9)] == 1.0
    assert mats1["any_skip_1_49"][0, col(10)] == 0.0

    # Zero ablation: w_zero = max(w_low, 0.1) even when w_low=0.0 (m05_l00)
    cfg = skip_models.STANDARD_PRESETS["m05_l00"]
    w_z = max(cfg.w_low, 0.1)
    M_z = (mats1["m05_l00"] + np.float32(w_z) * mats1["zero_only"]).tocsr()
    assert np.isclose(M_z[0, col(10)], 0.1 * 0.5)


def test_recommend_sparse_signed_matches_dense_scores_and_nontied_topk():
    """Verify sparse signed ItemKNN (with log1p on W_skip) matches dense scores and fills negative-scored items before unmodelled."""
    rng = np.random.default_rng(77)
    n_u, n_i = 35, 30
    X = sp.csr_matrix(rng.poisson(0.5, size=(n_u, n_i)).astype(np.float32)).tolil()
    X[:, 24:] = 0.0  # items 24..29 are unmodelled (< min_users)
    X[0, :24] = 0.0  # user 0 has 0 positives -> only negative-scored modelled items!
    X[1, :18] = 1.0  # user 1 excludes exactly 18 of 24 modelled items; remaining 6 modelled all pushed negative!
    X[1, 18:] = 0.0
    X = X.tocsr()

    X_skip = sp.csr_matrix(rng.poisson(0.4, size=(n_u, n_i)).astype(np.float32)).tolil()
    X_skip[0, :24] = 2.0  # drives user 0's modelled scores strictly negative
    X_skip[1, :24] = 5.0  # drives user 1's remaining 6 modelled items strictly negative
    X_skip = X_skip.tocsr()

    knn = models.ItemKNN(k=12, weighting="log", min_users=2, block=10).fit(X)
    beta = 0.8
    users = np.arange(n_u, dtype=np.int32)

    # Dense reference using exact same log1p weighting on both W_pos and W_neg
    W_pos = models.weight_matrix(X, "log")
    W_neg = models.weight_matrix(X_skip, "log")
    dense_scores = knn._mask(((W_pos - np.float32(beta) * W_neg)[users] @ knn.S).toarray())
    sparse_scores = knn._mask(((W_pos[users] @ knn.S) - np.float32(beta) * (W_neg[users] @ knn.S)).toarray())

    # Score agreement within float32 summation tolerance
    assert np.allclose(dense_scores[:, knn.items], sparse_scores[:, knn.items], atol=1e-5)

    recs_dense = benchmark.recommend(lambda u: dense_scores[u], users, k=8, exclude=X, tie_seed=5, batch=16)
    recs_sparse = knn.recommend_sparse_signed(
        users, k=8, pos_profile=X, neg_profile=X_skip, beta=beta, exclude=X, tie_seed=5, batch=16
    )

    # For every user, check exact match where there are no float32 near-ties (<1e-5) at boundary
    for r in range(n_u):
        d_sc = dense_scores[r, recs_dense[r]]
        s_sc = dense_scores[r, recs_sparse[r]]
        assert np.allclose(d_sc, s_sc, atol=1e-5, equal_nan=True)
        fin = np.isfinite(d_sc)
        if fin.all() and np.all(np.abs(np.diff(d_sc)) > 1e-4):
            assert np.array_equal(recs_dense[r], recs_sparse[r])

    # Explicitly assert user 1 reached negative-scored modelled items BEFORE unmodelled items (24..29)
    u1_recs = recs_sparse[1]
    u1_scores = sparse_scores[1, u1_recs]
    assert (u1_scores[:6] < 0.0).all() and np.isfinite(u1_scores[:6]).all()  # 6 negative modelled items first
    assert np.all(~np.isfinite(u1_scores[6:]))  # remaining 2 slots filled from unmodelled items


def test_track_a_pools_lazy_and_d2_offsets_exact():
    """Verify causal Pool 1/2/3 & C1 partition matches provenance.py, Pool 3 unioning works, Pool 2 is NOT unioned, and sd_u fallback works."""
    ev, am, _ = data.make_synthetic_yambda(n_users=30, n_items=80, n_artists=15, days=90, seed=11)
    _, sp_l = benchmark.standard_splits_lazy(ev.lazy(), window_days=14, gap_sec=1800)
    eval_u = sp_l.users_org_new
    pools = skip_models.track_a_pools_lazy(ev.lazy(), am.lazy(), sp_l, eval_u)

    # Disjoint partition must equal eval_org_new[eval_u] identically
    sub_all = sp_l.eval_org_new[eval_u]
    p_sum = (pools.eval_pool1 + pools.eval_pool2 + pools.eval_pool3)[eval_u]
    c_sum = (pools.eval_clean + pools.eval_rec_seeded)[eval_u]
    assert (sub_all - p_sum).nnz == 0
    assert (sub_all - c_sum).nnz == 0
    assert pools.eval_pool1.multiply(pools.eval_pool2).nnz == 0
    assert pools.eval_pool1.multiply(pools.eval_pool3).nnz == 0
    assert pools.eval_pool2.multiply(pools.eval_pool3).nnz == 0
    assert pools.eval_clean.multiply(pools.eval_rec_seeded).nnz == 0

    # Match provenance.audit_track_a_provenance pooled shares exactly
    prov_df = provenance.audit_track_a_provenance(ev, am, sp_l, n_boot=50)
    prov_map = dict(zip(prov_df["metric"].to_list(), prov_df["pooled_share"].to_list()))
    tot = float(sub_all.nnz)
    assert np.isclose(pools.eval_pool1.nnz / tot, prov_map["pool1_new_artist"])
    assert np.isclose(pools.eval_pool2.nnz / tot, prov_map["pool2_known_artist_new_track"])
    assert np.isclose(pools.eval_pool3.nnz / tot, prov_map["pool3_heard_track"])
    assert np.isclose(pools.eval_rec_seeded.nnz / tot, prov_map["rec_seeded_track_or_artist"])

    # Verify (delta2=0, delta3=0) matches un-offset recommend_sparse_signed identically
    knn = models.ItemKNN(k=20, min_users=2).fit(sp_l.train_comp)
    cands = skip_models.extract_itemknn_candidates(
        knn, eval_u, pos_profile=sp_l.train_comp, pools=pools, exclude=sp_l.train_comp, top_c=40, tie_seed=3
    )
    recs_d0 = skip_models.rerank_with_d2_offsets(cands, delta2=0.0, delta3=0.0, k=10, tie_seed=3)
    recs_base = knn.recommend_sparse(eval_u, k=10, profile=sp_l.train_comp, exclude=sp_l.train_comp, tie_seed=3)
    assert np.array_equal(recs_d0, recs_base)
    assert 0.0 <= skip_models.candidate_recall_ceiling(cands, sp_l.eval_org_new) <= 1.0

    # Dedicated check: Pool 3 zero-scored modelled track IS unioned & promoted by delta3 > 0;
    # Pool 2 zero-scored track outside top_c is NOT unioned; sd_u == 0 falls back to 1.0.
    X_tiny = sp.csr_matrix(
        np.array(
            [
                [1, 1, 0, 0, 0, 0],  # u0: likes 0,1; item 4 is Pool 3 (heard), item 5 is Pool 2 (same artist as 0)
                [1, 1, 1, 1, 0, 0],  # u1: co-listens 0,1 with 2,3 -> u0 scores >0 for 2,3 and 0.0 for 4,5
                [0, 0, 1, 1, 1, 1],  # u2: makes 4,5 pass min_users=2
                [0, 0, 0, 0, 1, 1],  # u3: makes 4,5 pass min_users=2
            ],
            dtype=np.float32,
        )
    )
    knn_t = models.ItemKNN(k=5, weighting="binary", min_users=2).fit(X_tiny)
    heard_t = sp.csr_matrix(([1.0], ([0], [4])), shape=(4, 6), dtype=np.float32)  # item 4 is Pool 3 for u0
    known_art_t = sp.csr_matrix(([1.0], ([0], [0])), shape=(4, 2), dtype=np.float32)  # u0 knows artist 0
    item_art_t = np.array([0, 1, 1, 1, 1, 0], dtype=np.int32)  # item 5 is by artist 0 (Pool 2)
    empty = sp.csr_matrix((4, 6), dtype=np.float32)
    pools_t = skip_models.PoolContext(
        user_heard_tracks=heard_t,
        user_known_artists=known_art_t,
        item_artist=item_art_t,
        n_artists=2,
        eval_pool1=empty,
        eval_pool2=empty,
        eval_pool3=empty,
        eval_clean=empty,
        eval_rec_seeded=empty,
        users_pool1=np.empty(0, dtype=np.int32),
        users_pool2=np.empty(0, dtype=np.int32),
        users_pool3=np.empty(0, dtype=np.int32),
        users_clean=np.empty(0, dtype=np.int32),
        users_rec_seeded=np.empty(0, dtype=np.int32),
    )
    # top_c=2 picks ONLY items {2, 3} for u0; Pool 3 item 4 MUST be unioned in, Pool 2 item 5 MUST NOT be unioned in
    cands_t = skip_models.extract_itemknn_candidates(
        knn_t, np.array([0], dtype=np.int32), pos_profile=X_tiny, pools=pools_t, exclude=X_tiny, top_c=2, tie_seed=0
    )
    u0_items = set(cands_t.items.tolist())
    assert 4 in u0_items and 5 not in u0_items
    # With delta3=+5.0, item 4 jumps to rank 1!
    recs_boost = skip_models.rerank_with_d2_offsets(cands_t, delta2=5.0, delta3=5.0, k=2, tie_seed=0)
    assert recs_boost[0, 0] == 4

    # sd_u fallback to 1.0 when all candidate scores are identical (user with empty profile)
    X_zero = X_tiny.tolil()
    X_zero[0, :] = 0.0
    cands_z = skip_models.extract_itemknn_candidates(
        knn_t, np.array([0], dtype=np.int32), pos_profile=X_zero.tocsr(), pools=pools_t, exclude=None, top_c=2, tie_seed=0
    )
    assert np.isclose(cands_z.sd_u[0], 1.0)


def test_exposure_conditioned_skip_metrics_exact():
    """Verify exposure-conditioned skip rate, overlap rate, and NaN when 0 recommended items were exposed."""
    recs = np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32)
    users = np.array([0, 1, 2], dtype=np.int32)
    # u0: item 0 completed, item 1 skipped -> n_played=2, overlap=0.5, cond_skip=0.5
    # u1: item 2 skipped only -> n_played=1, overlap=0.25, cond_skip=1.0
    # u2: neither completed nor skipped -> n_played=0, overlap=0.0, cond_skip=NaN
    comp = sp.csr_matrix(([1.0], ([0], [0])), shape=(3, 5), dtype=np.float32)
    skips = sp.csr_matrix(([1.0, 1.0], ([0, 1], [1, 2])), shape=(3, 5), dtype=np.float32)

    m = benchmark.exposure_conditioned_skip_metrics(recs, users, comp, skips)
    assert np.allclose(m["overlap_rate"], [0.5, 0.25, 0.0])
    assert np.allclose(m["n_played"], [2.0, 1.0, 0.0])
    assert np.allclose(m["n_skipped"], [1.0, 1.0, 0.0])
    assert np.isclose(m["cond_skip_rate"][0], 0.5)
    assert np.isclose(m["cond_skip_rate"][1], 1.0)
    assert np.isnan(m["cond_skip_rate"][2])


def test_extract_itemknn_candidates_pool3_scores_match_dense_exactly():
    """Regression test for SciPy unsorted CSR product indices: every unioned Pool 3 score must match dense (W_pos - beta*W_neg) @ S."""
    ev, am, _ = data.make_synthetic_yambda(n_users=50, n_items=120, n_artists=20, days=90, seed=29)
    _, sp_l = benchmark.standard_splits_lazy(ev.lazy(), window_days=14, gap_sec=1800)
    eval_u = sp_l.users_org_new

    pools1 = skip_models.track_a_pools_lazy(ev.lazy(), am.lazy(), sp_l, eval_u, n_shards=1)
    pools4 = skip_models.track_a_pools_lazy(ev.lazy(), am.lazy(), sp_l, eval_u, n_shards=4)
    # Sharded vs unsharded track_a_pools_lazy must match identically
    assert (pools1.user_heard_tracks - pools4.user_heard_tracks).nnz == 0
    assert (pools1.user_known_artists - pools4.user_known_artists).nnz == 0
    assert (pools1.eval_pool1 - pools4.eval_pool1).nnz == 0
    assert (pools1.eval_pool2 - pools4.eval_pool2).nnz == 0
    assert (pools1.eval_pool3 - pools4.eval_pool3).nnz == 0
    assert (pools1.eval_clean - pools4.eval_clean).nnz == 0
    assert (pools1.eval_rec_seeded - pools4.eval_rec_seeded).nnz == 0

    mats, _ = skip_models.skip_matrices_lazy(ev.lazy(), sp_l, half_life_days=7.0, n_shards=2)
    knn = models.ItemKNN(k=25, weighting="log", min_users=2).fit(sp_l.train_comp)

    beta = 0.5
    cands = skip_models.extract_itemknn_candidates(
        knn,
        eval_u,
        pos_profile=sp_l.train_comp,
        pools=pools4,
        neg_profile=mats["uniform"],
        beta=beta,
        exclude=sp_l.train_comp,
        top_c=10,  # small top_c forces many non-zero (positive & negative) Pool 3 tracks to be unioned via searchsorted
        tie_seed=7,
    )

    # Dense ground-truth signed scores (W_pos - beta * W_neg) @ S
    W_pos = models.weight_matrix(sp_l.train_comp, "log")
    W_neg = models.weight_matrix(mats["uniform"], "log")
    dense_ref = ((W_pos[eval_u] - np.float32(beta) * W_neg[eval_u]) @ knn.S).toarray()

    n_unioned_nonzero_p3 = 0
    n_unioned_neg_p3 = 0
    for idx in range(eval_u.size):
        lo, hi = int(cands.indptr[idx]), int(cands.indptr[idx + 1])
        c_it = cands.items[lo:hi]
        c_sc = cands.scores[lo:hi]
        c_pl = cands.pool_id[lo:hi]
        ref_sc = dense_ref[idx, c_it]
        assert np.allclose(c_sc, ref_sc, atol=1e-5), f"User {idx} mismatch: max diff {np.max(np.abs(c_sc - ref_sc))}"
        # Count Pool 3 items unioned beyond top_c=10 that carry genuinely non-zero / negative scores
        if hi - lo > 10:
            extra_sc = c_sc[10:]
            extra_pl = c_pl[10:]
            assert (extra_pl == 3).all()
            n_unioned_nonzero_p3 += int((np.abs(extra_sc) > 1e-4).sum())
            n_unioned_neg_p3 += int((extra_sc < -1e-4).sum())

    # Confirm the regression test actually exercised non-zero & negative unioned Pool 3 tracks!
    assert n_unioned_nonzero_p3 > 20
    assert n_unioned_neg_p3 > 5
