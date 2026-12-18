"""Scalable from-scratch collaborative baselines for Yambda-50M (~10k users x ~877k items).

Every model shares a simple `fit(X)` / `score(users)` interface where `X` is a CSR matrix
of completed play counts (users x items) and `score(users)` returns float32 scores of shape
`(len(users), n_items)` (with unmodelled items masked to `-inf`).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def _fit_knn_block_sparse(
    Wt: sp.csr_matrix, W_norm: sp.csc_matrix, start: int, stop: int, k_eff: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute top-k positive cosine neighbours for modelled items `[start, stop)` without densifying."""
    B = (Wt[start:stop] @ W_norm).tocsr()
    indptr = B.indptr
    indices = B.indices
    data = B.data
    r_out: list[np.ndarray] = []
    c_out: list[np.ndarray] = []
    v_out: list[np.ndarray] = []
    for local_r in range(stop - start):
        lo, hi = indptr[local_r], indptr[local_r + 1]
        if lo == hi:
            continue
        cols = indices[lo:hi]
        vals = data[lo:hi]
        self_col = start + local_r
        mask = (cols != self_col) & (vals > 0.0)
        if not mask.any():
            continue
        cols = cols[mask]
        vals = vals[mask]
        if vals.size > k_eff:
            # Exact deterministic tie-breaking by smallest item column index at the k-th boundary
            thr = -np.partition(-vals, k_eff - 1)[k_eff - 1]
            above_idx = np.flatnonzero(vals > thr)
            need = k_eff - above_idx.size
            if need > 0:
                tied_idx = np.flatnonzero(vals == thr)
                if tied_idx.size > need:
                    pick = np.argpartition(cols[tied_idx], need - 1)[:need]
                    tied_idx = tied_idx[pick]
                chosen_idx = np.concatenate([above_idx, tied_idx])
            else:
                chosen_idx = above_idx[:k_eff]
            cols = cols[chosen_idx]
            vals = vals[chosen_idx]
        r_out.append(np.full(cols.size, self_col, dtype=np.int32))
        c_out.append(cols.astype(np.int32, copy=False))
        v_out.append(vals.astype(np.float32, copy=False))
    if not r_out:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    return np.concatenate(r_out), np.concatenate(c_out), np.concatenate(v_out)


def _run_knn_shard_cli() -> None:
    """Clean subprocess worker for ItemKNN(n_jobs > 1): avoids fork deadlocks and spawn __main__ issues."""
    td, shard_idx, r_start, r_stop, block, k_eff, n_u, m = (
        Path(sys.argv[1]),
        int(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
        int(sys.argv[6]),
        int(sys.argv[7]),
        int(sys.argv[8]),
    )
    Wt = sp.csr_matrix(
        (
            np.load(td / "wt_d.npy", mmap_mode="r"),
            np.load(td / "wt_i.npy", mmap_mode="r"),
            np.load(td / "wt_p.npy", mmap_mode="r"),
        ),
        shape=(m, n_u),
        copy=False,
    )
    W_norm = sp.csc_matrix(
        (
            np.load(td / "wn_d.npy", mmap_mode="r"),
            np.load(td / "wn_i.npy", mmap_mode="r"),
            np.load(td / "wn_p.npy", mmap_mode="r"),
        ),
        shape=(n_u, m),
        copy=False,
    )
    rs, cs, vs = [], [], []
    for s in range(r_start, r_stop, block):
        e = min(s + block, r_stop)
        rb, cb, vb = _fit_knn_block_sparse(Wt, W_norm, s, e, k_eff)
        if rb.size:
            rs.append(rb)
            cs.append(cb)
            vs.append(vb)
    r_out = np.concatenate(rs) if rs else np.empty(0, dtype=np.int32)
    c_out = np.concatenate(cs) if cs else np.empty(0, dtype=np.int32)
    v_out = np.concatenate(vs) if vs else np.empty(0, dtype=np.float32)
    np.savez(td / f"shard_{shard_idx}.npz", r=r_out, c=c_out, v=v_out)


def weight_matrix(X: sp.csr_matrix, how: str = "log") -> sp.csr_matrix:
    W = X.astype(np.float32, copy=True)
    if how == "log":
        W.data = np.log1p(W.data)
    elif how == "binary":
        W.data[:] = 1.0
    elif how != "count":
        raise ValueError(f"Unknown weighting: {how}")
    return W


class Random:
    """Uniform random scores (floor baseline)."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X: sp.csr_matrix) -> "Random":
        self.n_items = X.shape[1]
        self.rng = np.random.default_rng(self.seed)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.rng.random((len(users), self.n_items), dtype=np.float32)


class Popularity:
    """Non-personalized popularity baseline by distinct listeners (`by='users'`) or plays (`by='plays'`)."""

    def __init__(self, by: str = "users"):
        assert by in ("users", "plays")
        self.by = by

    def fit(self, X: sp.csr_matrix) -> "Popularity":
        counts = (X > 0).sum(axis=0) if self.by == "users" else X.sum(axis=0)
        self.pop = np.asarray(counts, dtype=np.float32).ravel()
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.pop, (len(users), len(self.pop)))

    def recommend_fast(
        self,
        users: np.ndarray,
        k: int = 20,
        *,
        exclude: sp.csr_matrix | None = None,
        tie_seed: int = 0,
    ) -> np.ndarray:
        """Exact fast top-k popularity recommendations avoiding dense `(batch, n_items)` arrays on 500M."""
        users = np.asarray(users, dtype=np.int32)
        n_items = len(self.pop)
        rng = np.random.default_rng(tie_seed)
        tie_order = rng.permutation(n_items).astype(np.int32)
        tie_rank = np.empty(n_items, dtype=np.int32)
        tie_rank[tie_order] = np.arange(n_items, dtype=np.int32)

        ranked = np.lexsort((tie_rank, -self.pop)).astype(np.int32)
        out = np.empty((users.size, k), dtype=np.int32)
        if exclude is None:
            out[:] = ranked[:k]
            return out

        for idx, u in enumerate(users):
            lo, hi = exclude.indptr[u], exclude.indptr[u + 1]
            ex_set = set(exclude.indices[lo:hi].tolist()) if lo < hi else set()
            filled = 0
            for item in ranked:
                iv = int(item)
                if iv not in ex_set:
                    out[idx, filled] = iv
                    filled += 1
                    if filled == k:
                        break
        return out


class Favourites:
    """User's own play counts (repeat baseline for Track B where repeats count as hits)."""

    def fit(self, X: sp.csr_matrix) -> "Favourites":
        self.X = X.astype(np.float32, copy=False)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.X[users].toarray()


class ItemKNN:
    """Memory-safe sparse cosine item-item collaborative filtering.

    Avoids ever materializing a dense users x items or block x items matrix by extracting top-k
    neighbours directly from the sparse CSR product `Wt[start:stop] @ W_norm`.
    """

    def __init__(self, k: int = 100, weighting: str = "log", min_users: int = 5, block: int = 1024, n_jobs: int = 1):
        self.k = k
        self.weighting = weighting
        self.min_users = min_users
        self.block = block
        self.n_jobs = max(1, int(n_jobs))

    def _fit_block_sparse(
        self, Wt: sp.csr_matrix, W_norm: sp.csc_matrix, start: int, stop: int, k_eff: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _fit_knn_block_sparse(Wt, W_norm, start, stop, k_eff)

    def fit(self, X: sp.csr_matrix) -> "ItemKNN":
        self.n_items = X.shape[1]
        self.W = weight_matrix(X, self.weighting).tocsr()
        listeners = np.asarray((X > 0).sum(axis=0)).ravel()
        self.items = np.flatnonzero(listeners >= self.min_users).astype(np.int32)
        m = self.items.size
        if m <= 1:
            self.S = sp.csr_matrix((self.n_items, self.n_items), dtype=np.float32)
            return self

        # Column-normalized sparse matrix (users x m)
        W_sub = self.W[:, self.items].tocsc()
        col_norms = np.sqrt(np.asarray(W_sub.power(2).sum(axis=0)).ravel()).astype(np.float32)
        col_norms = np.where(col_norms > 0, col_norms, 1.0)
        W_norm = W_sub.multiply(1.0 / col_norms).tocsc()
        Wt = W_norm.T.tocsr()

        k_eff = min(self.k, m - 1)
        bounds = [(start, min(start + self.block, m)) for start in range(0, m, self.block)]
        rows, cols, vals = [], [], []

        if self.n_jobs > 1 and len(bounds) > 1:
            # Clean independent subprocesses + read-only memmap: works in Jupyter/nbclient,
            # avoids CUDA/Polars fork deadlocks and spawn __main__ re-import errors.
            n_workers = min(self.n_jobs, len(bounds))
            with tempfile.TemporaryDirectory(prefix="itemknn_") as td:
                p = Path(td)
                np.save(p / "wt_d.npy", Wt.data)
                np.save(p / "wt_i.npy", Wt.indices)
                np.save(p / "wt_p.npy", Wt.indptr)
                np.save(p / "wn_d.npy", W_norm.data)
                np.save(p / "wn_i.npy", W_norm.indices)
                np.save(p / "wn_p.npy", W_norm.indptr)
                # Partition rows cleanly on block boundaries into `n_workers` contiguous shards
                n_blocks = len(bounds)
                procs = []
                for w_idx in range(n_workers):
                    b_lo = (w_idx * n_blocks) // n_workers
                    b_hi = ((w_idx + 1) * n_blocks) // n_workers
                    r_lo = bounds[b_lo][0]
                    r_hi = bounds[b_hi - 1][1]
                    cmd = [
                        sys.executable,
                        "-c",
                        "from music_discovery.models import _run_knn_shard_cli; _run_knn_shard_cli()",
                        td,
                        str(w_idx),
                        str(r_lo),
                        str(r_hi),
                        str(self.block),
                        str(k_eff),
                        str(W_norm.shape[0]),
                        str(m),
                    ]
                    procs.append(subprocess.Popen(cmd, env=os.environ.copy()))
                for proc in procs:
                    rc = proc.wait()
                    if rc != 0:
                        raise RuntimeError(f"ItemKNN worker subprocess failed with exit code {rc}")
                # Assemble strictly in shard index order -> bit-identical to n_jobs=1
                for w_idx in range(n_workers):
                    sh = np.load(p / f"shard_{w_idx}.npz")
                    if sh["r"].size:
                        rows.append(sh["r"])
                        cols.append(sh["c"])
                        vals.append(sh["v"])
        else:
            for start, stop in bounds:
                rb, cb, vb = _fit_knn_block_sparse(Wt, W_norm, start, stop, k_eff)
                if rb.size:
                    rows.append(rb)
                    cols.append(cb)
                    vals.append(vb)

        if rows:
            r_all = self.items[np.concatenate(rows)]
            c_all = self.items[np.concatenate(cols)]
            v_all = np.concatenate(vals)
            self.S = sp.csr_matrix((v_all, (r_all, c_all)), shape=(self.n_items, self.n_items), dtype=np.float32)
        else:
            self.S = sp.csr_matrix((self.n_items, self.n_items), dtype=np.float32)
        self.S.eliminate_zeros()
        return self

    def _mask(self, s: np.ndarray) -> np.ndarray:
        out = np.full(s.shape, -np.inf, dtype=np.float32)
        if self.items.size:
            out[:, self.items] = s[:, self.items]
        return out

    def score(self, users: np.ndarray) -> np.ndarray:
        return self._mask((self.W[users] @ self.S).toarray())

    def score_with(self, profile: sp.csr_matrix, users: np.ndarray, *, raw_profile: bool = False) -> np.ndarray:
        """Score using an alternative user profile (e.g., recency-decayed plays or ACT-R) with fixed similarities."""
        W_prof = profile.astype(np.float32, copy=False).tocsr() if raw_profile else weight_matrix(profile, self.weighting)
        return self._mask((W_prof[users] @ self.S).toarray())

    def recommend_sparse(
        self,
        users: np.ndarray,
        k: int = 20,
        *,
        profile: sp.csr_matrix | None = None,
        raw_profile: bool = False,
        exclude: sp.csr_matrix | None = None,
        tie_seed: int = 0,
        batch: int = 512,
    ) -> np.ndarray:
        """Memory-safe sparse top-k recommendation avoiding dense `(batch, n_items)` arrays on 500M.

        Produces identical rankings to `benchmark.recommend(knn.score, ...)` (or `score_with(profile)`),
        breaking exact score ties (and filling any remaining slots among zero-scored modelled items)
        using the exact same seeded permutation `np.random.default_rng(tie_seed).permutation(n_items)`.
        """
        users = np.asarray(users, dtype=np.int32)
        out = np.empty((users.size, k), dtype=np.int32)
        if profile is None:
            W_prof = self.W
        elif raw_profile:
            W_prof = profile.astype(np.float32, copy=False).tocsr()
        else:
            W_prof = weight_matrix(profile, self.weighting).tocsr()

        rng = np.random.default_rng(tie_seed)
        tie_order = rng.permutation(self.n_items).astype(np.int32)
        tie_rank = np.empty(self.n_items, dtype=np.int32)
        tie_rank[tie_order] = np.arange(self.n_items, dtype=np.int32)

        is_mod = np.zeros(self.n_items, dtype=bool)
        is_mod[self.items] = True
        mod_tie_order = tie_order[is_mod[tie_order]]
        unmod_tie_order = tie_order[~is_mod[tie_order]]

        for start in range(0, users.size, batch):
            stop = min(start + batch, users.size)
            ub = users[start:stop]
            B = (W_prof[ub] @ self.S).tocsr()
            ex = exclude[ub] if exclude is not None else None

            for r in range(len(ub)):
                lo, hi = B.indptr[r], B.indptr[r + 1]
                cols = B.indices[lo:hi]
                vals = B.data[lo:hi]

                ex_cols = ex.indices[ex.indptr[r] : ex.indptr[r + 1]] if ex is not None else np.empty(0, dtype=np.int32)
                if cols.size and ex_cols.size:
                    # Both CSR index arrays are sorted -> fast searchsorted membership
                    pos = np.searchsorted(ex_cols, cols)
                    is_ex = (pos < ex_cols.size) & (ex_cols[np.minimum(pos, ex_cols.size - 1)] == cols)
                    cols = cols[~is_ex]
                    vals = vals[~is_ex]

                # Positive-scored candidates first (all entries of W_prof and S are >= 0)
                if cols.size:
                    pos_m = vals > 0.0
                    cols = cols[pos_m]
                    vals = vals[pos_m]

                if cols.size >= k:
                    if cols.size > k:
                        thr = -np.partition(-vals, k - 1)[k - 1]
                        above = cols[vals > thr]
                        above_v = vals[vals > thr]
                        if above.size:
                            order_a = np.lexsort((tie_rank[above], -above_v))
                            above = above[order_a]
                        need = k - above.size
                        if need > 0:
                            tied = cols[vals == thr]
                            if tied.size > need:
                                pick = np.argpartition(tie_rank[tied], need - 1)[:need]
                                tied = tied[pick]
                            tied = tied[np.argsort(tie_rank[tied])]
                            chosen = np.concatenate([above, tied])[:k]
                        else:
                            chosen = above[:k]
                    else:
                        chosen = cols[np.lexsort((tie_rank[cols], -vals))]
                    out[start + r] = chosen
                else:
                    picked = cols[np.lexsort((tie_rank[cols], -vals))] if cols.size else np.empty(0, dtype=np.int32)
                    need = k - picked.size
                    # Fill remaining slots from zero-scored modelled items first, then unmodelled, by tie_order
                    # Avoid O(n_items) scan by iterating tie_order prefix until `need` items are found
                    blocked = set(picked.tolist())
                    if ex_cols.size:
                        blocked.update(ex_cols.tolist())
                    fill = np.empty(need, dtype=np.int32)
                    filled = 0
                    for item in mod_tie_order:
                        iv = int(item)
                        if iv not in blocked:
                            fill[filled] = iv
                            filled += 1
                            if filled == need:
                                break
                    if filled < need:
                        for item in unmod_tie_order:
                            iv = int(item)
                            if iv not in blocked:
                                fill[filled] = iv
                                filled += 1
                                if filled == need:
                                    break
                    out[start + r] = np.concatenate([picked, fill])
        return out

    def recommend_sparse_signed(
        self,
        users: np.ndarray,
        k: int = 20,
        *,
        pos_profile: sp.csr_matrix,
        neg_profile: sp.csr_matrix | None = None,
        beta: float = 0.0,
        raw_profile: bool = False,
        exclude: sp.csr_matrix | None = None,
        tie_seed: int = 0,
        batch: int = 512,
    ) -> np.ndarray:
        """Memory-safe sparse top-k for signed scores `W_pos @ S - beta * (W_neg @ S)`.

        Both `pos_profile` and `neg_profile` pass through the same `weighting` transform (`log1p` by
        default) unless `raw_profile=True`. Exact ranking order matches dense `benchmark.recommend`:
        positive modelled > zero-scored modelled > negative modelled (descending) > unmodelled.
        """
        if neg_profile is None or beta == 0.0:
            return self.recommend_sparse(
                users, k=k, profile=pos_profile, raw_profile=raw_profile, exclude=exclude, tie_seed=tie_seed, batch=batch
            )

        users = np.asarray(users, dtype=np.int32)
        out = np.empty((users.size, k), dtype=np.int32)
        if raw_profile:
            W_pos = pos_profile.astype(np.float32, copy=False).tocsr()
            W_neg = neg_profile.astype(np.float32, copy=False).tocsr()
        else:
            W_pos = weight_matrix(pos_profile, self.weighting).tocsr()
            W_neg = weight_matrix(neg_profile, self.weighting).tocsr()
        beta_f = np.float32(beta)

        rng = np.random.default_rng(tie_seed)
        tie_order = rng.permutation(self.n_items).astype(np.int32)
        tie_rank = np.empty(self.n_items, dtype=np.int32)
        tie_rank[tie_order] = np.arange(self.n_items, dtype=np.int32)

        is_mod = np.zeros(self.n_items, dtype=bool)
        is_mod[self.items] = True
        mod_tie_order = tie_order[is_mod[tie_order]]
        unmod_tie_order = tie_order[~is_mod[tie_order]]

        for start in range(0, users.size, batch):
            stop = min(start + batch, users.size)
            ub = users[start:stop]
            B = ((W_pos[ub] @ self.S) - beta_f * (W_neg[ub] @ self.S)).tocsr()
            ex = exclude[ub] if exclude is not None else None

            for r in range(len(ub)):
                lo, hi = B.indptr[r], B.indptr[r + 1]
                cols = B.indices[lo:hi]
                vals = B.data[lo:hi]

                ex_cols = ex.indices[ex.indptr[r] : ex.indptr[r + 1]] if ex is not None else np.empty(0, dtype=np.int32)
                if cols.size and ex_cols.size:
                    pos = np.searchsorted(ex_cols, cols)
                    is_ex = (pos < ex_cols.size) & (ex_cols[np.minimum(pos, ex_cols.size - 1)] == cols)
                    cols = cols[~is_ex]
                    vals = vals[~is_ex]

                if cols.size:
                    pos_m = vals > 0.0
                    neg_m = vals < 0.0
                    p_cols, p_vals = cols[pos_m], vals[pos_m]
                    n_cols, n_vals = cols[neg_m], vals[neg_m]
                else:
                    p_cols = n_cols = np.empty(0, dtype=np.int32)
                    p_vals = n_vals = np.empty(0, dtype=np.float32)

                if p_cols.size >= k:
                    if p_cols.size > k:
                        thr = -np.partition(-p_vals, k - 1)[k - 1]
                        above = p_cols[p_vals > thr]
                        above_v = p_vals[p_vals > thr]
                        if above.size:
                            above = above[np.lexsort((tie_rank[above], -above_v))]
                        need = k - above.size
                        if need > 0:
                            tied = p_cols[p_vals == thr]
                            if tied.size > need:
                                pick = np.argpartition(tie_rank[tied], need - 1)[:need]
                                tied = tied[pick]
                            tied = tied[np.argsort(tie_rank[tied])]
                            chosen = np.concatenate([above, tied])[:k]
                        else:
                            chosen = above[:k]
                    else:
                        chosen = p_cols[np.lexsort((tie_rank[p_cols], -p_vals))]
                    out[start + r] = chosen
                else:
                    picked_list: list[np.ndarray] = []
                    if p_cols.size:
                        picked_list.append(p_cols[np.lexsort((tie_rank[p_cols], -p_vals))])
                    need = k - p_cols.size

                    # Tier 2: zero-scored modelled items (exclude picked, excluded, AND strictly negative items)
                    blocked_zero = set(p_cols.tolist())
                    if ex_cols.size:
                        blocked_zero.update(ex_cols.tolist())
                    if n_cols.size:
                        blocked_zero.update(n_cols.tolist())

                    zero_fill = np.empty(need, dtype=np.int32)
                    filled = 0
                    for item in mod_tie_order:
                        iv = int(item)
                        if iv not in blocked_zero:
                            zero_fill[filled] = iv
                            filled += 1
                            if filled == need:
                                break
                    if filled:
                        picked_list.append(zero_fill[:filled])
                    need -= filled

                    # Tier 3: negative-scored modelled items (descending score, tie_rank tie-break)
                    if need > 0 and n_cols.size:
                        if n_cols.size > need:
                            thr = -np.partition(-n_vals, need - 1)[need - 1]
                            above = n_cols[n_vals > thr]
                            above_v = n_vals[n_vals > thr]
                            if above.size:
                                above = above[np.lexsort((tie_rank[above], -above_v))]
                            rem = need - above.size
                            if rem > 0:
                                tied = n_cols[n_vals == thr]
                                if tied.size > rem:
                                    pick = np.argpartition(tie_rank[tied], rem - 1)[:rem]
                                    tied = tied[pick]
                                tied = tied[np.argsort(tie_rank[tied])]
                                neg_take = np.concatenate([above, tied])[:need]
                            else:
                                neg_take = above[:need]
                        else:
                            neg_take = n_cols[np.lexsort((tie_rank[n_cols], -n_vals))]
                        picked_list.append(neg_take)
                        need -= neg_take.size

                    # Tier 4: unmodelled items (by tie_order)
                    if need > 0:
                        blocked_unmod = set(ex_cols.tolist()) if ex_cols.size else set()
                        unmod_fill = np.empty(need, dtype=np.int32)
                        u_filled = 0
                        for item in unmod_tie_order:
                            iv = int(item)
                            if iv not in blocked_unmod:
                                unmod_fill[u_filled] = iv
                                u_filled += 1
                                if u_filled == need:
                                    break
                        if u_filled:
                            picked_list.append(unmod_fill[:u_filled])

                    out[start + r] = np.concatenate(picked_list)[:k]
        return out


class ALS:
    """Vectorized Conjugate-Gradient Implicit ALS (Hu, Koren & Volinsky 2008; Takács et al. 2011).

    Solves all rows simultaneously in vectorized NumPy + SciPy CSR operations with zero Python
    row loops, scaling cleanly to ~10k users x ~200k modelled items on CPU.
    """

    def __init__(
        self,
        factors: int = 64,
        alpha: float = 1.0,
        reg: float = 10.0,
        iterations: int = 10,
        cg_steps: int = 4,
        weighting: str = "log",
        min_users: int = 5,
        seed: int = 0,
        chunk_nnz: int = 2_000_000,
    ):
        self.factors = factors
        self.alpha = alpha
        self.reg = reg
        self.iterations = iterations
        self.cg_steps = cg_steps
        self.weighting = weighting
        self.min_users = min_users
        self.seed = seed
        self.chunk_nnz = chunk_nnz

    def _cg_half_step(self, W: sp.csr_matrix, rows_idx: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Solve (Y^T Y + reg*I + Y^T (C_u - I) Y) x_u = Y^T C_u p_u for all rows u via batched CG."""
        # W holds alpha * r_ui (i.e., C_ui - 1) on observed entries (p_ui = 1)
        f = Y.shape[1]
        YtY_reg = (Y.T @ Y).astype(np.float64) + self.reg * np.eye(f, dtype=np.float64)

        # RHS: B = (binary(W) + W) @ Y
        W_rhs = W.copy()
        W_rhs.data = W.data + 1.0
        B = (W_rhs @ Y).astype(np.float64)

        has_obs = np.diff(W.indptr) > 0
        X_cur = X.astype(np.float64, copy=True)
        X_cur[~has_obs] = 0.0

        cols_idx = W.indices
        w_data = W.data.astype(np.float64, copy=False)
        nnz = w_data.size
        indptr = W.indptr
        shape = W.shape

        def apply_A(V: np.ndarray) -> np.ndarray:
            out = V @ YtY_reg
            if nnz == 0:
                return out
            dots = np.empty(nnz, dtype=np.float64)
            for s in range(0, nnz, self.chunk_nnz):
                e = min(s + self.chunk_nnz, nnz)
                dots[s:e] = np.einsum("ij,ij->i", V[rows_idx[s:e]], Y[cols_idx[s:e]])
            S = sp.csr_matrix((w_data * dots, cols_idx, indptr), shape=shape)
            out += S @ Y
            return out

        R_res = B - apply_A(X_cur)
        R_res[~has_obs] = 0.0
        P = R_res.copy()
        rs_old = np.einsum("ij,ij->i", R_res, R_res)

        for _ in range(self.cg_steps):
            if rs_old.max() < 1e-12:
                break
            AP = apply_A(P)
            pAp = np.einsum("ij,ij->i", P, AP)
            step = np.where((rs_old > 1e-12) & (pAp > 1e-12), rs_old / np.maximum(pAp, 1e-12), 0.0)
            X_cur += step[:, None] * P
            R_res -= step[:, None] * AP
            R_res[~has_obs] = 0.0
            rs_new = np.einsum("ij,ij->i", R_res, R_res)
            beta = np.where(rs_old > 1e-12, rs_new / np.maximum(rs_old, 1e-12), 0.0)
            P = R_res + beta[:, None] * P
            rs_old = rs_new

        X_cur[~has_obs] = 0.0
        return X_cur.astype(np.float32)

    def fit(self, X: sp.csr_matrix) -> "ALS":
        self.n_items = X.shape[1]
        listeners = np.asarray((X > 0).sum(axis=0)).ravel()
        self.items = np.flatnonzero(listeners >= self.min_users).astype(np.int32)
        m = self.items.size
        n_users = X.shape[0]

        rng = np.random.default_rng(self.seed)
        self.user_factors = (rng.standard_normal((n_users, self.factors)) * 0.01).astype(np.float32)
        self.item_factors = (rng.standard_normal((m, self.factors)) * 0.01).astype(np.float32)
        if m == 0:
            return self

        W = weight_matrix(X[:, self.items].tocsr(), self.weighting)
        W.data *= np.float32(self.alpha)
        W.eliminate_zeros()
        Wt = W.T.tocsr()

        u_rows = np.repeat(np.arange(n_users, dtype=np.int32), np.diff(W.indptr))
        i_rows = np.repeat(np.arange(m, dtype=np.int32), np.diff(Wt.indptr))

        for _ in range(self.iterations):
            self.user_factors = self._cg_half_step(W, u_rows, self.user_factors, self.item_factors)
            self.item_factors = self._cg_half_step(Wt, i_rows, self.item_factors, self.user_factors)

        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        out = np.full((len(users), self.n_items), -np.inf, dtype=np.float32)
        if self.items.size:
            out[:, self.items] = self.user_factors[users] @ self.item_factors.T
        return out
