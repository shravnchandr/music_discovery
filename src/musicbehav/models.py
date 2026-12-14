"""Scalable from-scratch collaborative baselines for Yambda-50M (~10k users x ~877k items).

Every model shares a simple `fit(X)` / `score(users)` interface where `X` is a CSR matrix
of completed play counts (users x items) and `score(users)` returns float32 scores of shape
`(len(users), n_items)` (with unmodelled items masked to `-inf`).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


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


class Favourites:
    """User's own play counts (repeat baseline for Track B where repeats count as hits)."""

    def fit(self, X: sp.csr_matrix) -> "Favourites":
        self.X = X.astype(np.float32, copy=False)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.X[users].toarray()


class ItemKNN:
    """Memory-safe sparse cosine item-item collaborative filtering.

    Avoids ever materializing a dense users x items matrix by computing `W_norm.T @ W_norm`
    in sparse row blocks of `block` modelled items.
    """

    def __init__(self, k: int = 100, weighting: str = "log", min_users: int = 5, block: int = 1024):
        self.k = k
        self.weighting = weighting
        self.min_users = min_users
        self.block = block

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
        rows, cols, vals = [], [], []
        for start in range(0, m, self.block):
            stop = min(start + self.block, m)
            sim = (Wt[start:stop] @ W_norm).toarray().astype(np.float32, copy=False)
            sim[np.arange(stop - start), np.arange(start, stop)] = -1.0
            nn = np.argpartition(-sim, k_eff, axis=1)[:, :k_eff]
            v = np.take_along_axis(sim, nn, axis=1)
            pos = v > 0
            r_idx = np.repeat(np.arange(start, stop, dtype=np.int32), k_eff)
            rows.append(r_idx[pos.ravel()])
            cols.append(nn.ravel()[pos.ravel()])
            vals.append(v.ravel()[pos.ravel()])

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

    def score_with(self, profile: sp.csr_matrix, users: np.ndarray) -> np.ndarray:
        """Score using an alternative user profile (e.g., recency-decayed plays) with fixed item similarities."""
        return self._mask((weight_matrix(profile, self.weighting)[users] @ self.S).toarray())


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
