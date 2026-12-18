"""PyTorch GPU-accelerated Implicit ALS / WRMF-NR and GPU batched top-k scoring.

Designed to match `music_discovery.models.ALS` identically when `X_neg=None`, and to extend cleanly
to Wen et al. (2019) WRMF-NR (`p = 0, c = 1 + w_neg` with `w_neg >= 0`, strictly positive
semi-definite normal equations — never negative confidence).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import torch

from .models import ItemKNN, weight_matrix


def gpu_env_info() -> dict[str, object]:
    """Return PyTorch/CUDA/GPU metadata to log in every GPU notebook."""
    cuda_ok = torch.cuda.is_available()
    return {
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
        "device_count": torch.cuda.device_count() if cuda_ok else 0,
    }


def _build_combined_weights(
    X_pos: sp.csr_matrix,
    X_neg: sp.csr_matrix | None,
    alpha: float,
    weighting: str,
    items: np.ndarray,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Build `(W_total, W_pos_rhs)` over `items`:

    - `W_pos`: `alpha * weight(X_pos[:, items])` (confidence excess on positive entries, `p = 1`).
    - `W_neg`: non-negative confidence excess on never-completed skipped entries (`p = 0`).
      Any overlap with `X_pos` is zeroed out so positives always win (`p = 1`).
    - `W_total = W_pos + W_neg`: total confidence excess `(C - I)` entering the LHS operator `A`.
    - `W_pos_rhs = binary(W_pos) + W_pos`: exact `(1 + W_pos)` entering the RHS `B = W_pos_rhs @ Y`.
    """
    W_pos = weight_matrix(X_pos[:, items].tocsr(), weighting)
    W_pos.data *= np.float32(alpha)
    W_pos.eliminate_zeros()

    W_pos_rhs = W_pos.copy()
    if W_pos_rhs.nnz:
        W_pos_rhs.data = W_pos_rhs.data + np.float32(1.0)

    if X_neg is None:
        return W_pos, W_pos_rhs

    W_neg = X_neg[:, items].astype(np.float32, copy=True).tocsr()
    if W_neg.nnz:
        if (W_neg.data < 0).any():
            raise ValueError("WRMF-NR requires non-negative skip confidence excess (X_neg >= 0)")
        # Exclude any (u, i) that is already a positive completion
        if W_pos.nnz:
            pos_bin = W_pos.copy()
            pos_bin.data[:] = 1.0
            W_neg = (W_neg - W_neg.multiply(pos_bin)).tocsr()
            W_neg.eliminate_zeros()

    W_total = (W_pos + W_neg).tocsr()
    W_total.eliminate_zeros()
    return W_total, W_pos_rhs


class TorchALS:
    """PyTorch GPU Conjugate-Gradient Implicit ALS & WRMF-NR.

    When `X_neg=None`, minimizes the exact same Hu–Koren–Volinsky objective as `models.ALS`
    and uses the exact same NumPy `default_rng(seed)` Gaussian initialization (verified in
    `tests/test_gpu_models.py` against `models.ALS` and exact per-row solves).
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
        chunk_nnz: int = 1_000_000,
        device: str | None = None,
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
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _cg_half_step(
        self,
        rows_g: torch.Tensor,
        cols_g: torch.Tensor,
        w_g: torch.Tensor,
        rhs_rows_g: torch.Tensor,
        rhs_cols_g: torch.Tensor,
        rhs_w_g: torch.Tensor | None,
        has_obs: torch.Tensor,
        X_cur: torch.Tensor,
        Y: torch.Tensor,
        cg_steps: int | None = None,
        gram: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Solve `(Y^T Y + reg*I + Y^T (C_u - I) Y) x_u = Y^T C_u p_u` on GPU via chunked batched CG.

        Edge tensors (`rows_g`, `cols_g`, `w_g`) stay resident on GPU across iterations to avoid
        repeated host->device PCIe copies. When `rhs_w_g is None` (standard ALS without `X_neg`),
        the RHS weights are `w_g + 1.0` on the identical edge list.
        """
        dev = Y.device
        f = Y.shape[1]
        n_rows = X_cur.shape[0]
        YtY_reg = self._gram(Y) if gram is None else gram

        # RHS: B[u] = sum_{i in pos_u} (1 + w_pos_ui) * Y[i]
        B = torch.zeros((n_rows, f), dtype=torch.float32, device=dev)
        n_rhs = int(rhs_rows_g.numel())
        for s in range(0, n_rhs, self.chunk_nnz):
            e = min(s + self.chunk_nnz, n_rhs)
            r_t = rhs_rows_g[s:e].to(torch.long)
            c_t = rhs_cols_g[s:e].to(torch.long)
            w_t = (w_g[s:e] + 1.0) if rhs_w_g is None else rhs_w_g[s:e]
            B.index_add_(0, r_t, Y[c_t] * w_t.unsqueeze(1))

        X = X_cur.clone()
        X[~has_obs] = 0.0

        nnz = int(w_g.numel())

        def apply_A(V: torch.Tensor) -> torch.Tensor:
            out = V @ YtY_reg
            if nnz == 0:
                return out
            for s in range(0, nnz, self.chunk_nnz):
                e = min(s + self.chunk_nnz, nnz)
                r_t = rows_g[s:e].to(torch.long)
                c_t = cols_g[s:e].to(torch.long)
                w_t = w_g[s:e]
                Y_c = Y[c_t]
                dots = (V[r_t] * Y_c).sum(dim=1) * w_t
                out.index_add_(0, r_t, Y_c * dots.unsqueeze(1))
            return out

        R_res = B - apply_A(X)
        R_res[~has_obs] = 0.0
        P = R_res.clone()
        rs_old = (R_res * R_res).sum(dim=1)

        for _ in range(self.cg_steps if cg_steps is None else cg_steps):
            if float(rs_old.max()) < 1e-12:
                break
            AP = apply_A(P)
            pAp = (P * AP).sum(dim=1)
            step = torch.where(
                (rs_old > 1e-12) & (pAp > 1e-12),
                rs_old / torch.clamp(pAp, min=1e-12),
                torch.zeros_like(rs_old),
            )
            X.add_(P * step.unsqueeze(1))
            R_res.sub_(AP * step.unsqueeze(1))
            R_res[~has_obs] = 0.0
            rs_new = (R_res * R_res).sum(dim=1)
            beta = torch.where(rs_old > 1e-12, rs_new / torch.clamp(rs_old, min=1e-12), torch.zeros_like(rs_old))
            P = R_res + P * beta.unsqueeze(1)
            rs_old = rs_new

        X[~has_obs] = 0.0
        return X

    def fit(self, X_pos: sp.csr_matrix, X_neg: sp.csr_matrix | None = None) -> "TorchALS":
        """Fit ALS (`X_neg=None`) or WRMF-NR (`X_neg` = non-negative skip confidence excess)."""
        self.n_items = X_pos.shape[1]
        listeners = np.asarray((X_pos > 0).sum(axis=0)).ravel()
        self.items = np.flatnonzero(listeners >= self.min_users).astype(np.int32)
        m = self.items.size
        n_users = X_pos.shape[0]

        # Identical NumPy RNG init as CPU models.ALS so CPU/GPU equivalence is exact
        rng = np.random.default_rng(self.seed)
        U_init = (rng.standard_normal((n_users, self.factors)) * 0.01).astype(np.float32)
        V_init = (rng.standard_normal((m, self.factors)) * 0.01).astype(np.float32)

        if m == 0:
            self.user_factors = U_init
            self.item_factors = V_init
            return self

        W_tot, W_rhs = _build_combined_weights(X_pos, X_neg, self.alpha, self.weighting, self.items)
        Wt_tot = W_tot.T.tocsr()
        has_separate_rhs = X_neg is not None
        Wt_rhs = W_rhs.T.tocsr() if has_separate_rhs else None

        u_rows = np.repeat(np.arange(n_users, dtype=np.int32), np.diff(W_tot.indptr))
        u_has_obs = np.diff(W_tot.indptr) > 0
        i_rows = np.repeat(np.arange(m, dtype=np.int32), np.diff(Wt_tot.indptr))
        i_has_obs = np.diff(Wt_tot.indptr) > 0

        dev = torch.device(self.device)
        U = torch.from_numpy(U_init).to(dev)
        V = torch.from_numpy(V_init).to(dev)

        # Transfer edge tensors to GPU ONCE (int32 indices + float32 weights)
        u_rows_g = torch.from_numpy(u_rows).to(dev, dtype=torch.int32)
        u_cols_g = torch.from_numpy(np.asarray(W_tot.indices, dtype=np.int32)).to(dev, dtype=torch.int32)
        u_w_g = torch.from_numpy(np.asarray(W_tot.data, dtype=np.float32)).to(dev, dtype=torch.float32)
        u_obs_g = torch.from_numpy(u_has_obs).to(dev)

        i_rows_g = torch.from_numpy(i_rows).to(dev, dtype=torch.int32)
        i_cols_g = torch.from_numpy(np.asarray(Wt_tot.indices, dtype=np.int32)).to(dev, dtype=torch.int32)
        i_w_g = torch.from_numpy(np.asarray(Wt_tot.data, dtype=np.float32)).to(dev, dtype=torch.float32)
        i_obs_g = torch.from_numpy(i_has_obs).to(dev)

        if has_separate_rhs:
            u_rhs_rows = np.repeat(np.arange(n_users, dtype=np.int32), np.diff(W_rhs.indptr))
            i_rhs_rows = np.repeat(np.arange(m, dtype=np.int32), np.diff(Wt_rhs.indptr))
            u_rhs_rows_g = torch.from_numpy(u_rhs_rows).to(dev, dtype=torch.int32)
            u_rhs_cols_g = torch.from_numpy(np.asarray(W_rhs.indices, dtype=np.int32)).to(dev, dtype=torch.int32)
            u_rhs_w_g: torch.Tensor | None = torch.from_numpy(np.asarray(W_rhs.data, dtype=np.float32)).to(dev, dtype=torch.float32)
            i_rhs_rows_g = torch.from_numpy(i_rhs_rows).to(dev, dtype=torch.int32)
            i_rhs_cols_g = torch.from_numpy(np.asarray(Wt_rhs.indices, dtype=np.int32)).to(dev, dtype=torch.int32)
            i_rhs_w_g: torch.Tensor | None = torch.from_numpy(np.asarray(Wt_rhs.data, dtype=np.float32)).to(dev, dtype=torch.float32)
        else:
            u_rhs_rows_g, u_rhs_cols_g, u_rhs_w_g = u_rows_g, u_cols_g, None
            i_rhs_rows_g, i_rhs_cols_g, i_rhs_w_g = i_rows_g, i_cols_g, None

        try:
            with torch.no_grad():
                for _ in range(self.iterations):
                    U = self._cg_half_step(u_rows_g, u_cols_g, u_w_g, u_rhs_rows_g, u_rhs_cols_g, u_rhs_w_g, u_obs_g, U, V)
                    V = self._cg_half_step(i_rows_g, i_cols_g, i_w_g, i_rhs_rows_g, i_rhs_cols_g, i_rhs_w_g, i_obs_g, V, U)

            self.user_factors = U.cpu().numpy()
            self.item_factors = V.cpu().numpy()
        finally:
            del U, V, u_rows_g, u_cols_g, u_w_g, u_obs_g, i_rows_g, i_cols_g, i_w_g, i_obs_g
            del u_rhs_rows_g, u_rhs_cols_g, u_rhs_w_g, i_rhs_rows_g, i_rhs_cols_g, i_rhs_w_g
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        return self

    def _gram(self, Y: torch.Tensor) -> torch.Tensor:
        """`Y^T Y + reg*I`, computed in float64 for numerical stability, then cast to float32."""
        Y64 = Y.to(torch.float64)
        return (Y64.T @ Y64 + self.reg * torch.eye(Y.shape[1], dtype=torch.float64, device=Y.device)).to(torch.float32)

    def user_solver(self, cg_steps: int = 32) -> Callable[[sp.csr_matrix], torch.Tensor]:
        """A function giving factors, on `device`, for users who were not in `fit`, with item factors held fixed.

        Its input has the same columns as the matrix passed to `fit`. Each solve starts from zero, so it takes more
        steps than a training half-step, which starts close to the answer. Users with no modelled plays get zeros.
        The item factors are moved to the device and squared once, not per call.
        """
        dev = torch.device(self.device)
        V = torch.from_numpy(self.item_factors).to(dev)
        gram = self._gram(V)

        def solve(X_new: sp.csr_matrix) -> torch.Tensor:
            W, _ = _build_combined_weights(X_new, None, self.alpha, self.weighting, self.items)
            n, seen = X_new.shape[0], np.diff(W.indptr)
            rows = torch.from_numpy(np.repeat(np.arange(n, dtype=np.int32), seen)).to(dev)
            cols = torch.from_numpy(W.indices.astype(np.int32)).to(dev)
            w = torch.from_numpy(W.data.astype(np.float32)).to(dev)
            start = torch.zeros((n, self.factors), dtype=torch.float32, device=dev)
            has = torch.from_numpy(seen > 0).to(dev)
            with torch.no_grad():
                return self._cg_half_step(rows, cols, w, rows, cols, None, has, start, V, cg_steps, gram)

        return solve

    def fold_in(self, X_new: sp.csr_matrix, cg_steps: int = 32) -> np.ndarray:
        """Factors for users who were not in `fit`; see `user_solver`."""
        return self.user_solver(cg_steps)(X_new).cpu().numpy()

    def score(self, users: np.ndarray) -> np.ndarray:
        out = np.full((len(users), self.n_items), -np.inf, dtype=np.float32)
        if self.items.size:
            out[:, self.items] = self.user_factors[users] @ self.item_factors.T
        return out

    def recommend_gpu(
        self,
        users: np.ndarray,
        k: int = 20,
        *,
        exclude: sp.csr_matrix | None = None,
        tie_seed: int = 0,
        batch: int = 256,
    ) -> np.ndarray:
        """Fast GPU batched top-k recommendation over modelled items with excluded-item guard.

        Uses a fixed seeded random permutation over `0..n_items-1` to break any exact score ties
        deterministically (and fills from non-excluded unmodelled items if fewer than `k` modelled
        items remain).
        """
        users = np.asarray(users, dtype=np.int32)
        out = np.empty((users.size, k), dtype=np.int32)
        m = self.items.size

        rng = np.random.default_rng(tie_seed)
        tie_order = rng.permutation(self.n_items).astype(np.int32)
        tie_rank = np.empty(self.n_items, dtype=np.int32)
        tie_rank[tie_order] = np.arange(self.n_items, dtype=np.int32)

        # Map original item_id -> position in self.items (-1 if unmodelled)
        item_to_pos = np.full(self.n_items, -1, dtype=np.int32)
        item_to_pos[self.items] = np.arange(m, dtype=np.int32)
        is_mod = np.zeros(self.n_items, dtype=bool)
        is_mod[self.items] = True
        mod_tie_order = tie_order[is_mod[tie_order]]
        unmod_tie_order = tie_order[~is_mod[tie_order]]

        dev = torch.device(self.device)
        V_t = torch.from_numpy(self.item_factors).to(dev)
        U_all = self.user_factors

        with torch.no_grad():
            for start in range(0, users.size, batch):
                stop = min(start + batch, users.size)
                ub = users[start:stop]
                U_b = torch.from_numpy(U_all[ub]).to(dev)
                scores = U_b @ V_t.T  # (B, m)

                ex_rows = None
                if exclude is not None:
                    ex = exclude[ub]
                    ex_rows = []
                    for r in range(len(ub)):
                        cols = ex.indices[ex.indptr[r] : ex.indptr[r + 1]]
                        ex_rows.append(cols)
                        if cols.size:
                            pos = item_to_pos[cols]
                            pos = pos[pos >= 0]
                            if pos.size:
                                scores[r, torch.from_numpy(pos).to(dev, dtype=torch.long)] = float("-inf")

                k_fetch = min(k, m)
                top_vals, top_pos = torch.topk(scores, k_fetch, dim=1, largest=True, sorted=True)
                tv_np = top_vals.cpu().numpy()
                tp_np = top_pos.cpu().numpy()

                for r in range(len(ub)):
                    is_zero_u = float(np.dot(U_all[ub[r]], U_all[ub[r]])) == 0.0
                    finite = np.isfinite(tv_np[r])
                    if (not is_zero_u) and finite.all() and k_fetch == k:
                        row_items = self.items[tp_np[r]]
                        order_r = np.lexsort((tie_rank[row_items], -tv_np[r]))
                        out[start + r] = row_items[order_r]
                    else:
                        # Zero-factor user (all modelled items tie at 0) or < k finite modelled items:
                        # fill strictly by tie_order among non-excluded items (modelled first for zero-u).
                        picked = np.empty(0, dtype=np.int32) if is_zero_u else self.items[tp_np[r][finite]]
                        if picked.size:
                            order_p = np.lexsort((tie_rank[picked], -tv_np[r][finite]))
                            picked = picked[order_p]
                        need = k - picked.size
                        blocked = set(picked.tolist())
                        if ex_rows is not None and ex_rows[r].size:
                            blocked.update(ex_rows[r].tolist())
                        fill = np.empty(need, dtype=np.int32)
                        filled = 0
                        seq_list = (mod_tie_order, unmod_tie_order) if is_zero_u else (tie_order,)
                        for seq in seq_list:
                            for item in seq:
                                iv = int(item)
                                if iv not in blocked:
                                    fill[filled] = iv
                                    filled += 1
                                    if filled == need:
                                        break
                            if filled == need:
                                break
                        out[start + r] = np.concatenate([picked, fill])[:k]
        return out


def als_scorer(als: TorchALS) -> Callable[[sp.csr_matrix], torch.Tensor]:
    """Scores over `als.items` for users outside `fit`, given their play matrix."""
    VT = torch.from_numpy(als.item_factors).to(als.device).T
    solve = als.user_solver()

    def score(X: sp.csr_matrix) -> torch.Tensor:
        U = solve(X)
        return (U @ VT).masked_fill(~U.any(dim=1, keepdim=True), float("-inf"))

    return score


def knn_scorer(knn: ItemKNN, device: str) -> Callable[[sp.csr_matrix], torch.Tensor]:
    """The same scores as `ItemKNN.score_with`, over `knn.items`. Tracks with no similar play get `-inf`.

    The product is sparse and runs on the CPU, touching only the tracks each user played. Only its non-zero
    entries go to the device, where they are placed in a dense block.
    """
    S = knn.S[knn.items][:, knn.items].tocsr()

    def score(X: sp.csr_matrix) -> torch.Tensor:
        P = (weight_matrix(X[:, knn.items], knn.weighting) @ S).tocsr()
        out = torch.full(P.shape, float("-inf"), dtype=torch.float32, device=device)
        keep = P.data > 0
        at = np.repeat(np.arange(P.shape[0], dtype=np.int64) * P.shape[1], np.diff(P.indptr))[keep] + P.indices[keep]
        out.view(-1)[torch.from_numpy(at).to(device)] = torch.from_numpy(P.data[keep].astype(np.float32)).to(device)
        return out

    return score


def recommend_new_artists(
    score: Callable[[sp.csr_matrix], torch.Tensor],
    profiles: sp.csr_matrix,
    known: sp.csr_matrix,
    artist_of: np.ndarray,
    *,
    k: int = 20,
    batch: int = 256,
    seed: int = 0,
    within: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Each user's top `k` different artists they have not completed, as columns of `known`.

    An artist is ranked by their best-scoring track, so one album cannot fill several places. `artist_of` gives each
    scored track's artist column, or -1 if unknown; those tracks are skipped. Ties are broken by a seeded shuffle of
    artists. Places with nothing to recommend are -1, so the caller has to choose a fallback openly.

    With `within`, a mask over artist columns, it also returns each user's top `k` among those artists only.
    """
    n_artists = known.shape[1]
    order = np.random.default_rng(seed).permutation(n_artists)  # shuffled position -> artist column
    place = np.empty(n_artists + 1, dtype=np.int64)
    place[order] = np.arange(n_artists)
    place[-1] = n_artists  # spare column for tracks with no known artist
    out = np.full((profiles.shape[0], k), -1, dtype=np.int64)
    inside = out.copy()
    to = None
    with torch.no_grad():
        for s in range(0, profiles.shape[0], batch):
            scores = score(profiles[s : s + batch])
            if to is None:
                to = torch.from_numpy(place[artist_of]).to(scores.device)
            best = torch.full((scores.shape[0], n_artists + 1), float("-inf"), device=scores.device)
            best.scatter_reduce_(1, to.expand(scores.shape[0], -1), scores, "amax")
            had = known[s : s + batch].tocoo()
            best[torch.from_numpy(had.row.astype(np.int64)).to(best.device), torch.from_numpy(place[had.col]).to(best.device)] = float("-inf")
            value, at = torch.sort(best[:, :n_artists], dim=1, descending=True, stable=True)
            if within is not None:
                ok = torch.from_numpy(within[order]).to(at.device)[at] & torch.isfinite(value)
                # The earlier an eligible artist sits in the sorted row, the larger its key
                key = torch.where(ok, n_artists - torch.arange(n_artists, device=at.device), 0)
                key, pos = torch.topk(key, min(k, n_artists), dim=1)
                got = torch.gather(at, 1, pos).cpu().numpy()
                inside[s : s + batch, : got.shape[1]] = np.where(key.cpu().numpy() > 0, order[got], -1)
            value, at = value[:, :k].cpu().numpy(), at[:, :k].cpu().numpy()
            out[s : s + batch, : at.shape[1]] = np.where(np.isfinite(value), order[at], -1)
    return out if within is None else (out, inside)
