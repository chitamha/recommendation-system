"""Mô hình Phân rã Ma trận Không âm (`NMFRecommender`).

Huấn luyện bằng Sparse Masked Multiplicative Update chỉ trên các phần tử đã quan sát
nhằm tránh coi các ô khuyết là đánh giá 0 điểm, hỗ trợ fallback cho thực thể cold-start
và diễn giải chủ đề phim ẩn qua `top_items_per_factor()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from recsys._validation import is_bool, is_valid_int
from recsys.data.dataset import MovieLensDataset
from recsys.exceptions import (
    DataValidationError,
    HyperparameterError,
    InvalidParameterError,
)
from recsys.models.latent_factor import BaseLatentFactorRecommender


@dataclass(slots=True)
class _NMFTrainingState:
    """Trạng thái và bộ đệm trung gian phục vụ vòng lặp huấn luyện NMF."""

    R_obs: sp.csr_matrix
    P: np.ndarray
    Q: np.ndarray
    u_idx: np.ndarray
    i_idx: np.ndarray
    r_vals: np.ndarray
    R_hat: sp.csr_matrix
    uc_reg: np.ndarray
    ic_reg: np.ndarray
    inv_nnz: float


class NMFRecommender(BaseLatentFactorRecommender):
    """Lọc cộng tác Non-Negative Matrix Factorization với ràng buộc `P >= 0`, `Q >= 0`.

    Cập nhật nhân chỉ trên tập quan sát Omega:
        P <- P * (R @ Q) / (R_hat_Omega @ Q + reg * (|Omega_u| + prior_count) * P + l1_reg + eps)
        Q <- Q * (R^T @ P) / (R_hat_Omega^T @ P + reg * (|Omega_i| + prior_count) * Q + l1_reg + eps)
    """

    predicts_ratings: bool = True

    def __init__(
        self,
        n_factors: int = 15,
        n_epochs: int = 80,
        reg: float = 0.08,
        prior_count: float = 15.0,
        l1_reg: float = 0.0,
        eps: float = 1e-9,
        cold_item_rank_fallback: bool = False,
        random_state: int | None = 42,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            n_factors=n_factors,
            n_epochs=n_epochs,
            reg=reg,
            random_state=random_state,
            verbose=verbose,
            model_name="NMFRecommender",
        )
        self._validate_non_negative_float("prior_count", prior_count)
        self._validate_non_negative_float("l1_reg", l1_reg)
        self._validate_positive_float("eps", eps)

        min_f32 = float(np.finfo(np.float32).tiny)
        if float(eps) < min_f32:
            raise HyperparameterError(
                "eps",
                eps,
                f"must be >= float32 normal minimum ({min_f32:.3e}) to avoid float32 underflow",
            )
        if not is_bool(cold_item_rank_fallback):
            raise HyperparameterError(
                "cold_item_rank_fallback",
                cold_item_rank_fallback,
                "must be a boolean",
            )

        self.prior_count: float = float(prior_count)
        self.l1_reg: float = float(l1_reg)
        self.eps: float = float(eps)
        self.cold_item_rank_fallback: bool = bool(cold_item_rank_fallback)

        self._global_mean: float = 0.0
        self._user_counts: np.ndarray | None = None
        self._item_counts: np.ndarray | None = None
        self._cold_item_indices: np.ndarray = np.empty(0, dtype=np.int32)

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Tên định danh mô hình kèm `n_factors` và `reg`."""
        return f"NMF(factors={self.n_factors}, reg={self.reg})"

    @property
    def global_mean(self) -> float:
        """Điểm trung bình toàn cục của tập huấn luyện dùng để fallback."""
        return self._global_mean

    @property
    def user_counts(self) -> np.ndarray | None:
        """Bản sao số lượt tương tác huấn luyện của từng user index."""
        return None if self._user_counts is None else self._user_counts.copy()

    @property
    def item_counts(self) -> np.ndarray | None:
        """Bản sao số lượt tương tác huấn luyện của từng item index."""
        return None if self._item_counts is None else self._item_counts.copy()

    # -------------------------------------------------------------------------
    # Training Helpers: Sparse Masked Multiplicative Update
    # -------------------------------------------------------------------------

    @staticmethod
    def _observed_dot_products(
        P: np.ndarray,
        Q: np.ndarray,
        u_idx: np.ndarray,
        i_idx: np.ndarray,
        out: np.ndarray | None = None,
        chunk_size: int = 8192,
    ) -> np.ndarray:
        """Tính tích vô hướng `P[u] · Q[i]` tại các cặp quan sát theo từng chunk.

        Chia chunk giúp dữ liệu vừa bộ nhớ đệm và tránh cấp phát mảng `(nnz, n_factors)`.
        """
        nnz = u_idx.shape[0]
        if out is None:
            out = np.empty(nnz, dtype=np.float32)

        for start in range(0, nnz, chunk_size):
            end = min(start + chunk_size, nnz)
            out[start:end] = np.einsum(
                "ij,ij->i", P[u_idx[start:end]], Q[i_idx[start:end]]
            )
        return out

    @staticmethod
    def _compute_objective(
        r_vals: np.ndarray,
        r_hat_vals: np.ndarray,
        P: np.ndarray,
        Q: np.ndarray,
        uc_reg: np.ndarray,
        ic_reg: np.ndarray,
        l1_reg: float,
        inv_nnz: float,
    ) -> float:
        """Tính hàm mục tiêu điều hòa chuẩn hóa theo số tương tác đã quan sát."""
        diff = r_vals - r_hat_vals
        data_loss = 0.5 * float(np.dot(diff, diff))
        l2_loss = 0.5 * float(np.sum(uc_reg * (P * P)) + np.sum(ic_reg * (Q * Q)))
        l1_loss = (
            float(l1_reg) * (float(np.sum(P)) + float(np.sum(Q)))
            if l1_reg > 0.0
            else 0.0
        )
        return (data_loss + l2_loss + l1_loss) * inv_nnz

    def _prepare_training_state(self, dataset: MovieLensDataset) -> _NMFTrainingState:
        """Xác thực ma trận CSR chỉ đọc, lưu thống kê cold-start và cấp phát bộ đệm."""
        R = dataset.to_csr_matrix()
        if R.nnz > 0:
            min_val = float(np.min(R.data))
            if min_val < 0.0:
                raise DataValidationError(
                    "NMFRecommender requires non-negative ratings in the interaction matrix."
                )
            # Loại bỏ phần tử 0.0 tường minh (nếu có) trên bản sao để không đếm là đã quan sát.
            if min_val == 0.0:
                R_obs = R.copy()
                R_obs.eliminate_zeros()
                for arr in (R_obs.data, R_obs.indices, R_obs.indptr):
                    arr.flags.writeable = False
            else:
                R_obs = R
        else:
            R_obs = R

        num_users, num_items = R_obs.shape
        nnz = int(R_obs.nnz)

        self._global_mean = float(dataset.global_mean_rating)
        user_counts = np.diff(R_obs.indptr).astype(np.int32)
        item_counts = np.bincount(R_obs.indices, minlength=num_items).astype(np.int32)
        self._user_counts = user_counts
        self._item_counts = item_counts
        self._cold_item_indices = np.flatnonzero(item_counts == 0).astype(np.int32)

        rng = self._create_rng()
        init_scale = float(np.sqrt(max(self._global_mean, 1e-3) / self.n_factors))
        P, Q = self._init_factors(
            num_users=num_users,
            num_items=num_items,
            rng=rng,
            non_negative=True,
            scale=init_scale,
        )

        u_idx = np.repeat(np.arange(num_users, dtype=np.int32), user_counts)
        R_hat = sp.csr_matrix(
            (np.empty(nnz, dtype=np.float32), R_obs.indices.copy(), R_obs.indptr.copy()),
            shape=R_obs.shape,
            copy=False,
        )

        reg_f32 = np.float32(self.reg)
        prior_f32 = np.float32(self.prior_count)
        uc_reg = reg_f32 * (user_counts[:, None].astype(np.float32) + prior_f32)
        ic_reg = reg_f32 * (item_counts[:, None].astype(np.float32) + prior_f32)

        return _NMFTrainingState(
            R_obs=R_obs,
            P=P,
            Q=Q,
            u_idx=u_idx,
            i_idx=R_obs.indices,
            r_vals=R_obs.data,
            R_hat=R_hat,
            uc_reg=uc_reg,
            ic_reg=ic_reg,
            inv_nnz=1.0 / float(max(1, nnz)),
        )

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        state = self._prepare_training_state(dataset)
        eps_f32 = np.float32(self.eps)
        l1_f32 = np.float32(self.l1_reg)
        self._reset_loss_history()

        # Tính sẵn dự đoán ban đầu vào R_hat.data để tái sử dụng cho epoch đầu tiên.
        self._observed_dot_products(
            state.P, state.Q, state.u_idx, state.i_idx, out=state.R_hat.data
        )

        for epoch in range(1, self.n_epochs + 1):
            num_P = state.R_obs @ state.Q
            den_P = (state.R_hat @ state.Q) + (state.uc_reg * state.P) + l1_f32 + eps_f32
            state.P *= num_P / den_P
            np.maximum(state.P, 0.0, out=state.P)

            self._observed_dot_products(
                state.P, state.Q, state.u_idx, state.i_idx, out=state.R_hat.data
            )
            num_Q = state.R_obs.T @ state.P
            den_Q = (
                (state.R_hat.T @ state.P) + (state.ic_reg * state.Q) + l1_f32 + eps_f32
            )
            state.Q *= num_Q / den_Q
            np.maximum(state.Q, 0.0, out=state.Q)

            self._observed_dot_products(
                state.P, state.Q, state.u_idx, state.i_idx, out=state.R_hat.data
            )
            mean_obj = self._compute_objective(
                r_vals=state.r_vals,
                r_hat_vals=state.R_hat.data,
                P=state.P,
                Q=state.Q,
                uc_reg=state.uc_reg,
                ic_reg=state.ic_reg,
                l1_reg=self.l1_reg,
                inv_nnz=state.inv_nnz,
            )
            self._record_loss(
                epoch=epoch,
                loss_value=mean_obj,
                metric_label="RegLoss",
                log_every=10,
            )

    # -------------------------------------------------------------------------
    # Prediction with Cold-User / Cold-Item Fallback
    # -------------------------------------------------------------------------

    def _predict_one(self, user_idx: int, item_idx: int) -> float:
        P, Q = self._require_factors()
        assert self._user_counts is not None and self._item_counts is not None

        if self._user_counts[user_idx] == 0 or self._item_counts[item_idx] == 0:
            return float(self._global_mean)

        return float(np.dot(P[user_idx], Q[item_idx]))

    def _predict_all_items(self, user_idx: int) -> np.ndarray:
        P, Q = self._require_factors()
        assert self._user_counts is not None and self._item_counts is not None

        num_items = Q.shape[0]
        if self._user_counts[user_idx] == 0:
            return np.full(num_items, self._global_mean, dtype=np.float32)

        scores = np.dot(Q, P[user_idx]).astype(np.float32)
        if self.cold_item_rank_fallback and self._cold_item_indices.size > 0:
            scores[self._cold_item_indices] = np.float32(self._global_mean)
        return scores

    # -------------------------------------------------------------------------
    # Factor Interpretability
    # -------------------------------------------------------------------------

    def _validate_top_items_params(
        self,
        factor_idx: Any,
        top_n: Any,
        min_interactions: Any,
    ) -> tuple[int, int, int]:
        if not is_valid_int(factor_idx, min_value=0, max_value=self.n_factors - 1):
            raise InvalidParameterError(
                "factor_idx",
                factor_idx,
                f"must be an integer in [0, {self.n_factors - 1}]",
            )
        if not is_valid_int(top_n, min_value=1):
            raise InvalidParameterError("top_n", top_n, "must be a positive integer")
        if not is_valid_int(min_interactions, min_value=0):
            raise InvalidParameterError(
                "min_interactions",
                min_interactions,
                "must be a non-negative integer",
            )
        return int(factor_idx), int(top_n), int(min_interactions)

    def top_items_per_factor(
        self,
        factor_idx: int | np.integer[Any],
        top_n: int | np.integer[Any] = 10,
        min_interactions: int | np.integer[Any] = 0,
    ) -> list[tuple[Any, str, float]]:
        """Trích xuất `top_n` vật phẩm tiêu biểu nhất cho nhân tố ẩn `factor_idx`."""
        self._check_is_fitted()
        _, Q = self._require_factors()
        assert self._dataset is not None and self._item_counts is not None

        f_idx, n_top, min_inter = self._validate_top_items_params(
            factor_idx=factor_idx,
            top_n=top_n,
            min_interactions=min_interactions,
        )

        eligible_indices = np.flatnonzero(self._item_counts >= min_inter)
        if eligible_indices.size == 0:
            return []

        col_weights = Q[eligible_indices, f_idx]
        # Sắp xếp giảm dần theo trọng số; phá hòa xác định theo item index tăng dần.
        order = np.lexsort((eligible_indices, -col_weights))
        selected_indices = eligible_indices[order[: min(n_top, eligible_indices.size)]]

        results: list[tuple[Any, str, float]] = []
        for idx in selected_indices:
            item_idx = int(idx)
            item_id = self._dataset.get_item_id(item_idx)
            title = (
                self._dataset.get_item(item_id).title
                if self._dataset.has_item(item_id)
                else f"Item {item_id}"
            )
            results.append((item_id, title, float(Q[item_idx, f_idx])))

        return results
