"""Mô hình Weighted Matrix Factorization (`WMFRecommender`) bằng Implicit ALS.

Giải bài toán phân rã ma trận có trọng số độ tin cậy (Hu, Koren & Volinsky, 2008)
bằng nghiệm đóng Alternating Least Squares, hỗ trợ trọng số độ tin cậy
(`linear`, `log`, `binary`) và suy giảm theo thời gian `time_decay`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction
from recsys.exceptions import HyperparameterError
from recsys.models.latent_factor import BaseLatentFactorRecommender


class _UnsetParam:
    pass


_UNSET = _UnsetParam()


class WMFRecommender(BaseLatentFactorRecommender):
    """Mô hình Weighted Matrix Factorization (WMF) giải bằng Implicit ALS nghiệm đóng."""

    predicts_ratings: bool = False

    SUPPORTED_CONFIDENCE_MODES: tuple[str, ...] = ("linear", "log", "binary")
    SUPPORTED_TIME_DECAY_MODES: tuple[str, ...] = ("normalized", "days")
    SECONDS_PER_DAY: float = 86400.0

    def __init__(
        self,
        n_factors: int | _UnsetParam = _UNSET,
        n_iters: int | _UnsetParam = _UNSET,
        alpha: float = 1.5,
        reg: float = 50.0,
        time_decay: float = 0.0,
        confidence_mode: str = "linear",
        time_decay_mode: str = "normalized",
        init_std: float = 0.01,
        random_state: int | None = 42,
        verbose: bool = False,
        *,
        factors: int | None | _UnsetParam = _UNSET,
        n_epochs: int | None | _UnsetParam = _UNSET,
    ) -> None:
        resolved_factors = self._resolve_int_alias(
            "n_factors", n_factors, "factors", factors, default=32
        )
        resolved_iters = self._resolve_int_alias(
            "n_iters", n_iters, "n_epochs", n_epochs, default=15
        )

        super().__init__(
            n_factors=resolved_factors,
            n_epochs=resolved_iters,
            reg=reg,
            random_state=random_state,
            verbose=verbose,
            model_name="WMFRecommender",
        )
        self._validate_wmf_hyperparameters(
            alpha=alpha,
            time_decay=time_decay,
            confidence_mode=confidence_mode,
            time_decay_mode=time_decay_mode,
            init_std=init_std,
        )

        self.n_iters: int = self.n_epochs
        self.alpha: float = float(alpha)
        self.time_decay: float = float(time_decay)
        self.confidence_mode: str = confidence_mode
        self.time_decay_mode: str = time_decay_mode
        self.init_std: float = float(init_std)

        self._min_timestamp: int | None = None
        self._max_timestamp: int | None = None

    @classmethod
    def _resolve_int_alias(
        cls,
        primary_name: str,
        primary_val: Any,
        alias_name: str,
        alias_val: Any,
        *,
        default: int,
    ) -> int:
        """Hợp nhất tham số chính với bí danh keyword-only và chặn xung đột."""
        if not isinstance(alias_val, _UnsetParam) and alias_val is not None:
            if not isinstance(primary_val, _UnsetParam) and primary_val != alias_val:
                raise HyperparameterError(
                    alias_name, alias_val, f"cannot conflict with {primary_name}"
                )
            cls._validate_positive_int(alias_name, alias_val)
            return int(alias_val)
        if isinstance(primary_val, _UnsetParam):
            return default
        cls._validate_positive_int(primary_name, primary_val)
        return int(primary_val)

    def _validate_wmf_hyperparameters(
        self,
        alpha: Any,
        time_decay: Any,
        confidence_mode: str,
        time_decay_mode: str,
        init_std: Any,
    ) -> None:
        self._validate_non_negative_float("alpha", alpha)
        self._validate_non_negative_float("time_decay", time_decay)
        if confidence_mode not in self.SUPPORTED_CONFIDENCE_MODES:
            raise HyperparameterError(
                "confidence_mode",
                confidence_mode,
                f"must be one of {self.SUPPORTED_CONFIDENCE_MODES}",
            )
        if time_decay_mode not in self.SUPPORTED_TIME_DECAY_MODES:
            raise HyperparameterError(
                "time_decay_mode",
                time_decay_mode,
                f"must be one of {self.SUPPORTED_TIME_DECAY_MODES}",
            )
        self._validate_positive_float("init_std", init_std)

    @property
    def name(self) -> str:
        """Tên định danh mô hình kèm các siêu tham số chính."""
        return (
            f"WMF(factors={self.n_factors}, alpha={self.alpha}, "
            f"reg={self.reg}, time_decay={self.time_decay})"
        )

    @property
    def factors(self) -> int:
        """Bí danh của `n_factors`."""
        return self.n_factors

    @property
    def timestamp_bounds(self) -> tuple[int, int] | None:
        """Cặp `(min_timestamp, max_timestamp)` quan sát được khi huấn luyện."""
        if self._min_timestamp is None or self._max_timestamp is None:
            return None
        return (self._min_timestamp, self._max_timestamp)

    def _compute_time_weights(self, interactions: list[Interaction]) -> np.ndarray:
        """Tính hệ số suy giảm thời gian `tau_ui` trong `(0, 1]` cho từng tương tác."""
        n = len(interactions)
        weights = np.ones(n, dtype=np.float64)

        valid_ts = [
            inter.timestamp for inter in interactions if inter.timestamp is not None
        ]
        if not valid_ts:
            self._min_timestamp = None
            self._max_timestamp = None
            return weights

        t_min = min(valid_ts)
        t_max = max(valid_ts)
        self._min_timestamp = int(t_min)
        self._max_timestamp = int(t_max)

        if self.time_decay == 0.0 or t_max == t_min:
            return weights

        span = (
            float(t_max - t_min)
            if self.time_decay_mode == "normalized"
            else self.SECONDS_PER_DAY
        )
        # Gán trung vị cho bản ghi thiếu timestamp để tránh ưu ái nhầm bằng mốc mới nhất.
        fallback_ts = float(np.median(np.asarray(valid_ts, dtype=np.float64)))
        ts_arr = np.fromiter(
            (
                fallback_ts if inter.timestamp is None else float(inter.timestamp)
                for inter in interactions
            ),
            dtype=np.float64,
            count=n,
        )
        deltas = (float(t_max) - ts_arr) / span
        return np.exp(-self.time_decay * deltas)

    def _compute_interaction_confidences(
        self,
        interactions: list[Interaction],
        time_weights: np.ndarray,
    ) -> np.ndarray:
        """Tính vector trọng số độ tin cậy `c_ui = 1 + alpha * s(r_ui) * tau_ui`."""
        ratings = np.fromiter(
            (inter.rating for inter in interactions),
            dtype=np.float64,
            count=len(interactions),
        )

        if self.confidence_mode == "linear":
            base_strength = ratings
        elif self.confidence_mode == "log":
            base_strength = np.log1p(ratings)
        else:
            base_strength = np.ones_like(ratings)

        return 1.0 + self.alpha * base_strength * time_weights

    @staticmethod
    def _extract_slices(
        sparse_matrix: sp.csr_matrix | sp.csc_matrix,
        axis_size: int,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Tách trước các lát chỉ số và giá trị `(c_ui - 1)` để tránh cắt lại trong vòng lặp ALS."""
        indices_list: list[np.ndarray] = []
        data_list: list[np.ndarray] = []
        indptr = sparse_matrix.indptr
        indices = sparse_matrix.indices
        data = sparse_matrix.data

        for k in range(axis_size):
            start, end = indptr[k], indptr[k + 1]
            indices_list.append(indices[start:end])
            data_list.append(data[start:end])

        return indices_list, data_list

    def _solve_linear_system(
        self, gram_matrix: np.ndarray, rhs: np.ndarray
    ) -> np.ndarray:
        """Giải hệ tuyến tính ALS, tự động chuyển sang `lstsq` khi `reg == 0` hoặc suy biến."""
        if self.reg > 0.0:
            try:
                return np.linalg.solve(gram_matrix, rhs)
            except np.linalg.LinAlgError:
                pass
        solution, _, _, _ = np.linalg.lstsq(gram_matrix, rhs, rcond=1e-12)
        return solution

    def _als_update_step(
        self,
        fixed_factors: np.ndarray,
        neighbor_indices: list[np.ndarray],
        neighbor_cm1: list[np.ndarray],
        reg_eye: np.ndarray,
        target_factors: np.ndarray,
    ) -> None:
        """Thực hiện một pha cập nhật nghiệm đóng ALS cho toàn bộ user hoặc toàn bộ item."""
        base_gram = fixed_factors.T @ fixed_factors + reg_eye

        for entity_idx, (nbr_idx, cm1) in enumerate(
            zip(neighbor_indices, neighbor_cm1, strict=True)
        ):
            if nbr_idx.size == 0:
                target_factors[entity_idx] = 0.0
                continue

            local_factors = fixed_factors[nbr_idx]
            gram = base_gram + (local_factors.T * cm1) @ local_factors
            rhs = local_factors.T @ (cm1 + 1.0)
            target_factors[entity_idx] = self._solve_linear_system(gram, rhs)

    def _compute_objective_loss(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        u_indices: np.ndarray,
        i_indices: np.ndarray,
        c_obs: np.ndarray,
    ) -> float:
        """Tính hàm mục tiêu WMF toàn cục trong `O((M+N)K^2 + |O|K)` không cấp phát ma trận dày."""
        xtx = X.T @ X
        yty = Y.T @ Y
        all_pred_sq = float(np.sum(xtx * yty))

        obs_correction = 0.0
        nnz = len(u_indices)
        chunk_size = 8192
        for start in range(0, nnz, chunk_size):
            end = min(start + chunk_size, nnz)
            obs_preds = np.einsum(
                "ij,ij->i", X[u_indices[start:end]], Y[i_indices[start:end]]
            )
            obs_correction += float(
                np.sum(
                    c_obs[start:end] * np.square(1.0 - obs_preds) - np.square(obs_preds)
                )
            )

        reg_term = self.reg * float(np.sum(np.square(X)) + np.sum(np.square(Y)))
        return all_pred_sq + obs_correction + reg_term

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        num_users = dataset.num_users
        num_items = dataset.num_items
        interactions = dataset.interactions
        num_interactions = len(interactions)

        u_indices = np.fromiter(
            (dataset.get_user_idx(inter.user_id) for inter in interactions),
            dtype=np.int32,
            count=num_interactions,
        )
        i_indices = np.fromiter(
            (dataset.get_item_idx(inter.item_id) for inter in interactions),
            dtype=np.int32,
            count=num_interactions,
        )

        time_weights = self._compute_time_weights(interactions)
        c_obs = self._compute_interaction_confidences(interactions, time_weights)
        cm1_obs = c_obs - 1.0

        cm1_csr = sp.csr_matrix(
            (cm1_obs, (u_indices, i_indices)),
            shape=(num_users, num_items),
            dtype=np.float64,
        )
        cm1_csc = cm1_csr.tocsc()

        user_items, user_cm1 = self._extract_slices(cm1_csr, num_users)
        item_users, item_cm1 = self._extract_slices(cm1_csc, num_items)

        rng = self._create_rng()
        X = rng.normal(0.0, self.init_std, size=(num_users, self.n_factors)).astype(
            np.float64
        )
        Y = rng.normal(0.0, self.init_std, size=(num_items, self.n_factors)).astype(
            np.float64
        )

        reg_eye = self.reg * np.eye(self.n_factors, dtype=np.float64)
        self._reset_loss_history()

        for iteration in range(1, self.n_epochs + 1):
            self._als_update_step(Y, user_items, user_cm1, reg_eye, X)
            self._als_update_step(X, item_users, item_cm1, reg_eye, Y)

            loss = self._compute_objective_loss(X, Y, u_indices, i_indices, c_obs)
            self._record_loss(
                epoch=iteration,
                loss_value=loss,
                metric_label="WMF Loss",
                log_every=5,
            )

        self._P = X
        self._Q = Y
