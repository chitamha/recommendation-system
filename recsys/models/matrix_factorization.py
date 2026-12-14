"""Mô hình Matrix Factorization (Biased Funk SVD) tối ưu bằng SGD."""

from __future__ import annotations

import numpy as np

from recsys.data.dataset import MovieLensDataset
from recsys.models.latent_factor import BaseLatentFactorRecommender


class MatrixFactorizationRecommender(BaseLatentFactorRecommender):
    """Phân rã ma trận có thiên lệch (Biased SVD) tối ưu bằng Stochastic Gradient Descent.

    Dự đoán điểm đánh giá:
        r_hat(u, i) = mu + b_u + b_i + P_u · Q_i^T
    """

    def __init__(
        self,
        n_factors: int = 32,
        n_epochs: int = 25,
        lr: float = 0.005,
        reg: float = 0.02,
        random_state: int | None = 42,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            n_factors=n_factors,
            n_epochs=n_epochs,
            reg=reg,
            random_state=random_state,
            verbose=verbose,
            model_name="MatrixFactorizationRecommender",
        )
        self._validate_positive_float("lr", lr)
        self.lr: float = float(lr)

        self._mu: float = 0.0
        self._b_u: np.ndarray | None = None
        self._b_i: np.ndarray | None = None

    @property
    def name(self) -> str:
        """Tên định danh mô hình kèm `n_factors` và `reg`."""
        return f"MatrixFactorization(factors={self.n_factors}, reg={self.reg})"

    @staticmethod
    def _extract_training_arrays(
        dataset: MovieLensDataset,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trích xuất mảng liên tục `(u_indices, i_indices, ratings)` để tăng tốc vòng lặp SGD."""
        n = dataset.num_interactions
        u_indices = np.empty(n, dtype=np.int32)
        i_indices = np.empty(n, dtype=np.int32)
        ratings = np.empty(n, dtype=np.float32)

        for idx, inter in enumerate(dataset.interactions):
            u_indices[idx] = dataset.get_user_idx(inter.user_id)
            i_indices[idx] = dataset.get_item_idx(inter.item_id)
            ratings[idx] = inter.rating
        return u_indices, i_indices, ratings

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        num_users = dataset.num_users
        num_items = dataset.num_items
        num_interactions = dataset.num_interactions

        self._mu = dataset.global_mean_rating
        self._b_u = np.zeros(num_users, dtype=np.float32)
        self._b_i = np.zeros(num_items, dtype=np.float32)

        rng = self._create_rng()
        P, Q = self._init_factors(
            num_users=num_users, num_items=num_items, rng=rng, non_negative=False
        )
        u_indices, i_indices, ratings = self._extract_training_arrays(dataset)

        self._reset_loss_history()
        shuffled = np.arange(num_interactions)

        mu = self._mu
        lr = self.lr
        reg = self.reg
        b_u = self._b_u
        b_i = self._b_i

        for epoch in range(1, self.n_epochs + 1):
            rng.shuffle(shuffled)
            sq_err_sum = 0.0

            for k in shuffled:
                u = u_indices[k]
                i = i_indices[k]
                r = ratings[k]

                pred = mu + b_u[u] + b_i[i] + np.dot(P[u], Q[i])
                err = r - pred
                sq_err_sum += err * err

                b_u[u] += lr * (err - reg * b_u[u])
                b_i[i] += lr * (err - reg * b_i[i])

                # Lưu P[u] trước khi cập nhật để gradient của Q[i] dùng đúng vector cũ.
                p_u_old = P[u].copy()
                P[u] += lr * (err * Q[i] - reg * P[u])
                Q[i] += lr * (err * p_u_old - reg * Q[i])

            rmse = float(np.sqrt(sq_err_sum / num_interactions))
            self._record_loss(
                epoch=epoch,
                loss_value=rmse,
                metric_label="Train RMSE",
                log_every=5,
            )

    def _predict_one(self, user_idx: int, item_idx: int) -> float:
        P, Q = self._require_factors()
        assert self._b_u is not None and self._b_i is not None

        dot_val = float(np.dot(P[user_idx], Q[item_idx]))
        return float(self._mu + self._b_u[user_idx] + self._b_i[item_idx] + dot_val)

    def _predict_all_items(self, user_idx: int) -> np.ndarray:
        P, Q = self._require_factors()
        assert self._b_u is not None and self._b_i is not None

        user_dot = np.dot(Q, P[user_idx])
        scores = self._mu + self._b_u[user_idx] + self._b_i + user_dot
        return scores.astype(np.float32)
