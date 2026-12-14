"""Mô hình lọc cộng tác dựa trên láng giềng vật phẩm (`ItemKNNRecommender`)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from recsys._validation import is_valid_finite_float, is_valid_int
from recsys.data.dataset import MovieLensDataset
from recsys.exceptions import HyperparameterError
from recsys.models.base import BaseRecommender


class ItemKNNRecommender(BaseRecommender):
    """Lọc cộng tác Item-based KNN dùng Cosine trên phần dư baseline kèm co cụm shrinkage.

    Công thức dự đoán:
        b_{ui} = mu + b_u + b_i
        r_hat(u, i) = b_{ui} + sum_{j in N_k(i)} s_{ij} * (r_{uj} - b_{uj}) / (sum_{j in N_k(i)} s_{ij} + damping)
    """

    def __init__(self, k_neighbors: int = 20, shrinkage: float = 10.0) -> None:
        super().__init__(model_name="ItemKNNRecommender")
        if not is_valid_int(k_neighbors, min_value=1):
            raise HyperparameterError(
                "k_neighbors", k_neighbors, "Phải là một số nguyên dương."
            )
        if not is_valid_finite_float(shrinkage, min_value=0.0):
            raise HyperparameterError(
                "shrinkage", shrinkage, "Phải là số thực hữu hạn không âm."
            )

        self.k_neighbors: int = int(k_neighbors)
        self.shrinkage: float = float(shrinkage)

        self._similarity_matrix: np.ndarray | None = None
        self._global_mean: float = 0.0
        self._user_bias: np.ndarray | None = None
        self._item_bias: np.ndarray | None = None

    @property
    def name(self) -> str:
        """Tên định danh mô hình kèm `k_neighbors` và `shrinkage`."""
        return f"ItemKNN(k={self.k_neighbors}, shrinkage={self.shrinkage})"

    def _estimate_biases(
        self,
        R: sp.csr_matrix,
        num_users: int,
        num_items: int,
        mu: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Ước lượng độ lệch vật phẩm `b_i`, người dùng `b_u` và phần dư căn giữa."""
        item_counts = np.bincount(R.indices, minlength=num_items).astype(np.float32)
        item_sums = np.bincount(
            R.indices, weights=(R.data - mu), minlength=num_items
        ).astype(np.float32)
        item_denom = item_counts + np.float32(self.shrinkage)
        b_i = np.divide(
            item_sums,
            item_denom,
            out=np.zeros(num_items, dtype=np.float32),
            where=item_denom > 0,
        )

        user_counts = np.diff(R.indptr).astype(np.int32)
        u_idx = np.repeat(np.arange(num_users, dtype=np.int32), user_counts)
        residual_after_item = (R.data - mu - b_i[R.indices]).astype(np.float32)
        user_sums = np.bincount(
            u_idx, weights=residual_after_item, minlength=num_users
        ).astype(np.float32)
        user_denom = user_counts.astype(np.float32) + np.float32(self.shrinkage)
        b_u = np.divide(
            user_sums,
            user_denom,
            out=np.zeros(num_users, dtype=np.float32),
            where=user_denom > 0,
        )

        centered_vals = (residual_after_item - b_u[u_idx]).astype(np.float32)
        return b_u, b_i, centered_vals, user_counts

    def _build_top_k_similarity(
        self,
        R: sp.csr_matrix,
        centered_vals: np.ndarray,
        num_items: int,
    ) -> np.ndarray:
        """Tính ma trận tương đồng Cosine co cụm và giữ lại top-k láng giềng dương."""
        R_centered = sp.csr_matrix(
            (centered_vals, R.indices.copy(), R.indptr.copy()),
            shape=R.shape,
            dtype=np.float32,
        )
        item_user = R_centered.T.tocsr()

        item_norms = np.sqrt(np.asarray(item_user.power(2).sum(axis=1)).ravel())
        dot_matrix = (item_user @ item_user.T).toarray()
        norm_outer = np.outer(item_norms, item_norms)
        sim = np.divide(
            dot_matrix,
            norm_outer,
            out=np.zeros_like(dot_matrix),
            where=norm_outer > 1e-12,
        )

        if self.shrinkage > 0.0:
            R_bin = sp.csr_matrix(
                (np.ones_like(R.data, dtype=np.float32), R.indices.copy(), R.indptr.copy()),
                shape=R.shape,
            )
            co_counts = (R_bin.T @ R_bin).toarray()
            co_denom = co_counts + np.float32(self.shrinkage)
            shrink_weight = np.divide(
                co_counts,
                co_denom,
                out=np.zeros_like(co_counts),
                where=co_denom > 0,
            )
            sim = sim * shrink_weight

        np.fill_diagonal(sim, 0.0)
        np.maximum(sim, 0.0, out=sim)

        if self.k_neighbors >= num_items:
            return sim.astype(np.float32)

        filtered_sim = np.zeros_like(sim, dtype=np.float32)
        for i in range(num_items):
            row = sim[i]
            top_indices = np.argpartition(-row, self.k_neighbors)[: self.k_neighbors]
            filtered_sim[i, top_indices] = row[top_indices]
        return filtered_sim

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        num_users = dataset.num_users
        num_items = dataset.num_items
        mu = float(dataset.global_mean_rating)
        self._global_mean = mu

        R = dataset.to_csr_matrix()
        b_u, b_i, centered_vals, _ = self._estimate_biases(R, num_users, num_items, mu)
        self._user_bias = b_u
        self._item_bias = b_i
        self._similarity_matrix = self._build_top_k_similarity(
            R, centered_vals, num_items
        )

    def _predict_one(self, user_idx: int, item_idx: int) -> float:
        assert self._similarity_matrix is not None
        assert self._user_bias is not None and self._item_bias is not None
        assert self._dataset is not None

        mu = self._global_mean
        b_i = self._item_bias
        u_bias = float(self._user_bias[user_idx])
        base_ui = mu + u_bias + float(b_i[item_idx])

        ratings_dict = self._dataset.get_user_ratings(user_idx)
        if not ratings_dict:
            return float(mu + float(b_i[item_idx]))

        sim_row = self._similarity_matrix[item_idx]
        numerator = 0.0
        sim_sum = 0.0
        for other_idx, rating in ratings_dict.items():
            sim = float(sim_row[other_idx])
            if sim > 0.0:
                base_uj = mu + u_bias + float(b_i[other_idx])
                numerator += sim * (float(rating) - base_uj)
                sim_sum += sim

        if sim_sum == 0.0:
            return float(base_ui)

        damping = min(1.0, self.shrinkage)
        return float(base_ui + numerator / (sim_sum + damping))

    def _predict_all_items(self, user_idx: int) -> np.ndarray:
        assert self._similarity_matrix is not None
        assert self._user_bias is not None and self._item_bias is not None
        assert self._dataset is not None

        mu = np.float32(self._global_mean)
        b_i = self._item_bias
        ratings_dict = self._dataset.get_user_ratings(user_idx)
        num_items = self._dataset.num_items

        if not ratings_dict:
            return (mu + b_i).astype(np.float32)

        u_bias = np.float32(self._user_bias[user_idx])
        base_u = mu + u_bias + b_i

        deviations = np.zeros(num_items, dtype=np.float32)
        binary_mask = np.zeros(num_items, dtype=np.float32)
        for j_idx, rating in ratings_dict.items():
            deviations[j_idx] = np.float32(rating) - base_u[j_idx]
            binary_mask[j_idx] = 1.0

        num = self._similarity_matrix @ deviations
        sim_sum = self._similarity_matrix @ binary_mask
        denom = sim_sum + np.float32(min(1.0, self.shrinkage))

        adj = np.divide(
            num, denom, out=np.zeros(num_items, dtype=np.float32), where=sim_sum > 0.0
        )
        return (base_u + adj).astype(np.float32)
