"""Mô hình Bayesian Personalized Ranking (`BPRRecommender`) cho dữ liệu ngầm."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

from recsys.data.dataset import MovieLensDataset
from recsys.exceptions import HyperparameterError, InvalidParameterError
from recsys.models.latent_factor import BaseLatentFactorRecommender


class _UnsetSeed:
    pass


_UNSET_SEED = _UnsetSeed()


class BPRRecommender(BaseLatentFactorRecommender):
    """Bayesian Personalized Ranking tối ưu hóa xếp hạng cặp (pairwise ranking) bằng Mini-batch SGD.

    Sử dụng lấy mẫu âm đồng nhất trong O(log |O_u|) nhờ mảng ngưỡng `np.searchsorted`,
    và `loss_history` ghi lại giá trị trung bình hàm log-loss cặp BPR qua từng epoch.
    """

    predicts_ratings: bool = False

    def __init__(
        self,
        n_factors: int | np.integer = 64,
        lr: float = 0.03,
        reg: float = 0.005,
        n_epochs: int | np.integer = 40,
        batch_size: int | np.integer = 256,
        random_state: int | np.integer | None | _UnsetSeed = _UNSET_SEED,
        verbose: bool = False,
        *,
        seed: int | np.integer | None | _UnsetSeed = _UNSET_SEED,
    ) -> None:
        if not isinstance(seed, _UnsetSeed):
            if not isinstance(random_state, _UnsetSeed) and random_state != seed:
                raise HyperparameterError(
                    "random_state",
                    random_state,
                    "cannot differ from the legacy seed argument",
                )
            resolved_random_state: int | np.integer | None = seed
        elif isinstance(random_state, _UnsetSeed):
            resolved_random_state = 42
        else:
            resolved_random_state = random_state

        super().__init__(
            n_factors=n_factors,
            n_epochs=n_epochs,
            reg=reg,
            random_state=resolved_random_state,
            verbose=verbose,
            model_name="BPR",
        )
        self._validate_positive_float("lr", lr)
        self._validate_positive_int("batch_size", batch_size)

        self.lr: float = float(lr)
        self.batch_size: int = int(batch_size)

    @property
    def name(self) -> str:
        """Tên định danh mô hình kèm `n_factors` và `reg`."""
        return f"BPR(factors={self.n_factors}, reg={self.reg})"

    @property
    def seed(self) -> int | None:
        """Bí danh tương thích ngược của `random_state`."""
        return self.random_state

    @property
    def train_losses_(self) -> list[float]:
        """Bí danh tương thích ngược trả về bản sao của `loss_history`."""
        return self.loss_history

    @staticmethod
    def _canonical_csr(csr: sp.csr_matrix) -> sp.csr_matrix:
        """Đưa ma trận CSR về dạng chuẩn đã sắp xếp chỉ số mà không sửa bản gốc."""
        if csr.has_canonical_format:
            return csr
        canonical = csr.copy()
        canonical.sum_duplicates()
        canonical.sort_indices()
        return canonical

    def _build_neg_sampling_index(
        self, csr: sp.csr_matrix
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Xây dựng mảng ngưỡng 1D phục vụ lấy mẫu âm bằng `np.searchsorted`."""
        csr = self._canonical_csr(csr)
        n_users, n_items = csr.shape
        indptr = csr.indptr.astype(np.int64)
        n_neg_per_user = np.zeros(n_users, dtype=np.int64)
        global_thresholds = np.empty(len(csr.indices), dtype=np.int64)

        for u in range(n_users):
            start = int(indptr[u])
            end = int(indptr[u + 1])
            k_u = end - start
            n_neg_per_user[u] = n_items - k_u

            if k_u > 0:
                pos = csr.indices[start:end].astype(np.int64)
                global_thresholds[start:end] = u * n_items + (
                    pos - np.arange(k_u, dtype=np.int64)
                )

        return global_thresholds, indptr, n_neg_per_user

    def _sample_negatives(
        self,
        u_batch: np.ndarray,
        global_thresholds: np.ndarray,
        indptr: np.ndarray,
        n_neg_per_user: np.ndarray,
        n_items: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Lấy mẫu ngẫu nhiên một vật phẩm chưa tương tác cho mỗi user trong batch."""
        max_negs = n_neg_per_user[u_batch]
        if np.any(max_negs <= 0):
            raise InvalidParameterError(
                "u_batch",
                u_batch,
                "contains saturated user(s) with zero available negative items",
            )
        r_batch = (rng.random(len(u_batch)) * max_negs).astype(np.int64)

        queries = u_batch * n_items + r_batch
        idx = np.searchsorted(global_thresholds, queries, side="right")
        shifts = idx - indptr[u_batch]
        return r_batch + shifts

    def _update_mini_batch(
        self,
        u_batch: np.ndarray,
        i_pos_batch: np.ndarray,
        i_neg_batch: np.ndarray,
    ) -> float:
        """Cập nhật vector hóa ma trận `_P`, `_Q` cho một mini-batch và trả về tổng loss."""
        assert self._P is not None and self._Q is not None

        p_u = self._P[u_batch]
        q_pos = self._Q[i_pos_batch]
        q_neg = self._Q[i_neg_batch]

        q_diff = q_pos - q_neg
        x_uij = np.sum(p_u * q_diff, axis=1)

        # Đạo hàm của -ln(sigma(x_uij)) theo x_uij là -sigma(-x_uij).
        grad_coeff = expit(-x_uij)[:, np.newaxis]

        delta_p = self.lr * (grad_coeff * q_diff - self.reg * p_u)
        delta_q_pos = self.lr * (grad_coeff * p_u - self.reg * q_pos)
        delta_q_neg = self.lr * (-grad_coeff * p_u - self.reg * q_neg)

        # Dùng np.add.at để cộng dồn đúng khi có chỉ số lặp lại trong cùng mini-batch.
        np.add.at(self._P, u_batch, delta_p)
        np.add.at(self._Q, i_pos_batch, delta_q_pos)
        np.add.at(self._Q, i_neg_batch, delta_q_neg)

        return float(np.sum(np.logaddexp(0.0, -x_uij)))

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        rng = np.random.default_rng(self.random_state)
        n_users = dataset.num_users
        n_items = dataset.num_items

        # Dùng float64 + khởi tạo std=0.01 để giữ ổn định số học khi cộng dồn mini-batch.
        self._P = rng.normal(0.0, 0.01, size=(n_users, self.n_factors)).astype(
            np.float64
        )
        self._Q = rng.normal(0.0, 0.01, size=(n_items, self.n_factors)).astype(
            np.float64
        )
        self._reset_loss_history()

        csr = self._canonical_csr(dataset.to_csr_matrix())
        global_thresholds, indptr, n_neg_per_user = self._build_neg_sampling_index(csr)

        counts = np.diff(indptr)
        u_all = np.repeat(np.arange(n_users, dtype=np.int64), counts)
        i_pos_all = csr.indices.astype(np.int64)

        # Loại bỏ các user đã tương tác hết toàn bộ danh mục vì không thể lấy mẫu âm.
        valid_mask = n_neg_per_user[u_all] > 0
        u_all = u_all[valid_mask]
        i_pos_all = i_pos_all[valid_mask]

        n_samples = len(u_all)
        if n_samples == 0:
            return

        for epoch in range(1, self.n_epochs + 1):
            perm = rng.permutation(n_samples)
            u_shuffled = u_all[perm]
            i_pos_shuffled = i_pos_all[perm]

            epoch_loss = 0.0
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                u_batch = u_shuffled[start:end]
                i_pos_batch = i_pos_shuffled[start:end]

                i_neg_batch = self._sample_negatives(
                    u_batch=u_batch,
                    global_thresholds=global_thresholds,
                    indptr=indptr,
                    n_neg_per_user=n_neg_per_user,
                    n_items=n_items,
                    rng=rng,
                )
                epoch_loss += self._update_mini_batch(u_batch, i_pos_batch, i_neg_batch)

            self._record_loss(
                epoch=epoch,
                loss_value=epoch_loss / n_samples,
                metric_label="BPRLoss",
                log_every=10,
            )
