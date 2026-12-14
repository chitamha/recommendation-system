"""Lớp cơ sở trừu tượng cho họ mô hình nhân tố ẩn (Latent Factor Models).

Cung cấp hạ tầng dùng chung cho các mô hình phân rã ma trận (Funk SVD, BPR, NMF, WMF):
- Xác thực siêu tham số chung (`n_factors`, `n_epochs`, `reg`, `random_state`).
- Khởi tạo ma trận nhân tố ẩn người dùng (`_P`) và vật phẩm (`_Q`).
- Quản lý lịch sử hàm mất mát (`loss_history`) kèm bản sao phòng thủ.
- Dự đoán tích vô hướng mặc định (`_predict_one`, `_predict_all_items`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from recsys._validation import (
    is_valid_finite_float,
    is_valid_int,
    validate_random_state,
)
from recsys.exceptions import HyperparameterError, ModelNotTrainedError
from recsys.models.base import BaseRecommender


class BaseLatentFactorRecommender(BaseRecommender):
    """Lớp trừu tượng dùng chung cho mọi mô hình gợi ý dựa trên nhân tố ẩn."""

    predicts_ratings: bool = True

    def __init__(
        self,
        n_factors: int | np.integer = 32,
        n_epochs: int | np.integer = 25,
        reg: float | np.floating = 0.02,
        random_state: int | np.integer | None = 42,
        verbose: bool = False,
        model_name: str = "BaseLatentFactorRecommender",
    ) -> None:
        super().__init__(model_name=model_name)
        self._validate_common_hyperparameters(
            n_factors=n_factors,
            n_epochs=n_epochs,
            reg=reg,
            random_state=random_state,
        )

        self.n_factors: int = int(n_factors)
        self.n_epochs: int = int(n_epochs)
        self.reg: float = float(reg)
        self.random_state: int | None = (
            None if random_state is None else int(random_state)
        )
        self.verbose: bool = bool(verbose)

        self._P: np.ndarray | None = None  # shape: (num_users, n_factors)
        self._Q: np.ndarray | None = None  # shape: (num_items, n_factors)
        self._train_loss_history: list[float] = []

    # -------------------------------------------------------------------------
    # Validation Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _validate_positive_int(param_name: str, value: Any) -> None:
        """Kiểm tra tham số phải là số nguyên dương (từ chối kiểu `bool`)."""
        if not is_valid_int(value, min_value=1):
            raise HyperparameterError(param_name, value, "must be a positive integer")

    @staticmethod
    def _validate_non_negative_float(param_name: str, value: Any) -> None:
        """Kiểm tra tham số phải là số thực hữu hạn không âm (từ chối kiểu `bool`)."""
        if not is_valid_finite_float(value, min_value=0.0):
            raise HyperparameterError(
                param_name, value, "must be a finite non-negative number"
            )

    @staticmethod
    def _validate_positive_float(param_name: str, value: Any) -> None:
        """Kiểm tra tham số phải là số thực hữu hạn dương (từ chối kiểu `bool`)."""
        if not is_valid_finite_float(value, min_value=0.0, min_inclusive=False):
            raise HyperparameterError(
                param_name, value, "must be a finite positive number"
            )

    def _validate_common_hyperparameters(
        self,
        n_factors: Any,
        n_epochs: Any,
        reg: Any,
        random_state: Any,
    ) -> None:
        self._validate_positive_int("n_factors", n_factors)
        self._validate_positive_int("n_epochs", n_epochs)
        self._validate_non_negative_float("reg", reg)
        validate_random_state(
            random_state,
            on_error=lambda reason: HyperparameterError(
                "random_state", random_state, reason
            ),
        )

    # -------------------------------------------------------------------------
    # Encapsulated Properties
    # -------------------------------------------------------------------------

    @property
    def loss_history(self) -> list[float]:
        """Bản sao lịch sử giá trị hàm mất mát qua từng epoch."""
        return list(self._train_loss_history)

    @property
    def user_factors(self) -> np.ndarray | None:
        """Bản sao ma trận nhân tố ẩn của người dùng `P`."""
        return None if self._P is None else self._P.copy()

    @property
    def item_factors(self) -> np.ndarray | None:
        """Bản sao ma trận nhân tố ẩn của vật phẩm `Q`."""
        return None if self._Q is None else self._Q.copy()

    # -------------------------------------------------------------------------
    # Shared Initialization & Logging Utilities
    # -------------------------------------------------------------------------

    def _create_rng(self) -> np.random.RandomState:
        """Tạo bộ sinh số ngẫu nhiên tái lập theo `self.random_state`."""
        return np.random.RandomState(self.random_state)

    def _init_factors(
        self,
        num_users: int,
        num_items: int,
        rng: np.random.RandomState | None = None,
        non_negative: bool = False,
        scale: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Khởi tạo ma trận nhân tố ẩn `_P` và `_Q` với kiểu `float32`."""
        self._validate_positive_int("num_users", num_users)
        self._validate_positive_int("num_items", num_items)
        if scale is not None:
            self._validate_positive_float("scale", scale)

        n_u = int(num_users)
        n_i = int(num_items)
        generator = rng if rng is not None else self._create_rng()
        init_scale = (
            float(scale) if scale is not None else float(1.0 / np.sqrt(self.n_factors))
        )

        if non_negative:
            low = min(1e-3, init_scale * 0.1)
            high = max(init_scale, low + 1e-3)
            self._P = generator.uniform(low, high, size=(n_u, self.n_factors)).astype(
                np.float32
            )
            self._Q = generator.uniform(low, high, size=(n_i, self.n_factors)).astype(
                np.float32
            )
        else:
            self._P = generator.normal(0.0, init_scale, size=(n_u, self.n_factors)).astype(
                np.float32
            )
            self._Q = generator.normal(0.0, init_scale, size=(n_i, self.n_factors)).astype(
                np.float32
            )

        return self._P, self._Q

    def _reset_loss_history(self) -> None:
        self._train_loss_history.clear()

    def _record_loss(
        self,
        epoch: int,
        loss_value: float,
        metric_label: str = "Loss",
        log_every: int = 5,
    ) -> None:
        """Ghi nhận giá trị loss ở `epoch` hiện tại và in nhật ký nếu `verbose=True`."""
        val = float(loss_value)
        self._train_loss_history.append(val)
        if self.verbose and (epoch % max(1, log_every) == 0 or epoch == self.n_epochs):
            print(
                f"[{self.name}] Epoch {epoch:3d}/{self.n_epochs} - {metric_label}: {val:.4f}"
            )

    # -------------------------------------------------------------------------
    # Default Dot-Product Scoring
    # -------------------------------------------------------------------------

    def _require_factors(self) -> tuple[np.ndarray, np.ndarray]:
        if self._P is None or self._Q is None:
            raise ModelNotTrainedError(self.name)
        return self._P, self._Q

    def _predict_one(self, user_idx: int, item_idx: int) -> float:
        P, Q = self._require_factors()
        return float(np.dot(P[user_idx], Q[item_idx]))

    def _predict_all_items(self, user_idx: int) -> np.ndarray:
        P, Q = self._require_factors()
        return np.asarray(np.dot(Q, P[user_idx]))
