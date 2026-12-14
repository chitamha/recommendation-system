"""Các độ đo sai số dự đoán điểm số: MSE, RMSE và MAE."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np

from recsys._validation import is_bool
from recsys.exceptions import InvalidMetricParameterError


class BaseRatingMetric(ABC):
    """Lớp cơ sở trừu tượng cho các độ đo đánh giá sai số dự đoán điểm số."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tên ngắn của độ đo (ví dụ: `'RMSE'`, `'MSE'`, `'MAE'`)."""

    def compute(
        self,
        y_true: Sequence[float] | np.ndarray,
        y_pred: Sequence[float] | np.ndarray,
    ) -> float:
        """Xác thực hai chuỗi 1 chiều hữu hạn và tính sai số giữa `y_true` và `y_pred`."""
        true_arr = self._to_validated_array(y_true, "y_true")
        pred_arr = self._to_validated_array(y_pred, "y_pred")

        if true_arr.shape != pred_arr.shape:
            raise InvalidMetricParameterError(
                f"{self.name}: y_true and y_pred must have the same length "
                f"(got {len(true_arr)} vs {len(pred_arr)})."
            )

        return float(self._compute_error(true_arr, pred_arr))

    def _to_validated_array(self, values: Any, field_name: str) -> np.ndarray:
        """Chuyển đổi đầu vào về mảng NumPy `float64` 1 chiều hợp lệ."""
        if values is None or isinstance(
            values, (str, bytes, bytearray, dict, set, frozenset)
        ):
            raise InvalidMetricParameterError(
                f"{self.name}: '{field_name}' must be an ordered 1-D sequence of finite real numbers."
            )

        if not isinstance(values, np.ndarray):
            try:
                raw_list = list(values)
            except TypeError as exc:
                raise InvalidMetricParameterError(
                    f"{self.name}: '{field_name}' must be a 1-D sequence of finite real numbers."
                ) from exc
            if any(is_bool(v) for v in raw_list):
                raise InvalidMetricParameterError(
                    f"{self.name}: '{field_name}' must not contain boolean values."
                )
            values_for_array: Any = raw_list
        else:
            values_for_array = values

        try:
            raw_arr = np.asarray(values_for_array)
        except ValueError as exc:
            raise InvalidMetricParameterError(
                f"{self.name}: '{field_name}' must be a regular 1-D sequence: {exc}"
            ) from exc

        if raw_arr.ndim != 1:
            raise InvalidMetricParameterError(
                f"{self.name}: '{field_name}' must be 1-dimensional (got {raw_arr.ndim}D)."
            )
        if raw_arr.size == 0:
            raise InvalidMetricParameterError(
                f"{self.name}: '{field_name}' must not be empty."
            )
        if raw_arr.dtype.kind == "b":
            raise InvalidMetricParameterError(
                f"{self.name}: '{field_name}' must not contain boolean values."
            )
        if raw_arr.dtype == object:
            if any(
                is_bool(v) or not isinstance(v, (int, float, np.integer, np.floating))
                for v in raw_arr
            ):
                raise InvalidMetricParameterError(
                    f"{self.name}: '{field_name}' must contain only real numeric values."
                )
        elif raw_arr.dtype.kind not in ("i", "u", "f"):
            raise InvalidMetricParameterError(
                f"{self.name}: '{field_name}' must contain only real numeric values "
                f"(got dtype {raw_arr.dtype})."
            )

        arr = raw_arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr)):
            raise InvalidMetricParameterError(
                f"{self.name}: '{field_name}' must contain only finite numbers (no NaN/Inf)."
            )
        return arr

    @abstractmethod
    def _compute_error(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Tính sai số trên hai mảng NumPy `float64` đã được xác thực."""


class MSE(BaseRatingMetric):
    """Mean Squared Error: trung bình bình phương sai số."""

    @property
    def name(self) -> str:
        return "MSE"

    def _compute_error(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean((y_true - y_pred) ** 2))


class RMSE(BaseRatingMetric):
    """Root Mean Squared Error: căn bậc hai của MSE."""

    @property
    def name(self) -> str:
        return "RMSE"

    def _compute_error(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


class MAE(BaseRatingMetric):
    """Mean Absolute Error: trung bình trị tuyệt đối của sai số."""

    @property
    def name(self) -> str:
        return "MAE"

    def _compute_error(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.abs(y_true - y_pred)))
