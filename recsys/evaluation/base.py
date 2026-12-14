"""Lớp cơ sở trừu tượng `BaseMetric` cho các độ đo xếp hạng Top-K."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from recsys._validation import is_valid_int
from recsys.exceptions import InvalidMetricParameterError


class BaseMetric(ABC):
    """Lớp cơ sở trừu tượng cho các độ đo xếp hạng Top-K (Template Method Pattern)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tên ngắn của độ đo đánh giá."""

    def compute(
        self,
        ground_truth: Sequence[Any] | set[Any],
        recommendations: Sequence[Any],
        k: int,
    ) -> float:
        """Xác thực tham số `k` và tính điểm độ đo trên danh sách gợi ý Top-K."""
        if not is_valid_int(k, min_value=1):
            raise InvalidMetricParameterError(
                f"k must be a positive integer, got {k}", k=k
            )
        k_int = int(k)

        truth_set = (
            ground_truth if isinstance(ground_truth, set) else set(ground_truth)
        )
        if not truth_set or not recommendations:
            return 0.0

        top_k_recs = recommendations[:k_int]
        return float(self._compute_metric(truth_set, top_k_recs, k_int))

    @abstractmethod
    def _compute_metric(
        self,
        ground_truth: set[Any],
        top_k_recs: Sequence[Any],
        k: int,
    ) -> float:
        """Cài đặt công thức tính độ đo cụ thể tại lớp con."""
