"""Lớp cơ sở trừu tượng `BaseRecommender` cho toàn bộ các mô hình gợi ý."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypeVar

import numpy as np

from recsys._validation import is_valid_int
from recsys.data.dataset import MovieLensDataset
from recsys.exceptions import (
    EmptyDatasetError,
    InvalidParameterError,
    ItemNotFoundError,
    ModelNotTrainedError,
    UserNotFoundError,
)

# Giữ TypeVar thay cho typing.Self để đảm bảo tương thích Python 3.10+.
SelfT = TypeVar("SelfT", bound="BaseRecommender")


class BaseRecommender(ABC):
    """Lớp cơ sở trừu tượng định nghĩa vòng đời và hợp đồng chung của mọi mô hình gợi ý."""

    predicts_ratings: bool = True

    def __init__(self, model_name: str = "BaseRecommender") -> None:
        self.model_name = model_name
        self._dataset: MovieLensDataset | None = None
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Trả về `True` nếu mô hình đã hoàn tất huấn luyện."""
        return self._is_fitted

    @property
    def dataset(self) -> MovieLensDataset | None:
        """Tập dữ liệu mà mô hình đang gắn kết."""
        return self._dataset

    @dataset.setter
    def dataset(self, dataset: MovieLensDataset | None) -> None:
        self._dataset = dataset

    @property
    @abstractmethod
    def name(self) -> str:
        """Tên định danh của mô hình kèm cấu hình siêu tham số."""

    def fit(self: SelfT, dataset: Any) -> SelfT:  # noqa: PYI019
        """Huấn luyện mô hình trên `dataset`; tự hoàn nguyên trạng thái cũ nếu lỗi."""
        if dataset is None or getattr(dataset, "is_empty", False):
            raise EmptyDatasetError("Không thể train trên dataset rỗng.")

        prev_dataset = self._dataset
        prev_fitted = self._is_fitted
        self._dataset = dataset
        try:
            self._fit_model(dataset)
        except Exception:
            self._dataset = prev_dataset
            self._is_fitted = prev_fitted
            raise
        self._is_fitted = True
        return self

    def predict(self, user_id: Any, item_id: Any) -> float:
        """Dự đoán điểm số hoặc độ phù hợp cho cặp `(user_id, item_id)`."""
        self._check_is_fitted()
        assert self._dataset is not None

        if not self._dataset.has_user(user_id):
            raise UserNotFoundError(user_id)
        if not self._dataset.has_item(item_id):
            raise ItemNotFoundError(item_id)

        user_idx = self._dataset.get_user_idx(user_id)
        item_idx = self._dataset.get_item_idx(item_id)
        return float(self._predict_one(user_idx, item_idx))

    def recommend(
        self,
        user_id: Any,
        k: int = 10,
        filter_interacted: bool = True,
        filter_seen: bool | None = None,
    ) -> list[tuple[Any, float]]:
        """Trả về danh sách Top-K `(item_id, score)` sắp xếp giảm dần cho `user_id`."""
        self._check_is_fitted()
        assert self._dataset is not None

        if filter_seen is not None:
            filter_interacted = filter_seen

        if not is_valid_int(k, min_value=1):
            raise InvalidParameterError("k", k, "must be a positive integer")
        k_int = int(k)

        if not self._dataset.has_user(user_id):
            raise UserNotFoundError(user_id)

        user_idx = self._dataset.get_user_idx(user_id)
        scores = self._predict_all_items(user_idx).copy()

        if filter_interacted:
            seen_dict = self._dataset.get_user_ratings(user_idx)
            for i_idx in seen_dict:
                if 0 <= i_idx < len(scores):
                    scores[i_idx] = -np.inf

        num_candidates = int(np.sum(np.isfinite(scores)))
        effective_k = min(k_int, num_candidates)
        if effective_k == 0:
            return []

        if effective_k < len(scores):
            top_k_indices = np.argpartition(-scores, effective_k - 1)[:effective_k]
            top_k_indices = top_k_indices[np.argsort(-scores[top_k_indices])]
        else:
            top_k_indices = np.argsort(-scores)[:effective_k]

        recommendations: list[tuple[Any, float]] = []
        for idx in top_k_indices:
            score = float(scores[idx])
            if np.isfinite(score):
                item_id = self._dataset.get_item_id(int(idx))
                recommendations.append((item_id, score))

        return recommendations

    @abstractmethod
    def _fit_model(self, dataset: Any) -> None:
        """Cài đặt thuật toán huấn luyện cụ thể ở lớp con."""

    @abstractmethod
    def _predict_one(self, user_idx: int, item_idx: int) -> float:
        """Tính điểm dự đoán cho một cặp chỉ số nội bộ `(user_idx, item_idx)`."""

    @abstractmethod
    def _predict_all_items(self, user_idx: int) -> np.ndarray:
        """Tính vector điểm dự đoán trên toàn bộ danh mục cho `user_idx`."""

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise ModelNotTrainedError(self.name)

    def __repr__(self) -> str:
        state = "fitted" if self.is_fitted else "unfitted"
        return f"{self.__class__.__name__}(name={self.name!r}, state={state})"
