"""Mô hình gợi ý cơ sở theo mức độ phổ biến (`PopularityRecommender`)."""

from __future__ import annotations

import numpy as np

from recsys._validation import is_valid_finite_float
from recsys.data.dataset import MovieLensDataset
from recsys.exceptions import HyperparameterError
from recsys.models.base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    """Mô hình gợi ý không cá nhân hóa dựa trên số lượt hoặc điểm trung bình Bayes."""

    SUPPORTED_STRATEGIES: tuple[str, ...] = ("count", "bayesian_rating")

    def __init__(self, strategy: str = "count", prior_weight: float = 10.0) -> None:
        super().__init__(model_name="PopularityRecommender")
        if strategy not in self.SUPPORTED_STRATEGIES:
            raise HyperparameterError(
                "strategy", strategy, f"Must be one of {self.SUPPORTED_STRATEGIES}"
            )
        if not is_valid_finite_float(prior_weight, min_value=0.0):
            raise HyperparameterError(
                "prior_weight", prior_weight, "Must be a finite non-negative number"
            )

        self.strategy = strategy
        self.prior_weight = float(prior_weight)
        # Chỉ chiến lược bayesian_rating mới cho đầu ra nằm trên thang điểm đánh giá.
        self.predicts_ratings: bool = strategy != "count"
        self._item_scores: np.ndarray | None = None

    @property
    def name(self) -> str:
        """Tên định danh mô hình kèm chiến lược phổ biến đang dùng."""
        return f"PopularityRecommender({self.strategy})"

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        num_items = dataset.num_items
        scores = np.zeros(num_items, dtype=np.float32)
        global_mean = dataset.global_mean_rating

        for i_idx in range(num_items):
            ratings_dict = dataset.get_item_ratings(i_idx)
            count = len(ratings_dict)

            if self.strategy == "count":
                scores[i_idx] = float(count)
            else:
                if count == 0:
                    scores[i_idx] = float(global_mean)
                else:
                    item_mean = sum(ratings_dict.values()) / count
                    m = self.prior_weight
                    scores[i_idx] = float(
                        (count * item_mean + m * global_mean) / (count + m)
                    )

        self._item_scores = scores

    def _predict_one(self, user_idx: int, item_idx: int) -> float:
        assert self._item_scores is not None
        if 0 <= item_idx < len(self._item_scores):
            return float(self._item_scores[item_idx])
        return 0.0

    def _predict_all_items(self, user_idx: int) -> np.ndarray:
        assert self._item_scores is not None
        return self._item_scores.copy()
