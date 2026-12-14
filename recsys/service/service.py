"""Dịch vụ Gợi ý (`RecommendationService`) theo mẫu Facade và Strategy Pattern.

Cung cấp giao diện thống nhất cho lớp ứng dụng:
- Thực thi gợi ý và dự đoán điểm số trên mô hình đang kích hoạt.
- Chuyển đổi thuật toán gợi ý ngay lúc chạy (`switch_model`).
- Dự phòng an toàn cho người dùng mới (`cold-start fallback`).
- Làm giàu kết quả bằng metadata từ `Dataset` (tên phim, thể loại, metadata).
"""

from __future__ import annotations

import time
from typing import Any

from recsys._validation import is_bool, is_valid_id, is_valid_int
from recsys.data.dataset import Dataset
from recsys.exceptions import (
    InvalidParameterError,
    ItemNotFoundError,
    ModelNotTrainedError,
    ServiceConfigurationError,
    UserNotFoundError,
)
from recsys.models.base import BaseRecommender
from recsys.models.popularity import PopularityRecommender
from recsys.service.dto import (
    RatingPredictionResponse,
    RecommendationResponse,
    RecommendedItem,
)


class RecommendationService:
    """Facade điều phối giữa dữ liệu, mô hình gợi ý và cơ chế dự phòng Cold-Start."""

    def __init__(
        self,
        model: BaseRecommender,
        dataset: Dataset,
        fallback_model: BaseRecommender | None = None,
        allow_cold_start_fallback: bool = True,
    ) -> None:
        if not isinstance(model, BaseRecommender):
            raise ServiceConfigurationError(
                "Model must be an instance of BaseRecommender."
            )
        if not isinstance(dataset, Dataset):
            raise ServiceConfigurationError("Dataset must be an instance of Dataset.")
        if fallback_model is not None and not isinstance(
            fallback_model, BaseRecommender
        ):
            raise ServiceConfigurationError(
                "fallback_model must be an instance of BaseRecommender or None."
            )
        if not is_bool(allow_cold_start_fallback):
            raise ServiceConfigurationError(
                "allow_cold_start_fallback must be a boolean."
            )

        self._model = model
        self._dataset = dataset
        self._allow_cold_start_fallback = bool(allow_cold_start_fallback)

        if fallback_model is None and self._allow_cold_start_fallback:
            self._fallback_model: BaseRecommender | None = PopularityRecommender(
                strategy="count"
            )
            if not self._fallback_model.is_fitted and not dataset.is_empty:
                self._fallback_model.fit(dataset)
        else:
            self._fallback_model = fallback_model

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def model(self) -> BaseRecommender:
        """Mô hình gợi ý chính đang được kích hoạt."""
        return self._model

    @property
    def fallback_model(self) -> BaseRecommender | None:
        """Mô hình dự phòng cho người dùng Cold-Start."""
        return self._fallback_model

    @property
    def dataset(self) -> Dataset:
        """Tập dữ liệu mà dịch vụ đang phục vụ."""
        return self._dataset

    # -------------------------------------------------------------------------
    # Strategy Pattern: Runtime Model Swapping
    # -------------------------------------------------------------------------

    def switch_model(
        self, new_model: BaseRecommender, fit_if_needed: bool = True
    ) -> None:
        """Hoán đổi mô hình gợi ý ngay lúc chạy (Strategy Pattern)."""
        if not isinstance(new_model, BaseRecommender):
            raise ServiceConfigurationError(
                "new_model must be an instance of BaseRecommender."
            )

        is_foreign_fitted = (
            new_model.is_fitted
            and new_model.dataset is not None
            and new_model.dataset is not self._dataset
        )
        if is_foreign_fitted and not fit_if_needed:
            raise ServiceConfigurationError(
                f"Model '{new_model.name}' was trained on a different dataset than the service dataset."
            )
        if fit_if_needed and (not new_model.is_fitted or is_foreign_fitted):
            new_model.fit(self._dataset)

        self._model = new_model

    @staticmethod
    def _validate_entity_id(param_name: str, value: Any) -> None:
        if not is_valid_id(value):
            label = (
                "User ID"
                if param_name == "user_id"
                else ("Item ID" if param_name == "item_id" else param_name)
            )
            raise InvalidParameterError(
                param_name,
                value,
                f"{label} cannot be empty, null, boolean, or NaN/Inf",
            )

    def _enrich_recommendations(
        self, raw_recs: list[tuple[Any, float]]
    ) -> list[RecommendedItem]:
        """Gắn metadata phim từ `Dataset` vào danh sách cặp `(item_id, score)`."""
        enriched: list[RecommendedItem] = []
        for rank, (item_id, score) in enumerate(raw_recs, start=1):
            title = ""
            genres: list[str] = []
            meta: dict[str, Any] = {}

            if self._dataset.has_item(item_id):
                item_entity = self._dataset.get_item(item_id)
                title = item_entity.title
                genres = list(item_entity.genres)
                meta = dict(item_entity.metadata)

            enriched.append(
                RecommendedItem(
                    item_id=item_id,
                    score=float(score),
                    rank=rank,
                    title=title,
                    genres=genres,
                    metadata=meta,
                )
            )
        return enriched

    # -------------------------------------------------------------------------
    # Primary Service Methods
    # -------------------------------------------------------------------------

    def recommend(
        self,
        user_id: Any,
        k: int = 10,
        filter_interacted: bool = True,
    ) -> RecommendationResponse:
        """Tạo danh sách Top-K gợi ý kèm metadata và thông tin chiến lược sử dụng."""
        start_time = time.perf_counter()

        if not is_valid_int(k, min_value=1):
            raise InvalidParameterError("k", k, "Parameter k must be a positive integer")
        k_int = int(k)
        self._validate_entity_id("user_id", user_id)

        if not self._model.is_fitted:
            raise ModelNotTrainedError(self._model.name)

        is_cold_start = False
        strategy_used = "Personalized"
        raw_recs: list[tuple[Any, float]] = []

        if not self._dataset.has_user(user_id):
            if not self._allow_cold_start_fallback:
                raise UserNotFoundError(user_id)

            is_cold_start = True
            strategy_used = "Cold-Start Fallback (Popularity)"

            if self._fallback_model is not None:
                if not self._fallback_model.is_fitted:
                    self._fallback_model.fit(self._dataset)
                if self._dataset.num_users > 0:
                    first_user_id = self._dataset.get_user_id(0)
                    raw_recs = self._fallback_model.recommend(
                        user_id=first_user_id, k=k_int, filter_interacted=False
                    )
        else:
            raw_recs = self._model.recommend(
                user_id=user_id, k=k_int, filter_interacted=filter_interacted
            )

        enriched_items = self._enrich_recommendations(raw_recs)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return RecommendationResponse(
            user_id=user_id,
            items=enriched_items,
            k=k_int,
            model_name=self._model.name,
            is_cold_start=is_cold_start,
            strategy_used=strategy_used,
            latency_ms=latency_ms,
        )

    def predict_rating(self, user_id: Any, item_id: Any) -> RatingPredictionResponse:
        """Dự đoán điểm đánh giá của `user_id` cho `item_id` (hỗ trợ cold-start fallback)."""
        start_time = time.perf_counter()

        self._validate_entity_id("user_id", user_id)
        self._validate_entity_id("item_id", item_id)

        if not self._model.is_fitted:
            raise ModelNotTrainedError(self._model.name)
        if not self._dataset.has_item(item_id):
            raise ItemNotFoundError(item_id)

        item_entity = self._dataset.get_item(item_id)
        is_cold_start = False

        if not self._dataset.has_user(user_id):
            if not self._allow_cold_start_fallback:
                raise UserNotFoundError(user_id)
            is_cold_start = True
            item_ratings = self._dataset.get_item_ratings(
                self._dataset.get_item_idx(item_id)
            )
            pred = (
                sum(item_ratings.values()) / len(item_ratings)
                if item_ratings
                else self._dataset.global_mean_rating
            )
        else:
            if not bool(getattr(self._model, "predicts_ratings", True)):
                raise ServiceConfigurationError(
                    f"Active model '{self._model.name}' optimizes implicit ranking "
                    "(predicts_ratings=False) and does not predict explicit ratings."
                )
            pred = self._model.predict(user_id=user_id, item_id=item_id)

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return RatingPredictionResponse(
            user_id=user_id,
            item_id=item_id,
            predicted_rating=float(pred),
            item_title=item_entity.title,
            model_name=self._model.name,
            is_cold_start=is_cold_start,
            latency_ms=latency_ms,
        )

    def get_user_history(self, user_id: Any) -> list[dict[str, Any]]:
        """Trả về lịch sử các phim mà `user_id` đã đánh giá kèm metadata."""
        self._validate_entity_id("user_id", user_id)
        if not self._dataset.has_user(user_id):
            raise UserNotFoundError(user_id)

        result: list[dict[str, Any]] = []
        for item_id, rating in self._dataset.get_user_history_ids(user_id):
            item_entity = self._dataset.get_item(item_id)
            result.append(
                {
                    "item_id": item_id,
                    "rating": rating,
                    "title": item_entity.title,
                    "genres": list(item_entity.genres),
                }
            )
        return result

    def get_system_status(self) -> dict[str, Any]:
        """Trả về trạng thái vận hành hiện tại và thống kê dữ liệu của dịch vụ."""
        return {
            "service_status": "ONLINE",
            "model_name": self._model.name,
            "model_fitted": self._model.is_fitted,
            "dataset_name": self._dataset.name,
            "total_users": self._dataset.num_users,
            "total_items": self._dataset.num_items,
            "total_interactions": self._dataset.num_interactions,
            "sparsity": round(self._dataset.sparsity, 4),
            "cold_start_fallback_enabled": self._allow_cold_start_fallback,
            "fallback_model": (
                self._fallback_model.name if self._fallback_model else None
            ),
        }
