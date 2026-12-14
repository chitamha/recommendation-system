"""Các đối tượng truyền dữ liệu (DTO) bất biến trả về từ `RecommendationService`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RecommendedItem:
    """Một vật phẩm được gợi ý kèm thứ hạng, điểm số và metadata hiển thị."""

    item_id: Any
    score: float
    rank: int
    title: str = ""
    genres: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "genres", list(self.genres))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Chuyển đổi mục gợi ý sang từ điển thuần để tuần tự hóa."""
        return {
            "rank": self.rank,
            "item_id": self.item_id,
            "title": self.title,
            "score": round(self.score, 4),
            "genres": list(self.genres),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RecommendationResponse:
    """Kết quả trả về cho một yêu cầu gợi ý Top-K."""

    user_id: Any
    items: list[RecommendedItem]
    k: int
    model_name: str
    is_cold_start: bool = False
    strategy_used: str = "Personalized"
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", list(self.items))

    def to_dict(self) -> dict[str, Any]:
        """Chuyển đổi phản hồi gợi ý sang từ điển thuần."""
        return {
            "user_id": self.user_id,
            "k": self.k,
            "model_name": self.model_name,
            "is_cold_start": self.is_cold_start,
            "strategy_used": self.strategy_used,
            "latency_ms": round(self.latency_ms, 2),
            "recommendations": [item.to_dict() for item in self.items],
        }


@dataclass(frozen=True)
class RatingPredictionResponse:
    """Kết quả trả về cho một yêu cầu dự đoán điểm đánh giá cụ thể."""

    user_id: Any
    item_id: Any
    predicted_rating: float
    model_name: str
    item_title: str = ""
    is_cold_start: bool = False
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Chuyển đổi phản hồi dự đoán điểm số sang từ điển thuần."""
        return {
            "user_id": self.user_id,
            "item_id": self.item_id,
            "item_title": self.item_title,
            "predicted_rating": round(self.predicted_rating, 3),
            "model_name": self.model_name,
            "is_cold_start": self.is_cold_start,
            "latency_ms": round(self.latency_ms, 2),
        }
