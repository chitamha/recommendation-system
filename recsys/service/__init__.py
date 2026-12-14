"""Service Layer Package.

Cung cấp `RecommendationService` (Facade) và các DTO phản hồi bất biến.
"""

from recsys.service.dto import (
    RatingPredictionResponse,
    RecommendationResponse,
    RecommendedItem,
)
from recsys.service.service import RecommendationService

__all__ = [
    "RatingPredictionResponse",
    "RecommendationResponse",
    "RecommendationService",
    "RecommendedItem",
]
