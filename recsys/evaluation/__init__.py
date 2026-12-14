"""Evaluation Layer Package.

Cung cấp các độ đo xếp hạng Top-K (`BaseMetric`, `PrecisionAtK`, `RecallAtK`,
`NDCGAtK`, `MAPAtK`, `HitRateAtK`, `MRRAtK`, `AUCMetric`), độ đo sai số dự đoán
điểm số (`BaseRatingMetric`, `MSE`, `RMSE`, `MAE`) và bộ điều phối đánh giá
(`ModelEvaluator`, `ExtendedModelEvaluator`).
"""

from recsys.evaluation.auc import AUCMetric
from recsys.evaluation.base import BaseMetric
from recsys.evaluation.evaluator import ModelEvaluator
from recsys.evaluation.extended_evaluator import ExtendedModelEvaluator
from recsys.evaluation.metrics import (
    HitRateAtK,
    MAPAtK,
    MRRAtK,
    NDCGAtK,
    PrecisionAtK,
    RecallAtK,
)
from recsys.evaluation.rating_metrics import MAE, MSE, RMSE, BaseRatingMetric

__all__ = [
    "MAE",
    "MSE",
    "RMSE",
    "AUCMetric",
    "BaseMetric",
    "BaseRatingMetric",
    "ExtendedModelEvaluator",
    "HitRateAtK",
    "MAPAtK",
    "MRRAtK",
    "ModelEvaluator",
    "NDCGAtK",
    "PrecisionAtK",
    "RecallAtK",
]
