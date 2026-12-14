"""Bộ đánh giá mở rộng `ExtendedModelEvaluator` kế thừa `ModelEvaluator`.

Bổ sung độ đo ROC-AUC toàn danh mục (`AUCMetric`) và nhóm độ đo sai số dự đoán
điểm số (`RMSE`, `MSE`, `MAE`) mà vẫn kế thừa nguyên vẹn `compare_models()`
nhờ tính đa hình của `evaluate()`.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from recsys._validation import is_valid_finite_float, validate_sequence_of
from recsys.data.dataset import MovieLensDataset
from recsys.evaluation.auc import AUCMetric
from recsys.evaluation.base import BaseMetric
from recsys.evaluation.evaluator import ModelEvaluator
from recsys.evaluation.rating_metrics import MAE, MSE, RMSE, BaseRatingMetric
from recsys.exceptions import InvalidMetricParameterError
from recsys.models.base import BaseRecommender

logger = logging.getLogger(__name__)


class ExtendedModelEvaluator(ModelEvaluator):
    """Mở rộng `ModelEvaluator` với `AUCMetric` toàn danh mục và `RMSE`/`MSE`/`MAE`."""

    def __init__(
        self,
        metrics: Sequence[BaseMetric] | None = None,
        auc_metric: AUCMetric | None = None,
        rating_metrics: Sequence[BaseRatingMetric] | None = None,
        clip_range: tuple[float, float] | None = (1.0, 5.0),
        include_auc: bool = True,
        include_rating_metrics: bool = True,
    ) -> None:
        super().__init__(metrics=metrics)

        self._clip_range: tuple[float, float] | None = self._validate_clip_range(
            clip_range
        )

        if auc_metric is not None and not isinstance(auc_metric, AUCMetric):
            raise InvalidMetricParameterError(
                f"Expected an AUCMetric instance or None, got {type(auc_metric).__name__}."
            )

        if rating_metrics is not None:
            validated_rating_metrics = validate_sequence_of(
                rating_metrics,
                BaseRatingMetric,
                field_name="rating_metrics",
                on_error=lambda msg: InvalidMetricParameterError(msg),
            )
        else:
            validated_rating_metrics = [RMSE(), MSE(), MAE()]

        self._auc_metric: AUCMetric | None = (
            (auc_metric if auc_metric is not None else AUCMetric())
            if include_auc
            else None
        )
        self._rating_metrics: list[BaseRatingMetric] = (
            validated_rating_metrics if include_rating_metrics else []
        )

    @staticmethod
    def _validate_clip_range(clip_range: Any) -> tuple[float, float] | None:
        if clip_range is None:
            return None
        if (
            not isinstance(clip_range, (tuple, list))
            or len(clip_range) != 2
            or not all(is_valid_finite_float(v) for v in clip_range)
            or float(clip_range[0]) > float(clip_range[1])
        ):
            raise InvalidMetricParameterError(
                f"clip_range must be a (low, high) pair of finite numbers with low <= high, got {clip_range!r}"
            )
        return float(clip_range[0]), float(clip_range[1])

    # -------------------------------------------------------------------------
    # Properties & Extension Methods
    # -------------------------------------------------------------------------

    @property
    def auc_metric(self) -> AUCMetric | None:
        """Độ đo ROC-AUC đang cấu hình (hoặc `None` nếu đã tắt)."""
        return self._auc_metric

    @property
    def rating_metrics(self) -> list[BaseRatingMetric]:
        """Bản sao danh sách độ đo sai số điểm số đang cấu hình."""
        return list(self._rating_metrics)

    @property
    def clip_range(self) -> tuple[float, float] | None:
        """Khoảng cắt ngưỡng điểm dự đoán khi tính `RMSE`/`MSE`/`MAE`."""
        return self._clip_range

    def add_rating_metric(self, metric: BaseRatingMetric) -> None:
        """Bổ sung thêm một độ đo sai số điểm số kế thừa `BaseRatingMetric`."""
        if not isinstance(metric, BaseRatingMetric):
            raise InvalidMetricParameterError(
                f"Expected a BaseRatingMetric instance, got {type(metric).__name__}."
            )
        self._rating_metrics.append(metric)

    # -------------------------------------------------------------------------
    # Polymorphic Evaluation
    # -------------------------------------------------------------------------

    def evaluate(
        self,
        model: BaseRecommender,
        train_dataset: MovieLensDataset,
        test_dataset: MovieLensDataset,
        k: int = 10,
        rating_threshold: float | None = 3.5,
        min_test_items: int = 1,
    ) -> dict[str, float]:
        """Đánh giá mô hình trên bộ độ đo Top-K, ROC-AUC toàn danh mục và `RMSE`/`MSE`/`MAE`."""
        results = super().evaluate(
            model=model,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            k=k,
            rating_threshold=rating_threshold,
            min_test_items=min_test_items,
        )

        if self._auc_metric is not None:
            results.update(
                self._evaluate_auc(
                    model=model,
                    train_dataset=train_dataset,
                    test_dataset=test_dataset,
                    rating_threshold=rating_threshold,
                    min_test_items=min_test_items,
                )
            )

        if self._rating_metrics:
            results.update(
                self._evaluate_rating(
                    model=model,
                    train_dataset=train_dataset,
                    test_dataset=test_dataset,
                )
            )

        return results

    def _evaluate_auc(
        self,
        model: BaseRecommender,
        train_dataset: MovieLensDataset,
        test_dataset: MovieLensDataset,
        rating_threshold: float | None,
        min_test_items: int,
    ) -> dict[str, float]:
        auc_metric = self._auc_metric
        assert auc_metric is not None

        ground_truth_by_user, eval_users = self._collect_eval_ground_truth(
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            rating_threshold=rating_threshold,
            min_test_items=min_test_items,
        )
        if not eval_users:
            return {auc_metric.name: 0.0}

        full_k = max(1, train_dataset.num_items)
        auc_scores: list[float] = []

        for u_id in eval_users:
            gt_items = ground_truth_by_user[u_id]
            try:
                recs = model.recommend(user_id=u_id, k=full_k, filter_seen=True)
                rec_item_ids = [item_id for item_id, _ in recs]
            except Exception as exc:  # noqa: BLE001 - bỏ qua user lỗi để đánh giá tiếp tập test
                logger.debug(
                    "Model %s failed during AUC recommend(user_id=%r): %r",
                    model.name,
                    u_id,
                    exc,
                )
                rec_item_ids = []

            # Dùng max(1, len(rec_item_ids)) tránh lỗi khi user đã xem hết toàn bộ catalog.
            score = auc_metric.compute(
                ground_truth=gt_items,
                recommendations=rec_item_ids,
                k=max(1, len(rec_item_ids)),
            )
            auc_scores.append(score)

        return {
            auc_metric.name: float(np.mean(auc_scores)) if auc_scores else 0.0
        }

    @staticmethod
    def _supports_rating_prediction(model: BaseRecommender) -> bool:
        """Kiểm tra mô hình có dự đoán điểm trên thang rating hay không."""
        return bool(getattr(model, "predicts_ratings", True))

    def _evaluate_rating(
        self,
        model: BaseRecommender,
        train_dataset: MovieLensDataset,
        test_dataset: MovieLensDataset,
    ) -> dict[str, float]:
        if not self._supports_rating_prediction(model):
            return {metric.name: float("nan") for metric in self._rating_metrics}

        y_true: list[float] = []
        y_pred: list[float] = []

        for inter in test_dataset.interactions:
            if not (
                train_dataset.has_user(inter.user_id)
                and train_dataset.has_item(inter.item_id)
            ):
                continue
            try:
                pred = float(model.predict(inter.user_id, inter.item_id))
            except Exception as exc:  # noqa: BLE001 - bỏ qua cặp lỗi dự đoán đơn lẻ
                logger.debug(
                    "Model %s failed during predict(%r, %r): %r",
                    model.name,
                    inter.user_id,
                    inter.item_id,
                    exc,
                )
                continue
            if not math.isfinite(pred):
                continue
            if self._clip_range is not None:
                low, high = self._clip_range
                pred = min(max(pred, low), high)
            y_true.append(float(inter.rating))
            y_pred.append(pred)

        if not y_true:
            return {metric.name: float("nan") for metric in self._rating_metrics}

        y_true_arr = np.asarray(y_true, dtype=np.float64)
        y_pred_arr = np.asarray(y_pred, dtype=np.float64)
        return {
            metric.name: metric.compute(y_true_arr, y_pred_arr)
            for metric in self._rating_metrics
        }
