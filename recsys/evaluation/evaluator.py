"""Bộ đánh giá mô hình `ModelEvaluator` áp dụng mẫu thiết kế Composition."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from recsys._validation import is_valid_int, validate_sequence_of
from recsys.data.dataset import MovieLensDataset
from recsys.evaluation.base import BaseMetric
from recsys.evaluation.metrics import (
    HitRateAtK,
    MAPAtK,
    NDCGAtK,
    PrecisionAtK,
    RecallAtK,
)
from recsys.exceptions import InvalidMetricParameterError
from recsys.models.base import BaseRecommender

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Điều phối đánh giá và đối sánh mô hình qua tập các chiến lược `BaseMetric`."""

    def __init__(self, metrics: Sequence[BaseMetric] | None = None) -> None:
        if metrics is None:
            self._metrics: list[BaseMetric] = [
                PrecisionAtK(),
                RecallAtK(),
                NDCGAtK(),
                MAPAtK(),
                HitRateAtK(),
            ]
        else:
            self._metrics = validate_sequence_of(
                metrics,
                BaseMetric,
                field_name="metrics",
                on_error=lambda msg: InvalidMetricParameterError(msg),
            )
        self._last_inference_time_s: float | None = None

    @property
    def metrics(self) -> list[BaseMetric]:
        """Bản sao danh sách các độ đo xếp hạng đang cấu hình."""
        return list(self._metrics)

    @property
    def last_inference_time_s(self) -> float | None:
        """Tổng thời gian sinh gợi ý (giây) ở lần gọi `evaluate()` gần nhất."""
        return self._last_inference_time_s

    def add_metric(self, metric: BaseMetric) -> None:
        """Bổ sung thêm một độ đo kế thừa `BaseMetric` vào bộ đánh giá."""
        if not isinstance(metric, BaseMetric):
            raise InvalidMetricParameterError(
                f"Expected a BaseMetric instance, got {type(metric).__name__}."
            )
        self._metrics.append(metric)

    @staticmethod
    def _collect_eval_ground_truth(
        train_dataset: MovieLensDataset,
        test_dataset: MovieLensDataset,
        rating_threshold: float | None,
        min_test_items: int,
    ) -> tuple[dict[Any, set[Any]], list[Any]]:
        """Trích xuất ground-truth tập test và danh sách user hợp lệ có mặt trong train."""
        ground_truth_by_user: dict[Any, set[Any]] = defaultdict(set)
        for inter in test_dataset.interactions:
            if rating_threshold is None or inter.rating >= rating_threshold:
                ground_truth_by_user[inter.user_id].add(inter.item_id)

        eval_users = [
            u_id
            for u_id, items in ground_truth_by_user.items()
            if train_dataset.has_user(u_id) and len(items) >= min_test_items
        ]
        return ground_truth_by_user, eval_users

    def evaluate(
        self,
        model: BaseRecommender,
        train_dataset: MovieLensDataset,
        test_dataset: MovieLensDataset,
        k: int = 10,
        rating_threshold: float | None = 3.5,
        min_test_items: int = 1,
    ) -> dict[str, float]:
        """Đánh giá một mô hình đã huấn luyện qua toàn bộ độ đo Top-K đã cấu hình."""
        if not model.is_fitted:
            raise ValueError(f"Model {model.name} must be fitted before evaluation.")

        if not is_valid_int(k, min_value=1):
            raise InvalidMetricParameterError(
                f"k must be a positive integer, got {k}", k=k
            )
        k_int = int(k)

        ground_truth_by_user, eval_users = self._collect_eval_ground_truth(
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            rating_threshold=rating_threshold,
            min_test_items=min_test_items,
        )

        if not eval_users:
            self._last_inference_time_s = 0.0
            empty_res: dict[str, float] = {
                f"{m.name}@{k_int}": 0.0 for m in self._metrics
            }
            empty_res["_num_eval_users"] = 0
            return empty_res

        metric_accumulators: dict[str, list[float]] = {m.name: [] for m in self._metrics}
        total_infer_time = 0.0

        for u_id in eval_users:
            gt_items = ground_truth_by_user[u_id]
            t_infer = time.perf_counter()
            try:
                recs = model.recommend(user_id=u_id, k=k_int, filter_seen=True)
                rec_item_ids = [item_id for item_id, _ in recs]
            except Exception as exc:  # noqa: BLE001 - fallback an toàn khi mô hình lỗi với 1 user
                logger.debug(
                    "Model %s failed during recommend(user_id=%r): %r",
                    model.name,
                    u_id,
                    exc,
                )
                rec_item_ids = []
            total_infer_time += time.perf_counter() - t_infer

            for metric in self._metrics:
                score = metric.compute(
                    ground_truth=gt_items, recommendations=rec_item_ids, k=k_int
                )
                metric_accumulators[metric.name].append(score)

        self._last_inference_time_s = total_infer_time
        results: dict[str, float] = {
            f"{m_name}@{k_int}": float(np.mean(scores)) if scores else 0.0
            for m_name, scores in metric_accumulators.items()
        }
        results["_num_eval_users"] = len(eval_users)
        return results

    def compare_models(
        self,
        models: Sequence[BaseRecommender],
        train_dataset: MovieLensDataset,
        test_dataset: MovieLensDataset,
        k: int = 10,
        rating_threshold: float | None = 3.5,
    ) -> pd.DataFrame:
        """Huấn luyện (nếu chưa fit) và đối sánh nhiều mô hình thành bảng `DataFrame`."""
        records: list[dict[str, Any]] = []
        for model in models:
            start_train = time.perf_counter()
            if not model.is_fitted:
                model.fit(train_dataset)
            train_time = time.perf_counter() - start_train

            self._last_inference_time_s = None
            start_eval = time.perf_counter()
            metrics_dict = self.evaluate(
                model=model,
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                k=k,
                rating_threshold=rating_threshold,
            )
            eval_time = time.perf_counter() - start_eval

            num_users = metrics_dict.pop("_num_eval_users", 0)
            infer_time = (
                self._last_inference_time_s
                if self._last_inference_time_s is not None
                else eval_time
            )
            latency_ms = (infer_time / max(1, num_users)) * 1000.0

            records.append(
                {
                    "Model": model.name,
                    **metrics_dict,
                    "Train Time (s)": round(train_time, 3),
                    "Inference Latency (ms/user)": round(latency_ms, 2),
                }
            )

        return pd.DataFrame(records)
