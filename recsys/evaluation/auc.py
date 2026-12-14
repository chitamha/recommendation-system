"""Độ đo xếp hạng ROC-AUC (`AUCMetric`) tính trong thời gian tuyến tính O(N)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from recsys.evaluation.base import BaseMetric


class AUCMetric(BaseMetric):
    """ROC-AUC đo xác suất mục phù hợp được xếp hạng cao hơn mục không phù hợp.

    Công thức:
        AUC = (1 / (|P| * |N|)) * sum_{i in P} sum_{j in N} I[rank(i) < rank(j)]

    Trong đó `P = ground_truth` và `N` là các mục ngoài `ground_truth` xuất hiện
    trong `top_k_recs` (đã khử trùng lặp). Các mục thuộc `ground_truth` không nằm
    trong `top_k_recs` được xem là xếp sau toàn bộ các mục âm.
    """

    @property
    def name(self) -> str:
        """Tên định danh của độ đo."""
        return "AUC"

    def _compute_metric(
        self,
        ground_truth: set[Any],
        top_k_recs: Sequence[Any],
        k: int,
    ) -> float:
        if not ground_truth or not top_k_recs:
            return 0.0

        hits_so_far = 0
        correct_pairs = 0
        n_neg = 0
        seen: set[Any] = set()

        for item in top_k_recs:
            if item in seen:
                continue
            seen.add(item)
            if item in ground_truth:
                hits_so_far += 1
            else:
                # Mỗi mục âm đứng sau `hits_so_far` mục dương tạo thành tương ứng từng đó cặp đúng.
                correct_pairs += hits_so_far
                n_neg += 1

        n_pos = len(ground_truth)
        if n_pos == 0 or n_neg == 0:
            return 0.0

        return float(correct_pairs) / float(n_pos * n_neg)

    def compute_full(
        self,
        ground_truth: Sequence[Any] | set[Any],
        recommendations: Sequence[Any],
    ) -> float:
        """Tính ROC-AUC trên toàn bộ danh sách ứng viên với `k = max(1, len(recommendations))`."""
        if not ground_truth or not recommendations:
            return 0.0
        return self.compute(
            ground_truth=ground_truth,
            recommendations=recommendations,
            k=max(1, len(recommendations)),
        )
