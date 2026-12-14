"""Các độ đo xếp hạng Top-K chuẩn: Precision@K, Recall@K, NDCG@K, MAP@K, HitRate@K, MRR@K."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from recsys.evaluation.base import BaseMetric


class RecallAtK(BaseMetric):
    """Recall@K: Tỷ lệ các mục phù hợp được tìm thấy trong Top-K gợi ý."""

    @property
    def name(self) -> str:
        return "Recall"

    def _compute_metric(
        self,
        ground_truth: set[Any],
        top_k_recs: Sequence[Any],
        k: int,
    ) -> float:
        if not ground_truth:
            return 0.0
        return len(ground_truth.intersection(top_k_recs)) / float(len(ground_truth))


class NDCGAtK(BaseMetric):
    """Normalized Discounted Cumulative Gain (NDCG@K) có chiết khấu vị trí logarit.

    Công thức:
        DCG@K = sum_{i=1}^K rel_i / log2(i + 1)
        IDCG@K = sum_{i=1}^{min(K, |ground_truth|)} 1 / log2(i + 1)
    """

    @property
    def name(self) -> str:
        return "NDCG"

    def _compute_metric(
        self,
        ground_truth: set[Any],
        top_k_recs: Sequence[Any],
        k: int,
    ) -> float:
        dcg = 0.0
        seen_hits: set[Any] = set()
        for rank_idx, item in enumerate(top_k_recs):
            if item in ground_truth and item not in seen_hits:
                seen_hits.add(item)
                dcg += 1.0 / math.log2(rank_idx + 2)

        ideal_hits = min(k, len(ground_truth))
        if ideal_hits == 0:
            return 0.0

        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
        return dcg / idcg if idcg > 0 else 0.0


class PrecisionAtK(BaseMetric):
    """Precision@K: Tỷ lệ mục phù hợp trên tổng số `k` vị trí đầu tiên."""

    @property
    def name(self) -> str:
        return "Precision"

    def _compute_metric(
        self,
        ground_truth: set[Any],
        top_k_recs: Sequence[Any],
        k: int,
    ) -> float:
        return len(ground_truth.intersection(top_k_recs)) / float(k)


class HitRateAtK(BaseMetric):
    """HitRate@K: Chỉ báo nhị phân (`1.0` nếu Top-K chứa ít nhất một mục phù hợp)."""

    @property
    def name(self) -> str:
        return "HitRate"

    def _compute_metric(
        self,
        ground_truth: set[Any],
        top_k_recs: Sequence[Any],
        k: int,
    ) -> float:
        return 1.0 if any(item in ground_truth for item in top_k_recs) else 0.0


class MAPAtK(BaseMetric):
    """Mean Average Precision at K (MAP@K).

    Công thức:
        AP@K = (1 / min(K, |ground_truth|)) * sum_{i=1}^K (Precision@i * rel_i)
    """

    @property
    def name(self) -> str:
        return "MAP"

    def _compute_metric(
        self,
        ground_truth: set[Any],
        top_k_recs: Sequence[Any],
        k: int,
    ) -> float:
        hits = 0
        sum_precisions = 0.0
        seen_hits: set[Any] = set()

        for rank_idx, item in enumerate(top_k_recs):
            if item in ground_truth and item not in seen_hits:
                seen_hits.add(item)
                hits += 1
                sum_precisions += hits / float(rank_idx + 1)

        ideal_hits = min(k, len(ground_truth))
        if ideal_hits == 0:
            return 0.0
        return sum_precisions / float(ideal_hits)


class MRRAtK(BaseMetric):
    """Mean Reciprocal Rank at K (MRR@K): nghịch đảo thứ hạng của mục phù hợp đầu tiên."""

    @property
    def name(self) -> str:
        return "MRR"

    def _compute_metric(
        self,
        ground_truth: set[Any],
        top_k_recs: Sequence[Any],
        k: int,
    ) -> float:
        for rank_idx, item in enumerate(top_k_recs):
            if item in ground_truth:
                return 1.0 / float(rank_idx + 1)
        return 0.0
