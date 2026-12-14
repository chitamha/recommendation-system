"""Bộ kiểm thử toàn diện cho Tầng Đánh Giá (Evaluation Layer)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest

from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction
from recsys.evaluation.base import BaseMetric
from recsys.evaluation.evaluator import ModelEvaluator
from recsys.evaluation.metrics import (
    HitRateAtK,
    MAPAtK,
    MRRAtK,
    NDCGAtK,
    PrecisionAtK,
    RecallAtK,
)
from recsys.exceptions import InvalidMetricParameterError
from recsys.models.base import BaseRecommender
from recsys.models.popularity import PopularityRecommender

# =============================================================================
# Mock Classes & Test Helpers
# =============================================================================


class DummyMetric(BaseMetric):
    """Độ đo giả lập phục vụ kiểm thử mở rộng BaseMetric."""

    @property
    def name(self) -> str:
        return "DummyMetric"

    def _compute_metric(
        self,
        ground_truth: set[Any],
        top_k_recs: Sequence[Any],
        k: int,
    ) -> float:
        return 0.42


class MockRecommender(BaseRecommender):
    """Mô hình giả lập (Mock) kiểm soát hành vi đề xuất và bắt lỗi cho ModelEvaluator."""

    def __init__(
        self,
        name: str = "MockRecommender",
        fixed_recommendations: list[tuple[Any, float]] | None = None,
        raise_on_recommend: bool = False,
    ) -> None:
        super().__init__(model_name=name)
        self._name = name
        self.fixed_recommendations = fixed_recommendations or []
        self.raise_on_recommend = raise_on_recommend
        self.recommend_calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return self._name

    def _fit_model(self, dataset: Any) -> None:
        pass

    def _predict_one(self, user_idx: int, item_idx: int) -> float:
        return 1.0

    def _predict_all_items(self, user_idx: int) -> np.ndarray:
        return np.ones(10, dtype=np.float32)

    def fit(self, dataset: Any) -> MockRecommender:
        super().fit(dataset)
        return self

    def recommend(
        self,
        user_id: Any,
        k: int = 10,
        filter_interacted: bool = True,
        filter_seen: bool | None = None,
    ) -> list[tuple[Any, float]]:
        self.recommend_calls.append({
            "user_id": user_id,
            "k": k,
            "filter_interacted": filter_interacted,
            "filter_seen": filter_seen,
        })
        if self.raise_on_recommend:
            raise RuntimeError(f"Simulated failure recommending for user {user_id}")
        return self.fixed_recommendations[:k]


# =============================================================================
# Pytest Fixtures
# =============================================================================

@pytest.fixture
def all_standard_metrics() -> list[BaseMetric]:
    """Cung cấp danh sách tất cả 6 thang đo xếp hạng chuẩn."""
    return [
        PrecisionAtK(),
        RecallAtK(),
        NDCGAtK(),
        MAPAtK(),
        HitRateAtK(),
        MRRAtK(),
    ]


@pytest.fixture
def eval_datasets() -> tuple[MovieLensDataset, MovieLensDataset]:
    """Cung cấp cặp tập dữ liệu train và test có cấu trúc kiểm soát chặt chẽ.

    Cấu trúc người dùng:
    - u1: Có trong train. Trong test có: i3 (rating 5.0 >= 3.5), i4 (rating 2.0 < 3.5).
    - u2: Có trong train. Trong test có: i2 (rating 4.0 >= 3.5).
    - u3 (cold test user): Chỉ xuất hiện trong test với i1 (rating 5.0), KHÔNG có trong train.
    - u4 (train-only user): Chỉ xuất hiện trong train, KHÔNG có tương tác nào trong test.
    - u5 (low-rating only user): Có trong train. Trong test có: i5 (rating 2.0 < 3.5).
    """
    train_ds = MovieLensDataset("EvalTrainDS")
    test_ds = MovieLensDataset("EvalTestDS")

    train_interactions = [
        Interaction("u1", "i1", 5.0),
        Interaction("u1", "i2", 4.0),
        Interaction("u2", "i1", 4.0),
        Interaction("u2", "i3", 3.0),
        Interaction("u4", "i2", 5.0),
        Interaction("u5", "i1", 4.0),
    ]
    for inter in train_interactions:
        train_ds.add_interaction(inter)

    test_interactions = [
        Interaction("u1", "i3", 5.0),
        Interaction("u1", "i4", 2.0),
        Interaction("u2", "i2", 4.0),
        Interaction("u3", "i1", 5.0),
        Interaction("u5", "i5", 2.0),
    ]
    for inter in test_interactions:
        test_ds.add_interaction(inter)

    return train_ds, test_ds


# =============================================================================
# 1. BaseMetric Contract & Invariants
# =============================================================================

class TestBaseMetricContract:
    """Kiểm thử tính bất biến và hợp đồng giao diện của lớp trừu tượng BaseMetric."""

    def test_direct_instantiation_raises_type_error(self) -> None:
        """Đảm bảo không thể khởi tạo trực tiếp BaseMetric vì là Abstract Base Class."""
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            BaseMetric()  # type: ignore

    def test_subclass_missing_abstract_methods_raises(self) -> None:
        """Đảm bảo lớp con thiếu abstract property hoặc abstract method sẽ không khởi tạo được."""
        class IncompleteMetricNoName(BaseMetric):
            def _compute_metric(self, ground_truth: set[Any], top_k_recs: Sequence[Any], k: int) -> float:
                return 0.0

        with pytest.raises(TypeError):
            IncompleteMetricNoName()  # type: ignore

        class IncompleteMetricNoCompute(BaseMetric):
            @property
            def name(self) -> str:
                return "Incomplete"

        with pytest.raises(TypeError):
            IncompleteMetricNoCompute()  # type: ignore

    def test_valid_subclass_computes_successfully(self) -> None:
        """Đảm bảo lớp con triển khai đầy đủ hợp đồng BaseMetric hoạt động trơn tru."""
        metric = DummyMetric()
        assert metric.name == "DummyMetric"
        score = metric.compute(ground_truth={1, 2}, recommendations=[1, 2, 3], k=2)
        assert score == 0.42

    @pytest.mark.parametrize("invalid_k", [0, -1, -5, -100, 2.5, "10", None, [], {}])
    def test_invalid_k_raises_invalid_metric_parameter_error(self, invalid_k: Any) -> None:
        """Kiểm tra việc từ chối k <= 0 hoặc k không phải kiểu int."""
        metric = PrecisionAtK()
        with pytest.raises(InvalidMetricParameterError) as exc_info:
            metric.compute(ground_truth={1, 2}, recommendations=[1, 2], k=invalid_k)
        assert "positive integer" in str(exc_info.value)
        assert exc_info.value.k == invalid_k

    def test_empty_ground_truth_returns_zero(self) -> None:
        """Kiểm tra tập ground_truth rỗng (set, list, tuple) luôn trả về 0.0."""
        metric = PrecisionAtK()
        assert metric.compute(ground_truth=set(), recommendations=[1, 2, 3], k=3) == 0.0
        assert metric.compute(ground_truth=[], recommendations=[1, 2, 3], k=3) == 0.0
        assert metric.compute(ground_truth=(), recommendations=[1, 2, 3], k=3) == 0.0

    def test_empty_recommendations_returns_zero(self) -> None:
        """Kiểm tra danh sách gợi ý rỗng luôn trả về 0.0."""
        metric = RecallAtK()
        assert metric.compute(ground_truth={1, 2}, recommendations=[], k=5) == 0.0

    def test_both_empty_returns_zero(self) -> None:
        """Kiểm tra cả hai tập cùng rỗng trả về 0.0."""
        metric = NDCGAtK()
        assert metric.compute(ground_truth=set(), recommendations=[], k=10) == 0.0

    def test_recommendations_truncated_at_k(self) -> None:
        """Đảm bảo các mục vượt quá ngưỡng k hoàn toàn bị bỏ qua trong tính toán."""
        metric = PrecisionAtK()
        # Item 999 là item đúng nhưng nằm ngoài ngưỡng k=2
        gt = {999}
        recs = [1, 2, 999, 4, 5]
        score = metric.compute(ground_truth=gt, recommendations=recs, k=2)
        assert score == 0.0

    def test_ground_truth_sequence_conversion(self) -> None:
        """Kiểm tra ground_truth dạng list hoặc tuple được tự động ép thành set."""
        metric = PrecisionAtK()
        score_set = metric.compute(ground_truth={1, 2}, recommendations=[1, 2], k=2)
        score_list = metric.compute(ground_truth=[1, 2], recommendations=[1, 2], k=2)
        score_tuple = metric.compute(ground_truth=(1, 2), recommendations=[1, 2], k=2)
        assert score_set == score_list == score_tuple == 1.0


# =============================================================================
# 2. Precision@K Tests
# =============================================================================

class TestPrecisionAtK:
    """Kiểm thử độ đo PrecisionAtK: Precision@K = hits / k."""

    def test_name(self) -> None:
        assert PrecisionAtK().name == "Precision"

    def test_precision_perfect_match(self) -> None:
        """Tất cả k mục được đề xuất đều nằm trong ground_truth -> Precision = 1.0."""
        metric = PrecisionAtK()
        gt = {"a", "b", "c"}
        recs = ["a", "b", "c"]
        assert metric.compute(gt, recs, k=3) == 1.0

    def test_precision_zero_match(self) -> None:
        """Không có mục nào được đề xuất nằm trong ground_truth -> Precision = 0.0."""
        metric = PrecisionAtK()
        gt = {"a", "b"}
        recs = ["x", "y", "z"]
        assert metric.compute(gt, recs, k=3) == 0.0

    def test_precision_partial_match(self) -> None:
        """2 trên 4 mục đề xuất phù hợp -> Precision = 2 / 4 = 0.5."""
        metric = PrecisionAtK()
        gt = {"a", "c", "target"}
        recs = ["a", "x", "c", "y"]
        assert metric.compute(gt, recs, k=4) == 0.5

    def test_precision_denominator_is_always_k(self) -> None:
        """Mẫu số luôn là k kể cả khi độ dài danh sách gợi ý nhỏ hơn k."""
        metric = PrecisionAtK()
        gt = {1, 2}
        recs = [1, 2]  # len(recs) = 2, k = 4
        # hits = 2, k = 4 -> 2 / 4 = 0.5
        assert metric.compute(gt, recs, k=4) == 0.5

    def test_precision_position_invariance_in_top_k(self) -> None:
        """Precision chỉ quan tâm đến số lượng hit trong top-k, không phụ thuộc vị trí thứ tự."""
        metric = PrecisionAtK()
        gt = {10}
        score1 = metric.compute(gt, [10, 20, 30], k=3)
        score2 = metric.compute(gt, [20, 30, 10], k=3)
        assert score1 == score2 == 1.0 / 3.0


# =============================================================================
# 3. Recall@K Tests
# =============================================================================

class TestRecallAtK:
    """Kiểm thử độ đo RecallAtK: Recall@K = hits / |ground_truth|."""

    def test_name(self) -> None:
        assert RecallAtK().name == "Recall"

    def test_recall_perfect_score(self) -> None:
        """Tất cả các mục trong ground_truth đều có mặt trong top-k -> Recall = 1.0."""
        metric = RecallAtK()
        gt = {1, 2}
        recs = [1, 9, 2, 8]
        assert metric.compute(gt, recs, k=4) == 1.0

    def test_recall_zero_score(self) -> None:
        """Không có mục ground_truth nào trong top-k -> Recall = 0.0."""
        metric = RecallAtK()
        gt = {1, 2}
        recs = [3, 4, 5]
        assert metric.compute(gt, recs, k=3) == 0.0

    def test_recall_partial_score(self) -> None:
        """Tìm được 2 trong tổng số 4 mục ground_truth -> Recall = 2 / 4 = 0.5."""
        metric = RecallAtK()
        gt = {1, 2, 3, 4}
        recs = [1, 99, 2, 88]
        assert metric.compute(gt, recs, k=4) == 0.5

    def test_recall_when_ground_truth_larger_than_k(self) -> None:
        """Khi |ground_truth| > k, recall tối đa đạt được là k / |ground_truth|."""
        metric = RecallAtK()
        gt = set(range(10))  # 10 mục
        recs = list(range(5))  # 5 mục đúng trong top 5
        # 5 hits / 10 = 0.5
        assert metric.compute(gt, recs, k=5) == 0.5

    def test_recall_position_invariance_in_top_k(self) -> None:
        """Recall không phụ thuộc thứ tự vị trí xuất hiện của các mục trong top-k."""
        metric = RecallAtK()
        gt = {1, 2}
        score1 = metric.compute(gt, [1, 2, 3, 4], k=4)
        score2 = metric.compute(gt, [3, 4, 2, 1], k=4)
        assert score1 == score2 == 1.0


# =============================================================================
# 4. NDCG@K Tests
# =============================================================================

class TestNDCGAtK:
    """Kiểm thử độ đo NDCGAtK: Normalized Discounted Cumulative Gain."""

    def test_name(self) -> None:
        assert NDCGAtK().name == "NDCG"

    def test_ndcg_perfect_ranking(self) -> None:
        """Các mục ground_truth đứng đầu danh sách -> DCG = IDCG -> NDCG = 1.0."""
        metric = NDCGAtK()
        gt = {1, 2}
        recs = [1, 2, 3, 4]
        assert pytest.approx(metric.compute(gt, recs, k=4), rel=1e-6) == 1.0

    def test_ndcg_zero_hits(self) -> None:
        """Không có mục nào đúng -> NDCG = 0.0."""
        metric = NDCGAtK()
        gt = {1, 2}
        recs = [3, 4, 5]
        assert metric.compute(gt, recs, k=3) == 0.0

    def test_ndcg_ranking_sensitivity(self) -> None:
        """Xếp hạng mục đúng ở vị trí cao hơn phải cho điểm NDCG cao hơn rõ rệt."""
        metric = NDCGAtK()
        gt = {1}
        # Hit ở rank 1: DCG = 1 / log2(2) = 1.0, IDCG = 1.0 -> NDCG = 1.0
        score_rank_1 = metric.compute(gt, [1, 2, 3], k=3)
        # Hit ở rank 2: DCG = 1 / log2(3), IDCG = 1.0 -> NDCG = 1 / log2(3) ≈ 0.6309
        score_rank_2 = metric.compute(gt, [2, 1, 3], k=3)
        # Hit ở rank 3: DCG = 1 / log2(4) = 0.5, IDCG = 1.0 -> NDCG = 0.5
        score_rank_3 = metric.compute(gt, [2, 3, 1], k=3)

        assert score_rank_1 > score_rank_2 > score_rank_3
        assert pytest.approx(score_rank_1, rel=1e-6) == 1.0
        assert pytest.approx(score_rank_2, rel=1e-6) == 1.0 / math.log2(3)
        assert pytest.approx(score_rank_3, rel=1e-6) == 0.5

    def test_ndcg_exact_formula_verification(self) -> None:
        """Tính toán đối chiếu trực tiếp với công thức giải tích."""
        metric = NDCGAtK()
        gt = {10, 20}
        recs = [99, 10, 88, 20]  # rank 2 (index 1) và rank 4 (index 3)
        k = 4

        dcg = (1.0 / math.log2(1 + 2)) + (1.0 / math.log2(3 + 2))
        idcg = (1.0 / math.log2(0 + 2)) + (1.0 / math.log2(1 + 2))
        expected_ndcg = dcg / idcg

        actual = metric.compute(gt, recs, k=k)
        assert pytest.approx(actual, rel=1e-6) == expected_ndcg

    def test_ndcg_idcg_capped_by_k(self) -> None:
        """Khi |ground_truth| > k, IDCG chỉ tính tổng trên k mục tốt nhất."""
        metric = NDCGAtK()
        gt = {1, 2, 3, 4, 5}
        recs = [1, 2]
        k = 2
        # Lý tưởng trong top 2 là 2 mục đúng -> IDCG = 1/log2(2) + 1/log2(3)
        # DCG của recs [1, 2] = 1/log2(2) + 1/log2(3)
        # NDCG phải đạt tối đa 1.0!
        assert pytest.approx(metric.compute(gt, recs, k=k), rel=1e-6) == 1.0


# =============================================================================
# 5. HitRate@K Tests
# =============================================================================

class TestHitRateAtK:
    """Kiểm thử độ đo HitRateAtK: Chỉ báo nhị phân (1.0 nếu có ít nhất 1 hit)."""

    def test_name(self) -> None:
        assert HitRateAtK().name == "HitRate"

    def test_hit_rate_returns_one_on_hit(self) -> None:
        """Có ít nhất 1 mục đúng trong top-k trả về 1.0."""
        metric = HitRateAtK()
        gt = {"i1"}
        assert metric.compute(gt, ["i1", "i2", "i3"], k=3) == 1.0

    def test_hit_rate_multiple_hits_still_returns_one(self) -> None:
        """Nhiều mục đúng vẫn chỉ trả về 1.0 (nhị phân)."""
        metric = HitRateAtK()
        gt = {"i1", "i2", "i3"}
        assert metric.compute(gt, ["i1", "i2", "i3"], k=3) == 1.0

    def test_hit_rate_zero_hits_returns_zero(self) -> None:
        """Không có mục đúng nào trong top-k trả về 0.0."""
        metric = HitRateAtK()
        gt = {"i1"}
        assert metric.compute(gt, ["i2", "i3", "i4"], k=3) == 0.0

    def test_hit_rate_boundary_k(self) -> None:
        """Mục đúng nằm ở vị trí k trả về 1.0, nhưng ở k+1 thì trả về 0.0."""
        metric = HitRateAtK()
        gt = {"target"}
        recs = ["a", "b", "target", "d"]
        assert metric.compute(gt, recs, k=3) == 1.0  # target ở vị trí thứ 3 (index 2)
        assert metric.compute(gt, recs, k=2) == 0.0  # target bị cắt bỏ


# =============================================================================
# 6. MAP@K Tests
# =============================================================================

class TestMAPAtK:
    """Kiểm thử độ đo MAPAtK: Mean Average Precision at K."""

    def test_name(self) -> None:
        assert MAPAtK().name == "MAP"

    def test_map_perfect_score(self) -> None:
        """Tất cả mục đúng nằm ở đầu danh sách -> MAP = 1.0."""
        metric = MAPAtK()
        gt = {1, 2}
        recs = [1, 2, 3, 4]
        assert pytest.approx(metric.compute(gt, recs, k=4), rel=1e-6) == 1.0

    def test_map_zero_score(self) -> None:
        """Không có mục đúng nào trong top-k -> MAP = 0.0."""
        metric = MAPAtK()
        gt = {1, 2}
        recs = [3, 4, 5]
        assert metric.compute(gt, recs, k=3) == 0.0

    def test_map_ranking_sensitivity(self) -> None:
        """Vị trí xuất hiện của hit càng sớm thì MAP càng cao."""
        metric = MAPAtK()
        gt = {1}
        # Hit ở rank 1: AP = (1 / min(2, 1)) * (1/1) = 1.0
        score_rank_1 = metric.compute(gt, [1, 2], k=2)
        # Hit ở rank 2: AP = (1 / min(2, 1)) * (1/2) = 0.5
        score_rank_2 = metric.compute(gt, [2, 1], k=2)
        assert score_rank_1 > score_rank_2
        assert score_rank_1 == 1.0
        assert score_rank_2 == 0.5

    def test_map_exact_manual_calculation(self) -> None:
        """Kiểm tra đối chiếu với ví dụ tính tay chi tiết.

        GT = {10, 20} -> |GT| = 2
        Recs = [10, 99, 20, 88], k = 4
        ideal_hits = min(4, 2) = 2
        - Rank 1: item 10 -> hit=1, prec@1 = 1/1 = 1.0
        - Rank 2: item 99 -> miss
        - Rank 3: item 20 -> hit=2, prec@3 = 2/3 ≈ 0.66667
        - Rank 4: item 88 -> miss
        Tổng precision = 1.0 + 2/3 = 5/3
        AP@4 = (5/3) / 2 = 5/6 ≈ 0.8333333333333334
        """
        metric = MAPAtK()
        gt = {10, 20}
        recs = [10, 99, 20, 88]
        expected_ap = (1.0 + (2.0 / 3.0)) / 2.0
        actual = metric.compute(gt, recs, k=4)
        assert pytest.approx(actual, rel=1e-6) == expected_ap


# =============================================================================
# 7. MRRAtK Tests
# =============================================================================

class TestMRRAtK:
    """Kiểm thử độ đo MRRAtK: Mean Reciprocal Rank at K."""

    def test_name(self) -> None:
        assert MRRAtK().name == "MRR"

    @pytest.mark.parametrize(
        ("rank_index", "expected_mrr"),
        [
            (0, 1.0),            # Rank 1 -> 1/1 = 1.0
            (1, 0.5),            # Rank 2 -> 1/2 = 0.5
            (2, 1.0 / 3.0),      # Rank 3 -> 1/3 ≈ 0.3333
            (3, 0.25),           # Rank 4 -> 1/4 = 0.25
        ],
    )
    def test_mrr_first_hit_positions(self, rank_index: int, expected_mrr: float) -> None:
        """MRR bằng 1 / thứ hạng của mục đúng đầu tiên."""
        metric = MRRAtK()
        gt = {"target"}
        recs = ["noise"] * 4
        recs[rank_index] = "target"
        score = metric.compute(gt, recs, k=4)
        assert pytest.approx(score, rel=1e-6) == expected_mrr

    def test_mrr_multiple_hits_only_evaluates_first(self) -> None:
        """MRR chỉ quan tâm vị trí của mục đúng đầu tiên, bỏ qua các mục sau."""
        metric = MRRAtK()
        gt = {"a", "b"}
        # 'a' xuất hiện ở rank 2 (index 1), 'b' ở rank 3 (index 2)
        # Điểm số phải là 1 / 2 = 0.5
        recs = ["x", "a", "b", "y"]
        assert metric.compute(gt, recs, k=4) == 0.5

    def test_mrr_zero_hits_returns_zero(self) -> None:
        """Không có hit nào trong top-k trả về 0.0."""
        metric = MRRAtK()
        gt = {"a"}
        recs = ["b", "c", "d"]
        assert metric.compute(gt, recs, k=3) == 0.0

    def test_mrr_hit_outside_k_returns_zero(self) -> None:
        """Hit nằm ở vị trí k+1 bị cắt tỉa và trả về 0.0."""
        metric = MRRAtK()
        gt = {"target"}
        recs = ["noise1", "noise2", "target"]
        assert metric.compute(gt, recs, k=2) == 0.0


# =============================================================================
# 8. Common Mathematical Properties Across All Metrics
# =============================================================================

class TestCommonMetricProperties:
    """Kiểm thử các tính chất toán học cơ bản áp dụng cho toàn bộ các thang đo."""

    @pytest.mark.parametrize(
        "metric",
        [
            PrecisionAtK(),
            RecallAtK(),
            NDCGAtK(),
            MAPAtK(),
            HitRateAtK(),
            MRRAtK(),
        ],
    )
    def test_boundedness_in_unit_interval(self, metric: BaseMetric) -> None:
        """Mọi thang đo luôn cho kết quả trong khoảng [0.0, 1.0]."""
        test_cases = [
            ({1, 2}, [1, 2, 3], 3),
            ({1, 2}, [3, 4, 5], 3),
            ({1}, [2, 1], 2),
            ({1, 2, 3, 4}, [4, 3, 2, 1], 4),
            ({10}, [10], 1),
        ]
        for gt, recs, k in test_cases:
            score = metric.compute(gt, recs, k=k)
            assert 0.0 <= score <= 1.0, f"{metric.name} vượt quá khoảng [0, 1]: {score}"

    @pytest.mark.parametrize(
        "metric",
        [
            PrecisionAtK(),
            RecallAtK(),
            NDCGAtK(),
            MAPAtK(),
            HitRateAtK(),
            MRRAtK(),
        ],
    )
    def test_idempotence(self, metric: BaseMetric) -> None:
        """Gọi hàm compute nhiều lần với cùng dữ liệu đầu vào luôn cho kết quả bất biến."""
        gt = {"i1", "i2"}
        recs = ["i2", "i3", "i1"]
        score1 = metric.compute(gt, recs, k=3)
        score2 = metric.compute(gt, recs, k=3)
        assert score1 == score2

    @pytest.mark.parametrize(
        "metric",
        [
            PrecisionAtK(),
            RecallAtK(),
            NDCGAtK(),
            MAPAtK(),
            HitRateAtK(),
            MRRAtK(),
        ],
    )
    def test_supports_diverse_identifier_types(self, metric: BaseMetric) -> None:
        """Thang đo hoạt động chính xác với cả string, int, và tuple ID."""
        # Integer IDs
        s_int = metric.compute(ground_truth={101, 102}, recommendations=[101, 999], k=2)
        assert s_int > 0.0

        # String IDs
        s_str = metric.compute(ground_truth={"film_A", "film_B"}, recommendations=["film_A", "film_Z"], k=2)
        assert s_str > 0.0

        # Tuple IDs
        s_tuple = metric.compute(ground_truth={(1, "A"), (2, "B")}, recommendations=[(1, "A"), (3, "C")], k=2)
        assert s_tuple > 0.0

    @pytest.mark.parametrize(
        "metric",
        [
            PrecisionAtK(),
            RecallAtK(),
            NDCGAtK(),
            MAPAtK(),
            HitRateAtK(),
            MRRAtK(),
        ],
    )
    def test_monotonicity_improving_recommendations(self, metric: BaseMetric) -> None:
        """Thay thế một mục không phù hợp bằng mục phù hợp không bao giờ làm giảm điểm số."""
        gt = {1, 2}
        worse_recs = [99, 98]
        better_recs = [1, 98]

        worse_score = metric.compute(gt, worse_recs, k=2)
        better_score = metric.compute(gt, better_recs, k=2)
        assert better_score >= worse_score


# =============================================================================
# 9. ModelEvaluator Composition Pattern Tests
# =============================================================================

class TestModelEvaluatorComposition:
    """Kiểm thử tính Kết hợp (Composition) và quản lý thang đo của ModelEvaluator."""

    def test_default_metrics_initialization(self) -> None:
        """ModelEvaluator mặc định khởi tạo 5 thang đo tiêu chuẩn."""
        evaluator = ModelEvaluator()
        metric_names = [m.name for m in evaluator.metrics]
        assert len(evaluator.metrics) == 5
        assert "Precision" in metric_names
        assert "Recall" in metric_names
        assert "NDCG" in metric_names
        assert "MAP" in metric_names
        assert "HitRate" in metric_names

    def test_metrics_property_is_encapsulated_copy(self) -> None:
        """Thuộc tính metrics trả về bản sao nông, ngăn chặn việc sửa đổi trực tiếp từ bên ngoài."""
        evaluator = ModelEvaluator()
        retrieved_metrics = evaluator.metrics
        retrieved_metrics.clear()  # Sửa đổi list trả về
        assert len(evaluator.metrics) == 5, "Internal _metrics was modified via property!"

    def test_custom_metrics_injection(self) -> None:
        """Cho phép truyền danh sách thang đo tùy chỉnh khi khởi tạo."""
        custom_metrics = [MRRAtK(), PrecisionAtK()]
        evaluator = ModelEvaluator(metrics=custom_metrics)
        assert len(evaluator.metrics) == 2
        assert [m.name for m in evaluator.metrics] == ["MRR", "Precision"]

    def test_add_metric_dynamically(self) -> None:
        """Cho phép bổ sung thang đo mới vào bộ đánh giá khi đang chạy (add_metric)."""
        evaluator = ModelEvaluator()
        initial_count = len(evaluator.metrics)

        evaluator.add_metric(MRRAtK())
        assert len(evaluator.metrics) == initial_count + 1
        assert evaluator.metrics[-1].name == "MRR"

    def test_extensibility_with_custom_base_metric(self) -> None:
        """Đảm bảo nguyên lý Open-Closed (OCP): Có thể thêm thang đo mới kế thừa BaseMetric."""
        evaluator = ModelEvaluator(metrics=[DummyMetric()])
        assert len(evaluator.metrics) == 1
        assert evaluator.metrics[0].name == "DummyMetric"


# =============================================================================
# 10. ModelEvaluator.evaluate Execution Flow Tests
# =============================================================================

class TestModelEvaluatorEvaluateFlow:
    """Kiểm thử quy trình thực thi phương thức evaluate() của ModelEvaluator."""

    def test_evaluate_unfitted_model_raises_value_error(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """Mô hình chưa huấn luyện (is_fitted=False) phải ném ValueError."""
        train_ds, test_ds = eval_datasets
        unfitted_model = PopularityRecommender()
        evaluator = ModelEvaluator()

        with pytest.raises(ValueError, match="must be fitted before evaluation"):
            evaluator.evaluate(unfitted_model, train_ds, test_ds)

    def test_evaluate_output_structure_and_types(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """Kết quả trả về phải chứa các khóa metric theo định dạng '{metric_name}@{k}' và '_num_eval_users'."""
        train_ds, test_ds = eval_datasets
        model = PopularityRecommender().fit(train_ds)
        evaluator = ModelEvaluator(metrics=[PrecisionAtK(), RecallAtK()])

        results = evaluator.evaluate(
            model=model,
            train_dataset=train_ds,
            test_dataset=test_ds,
            k=5,
            rating_threshold=3.5,
        )

        assert isinstance(results, dict)
        assert "Precision@5" in results
        assert "Recall@5" in results
        assert "_num_eval_users" in results
        assert isinstance(results["Precision@5"], float)
        assert isinstance(results["Recall@5"], float)
        assert isinstance(results["_num_eval_users"], int)

    def test_evaluate_rating_threshold_filtering(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """rating_threshold lọc bỏ các tương tác test có rating nhỏ hơn ngưỡng quy định."""
        train_ds, test_ds = eval_datasets
        model = PopularityRecommender().fit(train_ds)
        evaluator = ModelEvaluator()

        # Với rating_threshold=3.5: u5 chỉ có rating 2.0 nên bị loại -> chỉ còn u1 và u2
        res_threshold = evaluator.evaluate(
            model, train_ds, test_ds, k=5, rating_threshold=3.5, min_test_items=1
        )
        assert res_threshold["_num_eval_users"] == 2

        # Với rating_threshold=None: u5 được tính -> có u1, u2, u5
        res_no_threshold = evaluator.evaluate(
            model, train_ds, test_ds, k=5, rating_threshold=None, min_test_items=1
        )
        assert res_no_threshold["_num_eval_users"] == 3

    def test_evaluate_user_filtering_cold_start_users(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """Người dùng chỉ có trong tập test mà không có trong tập train (u3) phải bị bỏ qua."""
        train_ds, test_ds = eval_datasets
        assert not train_ds.has_user("u3")
        assert test_ds.has_user("u3")

        model = PopularityRecommender().fit(train_ds)
        evaluator = ModelEvaluator()
        results = evaluator.evaluate(model, train_ds, test_ds, rating_threshold=None)

        # Tổng user hợp lệ trong test_ds có mặt ở train_ds là u1, u2, u5 (3 users)
        assert results["_num_eval_users"] == 3

    def test_evaluate_user_filtering_min_test_items(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """Chỉ đánh giá người dùng có số lượng mục test tích cực >= min_test_items."""
        train_ds, test_ds = eval_datasets
        model = PopularityRecommender().fit(train_ds)
        evaluator = ModelEvaluator()

        # Với threshold=None: u1 có 2 test items (i3, i4), u2 có 1 (i2), u5 có 1 (i5)
        # min_test_items=2 chỉ giữ lại u1
        results = evaluator.evaluate(
            model, train_ds, test_ds, k=5, rating_threshold=None, min_test_items=2
        )
        assert results["_num_eval_users"] == 1

    def test_evaluate_no_eligible_users_returns_zero_dict(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """Khi không có người dùng nào thỏa mãn điều kiện lọc, trả về dict toàn số 0.0."""
        train_ds, test_ds = eval_datasets
        model = PopularityRecommender().fit(train_ds)
        evaluator = ModelEvaluator()

        # Không user nào có >= 100 test items
        results = evaluator.evaluate(
            model, train_ds, test_ds, k=5, rating_threshold=3.5, min_test_items=100
        )
        for metric in evaluator.metrics:
            assert results[f"{metric.name}@5"] == 0.0

    def test_evaluate_graceful_fallback_on_model_recommend_exception(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """Khi model.recommend ném biệt lệ, evaluator vẫn an toàn fallback về rỗng và không crash."""
        train_ds, test_ds = eval_datasets
        mock_model = MockRecommender(raise_on_recommend=True)
        mock_model.fit(train_ds)
        evaluator = ModelEvaluator(metrics=[PrecisionAtK(), HitRateAtK()])

        results = evaluator.evaluate(
            model=mock_model,
            train_dataset=train_ds,
            test_dataset=test_ds,
            k=5,
            rating_threshold=3.5,
        )

        assert results["_num_eval_users"] == 2
        # Vì gợi ý fallback về rỗng nên mọi metric = 0.0
        assert results["Precision@5"] == 0.0
        assert results["HitRate@5"] == 0.0

    def test_evaluate_passes_filter_seen_flag_to_recommender(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """Đảm bảo evaluator luôn gọi recommend với tham số filter_seen=True."""
        train_ds, test_ds = eval_datasets
        mock_model = MockRecommender()
        mock_model.fit(train_ds)
        evaluator = ModelEvaluator()

        evaluator.evaluate(
            model=mock_model,
            train_dataset=train_ds,
            test_dataset=test_ds,
            k=5,
            rating_threshold=3.5,
        )

        assert len(mock_model.recommend_calls) > 0
        for call_args in mock_model.recommend_calls:
            assert call_args["filter_seen"] is True
            assert call_args["k"] == 5


# =============================================================================
# 11. ModelEvaluator.compare_models Benchmark Tests
# =============================================================================

class TestModelEvaluatorCompareModels:
    """Kiểm thử tính năng đối sánh benchmark nhiều mô hình của ModelEvaluator."""

    def test_compare_models_returns_dataframe(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """compare_models trả về một pandas DataFrame với đầy đủ các cột mong đợi."""
        train_ds, test_ds = eval_datasets
        pop_count = PopularityRecommender(strategy="count").fit(train_ds)
        pop_bayes = PopularityRecommender(strategy="bayesian_rating").fit(train_ds)

        evaluator = ModelEvaluator(metrics=[PrecisionAtK(), RecallAtK()])
        df = evaluator.compare_models(
            models=[pop_count, pop_bayes],
            train_dataset=train_ds,
            test_dataset=test_ds,
            k=5,
            rating_threshold=3.5,
        )

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert "Model" in df.columns
        assert "Precision@5" in df.columns
        assert "Recall@5" in df.columns
        assert "Train Time (s)" in df.columns
        assert "Inference Latency (ms/user)" in df.columns
        assert "_num_eval_users" not in df.columns  # Đã được pop để tính latency

    def test_compare_models_auto_fits_unfitted_model(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """compare_models tự động gọi fit() nếu mô hình truyền vào chưa được huấn luyện."""
        train_ds, test_ds = eval_datasets
        unfitted_model = PopularityRecommender(strategy="count")
        assert not unfitted_model.is_fitted

        evaluator = ModelEvaluator()
        df = evaluator.compare_models(
            models=[unfitted_model],
            train_dataset=train_ds,
            test_dataset=test_ds,
            k=5,
        )

        assert unfitted_model.is_fitted
        assert len(df) == 1
        assert df.iloc[0]["Model"] == unfitted_model.name

    def test_compare_models_performance_metrics_non_negative(
        self,
        eval_datasets: tuple[MovieLensDataset, MovieLensDataset],
    ) -> None:
        """Thời gian huấn luyện và độ trễ suy diễn (latency) phải là số không âm."""
        train_ds, test_ds = eval_datasets
        model = PopularityRecommender().fit(train_ds)
        evaluator = ModelEvaluator()

        df = evaluator.compare_models(
            models=[model],
            train_dataset=train_ds,
            test_dataset=test_ds,
            k=5,
        )

        train_time = df.iloc[0]["Train Time (s)"]
        latency = df.iloc[0]["Inference Latency (ms/user)"]
        assert train_time >= 0.0
        assert latency >= 0.0
