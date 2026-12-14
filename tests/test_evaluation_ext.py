"""Bộ kiểm thử đơn vị, hồi quy và tích hợp Service cho phần mở rộng mô hình và đánh giá:
- `recsys/models/latent_factor.py` (`BaseLatentFactorRecommender`)
- `recsys/evaluation/auc.py` (`AUCMetric`)
- `recsys/evaluation/rating_metrics.py` (`BaseRatingMetric`, `MSE`, `RMSE`, `MAE`)
- `recsys/evaluation/extended_evaluator.py` (`ExtendedModelEvaluator`)
- Tích hợp với `RecommendationService` (Facade + Strategy `switch_model`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction
from recsys.data.loaders import DummyDataLoader
from recsys.evaluation.auc import AUCMetric
from recsys.evaluation.base import BaseMetric
from recsys.evaluation.evaluator import ModelEvaluator
from recsys.evaluation.extended_evaluator import ExtendedModelEvaluator
from recsys.evaluation.metrics import PrecisionAtK
from recsys.evaluation.rating_metrics import MAE, MSE, RMSE, BaseRatingMetric
from recsys.exceptions import (
    EmptyDatasetError,
    HyperparameterError,
    InvalidMetricParameterError,
    InvalidParameterError,
    ItemNotFoundError,
    ModelNotTrainedError,
    UserNotFoundError,
)
from recsys.models.item_knn import ItemKNNRecommender
from recsys.models.latent_factor import BaseLatentFactorRecommender
from recsys.models.matrix_factorization import MatrixFactorizationRecommender
from recsys.models.nmf import NMFRecommender
from recsys.models.popularity import PopularityRecommender
from recsys.service.service import RecommendationService

# =============================================================================
# Concrete Minimal Subclasses & Helpers for Testing
# =============================================================================


class DummyRatingLatentModel(BaseLatentFactorRecommender):
    """Lớp con tối giản dùng mặc định `predicts_ratings=True` và dot-product mặc định."""

    @property
    def name(self) -> str:
        return f"DummyRatingLF(factors={self.n_factors})"

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        self._reset_loss_history()
        rng = self._create_rng()
        P, Q = self._init_factors(dataset.num_users, dataset.num_items, rng=rng, non_negative=True)
        # Đặt giá trị xác định dễ kiểm tra tích vô hướng: P[u] · Q[i] = 2.0 với mọi (u, i)
        P.fill(1.0)
        Q.fill(2.0 / self.n_factors)
        for epoch in range(1, self.n_epochs + 1):
            self._record_loss(epoch, 1.0 / epoch, metric_label="RMSE", log_every=2)


class NonUniformLatentModel(BaseLatentFactorRecommender):
    """Lớp con có ma trận `_P`, `_Q` không đồng nhất để kiểm chứng chính xác dot-product và xếp hạng."""

    @property
    def name(self) -> str:
        return f"NonUniformLF(factors={self.n_factors})"

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        self._reset_loss_history()
        rng = self._create_rng()
        self._init_factors(dataset.num_users, dataset.num_items, rng=rng, non_negative=False)
        for epoch in range(1, self.n_epochs + 1):
            self._record_loss(epoch, 0.5 / epoch)


class DummyRankingLatentModel(BaseLatentFactorRecommender):
    """Lớp con mô phỏng mô hình xếp hạng ngầm (`predicts_ratings=False`)."""

    predicts_ratings: bool = False

    @property
    def name(self) -> str:
        return f"DummyRankingLF(factors={self.n_factors})"

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        self._reset_loss_history()
        self._init_factors(dataset.num_users, dataset.num_items, non_negative=False)
        self._record_loss(1, 0.5)


class MissingFactorsLatentModel(BaseLatentFactorRecommender):
    """Lớp con quên khởi tạo `_P`/`_Q` trong `_fit_model()` để kiểm tra `_require_factors()`."""

    @property
    def name(self) -> str:
        return "MissingFactorsLF"

    def _fit_model(self, dataset: MovieLensDataset) -> None:
        self._reset_loss_history()


class FailingRecommendLatentModel(DummyRankingLatentModel):
    """Mô hình giả lập lỗi khi gọi `recommend()` để kiểm tra fallback an toàn của evaluator."""

    def recommend(self, *args: Any, **kwargs: Any) -> list[tuple[Any, float]]:
        raise RuntimeError("Simulated recommend failure")


class FlakyPredictLatentModel(DummyRatingLatentModel):
    """Mô hình giả lập `predict()` trả về NaN/Inf hoặc ném ngoại lệ trên một số item."""

    def __init__(self, mode: str = "mixed", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._mode = mode

    def predict(self, user_id: Any, item_id: Any) -> float:
        if self._mode == "all_fail":
            raise RuntimeError("Predict failed")
        if self._mode == "all_nan":
            return float("nan")
        if item_id == "i_err":
            raise RuntimeError("Item error")
        if item_id == "i_nan":
            return float("nan")
        if item_id == "i_inf":
            return float("inf")
        return super().predict(user_id, item_id)


class MaxAbsoluteError(BaseRatingMetric):
    """Độ đo sai số tùy chỉnh kế thừa `BaseRatingMetric` để kiểm tra tính mở rộng (OCP)."""

    @property
    def name(self) -> str:
        return "MaxAE"

    def _compute_error(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.max(np.abs(y_true - y_pred)))


def _brute_force_auc(ground_truth: set[Any], recommendations: list[Any], k: int) -> float:
    """Tham chiếu O(N^2) kiểm chứng chéo tính đúng đắn tuyệt đối của `AUCMetric` O(N)."""
    if not ground_truth or not recommendations:
        return 0.0
    dedup: list[Any] = []
    seen: set[Any] = set()
    for item in recommendations[:k]:
        if item not in seen:
            seen.add(item)
            dedup.append(item)
    neg_positions = [idx for idx, item in enumerate(dedup) if item not in ground_truth]
    if not neg_positions:
        return 0.0
    pos_rank = {item: idx for idx, item in enumerate(dedup) if item in ground_truth}
    n_items = len(dedup)
    correct = 0
    for pos_item in ground_truth:
        r_pos = pos_rank.get(pos_item, n_items)
        for r_neg in neg_positions:
            if r_pos < r_neg:
                correct += 1
    return float(correct) / float(len(ground_truth) * len(neg_positions))


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def dummy_split() -> tuple[MovieLensDataset, MovieLensDataset]:
    ds = DummyDataLoader(
        num_users=25,
        num_items=35,
        num_interactions=300,
        seed=42,
        min_interactions_per_user=4,
    ).load()
    return ds.train_test_split(test_ratio=0.25, random_state=42, stratified=True)


# =============================================================================
# 1. BaseLatentFactorRecommender Tests
# =============================================================================


class TestBaseLatentFactorRecommender:
    def test_abstract_base_and_incomplete_subclasses_cannot_be_instantiated(self) -> None:
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            BaseLatentFactorRecommender()  # type: ignore[abstract]

        class MissingName(BaseLatentFactorRecommender):
            def _fit_model(self, dataset: MovieLensDataset) -> None:
                pass

        class MissingFit(BaseLatentFactorRecommender):
            @property
            def name(self) -> str:
                return "MissingFit"

        with pytest.raises(TypeError):
            MissingName()  # type: ignore[abstract]
        with pytest.raises(TypeError):
            MissingFit()  # type: ignore[abstract]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_factors": 0},
            {"n_factors": -4},
            {"n_factors": True},
            {"n_factors": np.bool_(True)},
            {"n_factors": 3.5},
            {"n_factors": "8"},
            {"n_epochs": 0},
            {"n_epochs": -1},
            {"n_epochs": False},
            {"n_epochs": 1.5},
            {"reg": -0.01},
            {"reg": True},
            {"reg": np.bool_(False)},
            {"reg": float("nan")},
            {"reg": float("inf")},
            {"reg": float("-inf")},
            {"reg": np.float32("nan")},
            {"reg": "0.01"},
            {"random_state": True},
            {"random_state": np.bool_(True)},
            {"random_state": "42"},
            {"random_state": 3.14},
            {"random_state": -1},
            {"random_state": 2**32},
        ],
    )
    def test_invalid_hyperparameters_raise(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(HyperparameterError):
            DummyRatingLatentModel(**kwargs)

    def test_valid_boundary_and_numpy_scalar_hyperparameters(self) -> None:
        m_zero = DummyRatingLatentModel(
            n_factors=np.int64(4),
            n_epochs=np.int32(2),
            reg=np.float32(0.0),
            random_state=np.int64(0),
        )
        assert m_zero.n_factors == 4 and type(m_zero.n_factors) is int
        assert m_zero.n_epochs == 2 and type(m_zero.n_epochs) is int
        assert m_zero.reg == 0.0 and type(m_zero.reg) is float
        assert m_zero.random_state == 0 and type(m_zero.random_state) is int
        assert isinstance(m_zero._create_rng(), np.random.RandomState)

        m_max_seed = DummyRatingLatentModel(random_state=2**32 - 1)
        assert m_max_seed.random_state == 2**32 - 1
        assert isinstance(m_max_seed._create_rng(), np.random.RandomState)

        m_none_seed = DummyRatingLatentModel(random_state=None)
        assert m_none_seed.random_state is None
        assert isinstance(m_none_seed._create_rng(), np.random.RandomState)

        # Kiểm tra helper `_validate_positive_float` chấp nhận giá trị dương hợp lệ (gồm numpy scalar)
        BaseLatentFactorRecommender._validate_positive_float("lr", 0.01)
        BaseLatentFactorRecommender._validate_positive_float("lr", np.float32(0.05))
        BaseLatentFactorRecommender._validate_positive_float("alpha", np.int64(2))

    @pytest.mark.parametrize(
        "bad_val",
        [0.0, -0.5, True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), "0.1"],
    )
    def test_validate_positive_float_rejects_invalid(self, bad_val: Any) -> None:
        with pytest.raises(HyperparameterError):
            BaseLatentFactorRecommender._validate_positive_float("lr", bad_val)

    def test_fit_default_dot_product_defensive_copies_and_refit(
        self,
        dummy_split: tuple[MovieLensDataset, MovieLensDataset],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        train_ds, _ = dummy_split
        model = DummyRatingLatentModel(
            n_factors=8,
            n_epochs=4,
            reg=0.05,
            random_state=7,
            verbose=True,
        )
        assert model.predicts_ratings is True
        assert model.user_factors is None and model.item_factors is None
        assert model.loss_history == []
        assert "unfitted" in repr(model)

        model.fit(train_ds)
        assert model.is_fitted is True
        assert "fitted" in repr(model)

        # Kiểm tra log verbose ở `_record_loss()`
        captured = capsys.readouterr().out
        assert "Epoch   2/4 - RMSE:" in captured
        assert "Epoch   4/4 - RMSE:" in captured

        # loss_history trả về đúng kiểu list[float] và là bản sao phòng thủ
        history = model.loss_history
        assert isinstance(history, list)
        assert all(isinstance(v, float) for v in history)
        assert len(history) == 4
        assert history[0] == pytest.approx(1.0)
        assert history[-1] == pytest.approx(0.25)
        history.clear()
        assert len(model.loss_history) == 4

        # Refit phải reset sạch loss_history (không cộng dồn thành 8)
        model.fit(train_ds)
        assert len(model.loss_history) == 4

        # user_factors / item_factors là bản sao phòng thủ, không sửa ngược _P/_Q
        P_copy = model.user_factors
        Q_copy = model.item_factors
        assert P_copy is not None and Q_copy is not None
        assert P_copy.shape == (train_ds.num_users, 8)
        assert Q_copy.shape == (train_ds.num_items, 8)
        assert P_copy.dtype == np.float32
        P_copy.fill(-999.0)
        Q_copy.fill(-999.0)

        # Kiểm tra dot-product mặc định vẫn chính xác = 2.0
        u0 = train_ds.user_ids[0]
        i0 = train_ds.item_ids[0]
        assert model.predict(u0, i0) == pytest.approx(2.0, abs=1e-5)

        all_scores = model._predict_all_items(0)
        assert all_scores.dtype == np.float32
        assert all_scores.shape == (train_ds.num_items,)
        assert np.allclose(all_scores, 2.0, atol=1e-5)

    def test_non_uniform_default_dot_product_matches_predict_and_recommend(
        self, dummy_split: tuple[MovieLensDataset, MovieLensDataset]
    ) -> None:
        train_ds, _ = dummy_split
        model = NonUniformLatentModel(n_factors=6, n_epochs=2, random_state=99).fit(train_ds)
        P = model.user_factors
        Q = model.item_factors
        assert P is not None and Q is not None

        u_id = train_ds.user_ids[0]
        u_idx = train_ds.get_user_idx(u_id)
        expected_scores = Q @ P[u_idx]

        # Từng điểm `predict(u, i)` khớp chính xác tích vô hướng `P[u] · Q[i]`
        for i_idx, i_id in enumerate(train_ds.item_ids):
            assert model.predict(u_id, i_id) == pytest.approx(float(expected_scores[i_idx]), abs=1e-5)

        # `_predict_all_items` khớp toàn bộ vector điểm số
        assert np.allclose(model._predict_all_items(u_idx), expected_scores, atol=1e-5)

        # `recommend()` xếp hạng giảm dần theo đúng tích vô hướng và lọc đúng item đã xem
        seen_ids = {item_id for item_id, _ in train_ds.get_user_history_ids(u_id)}
        recs_filtered = model.recommend(u_id, k=5, filter_interacted=True)
        assert len(recs_filtered) == 5
        rec_scores = [s for _, s in recs_filtered]
        assert rec_scores == sorted(rec_scores, reverse=True)
        assert all(item_id not in seen_ids for item_id, _ in recs_filtered)

        recs_all = model.recommend(u_id, k=train_ds.num_items, filter_interacted=False)
        assert len(recs_all) == train_ds.num_items
        assert recs_all[0][0] == train_ds.get_item_id(int(np.argmax(expected_scores)))

    def test_init_factors_modes_reproducibility_and_validation(self) -> None:
        m1 = DummyRankingLatentModel(n_factors=6, n_epochs=1, random_state=123)
        m2 = DummyRankingLatentModel(n_factors=6, n_epochs=1, random_state=123)
        m3 = DummyRankingLatentModel(n_factors=6, n_epochs=1, random_state=456)

        # Chế độ non_negative=True
        P1, Q1 = m1._init_factors(10, 12, non_negative=True, scale=0.5)
        P2, Q2 = m2._init_factors(10, 12, non_negative=True, scale=0.5)
        P3, _Q3 = m3._init_factors(10, 12, non_negative=True, scale=0.5)
        assert np.all(P1 > 0.0) and np.all(Q1 > 0.0)
        assert np.all(P1 <= 0.5 + 1e-6) and np.all(Q1 <= 0.5 + 1e-6)
        assert np.array_equal(P1, P2) and np.array_equal(Q1, Q2)
        assert not np.array_equal(P1, P3)

        # Chế độ non_negative=False (phân phối chuẩn quanh 0, có cả giá trị âm và dương)
        Pn1, Qn1 = m1._init_factors(20, 20, non_negative=False)
        Pn2, Qn2 = m2._init_factors(20, 20, non_negative=False)
        assert np.array_equal(Pn1, Pn2) and np.array_equal(Qn1, Qn2)
        assert np.any(Pn1 < 0.0) and np.any(Pn1 > 0.0)

        # Tham số bất hợp lệ phải ném HyperparameterError
        with pytest.raises(HyperparameterError):
            m1._init_factors(0, 5)
        with pytest.raises(HyperparameterError):
            m1._init_factors(5, -1)
        with pytest.raises(HyperparameterError):
            m1._init_factors(5, 5, scale=0.0)
        with pytest.raises(HyperparameterError):
            m1._init_factors(5, 5, scale=-1.0)
        with pytest.raises(HyperparameterError):
            m1._init_factors(5, 5, scale=float("nan"))

    def test_require_factors_and_inherited_invariants(
        self, dummy_split: tuple[MovieLensDataset, MovieLensDataset]
    ) -> None:
        train_ds, _ = dummy_split
        unfitted = DummyRatingLatentModel(n_factors=4, n_epochs=2)
        with pytest.raises(ModelNotTrainedError):
            unfitted.predict(train_ds.user_ids[0], train_ds.item_ids[0])
        with pytest.raises(ModelNotTrainedError):
            unfitted.recommend(train_ds.user_ids[0], k=3)
        with pytest.raises(EmptyDatasetError):
            unfitted.fit(MovieLensDataset("Empty"))

        # Lớp con quên khởi tạo `_P`/`_Q` vẫn bị `_require_factors()` chặn bằng `ModelNotTrainedError`
        broken = MissingFactorsLatentModel(n_factors=4, n_epochs=1).fit(train_ds)
        with pytest.raises(ModelNotTrainedError):
            broken.predict(train_ds.user_ids[0], train_ds.item_ids[0])
        with pytest.raises(ModelNotTrainedError):
            broken.recommend(train_ds.user_ids[0], k=3)

        fitted = unfitted.fit(train_ds)
        with pytest.raises(UserNotFoundError):
            fitted.predict("ghost_user", train_ds.item_ids[0])
        with pytest.raises(ItemNotFoundError):
            fitted.predict(train_ds.user_ids[0], "ghost_item")
        with pytest.raises(InvalidParameterError):
            fitted.recommend(train_ds.user_ids[0], k=0)


# =============================================================================
# 2. AUCMetric O(N) Hand-Calculated, Cross-Check & Scaling Tests
# =============================================================================


class TestAUCMetric:
    def test_name_and_inheritance(self) -> None:
        metric = AUCMetric()
        assert metric.name == "AUC"
        assert isinstance(metric, BaseMetric)

    @pytest.mark.parametrize(
        ("gt", "recs", "k", "expected"),
        [
            ({"a", "c"}, ["a", "c", "b", "d"], 4, 1.0),    # Xếp hạng hoàn hảo
            ({"a", "c"}, ["b", "d", "a", "c"], 4, 0.0),    # Xếp hạng đảo ngược hoàn toàn
            ({"a", "c"}, ["a", "b", "c", "d"], 4, 0.75),   # 3/4 cặp đúng: (a,b),(a,d),(c,d)
            ({"a", "c"}, ["b", "a", "c", "d"], 4, 0.50),   # 2/4 cặp đúng: (a,d),(c,d)
            ({"a"}, ["b", "a", "d"], 3, 0.50),             # 1/2 cặp đúng: (a,d)
            ({"a", "z"}, ["a", "b", "c"], 3, 0.50),        # 'z' thiếu trong recs -> xếp sau b,c
            ({"a", "c"}, ["a", "a", "b", "b", "c", "d"], 6, 0.75),  # Khử trùng lặp an toàn
            ({"a", "c"}, ["a", "b", "c", "d"], 2, 0.50),   # Cắt tại k=2: chỉ còn [a, b], c xếp sau b
            ((10, 20), [10, 30, 20, 40], 4, 0.75),         # ground_truth dạng tuple + ID số nguyên
            (["x", "y"], ["x", "z", "y"], 3, 0.50),        # ground_truth dạng list
        ],
    )
    def test_hand_calculated_auc(
        self, gt: Any, recs: list[Any], k: int, expected: float
    ) -> None:
        metric = AUCMetric()
        assert metric.compute(gt, recs, k=k) == pytest.approx(expected, abs=1e-9)

    def test_matches_quadratic_brute_force_oracle_across_random_permutations(self) -> None:
        """Đối chiếu `AUCMetric` O(N) với công thức vét cạn O(N^2) trên nhiều hoán vị ngẫu nhiên."""
        rng = np.random.RandomState(2026)
        metric = AUCMetric()
        catalog = list(range(60))

        for _ in range(40):
            n_pos = int(rng.randint(1, 15))
            gt = set(rng.choice(catalog, size=n_pos, replace=False).tolist())
            perm = rng.permutation(catalog).tolist()
            # Thử cả danh sách đầy đủ, danh sách bị cắt ngắn và danh sách có phần tử trùng lặp
            n_recs = int(rng.randint(5, len(catalog) + 1))
            recs = perm[:n_recs]
            if rng.rand() < 0.4:
                recs = recs[:3] + recs
            k = int(rng.randint(1, len(recs) + 1))

            fast_score = metric.compute(gt, recs, k=k)
            ref_score = _brute_force_auc(gt, recs, k=k)
            assert fast_score == pytest.approx(ref_score, abs=1e-12)
            assert 0.0 <= fast_score <= 1.0

    def test_monotonicity_and_large_n_linear_behavior(self) -> None:
        metric = AUCMetric()
        gt = {"p1", "p2"}
        # Đẩy phần tử dương lên hạng cao hơn phải làm tăng AUC
        s_low = metric.compute(gt, ["n1", "n2", "p1", "n3", "p2"], k=5)
        s_mid = metric.compute(gt, ["n1", "p1", "n2", "n3", "p2"], k=5)
        s_high = metric.compute(gt, ["p1", "p2", "n1", "n2", "n3"], k=5)
        assert s_low < s_mid < s_high == 1.0

        # Kiểm chứng độ chính xác O(N) trên danh sách lớn N = 20,000
        n_neg = 19_998
        large_recs = [0] + list(range(2, n_neg + 2)) + [1]  # 0 ở đầu, 1 ở cuối -> đúng 1/2 cặp
        assert metric.compute_full({0, 1}, large_recs) == pytest.approx(0.5, abs=1e-12)

    def test_edge_cases_invalid_k_and_base_evaluator_compatibility(
        self, dummy_split: tuple[MovieLensDataset, MovieLensDataset]
    ) -> None:
        metric = AUCMetric()
        assert metric.compute(set(), ["a", "b"], k=2) == 0.0
        assert metric.compute({"a"}, [], k=2) == 0.0
        # Gọi trực tiếp `_compute_metric` kiểm tra nhánh guard nội bộ
        assert metric._compute_metric(set(), ["a"], k=1) == 0.0
        assert metric._compute_metric({"a"}, [], k=1) == 0.0
        # Không có mục âm nào -> quy ước 0.0 (không chia cho 0)
        assert metric.compute({"a", "b"}, ["a", "b"], k=2) == 0.0
        assert metric.compute_full({"a", "c"}, ["a", "b", "c", "d"]) == pytest.approx(0.75)
        assert metric.compute_full({"a"}, []) == 0.0
        assert metric.compute_full(set(), ["a", "b"]) == 0.0
        assert metric.compute_full({"a", "b"}, ["a", "b"]) == 0.0

        for bad_k in (0, -3, True, False, 2.5, "5", None):
            with pytest.raises(InvalidMetricParameterError):
                metric.compute({"a"}, ["a", "b"], k=bad_k)  # type: ignore[arg-type]

        # Tương thích đa hình trực tiếp với `ModelEvaluator` cũ (OCP)
        train_ds, test_ds = dummy_split
        pop = PopularityRecommender(strategy="count").fit(train_ds)
        legacy_eval = ModelEvaluator(metrics=[PrecisionAtK(), AUCMetric()])
        res = legacy_eval.evaluate(pop, train_ds, test_ds, k=10)
        assert "AUC@10" in res and 0.0 <= res["AUC@10"] <= 1.0


# =============================================================================
# 3. BaseRatingMetric (MSE, RMSE, MAE) Hand-Calculated & Validation Tests
# =============================================================================


class TestRatingMetrics:
    def test_abstract_base_and_custom_subclass(self) -> None:
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            BaseRatingMetric()  # type: ignore[abstract]

        class IncompleteNoName(BaseRatingMetric):
            def _compute_error(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
                return 0.0

        class IncompleteNoCompute(BaseRatingMetric):
            @property
            def name(self) -> str:
                return "NoCompute"

        with pytest.raises(TypeError):
            IncompleteNoName()  # type: ignore[abstract]
        with pytest.raises(TypeError):
            IncompleteNoCompute()  # type: ignore[abstract]

        # Lớp con mở rộng tuân thủ Template Method hoạt động ngay
        max_ae = MaxAbsoluteError()
        assert max_ae.name == "MaxAE"
        assert max_ae.compute([1.0, 2.0, 5.0], [1.5, 4.0, 4.5]) == pytest.approx(2.0)

    def test_hand_calculated_mse_rmse_mae_and_mathematical_invariants(self) -> None:
        y_true = [1.0, 2.0]
        y_pred = [1.0, 4.0]

        mse_m, rmse_m, mae_m = MSE(), RMSE(), MAE()
        assert mse_m.name == "MSE"
        assert rmse_m.name == "RMSE"
        assert mae_m.name == "MAE"

        # sai số: [0, -2] -> bình phương: [0, 4] -> MSE = 2.0, RMSE = sqrt(2), MAE = 1.0
        assert mse_m.compute(y_true, y_pred) == pytest.approx(2.0, abs=1e-9)
        assert rmse_m.compute(y_true, y_pred) == pytest.approx(math.sqrt(2.0), abs=1e-9)
        assert mae_m.compute(y_true, y_pred) == pytest.approx(1.0, abs=1e-9)

        # Dự đoán hoàn hảo -> sai số = 0.0
        for m in (mse_m, rmse_m, mae_m):
            assert m.compute([3.0, 5.0], [3.0, 5.0]) == 0.0

        # Đối xứng, Cauchy-Schwarz (MAE <= RMSE), RMSE == sqrt(MSE), và hỗ trợ tuple / float32 / int / object
        a = np.array([1.0, 3.0, 4.5, 5.0], dtype=np.float32)
        b = np.array([2.0, 2.5, 4.0, 3.0], dtype=np.float64)
        mse_ab = mse_m.compute(a, b)
        rmse_ab = rmse_m.compute(a, b)
        mae_ab = mae_m.compute(a, b)
        assert rmse_ab == pytest.approx(math.sqrt(mse_ab), abs=1e-9)
        assert 0.0 <= mae_ab <= rmse_ab + 1e-12
        assert rmse_m.compute(b, a) == pytest.approx(rmse_ab, abs=1e-9)
        assert mae_m.compute(b, a) == pytest.approx(mae_ab, abs=1e-9)
        assert rmse_m.compute(2.0 * a, 2.0 * b) == pytest.approx(2.0 * rmse_ab, abs=1e-9)

        # Chấp nhận tuple số nguyên và object array chỉ gồm số thực
        assert mae_m.compute((1, 2, 3), (2, 2, 5)) == pytest.approx(1.0)
        obj_true = np.array([1.0, 2], dtype=object)
        obj_pred = np.array([1.0, 4.0], dtype=object)
        assert mse_m.compute(obj_true, obj_pred) == pytest.approx(2.0)

    @pytest.mark.parametrize(
        ("y_true", "y_pred"),
        [
            ([], []),
            (np.array([]), np.array([])),
            ([1.0, 2.0], [1.0]),
            ([[1.0, 2.0]], [[1.0, 2.0]]),
            ([[1.0], [2.0, 3.0]], [1.0, 2.0]),            # Mảng lồng nhau không đều (ragged)
            (np.array(3.0), np.array(3.0)),                # Mảng 0-D
            (3.0, [3.0]),                                  # Scalar không phải sequence
            (None, [1.0]),
            ([1.0], None),
            ("123", [1.0, 2.0, 3.0]),
            (b"123", [1.0, 2.0, 3.0]),
            (bytearray(b"123"), [1.0, 2.0, 3.0]),
            ({"a": 1.0}, [1.0]),
            ({1.0, 2.0}, [1.0, 2.0]),                      # Set không có thứ tự
            ([True, False], [1.0, 0.0]),
            ([True, 1.0], [1.0, 1.0]),                     # Bool trộn float trong list
            ([1, False], [1.0, 0.0]),                      # Bool trộn int trong list
            (np.array([True, False]), np.array([1.0, 0.0])),
            (np.array([True, 1.0], dtype=object), [1.0, 1.0]),
            ([1.0, None], [1.0, 2.0]),
            (["1.0", "2.0"], [1.0, 2.0]),                  # Chuỗi số phải bị từ chối
            (["bad"], [1.0]),
            ([1 + 2j], [1.0]),                             # Số phức phải bị từ chối
            (np.array([1 + 2j]), np.array([1.0])),
            ([1.0, float("nan")], [1.0, 2.0]),
            ([1.0, 2.0], [1.0, float("inf")]),
            ([1.0, 2.0], [1.0, float("-inf")]),
        ],
    )
    def test_invalid_inputs_raise(self, y_true: Any, y_pred: Any) -> None:
        for metric in (MSE(), RMSE(), MAE()):
            with pytest.raises(InvalidMetricParameterError):
                metric.compute(y_true, y_pred)


# =============================================================================
# 4. ExtendedModelEvaluator Regression, Polymorphism & Edge-Case Tests
# =============================================================================


class TestExtendedModelEvaluator:
    def test_regression_exact_match_with_base_model_evaluator(
        self, dummy_split: tuple[MovieLensDataset, MovieLensDataset]
    ) -> None:
        """Mọi khóa cũ của `ExtendedModelEvaluator.evaluate()` phải khớp tuyệt đối `ModelEvaluator`."""
        train_ds, test_ds = dummy_split
        base_eval = ModelEvaluator()
        ext_eval = ExtendedModelEvaluator()

        models = [
            PopularityRecommender(strategy="count").fit(train_ds),
            PopularityRecommender(strategy="bayesian_rating").fit(train_ds),
            ItemKNNRecommender(k_neighbors=10, shrinkage=5.0).fit(train_ds),
            MatrixFactorizationRecommender(n_factors=6, n_epochs=3, random_state=42).fit(train_ds),
            NMFRecommender(n_factors=6, n_epochs=10, random_state=42).fit(train_ds),
            DummyRatingLatentModel(n_factors=6, n_epochs=2).fit(train_ds),
            DummyRankingLatentModel(n_factors=6, n_epochs=2).fit(train_ds),
        ]

        for model in models:
            old_res = base_eval.evaluate(model, train_ds, test_ds, k=10, rating_threshold=3.5)
            new_res = ext_eval.evaluate(model, train_ds, test_ds, k=10, rating_threshold=3.5)

            for key, old_val in old_res.items():
                assert key in new_res, f"Missing legacy key {key}"
                assert new_res[key] == pytest.approx(old_val, abs=1e-12)

            assert "AUC" in new_res and 0.0 <= new_res["AUC"] <= 1.0
            for rm_key in ("RMSE", "MSE", "MAE"):
                assert rm_key in new_res

    def test_non_rating_models_produce_nan_for_rating_metrics(
        self, dummy_split: tuple[MovieLensDataset, MovieLensDataset]
    ) -> None:
        train_ds, test_ds = dummy_split
        ext_eval = ExtendedModelEvaluator()

        pop_count = PopularityRecommender(strategy="count").fit(train_ds)
        ranking_lf = DummyRankingLatentModel(n_factors=4, n_epochs=2).fit(train_ds)

        class NumpyBoolFalseModel(DummyRatingLatentModel):
            predicts_ratings: Any = np.bool_(False)

        np_false_lf = NumpyBoolFalseModel(n_factors=4, n_epochs=1).fit(train_ds)

        for model in (pop_count, ranking_lf, np_false_lf):
            res = ext_eval.evaluate(model, train_ds, test_ds, k=5)
            assert math.isnan(res["RMSE"])
            assert math.isnan(res["MSE"])
            assert math.isnan(res["MAE"])
            assert 0.0 <= res["AUC"] <= 1.0

    def test_rating_metrics_exact_calculation_and_clipping_modes(self) -> None:
        train_ds = MovieLensDataset("TrainClip")
        test_ds = MovieLensDataset("TestClip")
        train_ds.add_interaction(Interaction("u1", "i1", 4.0))
        train_ds.add_interaction(Interaction("u1", "i2", 5.0))
        test_ds.add_interaction(Interaction("u1", "i1", 4.0))
        test_ds.add_interaction(Interaction("u1", "i2", 5.0))

        # DummyRatingLatentModel luôn dự đoán 2.0 -> errors: (4-2)=2, (5-2)=3
        # MSE = (4 + 9)/2 = 6.5, RMSE = sqrt(6.5), MAE = (2 + 3)/2 = 2.5
        model = DummyRatingLatentModel(n_factors=4, n_epochs=1).fit(train_ds)
        ext_eval = ExtendedModelEvaluator(clip_range=(1.0, 5.0))
        assert ext_eval.clip_range == (1.0, 5.0)
        res = ext_eval.evaluate(model, train_ds, test_ds, k=2)

        assert res["MSE"] == pytest.approx(6.5, abs=1e-5)
        assert res["RMSE"] == pytest.approx(math.sqrt(6.5), abs=1e-5)
        assert res["MAE"] == pytest.approx(2.5, abs=1e-5)

        # Kiểm tra clip_range=(4.0, 4.0): pred bị cắt lên 4.0 -> errors: [0, 1] -> MSE=0.5, MAE=0.5
        clipped_eval = ExtendedModelEvaluator(clip_range=(4.0, 4.0))
        clipped_res = clipped_eval.evaluate(model, train_ds, test_ds, k=2)
        assert clipped_res["MSE"] == pytest.approx(0.5, abs=1e-5)
        assert clipped_res["MAE"] == pytest.approx(0.5, abs=1e-5)

        # Kiểm tra clip_range=None: tắt cắt ngưỡng hoàn toàn
        unclipped_eval = ExtendedModelEvaluator(clip_range=None)
        assert unclipped_eval.clip_range is None
        # Nếu dự đoán là 2.0 thì unclipped == 6.5; thử model dự đoán 10.0 để thấy rõ khác biệt
        assert model._P is not None
        model._P.fill(5.0)  # dot product = 10.0
        res_unclipped = unclipped_eval.evaluate(model, train_ds, test_ds, k=2)
        res_clipped_15 = ext_eval.evaluate(model, train_ds, test_ds, k=2)
        # Unclipped errors: (4-10)=-6, (5-10)=-5 -> MSE = (36 + 25)/2 = 30.5
        assert res_unclipped["MSE"] == pytest.approx(30.5, abs=1e-4)
        # Clipped to 5.0: errors (4-5)=-1, (5-5)=0 -> MSE = 0.5
        assert res_clipped_15["MSE"] == pytest.approx(0.5, abs=1e-4)

    def test_auc_guard_when_user_saw_all_items_and_on_recommend_failure(self) -> None:
        """Guard `k = max(1, len(rec_item_ids))`: không ném InvalidMetricParameterError khi recs rỗng."""
        train_ds = MovieLensDataset("AllSeenTrain")
        test_ds = MovieLensDataset("AllSeenTest")
        # u1 đã tương tác hết toàn bộ 2 item trong train -> filter_seen=True trả danh sách rỗng []
        train_ds.add_interaction(Interaction("u1", "i1", 5.0))
        train_ds.add_interaction(Interaction("u1", "i2", 4.0))
        test_ds.add_interaction(Interaction("u1", "i1", 5.0))

        pop = PopularityRecommender(strategy="count").fit(train_ds)
        ext_eval = ExtendedModelEvaluator()
        res = ext_eval.evaluate(pop, train_ds, test_ds, k=2, rating_threshold=3.5)
        assert res["AUC"] == 0.0

        # Kiểm tra fallback an toàn nếu model.recommend() ném ngoại lệ
        failing = FailingRecommendLatentModel(n_factors=4, n_epochs=1).fit(train_ds)
        res_fail = ext_eval.evaluate(failing, train_ds, test_ds, k=2, rating_threshold=3.5)
        assert res_fail["AUC"] == 0.0

    def test_empty_eval_users_cold_pairs_and_flaky_predict_handling(self) -> None:
        train_ds = MovieLensDataset("EdgeTrain")
        train_ds.add_interaction(Interaction("u1", "i_ok", 4.0))
        train_ds.add_interaction(Interaction("u1", "i_err", 4.0))
        train_ds.add_interaction(Interaction("u1", "i_nan", 4.0))
        train_ds.add_interaction(Interaction("u1", "i_inf", 4.0))

        # Tập test chỉ có điểm dưới ngưỡng 3.5 -> eval_users rỗng (AUC = 0.0),
        # nhưng rating metrics vẫn tính bình thường trên các cặp ấm hợp lệ.
        low_test = MovieLensDataset("LowTest")
        low_test.add_interaction(Interaction("u1", "i_ok", 2.0))
        low_test.add_interaction(Interaction("u1", "i_err", 2.0))
        low_test.add_interaction(Interaction("u1", "i_nan", 2.0))
        low_test.add_interaction(Interaction("u1", "i_inf", 2.0))
        low_test.add_interaction(Interaction("cold_u", "i_ok", 5.0))   # user lạnh -> bỏ qua
        low_test.add_interaction(Interaction("u1", "cold_i", 5.0))     # item lạnh -> bỏ qua

        flaky_model = FlakyPredictLatentModel(mode="mixed", n_factors=4, n_epochs=1).fit(train_ds)
        ext_eval = ExtendedModelEvaluator()
        res = ext_eval.evaluate(flaky_model, train_ds, low_test, k=2, rating_threshold=3.5)
        # Chỉ còn (u1, i_ok) hợp lệ với true=2.0, pred=2.0 -> RMSE = MSE = MAE = 0.0
        assert res["AUC"] == 0.0
        assert res["Precision@2"] == 0.0
        assert res["RMSE"] == pytest.approx(0.0, abs=1e-6)
        assert res["MSE"] == pytest.approx(0.0, abs=1e-6)
        assert res["MAE"] == pytest.approx(0.0, abs=1e-6)

        # Khi mọi predict đều lỗi / NaN hoặc không có cặp ấm nào -> rating metrics = NaN
        for mode in ("all_fail", "all_nan"):
            bad_model = FlakyPredictLatentModel(mode=mode, n_factors=4, n_epochs=1).fit(train_ds)
            res_bad = ext_eval.evaluate(bad_model, train_ds, low_test, k=2)
            assert math.isnan(res_bad["RMSE"])
            assert math.isnan(res_bad["MSE"])
            assert math.isnan(res_bad["MAE"])

        cold_only_test = MovieLensDataset("ColdOnlyTest")
        cold_only_test.add_interaction(Interaction("ghost_u", "ghost_i", 5.0))
        res_cold = ext_eval.evaluate(flaky_model, train_ds, cold_only_test, k=2)
        assert res_cold["AUC"] == 0.0
        assert math.isnan(res_cold["RMSE"])

    def test_unfitted_model_and_toggle_flags_and_custom_metrics(
        self, dummy_split: tuple[MovieLensDataset, MovieLensDataset]
    ) -> None:
        train_ds, test_ds = dummy_split
        unfitted = DummyRatingLatentModel(n_factors=4, n_epochs=1)
        ext_eval = ExtendedModelEvaluator()
        with pytest.raises(ValueError, match="must be fitted before evaluation"):
            ext_eval.evaluate(unfitted, train_ds, test_ds)

        fitted = unfitted.fit(train_ds)

        # Tắt AUC, chỉ giữ rating metric tùy chỉnh (MAE + MaxAE)
        no_auc_eval = ExtendedModelEvaluator(
            include_auc=False,
            rating_metrics=[MAE()],
        )
        assert no_auc_eval.auc_metric is None
        no_auc_eval.add_rating_metric(MaxAbsoluteError())
        copied_rm = no_auc_eval.rating_metrics
        copied_rm.clear()
        assert [m.name for m in no_auc_eval.rating_metrics] == ["MAE", "MaxAE"]

        res_no_auc = no_auc_eval.evaluate(fitted, train_ds, test_ds, k=5)
        assert "AUC" not in res_no_auc
        assert "RMSE" not in res_no_auc
        assert "MAE" in res_no_auc and "MaxAE" in res_no_auc
        assert res_no_auc["MaxAE"] >= res_no_auc["MAE"]

        # Tắt rating metrics, giữ custom AUCMetric
        custom_auc = AUCMetric()
        only_auc_eval = ExtendedModelEvaluator(
            auc_metric=custom_auc,
            include_rating_metrics=False,
        )
        assert only_auc_eval.auc_metric is custom_auc
        assert only_auc_eval.rating_metrics == []
        res_only_auc = only_auc_eval.evaluate(fitted, train_ds, test_ds, k=5)
        assert "AUC" in res_only_auc
        assert "RMSE" not in res_only_auc

    def test_compare_models_polymorphism_without_override(
        self, dummy_split: tuple[MovieLensDataset, MovieLensDataset]
    ) -> None:
        """`compare_models` không bị override nhưng vẫn xuất đủ cột AUC/RMSE/MSE/MAE nhờ đa hình."""
        assert ExtendedModelEvaluator.compare_models is ModelEvaluator.compare_models

        train_ds, test_ds = dummy_split
        ext_eval = ExtendedModelEvaluator()
        df = ext_eval.compare_models(
            models=[
                PopularityRecommender(strategy="count"),
                PopularityRecommender(strategy="bayesian_rating"),
                DummyRatingLatentModel(n_factors=4, n_epochs=2),
                DummyRankingLatentModel(n_factors=4, n_epochs=2),
            ],
            train_dataset=train_ds,
            test_dataset=test_ds,
            k=5,
            rating_threshold=3.5,
        )

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4
        for col in (
            "Model",
            "Precision@5",
            "Recall@5",
            "NDCG@5",
            "MAP@5",
            "HitRate@5",
            "AUC",
            "RMSE",
            "MSE",
            "MAE",
            "Train Time (s)",
            "Inference Latency (ms/user)",
        ):
            assert col in df.columns
        assert "_num_eval_users" not in df.columns

        # Kiểm tra từng dòng theo đúng hợp đồng rating vs ranking
        rows = df.set_index("Model")
        for non_rating_name in ("PopularityRecommender(count)", "DummyRankingLF(factors=4)"):
            assert math.isnan(rows.loc[non_rating_name, "RMSE"])
            assert math.isnan(rows.loc[non_rating_name, "MSE"])
            assert math.isnan(rows.loc[non_rating_name, "MAE"])
            assert 0.0 <= rows.loc[non_rating_name, "AUC"] <= 1.0

        for rating_name in ("PopularityRecommender(bayesian_rating)", "DummyRatingLF(factors=4)"):
            rmse_val = float(rows.loc[rating_name, "RMSE"])
            mse_val = float(rows.loc[rating_name, "MSE"])
            mae_val = float(rows.loc[rating_name, "MAE"])
            assert math.isfinite(rmse_val) and rmse_val >= 0.0
            assert mse_val == pytest.approx(rmse_val**2, rel=1e-6)
            assert mae_val <= rmse_val + 1e-9

    def test_invalid_init_params_and_add_rating_metric_validation(self) -> None:
        for bad_clip in (
            (5.0, 1.0),
            (1.0, float("nan")),
            (1.0, float("inf")),
            (True, 5.0),
            (np.bool_(False), 5.0),
            (1.0, 2.0, 3.0),
            "1..5",
        ):
            with pytest.raises(InvalidMetricParameterError):
                ExtendedModelEvaluator(clip_range=bad_clip)  # type: ignore[arg-type]

        with pytest.raises(InvalidMetricParameterError):
            ExtendedModelEvaluator(auc_metric=PrecisionAtK())  # type: ignore[arg-type]
        with pytest.raises(InvalidMetricParameterError):
            ExtendedModelEvaluator(rating_metrics="RMSE")  # type: ignore[arg-type]
        with pytest.raises(InvalidMetricParameterError):
            ExtendedModelEvaluator(rating_metrics=123)  # type: ignore[arg-type]
        with pytest.raises(InvalidMetricParameterError):
            ExtendedModelEvaluator(rating_metrics=[RMSE(), "bad"])  # type: ignore[list-item]

        ext_eval = ExtendedModelEvaluator(include_rating_metrics=False)
        assert ext_eval.rating_metrics == []
        ext_eval.add_rating_metric(RMSE())
        assert [m.name for m in ext_eval.rating_metrics] == ["RMSE"]
        with pytest.raises(InvalidMetricParameterError):
            ext_eval.add_rating_metric("not_a_metric")  # type: ignore[arg-type]


# =============================================================================
# 5. RecommendationService Integration & Regression Tests (Facade + Strategy)
# =============================================================================


class TestServiceIntegrationWithLatentFactor:
    def test_switch_model_auto_fit_recommend_and_predict_rating(
        self, dummy_split: tuple[MovieLensDataset, MovieLensDataset]
    ) -> None:
        train_ds, _ = dummy_split
        pop = PopularityRecommender(strategy="count").fit(train_ds)
        service = RecommendationService(
            model=pop,
            dataset=train_ds,
            fallback_model=pop,
            allow_cold_start_fallback=True,
        )

        # Hoán đổi sang mô hình nhân tố ẩn chưa fit -> Service tự động fit (`fit_if_needed=True`)
        latent_model = NonUniformLatentModel(n_factors=6, n_epochs=2, random_state=42)
        assert latent_model.is_fitted is False
        service.switch_model(latent_model, fit_if_needed=True)
        assert service.model is latent_model
        assert latent_model.is_fitted is True

        u_id = train_ds.user_ids[0]
        i_id = train_ds.item_ids[0]
        seen_ids = {item_id for item_id, _ in train_ds.get_user_history_ids(u_id)}

        # Kiểm tra RecommendationResponse đầy đủ metadata và lọc đúng mục đã xem
        rec_resp = service.recommend(user_id=u_id, k=5, filter_interacted=True)
        assert rec_resp.user_id == u_id
        assert rec_resp.model_name == latent_model.name
        assert rec_resp.is_cold_start is False
        assert rec_resp.strategy_used == "Personalized"
        assert len(rec_resp.items) == 5
        assert [it.rank for it in rec_resp.items] == [1, 2, 3, 4, 5]
        assert all(it.item_id not in seen_ids for it in rec_resp.items)
        assert all(isinstance(it.title, str) and len(it.title) > 0 for it in rec_resp.items)
        scores = [it.score for it in rec_resp.items]
        assert scores == sorted(scores, reverse=True)

        # Kiểm tra predict_rating khớp tuyệt đối model.predict()
        pred_resp = service.predict_rating(user_id=u_id, item_id=i_id)
        assert pred_resp.model_name == latent_model.name
        assert pred_resp.is_cold_start is False
        assert pred_resp.predicted_rating == pytest.approx(latent_model.predict(u_id, i_id), abs=1e-6)
        assert pred_resp.item_title == train_ds.get_item(i_id).title

        # Kiểm tra get_system_status() phản ánh đúng mô hình đang kích hoạt
        status = service.get_system_status()
        assert status["service_status"] == "ONLINE"
        assert status["model_name"] == latent_model.name
        assert status["model_fitted"] is True
        assert status["total_users"] == train_ds.num_users
        assert status["total_items"] == train_ds.num_items

        # Hoán đổi tiếp sang mô hình ranking (`predicts_ratings=False`) vẫn chạy mượt
        ranking_model = DummyRankingLatentModel(n_factors=4, n_epochs=1)
        service.switch_model(ranking_model, fit_if_needed=True)
        assert service.model is ranking_model
        rank_resp = service.recommend(user_id=u_id, k=4)
        assert rank_resp.model_name == ranking_model.name
        assert len(rank_resp.items) == 4

    def test_service_cold_start_fallback_and_error_contracts(
        self, dummy_split: tuple[MovieLensDataset, MovieLensDataset]
    ) -> None:
        train_ds, _ = dummy_split
        latent_model = DummyRatingLatentModel(n_factors=4, n_epochs=1).fit(train_ds)
        known_item = train_ds.item_ids[0]

        # 1. Khi bật cold-start fallback: người dùng mới nhận gợi ý fallback và điểm dự đoán fallback
        service_fb = RecommendationService(
            model=latent_model,
            dataset=train_ds,
            allow_cold_start_fallback=True,
        )
        cold_rec = service_fb.recommend(user_id="new_guest_cold", k=5)
        assert cold_rec.is_cold_start is True
        assert "Cold-Start" in cold_rec.strategy_used
        assert len(cold_rec.items) == 5

        cold_pred = service_fb.predict_rating(user_id="new_guest_cold", item_id=known_item)
        assert cold_pred.is_cold_start is True
        assert math.isfinite(cold_pred.predicted_rating)

        # Kiểm tra ngoại lệ runtime qua Service
        with pytest.raises(InvalidParameterError):
            service_fb.recommend(user_id=train_ds.user_ids[0], k=0)
        with pytest.raises(InvalidParameterError):
            service_fb.recommend(user_id="   ", k=5)
        with pytest.raises(ItemNotFoundError):
            service_fb.predict_rating(user_id=train_ds.user_ids[0], item_id="ghost_item")

        # 2. Khi tắt cold-start fallback: người dùng mới phải ném UserNotFoundError
        service_strict = RecommendationService(
            model=latent_model,
            dataset=train_ds,
            allow_cold_start_fallback=False,
        )
        with pytest.raises(UserNotFoundError):
            service_strict.recommend(user_id="new_guest_cold", k=5)
        with pytest.raises(UserNotFoundError):
            service_strict.predict_rating(user_id="new_guest_cold", item_id=known_item)

        # 3. switch_model(..., fit_if_needed=False) với mô hình chưa fit phải ném ModelNotTrainedError
        unfitted = DummyRatingLatentModel(n_factors=4, n_epochs=1)
        service_strict.switch_model(unfitted, fit_if_needed=False)
        with pytest.raises(ModelNotTrainedError):
            service_strict.recommend(user_id=train_ds.user_ids[0], k=3)
        with pytest.raises(ModelNotTrainedError):
            service_strict.predict_rating(user_id=train_ds.user_ids[0], item_id=known_item)
