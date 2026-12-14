"""Bộ unit test chuyên sâu cho WMFRecommender (recsys/models/improved_mf.py).

Bao phủ:
- Hợp đồng OOP & vòng đời của BaseRecommender (fit, predict, recommend, encapsulation).
- Kiểm tra tính hợp lệ siêu tham số (HyperparameterError cho kiểu sai, bool, NaN, giá trị âm).
- Kiểm chứng toán học nghiệm đóng Implicit ALS & hàm mất mát toàn cục so với cách tính trực tiếp (brute-force).
- Kiểm chứng cơ chế trọng số độ tin cậy c_ui (linear, log, binary) & suy giảm thời gian time_decay.
- Các trường hợp biên (timestamp=None, timestamp đồng nhất, user/item lạnh 0 tương tác, reg=0.0).
- Tích hợp Service Layer (Facade, Strategy switch_model) & Evaluation Layer trên MovieLens-100K.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction, Item, User
from recsys.data.loaders import DummyDataLoader, MovieLensDataLoader
from recsys.evaluation import ModelEvaluator, NDCGAtK, PrecisionAtK, RecallAtK
from recsys.evaluation.extended_evaluator import ExtendedModelEvaluator
from recsys.exceptions import (
    EmptyDatasetError,
    HyperparameterError,
    InvalidParameterError,
    ItemNotFoundError,
    ModelNotTrainedError,
    UserNotFoundError,
)
from recsys.models.base import BaseRecommender
from recsys.models.improved_mf import WMFRecommender
from recsys.models.latent_factor import BaseLatentFactorRecommender
from recsys.models.matrix_factorization import MatrixFactorizationRecommender
from recsys.service.service import RecommendationService


@pytest.fixture
def mini_temporal_dataset() -> MovieLensDataset:
    """Dataset nhỏ có cấu trúc cộng tác rõ ràng kèm timestamp tăng dần."""
    ds = MovieLensDataset("MiniTemporalWMF")
    for uid in ("u1", "u2", "u3", "u4"):
        ds.add_user(User(uid))
    for iid in ("i1", "i2", "i3", "i4", "i5"):
        ds.add_item(Item(iid, title=f"Movie {iid}"))

    interactions = [
        Interaction("u1", "i1", 5.0, timestamp=100),
        Interaction("u1", "i2", 4.0, timestamp=200),
        Interaction("u2", "i1", 5.0, timestamp=150),
        Interaction("u2", "i2", 4.0, timestamp=250),
        Interaction("u2", "i3", 2.0, timestamp=300),
        Interaction("u3", "i1", 4.0, timestamp=200),
        Interaction("u3", "i3", 5.0, timestamp=350),
        Interaction("u3", "i4", 4.0, timestamp=400),
        Interaction("u4", "i2", 5.0, timestamp=300),
        Interaction("u4", "i4", 5.0, timestamp=450),
        Interaction("u4", "i5", 1.0, timestamp=500),
    ]
    for inter in interactions:
        ds.add_interaction(inter)
    return ds


# =============================================================================
# 1. OOP Interface, Lifecycle & Encapsulation
# =============================================================================
class TestWMFLifecycleAndEncapsulation:
    """Kiểm tra tính kế thừa BaseRecommender, vòng đời fit/predict và tính đóng gói."""

    def test_inherits_base_recommender_and_initial_state(self) -> None:
        model = WMFRecommender(n_factors=8, alpha=2.0, reg=5.0, time_decay=0.5)
        assert isinstance(model, BaseLatentFactorRecommender)
        assert isinstance(model, BaseRecommender)
        assert model.predicts_ratings is False
        assert model.is_fitted is False
        assert model.user_factors is None
        assert model.item_factors is None
        assert model.loss_history == []
        assert model.timestamp_bounds is None
        assert model.factors == 8
        assert "WMF(" in model.name
        assert "unfitted" in repr(model)

    def test_factors_alias_supported(self) -> None:
        model = WMFRecommender(factors=12, n_epochs=9, alpha=1.5, reg=10.0)
        assert model.n_factors == 12
        assert model.factors == 12
        assert model.n_iters == 9
        assert model.n_epochs == 9

        with pytest.raises(HyperparameterError):
            WMFRecommender(n_factors=32, factors=16)
        with pytest.raises(HyperparameterError):
            WMFRecommender(n_iters=15, n_epochs=20)
        with pytest.raises(HyperparameterError, match="factors"):
            WMFRecommender(factors="bad")  # type: ignore[arg-type]

    def test_predict_and_recommend_before_fit_raise(self) -> None:
        model = WMFRecommender()
        with pytest.raises(ModelNotTrainedError):
            model.predict("u1", "i1")
        with pytest.raises(ModelNotTrainedError):
            model.recommend("u1", k=5)

    def test_fit_empty_dataset_raises(self) -> None:
        model = WMFRecommender()
        with pytest.raises(EmptyDatasetError):
            model.fit(MovieLensDataset("Empty"))

    def test_invalid_k_and_unknown_entities(self, mini_temporal_dataset: MovieLensDataset) -> None:
        model = WMFRecommender(n_factors=4, n_iters=5).fit(mini_temporal_dataset)
        for bad_k in (0, -3, True, 2.5, "5"):
            with pytest.raises(InvalidParameterError):
                model.recommend("u1", k=bad_k)  # type: ignore[arg-type]

        with pytest.raises(UserNotFoundError):
            model.predict("unknown_u", "i1")
        with pytest.raises(UserNotFoundError):
            model.recommend("unknown_u", k=3)
        with pytest.raises(ItemNotFoundError):
            model.predict("u1", "unknown_i")

    def test_defensive_copy_protects_internal_state(self, mini_temporal_dataset: MovieLensDataset) -> None:
        model = WMFRecommender(n_factors=4, n_iters=5).fit(mini_temporal_dataset)
        assert model.is_fitted is True
        assert "fitted" in repr(model)

        u_factors = model.user_factors
        i_factors = model.item_factors
        losses = model.loss_history
        assert u_factors is not None and i_factors is not None

        orig_score = model.predict("u1", "i3")
        u_factors[:] = 999.0
        i_factors[:] = -999.0
        losses.append(-1.0)

        assert model.predict("u1", "i3") == pytest.approx(orig_score)
        assert len(model.loss_history) == 5


# =============================================================================
# 2. Strict Hyperparameter Validation
# =============================================================================
class TestWMFHyperparameterValidation:
    """Kiểm tra kiểm soát siêu tham số đầu vào (fail-fast với HyperparameterError)."""

    @pytest.mark.parametrize("bad_factors", [0, -4, True, False, 3.5, "16"])
    def test_invalid_n_factors(self, bad_factors) -> None:
        with pytest.raises(HyperparameterError, match="n_factors"):
            WMFRecommender(n_factors=bad_factors)

    @pytest.mark.parametrize("bad_iters", [0, -1, True, 2.5, "10"])
    def test_invalid_n_iters(self, bad_iters) -> None:
        with pytest.raises(HyperparameterError, match="n_iters"):
            WMFRecommender(n_iters=bad_iters)

    @pytest.mark.parametrize("bad_alpha", [-0.01, -10, True, False, float("nan"), float("inf"), "1.0"])
    def test_invalid_alpha(self, bad_alpha) -> None:
        with pytest.raises(HyperparameterError, match="alpha"):
            WMFRecommender(alpha=bad_alpha)

    @pytest.mark.parametrize("bad_reg", [-0.1, True, float("nan"), float("-inf"), "0.5"])
    def test_invalid_reg(self, bad_reg) -> None:
        with pytest.raises(HyperparameterError, match="reg"):
            WMFRecommender(reg=bad_reg)

    @pytest.mark.parametrize("bad_decay", [-0.5, True, False, float("nan"), float("inf")])
    def test_invalid_time_decay(self, bad_decay) -> None:
        with pytest.raises(HyperparameterError, match="time_decay"):
            WMFRecommender(time_decay=bad_decay)

    def test_invalid_modes_init_std_and_seed(self) -> None:
        with pytest.raises(HyperparameterError, match="confidence_mode"):
            WMFRecommender(confidence_mode="quadratic")
        with pytest.raises(HyperparameterError, match="time_decay_mode"):
            WMFRecommender(time_decay_mode="hours")
        with pytest.raises(HyperparameterError, match="init_std"):
            WMFRecommender(init_std=0.0)
        with pytest.raises(HyperparameterError, match="init_std"):
            WMFRecommender(init_std=-0.1)
        with pytest.raises(HyperparameterError, match="random_state"):
            WMFRecommender(random_state=True)  # type: ignore[arg-type]
        with pytest.raises(HyperparameterError, match="random_state"):
            WMFRecommender(random_state=-1)
        with pytest.raises(HyperparameterError, match="factors"):
            WMFRecommender(n_factors=16, factors=32)
        with pytest.raises(HyperparameterError, match="n_epochs"):
            WMFRecommender(n_iters=10, n_epochs=20)


# =============================================================================
# 3. Mathematical Verification (Closed-Form ALS & Global Loss)
# =============================================================================
class TestWMFMathematicalCorrectness:
    """Kiểm chứng tính chính xác đại số tuyến tính của nghiệm đóng ALS và hàm mất mát."""

    @staticmethod
    def _build_dense_p_and_c(
        ds: MovieLensDataset, alpha: float, time_decay: float
    ) -> tuple[np.ndarray, np.ndarray]:
        m, n = ds.num_users, ds.num_items
        P = np.zeros((m, n), dtype=np.float64)
        C = np.ones((m, n), dtype=np.float64)

        ts_vals = [inter.timestamp for inter in ds.interactions if inter.timestamp is not None]
        t_min, t_max = (min(ts_vals), max(ts_vals)) if ts_vals else (0, 0)

        for inter in ds.interactions:
            u = ds.get_user_idx(inter.user_id)
            i = ds.get_item_idx(inter.item_id)
            P[u, i] = 1.0
            if time_decay > 0.0 and inter.timestamp is not None and t_max > t_min:
                tau = math.exp(-time_decay * (t_max - inter.timestamp) / (t_max - t_min))
            else:
                tau = 1.0
            C[u, i] = 1.0 + alpha * inter.rating * tau
        return P, C

    def test_closed_form_als_and_loss_match_bruteforce_exact(
        self, mini_temporal_dataset: MovieLensDataset
    ) -> None:
        """So sánh trực tiếp kết quả WMFRecommender với công thức ma trận dày O(MN)."""
        alpha = 2.5
        reg = 3.0
        time_decay = 1.2
        k_factors = 3
        n_iters = 6
        seed = 123

        model = WMFRecommender(
            n_factors=k_factors,
            n_iters=n_iters,
            alpha=alpha,
            reg=reg,
            time_decay=time_decay,
            time_decay_mode="normalized",
            confidence_mode="linear",
            init_std=0.05,
            random_state=seed,
        ).fit(mini_temporal_dataset)

        # Chạy lời giải brute-force dùng công thức gốc với ma trận đường chéo C^u, C^i đầy đủ
        P_dense, C_dense = self._build_dense_p_and_c(mini_temporal_dataset, alpha, time_decay)
        m, n = P_dense.shape
        rng = np.random.RandomState(seed)
        X_ref = rng.normal(0.0, 0.05, size=(m, k_factors)).astype(np.float64)
        Y_ref = rng.normal(0.0, 0.05, size=(n, k_factors)).astype(np.float64)
        eye_k = reg * np.eye(k_factors, dtype=np.float64)

        ref_losses: list[float] = []
        for _ in range(n_iters):
            for u in range(m):
                Cu = np.diag(C_dense[u])
                X_ref[u] = np.linalg.solve(Y_ref.T @ Cu @ Y_ref + eye_k, Y_ref.T @ Cu @ P_dense[u])
            for i in range(n):
                Ci = np.diag(C_dense[:, i])
                Y_ref[i] = np.linalg.solve(X_ref.T @ Ci @ X_ref + eye_k, X_ref.T @ Ci @ P_dense[:, i])

            pred = X_ref @ Y_ref.T
            loss = float(
                np.sum(C_dense * np.square(P_dense - pred))
                + reg * (np.sum(np.square(X_ref)) + np.sum(np.square(Y_ref)))
            )
            ref_losses.append(loss)

        uf = model.user_factors
        itf = model.item_factors
        assert uf is not None and itf is not None
        np.testing.assert_allclose(np.asarray(uf, dtype=np.float64), X_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.asarray(itf, dtype=np.float64), Y_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(model.loss_history, ref_losses, rtol=1e-9, atol=1e-9)

    def test_loss_monotonically_decreases(self) -> None:
        """Nghiệm đóng ALS phải làm hàm mục tiêu giảm đơn điệu qua các vòng lặp."""
        ds = DummyDataLoader(num_users=30, num_items=40, num_interactions=400, seed=7).load()
        model = WMFRecommender(n_factors=8, n_iters=12, alpha=2.0, reg=5.0, time_decay=1.0).fit(ds)

        losses = model.loss_history
        assert len(losses) == 12
        assert all(math.isfinite(val) and val >= 0.0 for val in losses)
        for prev, curr in itertools.pairwise(losses):
            assert curr <= prev + 1e-8
        assert losses[-1] < losses[0]

    def test_predict_and_recommend_score_consistency_and_reproducibility(
        self, mini_temporal_dataset: MovieLensDataset
    ) -> None:
        m1 = WMFRecommender(n_factors=4, n_iters=6, random_state=99).fit(mini_temporal_dataset)
        m2 = WMFRecommender(n_factors=4, n_iters=6, random_state=99).fit(mini_temporal_dataset)

        np.testing.assert_array_equal(m1.user_factors, m2.user_factors)
        np.testing.assert_array_equal(m1.item_factors, m2.item_factors)

        recs_all = m1.recommend("u1", k=5, filter_interacted=False)
        for item_id, rec_score in recs_all:
            assert rec_score == pytest.approx(m1.predict("u1", item_id), abs=1e-5)


# =============================================================================
# 4. Confidence Weighting & Time Decay Behavior
# =============================================================================
class TestConfidenceAndTimeDecay:
    """Kiểm tra hành vi trọng số c_ui và tùy chọn time_decay từ timestamp."""

    def test_rating_weighted_confidence_prefers_higher_rating_item(self) -> None:
        """Với cùng mức độ phổ biến nền, item có rating 5.0 (c_ui lớn) thắng item rating 1.0."""
        ds = MovieLensDataset("ConfidenceTieBreak")
        # u1 thích cả i_high (5.0) và i_low (1.0); u2 và u3 thích đối xứng để kiểm tra phân biệt
        ds.add_interaction(Interaction("u1", "i_high", 5.0))
        ds.add_interaction(Interaction("u1", "i_low", 1.0))
        ds.add_interaction(Interaction("u2", "i_high", 5.0))
        ds.add_interaction(Interaction("u3", "i_low", 1.0))
        ds.add_interaction(Interaction("target", "i_high", 5.0))
        ds.add_interaction(Interaction("target", "i_low", 1.0))

        m_linear = WMFRecommender(
            n_factors=2, n_iters=10, alpha=10.0, reg=0.5, confidence_mode="linear"
        ).fit(ds)
        m_log = WMFRecommender(
            n_factors=2, n_iters=10, alpha=10.0, reg=0.5, confidence_mode="log"
        ).fit(ds)
        m_binary = WMFRecommender(
            n_factors=2, n_iters=10, alpha=10.0, reg=0.5, confidence_mode="binary"
        ).fit(ds)

        # Trong linear và log mode: i_high có c_ui lớn hơn i_low nên được ưu tiên hơn
        assert m_linear.predict("target", "i_high") > m_linear.predict("target", "i_low")
        assert m_log.predict("target", "i_high") > m_log.predict("target", "i_low")
        # Trong binary mode: i_high và i_low có cùng trọng số c_ui = 1 + 10*1 = 11 (đối xứng)
        assert m_binary.predict("target", "i_high") == pytest.approx(
            m_binary.predict("target", "i_low"), abs=1e-4
        )

    def test_time_decay_prioritizes_recent_interactions(self) -> None:
        """Tương tác gần hơn (timestamp lớn) nhận trọng số lớn hơn khi time_decay > 0."""
        ds = MovieLensDataset("TimeDecayCheck")
        # u1 có 2 tương tác cùng rating=5.0: i_old ở t=100, i_new ở t=1000
        # u2 cũng thích i_old (t=100), u3 thích i_new (t=1000) -> kiểm tra u1 nghiêng về i_new
        ds.add_interaction(Interaction("u1", "i_old", 5.0, timestamp=100))
        ds.add_interaction(Interaction("u1", "i_new", 5.0, timestamp=1000))
        ds.add_interaction(Interaction("u2", "i_old", 5.0, timestamp=100))
        ds.add_interaction(Interaction("u3", "i_new", 5.0, timestamp=1000))

        m_no_decay = WMFRecommender(
            n_factors=1, n_iters=10, alpha=5.0, reg=1.0, time_decay=0.0
        ).fit(ds)
        m_with_decay = WMFRecommender(
            n_factors=1, n_iters=10, alpha=5.0, reg=1.0, time_decay=3.0, time_decay_mode="normalized"
        ).fit(ds)

        assert m_with_decay.timestamp_bounds == (100, 1000)
        # Không decay: đối xứng hoàn toàn
        assert m_no_decay.predict("u1", "i_new") == pytest.approx(
            m_no_decay.predict("u1", "i_old"), abs=1e-4
        )
        # Có decay: i_new gần thời điểm hiện tại hơn nên trọng số cao hơn -> điểm ưu tiên cao hơn
        assert m_with_decay.predict("u1", "i_new") > m_with_decay.predict("u1", "i_old")

    def test_time_decay_days_mode_matches_expected_scale(self) -> None:
        """Chế độ time_decay_mode='days' tính suy giảm theo đơn vị 86,400 giây/ngày."""
        day = 86400
        ds = MovieLensDataset("DaysDecay")
        ds.add_interaction(Interaction("u1", "i1", 4.0, timestamp=1_000_000))
        ds.add_interaction(Interaction("u1", "i2", 4.0, timestamp=1_000_000 + 30 * day))
        ds.add_interaction(Interaction("u2", "i2", 5.0, timestamp=1_000_000 + 30 * day))

        model = WMFRecommender(
            n_factors=2, n_iters=5, alpha=2.0, reg=1.0, time_decay=0.1, time_decay_mode="days"
        )
        tw = model._compute_time_weights(ds.interactions)
        assert tw[0] == pytest.approx(math.exp(-0.1 * 30), rel=1e-9)
        assert tw[1] == pytest.approx(1.0, rel=1e-9)

        model.fit(ds)
        assert np.isfinite(model.predict("u1", "i2"))


# =============================================================================
# 5. Edge Cases & System Integration
# =============================================================================
class TestEdgeCasesAndIntegration:
    """Kiểm tra trường hợp biên, cold items, tích hợp Service và đối sánh trên ML-100K."""

    def test_missing_or_equal_timestamps_fallback_gracefully(self) -> None:
        ds_none = MovieLensDataset("NoTimestamps")
        ds_none.add_interaction(Interaction("u1", "i1", 5.0, timestamp=None))
        ds_none.add_interaction(Interaction("u2", "i2", 4.0, timestamp=None))
        model = WMFRecommender(n_factors=2, n_iters=5, time_decay=2.0).fit(ds_none)
        assert model.timestamp_bounds is None
        assert np.isfinite(model.predict("u1", "i2"))

        ds_mixed = MovieLensDataset("MixedTimestamps")
        ds_mixed.add_interaction(Interaction("u1", "i1", 5.0, timestamp=500))
        ds_mixed.add_interaction(Interaction("u1", "i2", 4.0, timestamp=None))
        ds_mixed.add_interaction(Interaction("u2", "i1", 3.0, timestamp=500))  # t_min == t_max
        model_mixed = WMFRecommender(n_factors=2, n_iters=5, time_decay=2.0).fit(ds_mixed)
        assert model_mixed.timestamp_bounds == (500, 500)
        assert np.isfinite(model_mixed.predict("u2", "i2"))

    def test_cold_entity_zero_interactions_and_zero_reg(self) -> None:
        ds = MovieLensDataset("ColdEntityDS")
        ds.add_user(User("u1"))
        ds.add_user(User("cold_u"))
        ds.add_item(Item("i1", title="Movie 1"))
        ds.add_item(Item("cold_i", title="Cold Movie"))
        ds.add_interaction(Interaction("u1", "i1", 5.0))

        # reg=0.0 với n_factors > num_items (kiểm tra fallback lstsq không lỗi LinAlgError)
        model = WMFRecommender(n_factors=6, n_iters=4, alpha=1.0, reg=0.0).fit(ds)
        u_factors = model.user_factors
        i_factors = model.item_factors
        assert u_factors is not None and i_factors is not None

        cold_u_idx = ds.get_user_idx("cold_u")
        cold_i_idx = ds.get_item_idx("cold_i")
        np.testing.assert_array_equal(u_factors[cold_u_idx], np.zeros(6))
        np.testing.assert_array_equal(i_factors[cold_i_idx], np.zeros(6))
        assert model.predict("cold_u", "i1") == pytest.approx(0.0)
        assert model.predict("u1", "cold_i") == pytest.approx(0.0)

    def test_service_integration_and_runtime_model_switch(
        self, mini_temporal_dataset: MovieLensDataset
    ) -> None:
        old_mf = MatrixFactorizationRecommender(n_factors=4, n_epochs=5, random_state=42).fit(
            mini_temporal_dataset
        )
        wmf = WMFRecommender(n_factors=4, n_iters=8, alpha=1.0, reg=5.0, random_state=42)

        service = RecommendationService(
            model=old_mf,
            dataset=mini_temporal_dataset,
            allow_cold_start_fallback=True,
        )
        res_old = service.recommend("u1", k=2)
        assert len(res_old.items) == 2

        service.switch_model(wmf, fit_if_needed=True)
        assert wmf.is_fitted is True
        res_new = service.recommend("u1", k=2)
        assert res_new.model_name == wmf.name
        assert len(res_new.items) == 2
        assert all(item.item_id not in {"i1", "i2"} for item in res_new.items)

        cold_res = service.recommend("brand_new_guest", k=2)
        assert cold_res.is_cold_start is True
        assert len(cold_res.items) == 2

        # Kiểm chứng ExtendedModelEvaluator không tính RMSE/MSE/MAE vô nghĩa cho WMF (predicts_ratings=False)
        ext_res = ExtendedModelEvaluator().evaluate(
            wmf, mini_temporal_dataset, mini_temporal_dataset, k=2, rating_threshold=3.5
        )
        assert math.isnan(ext_res["RMSE"])
        assert math.isnan(ext_res["MSE"])
        assert math.isnan(ext_res["MAE"])
        assert 0.0 <= ext_res["AUC"] <= 1.0

    def test_wmf_outperforms_old_mf_on_movielens_100k(self, real_ml100k_dir: Path) -> None:
        """Kiểm chứng hiệu năng thực nghiệm: WMF mới vượt trội rõ rệt MF SGD cũ trên ML-100K."""
        dataset = MovieLensDataLoader(data_dir=real_ml100k_dir).load()
        train_ds, test_ds = dataset.train_test_split(test_ratio=0.2, random_state=42, stratified=True)

        old_mf = MatrixFactorizationRecommender(
            n_factors=20, n_epochs=5, lr=0.005, reg=0.02, random_state=42
        ).fit(train_ds)
        new_wmf = WMFRecommender(
            n_factors=20, n_iters=10, alpha=1.0, reg=30.0, time_decay=0.0, random_state=42
        ).fit(train_ds)

        evaluator = ModelEvaluator(metrics=[PrecisionAtK(), RecallAtK(), NDCGAtK()])
        old_metrics = evaluator.evaluate(old_mf, train_ds, test_ds, k=10, rating_threshold=3.5)
        new_metrics = evaluator.evaluate(new_wmf, train_ds, test_ds, k=10, rating_threshold=3.5)

        assert new_metrics["NDCG@10"] > old_metrics["NDCG@10"] * 3.0
        assert new_metrics["Precision@10"] > old_metrics["Precision@10"] * 3.0
        assert new_metrics["Recall@10"] > old_metrics["Recall@10"] * 3.0
