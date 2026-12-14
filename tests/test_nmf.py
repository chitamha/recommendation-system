"""Bộ kiểm thử toàn diện cho `NMFRecommender`.

Bao phủ:
1. Kế thừa & hợp đồng OOP (`BaseLatentFactorRecommender`, `BaseRecommender`, `predicts_ratings=True`).
2. Kiểm tra ngoại lệ siêu tham số (`HyperparameterError`, gồm guard `eps`, `l1_reg`,
   `cold_item_rank_fallback`), trạng thái chưa huấn luyện và tham số runtime.
3. Bất biến thuật toán Sparse Masked Multiplicative Update:
   - Ràng buộc không âm `P >= 0`, `Q >= 0`, hội tụ đơn điệu và kiểm chứng chunked dot product.
   - Điều hòa `l1_reg > 0`, xử lý CSR có phần tử `0.0` tường minh và CSR chỉ đọc (`writeable=False`).
   - Tính tái lập theo `random_state`, tái huấn luyện sạch và `verbose=True`.
4. Cơ chế fallback `global_mean` cho cold items & cold users.
5. Diễn giải chủ đề ẩn qua `top_items_per_factor()`.
6. Tích hợp với `ExtendedModelEvaluator`, `RecommendationService` và benchmark trên MovieLens-100K.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction, Item, User
from recsys.data.loaders import DummyDataLoader, MovieLensDataLoader
from recsys.evaluation.extended_evaluator import ExtendedModelEvaluator
from recsys.exceptions import (
    DataValidationError,
    EmptyDatasetError,
    HyperparameterError,
    InvalidParameterError,
    ItemNotFoundError,
    ModelNotTrainedError,
    UserNotFoundError,
)
from recsys.models.base import BaseRecommender
from recsys.models.latent_factor import BaseLatentFactorRecommender
from recsys.models.nmf import NMFRecommender
from recsys.models.popularity import PopularityRecommender
from recsys.service.service import RecommendationService

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def two_topic_dataset() -> MovieLensDataset:
    """Tập dữ liệu 2 cụm chủ đề rõ rệt (Action vs Romance) dùng kiểm thử NMF và diễn giải factor."""
    ds = MovieLensDataset("TwoTopicDS")

    action_items = [
        ("a1", "Die Hard", ["Action", "Thriller"]),
        ("a2", "Mad Max", ["Action", "Sci-Fi"]),
        ("a3", "Terminator 2", ["Action", "Sci-Fi"]),
        ("a4", "Speed", ["Action", "Thriller"]),
    ]
    romance_items = [
        ("r1", "Titanic", ["Drama", "Romance"]),
        ("r2", "Notting Hill", ["Comedy", "Romance"]),
        ("r3", "Pride and Prejudice", ["Drama", "Romance"]),
        ("r4", "Pretty Woman", ["Comedy", "Romance"]),
    ]

    for item_id, title, genres in action_items + romance_items:
        ds.add_item(Item(item_id=item_id, title=title, genres=genres))

    # Nhóm user 1 (u1..u5): chấm 5.0 cho Action, 1.0 cho Romance
    # (giữ lại a4, r4 chưa xem cho u1 để kiểm thử dự đoán & xếp hạng unseen items)
    for u in ["u1", "u2", "u3", "u4", "u5"]:
        ds.add_user(User(u))
        for item_id, _, _ in action_items:
            if u == "u1" and item_id == "a4":
                continue
            ds.add_interaction(Interaction(u, item_id, 5.0))
        for item_id, _, _ in romance_items:
            if u == "u1" and item_id == "r4":
                continue
            ds.add_interaction(Interaction(u, item_id, 1.0))

    # Nhóm user 2 (u6..u10): chấm 5.0 cho Romance, 1.0 cho Action
    # (giữ lại a4, r4 chưa xem cho u6 để kiểm thử dự đoán & xếp hạng unseen items)
    for u in ["u6", "u7", "u8", "u9", "u10"]:
        ds.add_user(User(u))
        for item_id, _, _ in romance_items:
            if u == "u6" and item_id == "r4":
                continue
            ds.add_interaction(Interaction(u, item_id, 5.0))
        for item_id, _, _ in action_items:
            if u == "u6" and item_id == "a4":
                continue
            ds.add_interaction(Interaction(u, item_id, 1.0))

    return ds


@pytest.fixture
def dataset_with_cold_entities() -> MovieLensDataset:
    """Tập dữ liệu chứa cả warm users/items lẫn cold user và cold item có 0 tương tác."""
    ds = MovieLensDataset("ColdEntitiesDS")

    for u in ["u1", "u2", "u3", "cold_u"]:
        ds.add_user(User(u))

    ds.add_item(Item("i1", title="Warm Movie 1", genres=["Drama"]))
    ds.add_item(Item("i2", title="Warm Movie 2", genres=["Action"]))
    ds.add_item(Item("i3", title="Warm Movie 3", genres=["Comedy"]))
    ds.add_item(Item("cold_i", title="Zero Rating Movie", genres=["Documentary"]))

    interactions = [
        Interaction("u1", "i1", 5.0),
        Interaction("u1", "i2", 4.0),
        Interaction("u2", "i1", 4.0),
        Interaction("u2", "i3", 3.0),
        Interaction("u3", "i2", 5.0),
        Interaction("u3", "i3", 2.0),
    ]
    for inter in interactions:
        ds.add_interaction(inter)

    return ds


# =============================================================================
# 1. Hợp đồng OOP & Xác thực Siêu tham số
# =============================================================================

class TestNMFHyperparametersAndContract:
    """Kiểm thử quan hệ kế thừa, thuộc tính mặc định và kiểm tra hợp lệ tham số."""

    def test_inheritance_and_class_contract(self) -> None:
        model = NMFRecommender()
        assert isinstance(model, BaseLatentFactorRecommender)
        assert isinstance(model, BaseRecommender)
        assert model.predicts_ratings is True
        assert model.cold_item_rank_fallback is False
        assert model.l1_reg == 0.0
        assert model.is_fitted is False
        assert "NMF" in model.name
        assert model.user_factors is None
        assert model.item_factors is None
        assert model.user_counts is None
        assert model.item_counts is None
        assert model.loss_history == []

    @pytest.mark.parametrize("bad_factors", [0, -5, True, False, 3.5, "10", None])
    def test_invalid_n_factors_raises_hyperparameter_error(self, bad_factors: Any) -> None:
        with pytest.raises(HyperparameterError):
            NMFRecommender(n_factors=bad_factors)

    @pytest.mark.parametrize("bad_epochs", [0, -1, True, False, 1.5, "20"])
    def test_invalid_n_epochs_raises_hyperparameter_error(self, bad_epochs: Any) -> None:
        with pytest.raises(HyperparameterError):
            NMFRecommender(n_epochs=bad_epochs)

    @pytest.mark.parametrize("bad_reg", [-0.01, -5, True, False, float("nan"), float("inf"), "0.1"])
    def test_invalid_reg_raises_hyperparameter_error(self, bad_reg: Any) -> None:
        with pytest.raises(HyperparameterError):
            NMFRecommender(reg=bad_reg)

    @pytest.mark.parametrize("bad_prior", [-1.0, True, False, float("nan"), float("inf"), "5"])
    def test_invalid_prior_count_raises_hyperparameter_error(self, bad_prior: Any) -> None:
        with pytest.raises(HyperparameterError):
            NMFRecommender(prior_count=bad_prior)

    @pytest.mark.parametrize("bad_l1", [-0.1, -2, True, False, float("nan"), float("inf"), "0.1"])
    def test_invalid_l1_reg_raises_hyperparameter_error(self, bad_l1: Any) -> None:
        with pytest.raises(HyperparameterError):
            NMFRecommender(l1_reg=bad_l1)

    @pytest.mark.parametrize(
        "bad_eps",
        [0.0, -1e-9, 1e-50, 1e-40, True, False, float("nan"), float("inf"), "1e-9"],
    )
    def test_invalid_eps_raises_hyperparameter_error(self, bad_eps: Any) -> None:
        with pytest.raises(HyperparameterError):
            NMFRecommender(eps=bad_eps)

    @pytest.mark.parametrize("bad_flag", [1, 0, "true", None, []])
    def test_invalid_cold_item_rank_fallback_raises_hyperparameter_error(
        self, bad_flag: Any
    ) -> None:
        with pytest.raises(HyperparameterError):
            NMFRecommender(cold_item_rank_fallback=bad_flag)

    @pytest.mark.parametrize("bad_seed", [True, False, 3.14, "42"])
    def test_invalid_random_state_raises_hyperparameter_error(self, bad_seed: Any) -> None:
        with pytest.raises(HyperparameterError):
            NMFRecommender(random_state=bad_seed)

    def test_unfitted_model_methods_raise_model_not_trained(self) -> None:
        model = NMFRecommender()
        with pytest.raises(ModelNotTrainedError):
            model.predict("u1", "i1")
        with pytest.raises(ModelNotTrainedError):
            model.recommend("u1", k=5)
        with pytest.raises(ModelNotTrainedError):
            model.top_items_per_factor(0, top_n=5)

    def test_fit_on_empty_dataset_raises_empty_dataset_error(self) -> None:
        model = NMFRecommender()
        with pytest.raises(EmptyDatasetError):
            model.fit(MovieLensDataset("Empty"))

    def test_negative_ratings_in_csr_raise_data_validation_error(self) -> None:
        """Bảo vệ phòng thủ nếu ma trận đầu vào bất thường chứa phần tử âm."""

        class NegativeCSRDataset:
            is_empty = False
            global_mean_rating = 1.0

            @staticmethod
            def to_csr_matrix() -> sp.csr_matrix:
                mat = sp.csr_matrix(np.array([[2.0, -1.0]], dtype=np.float32))
                for arr in (mat.data, mat.indices, mat.indptr):
                    arr.flags.writeable = False
                return mat

        model = NMFRecommender(n_factors=2, n_epochs=5)
        with pytest.raises(DataValidationError, match="non-negative"):
            model.fit(NegativeCSRDataset())


# =============================================================================
# 2. Bất biến Thuật toán NMF & CSR Chỉ đọc
# =============================================================================

class TestNMFAlgorithmInvariants:
    """Kiểm thử tính không âm, hội tụ đơn điệu, CSR chỉ đọc, tái lập và tái tạo ma trận."""

    def test_non_negativity_and_monotonic_loss(self, two_topic_dataset: MovieLensDataset) -> None:
        for reg in (0.0, 0.08):
            model = NMFRecommender(
                n_factors=4,
                n_epochs=40,
                reg=reg,
                prior_count=2.0,
                random_state=42,
            ).fit(two_topic_dataset)

            P = model.user_factors
            Q = model.item_factors
            assert P is not None and Q is not None
            assert P.shape == (two_topic_dataset.num_users, 4)
            assert Q.shape == (two_topic_dataset.num_items, 4)
            assert np.all(np.isfinite(P)) and np.all(np.isfinite(Q))
            assert np.all(P >= 0.0), "Ma trận nhân tố người dùng P chứa giá trị âm!"
            assert np.all(Q >= 0.0), "Ma trận nhân tố vật phẩm Q chứa giá trị âm!"

            losses = model.loss_history
            assert len(losses) == 40
            assert losses[-1] < losses[0], "Hàm mất mát NMF phải giảm sau quá trình huấn luyện!"
            for i in range(1, len(losses)):
                assert losses[i] <= losses[i - 1] + 1e-5, (
                    f"Loss tăng ở epoch {i + 1}: {losses[i - 1]:.6f} -> {losses[i]:.6f}"
                )

    def test_readonly_csr_matrix_not_mutated(
        self, two_topic_dataset: MovieLensDataset
    ) -> None:
        """NMF chỉ đọc CSR khóa `writeable=False`, tuyệt đối không làm hỏng cache."""
        csr_before = two_topic_dataset.to_csr_matrix()
        assert csr_before.data.flags.writeable is False
        assert csr_before.indices.flags.writeable is False
        assert csr_before.indptr.flags.writeable is False

        data_snapshot = csr_before.data.copy()
        indices_snapshot = csr_before.indices.copy()
        indptr_snapshot = csr_before.indptr.copy()

        model = NMFRecommender(n_factors=3, n_epochs=25, reg=0.05, random_state=42)
        model.fit(two_topic_dataset)

        csr_after = two_topic_dataset.to_csr_matrix()
        assert csr_after is csr_before
        assert csr_after.data.flags.writeable is False
        assert csr_after.indices.flags.writeable is False
        assert csr_after.indptr.flags.writeable is False
        assert np.array_equal(csr_after.data, data_snapshot)
        assert np.array_equal(csr_after.indices, indices_snapshot)
        assert np.array_equal(csr_after.indptr, indptr_snapshot)

    def test_reproducibility_with_same_seed(self, two_topic_dataset: MovieLensDataset) -> None:
        m1 = NMFRecommender(n_factors=4, n_epochs=30, reg=0.05, random_state=123).fit(
            two_topic_dataset
        )
        m2 = NMFRecommender(n_factors=4, n_epochs=30, reg=0.05, random_state=123).fit(
            two_topic_dataset
        )

        assert m1.user_factors is not None and m2.user_factors is not None
        assert m1.item_factors is not None and m2.item_factors is not None
        assert np.array_equal(m1.user_factors, m2.user_factors)
        assert np.array_equal(m1.item_factors, m2.item_factors)
        assert m1.loss_history == m2.loss_history
        assert m1.predict("u1", "a1") == m2.predict("u1", "a1")

    def test_refit_resets_loss_history_and_defensive_copies(
        self, two_topic_dataset: MovieLensDataset
    ) -> None:
        model = NMFRecommender(n_factors=3, n_epochs=15, reg=0.05, random_state=42)
        model.fit(two_topic_dataset)
        assert len(model.loss_history) == 15

        # Sửa đổi các bản sao trả về không ảnh hưởng trạng thái nội bộ
        p_copy = model.user_factors
        q_copy = model.item_factors
        uc_copy = model.user_counts
        ic_copy = model.item_counts
        lh_copy = model.loss_history
        assert p_copy is not None and q_copy is not None
        assert uc_copy is not None and ic_copy is not None

        p_copy[:] = -999.0
        q_copy[:] = -999.0
        uc_copy[:] = 0
        ic_copy[:] = 0
        lh_copy.clear()

        uf_after = model.user_factors
        if_after = model.item_factors
        uc_after = model.user_counts
        assert uf_after is not None and if_after is not None and uc_after is not None
        assert np.all(uf_after >= 0.0)
        assert np.all(if_after >= 0.0)
        assert len(model.loss_history) == 15
        assert int(uc_after.sum()) == two_topic_dataset.num_interactions

        # Tái huấn luyện phải reset lịch sử mất mát về đúng n_epochs
        model.fit(two_topic_dataset)
        assert len(model.loss_history) == 15

    def test_low_rank_reconstruction_and_ranking_on_two_topics(
        self, two_topic_dataset: MovieLensDataset
    ) -> None:
        """Với reg=0, NMF khôi phục chính xác ratings quan sát và xếp hạng đúng sở thích."""
        model = NMFRecommender(
            n_factors=2,
            n_epochs=80,
            reg=0.0,
            prior_count=0.0,
            random_state=42,
        ).fit(two_topic_dataset)

        sq_errors = []
        for inter in two_topic_dataset.interactions:
            pred = model.predict(inter.user_id, inter.item_id)
            sq_errors.append((inter.rating - pred) ** 2)
        train_rmse = float(np.sqrt(np.mean(sq_errors)))
        assert train_rmse < 0.25, f"Train RMSE trên ma trận hạng 2 quá cao: {train_rmse:.4f}"

        # u1 thuộc nhóm Action -> phải dự đoán Action chưa xem (a4) cao hơn Romance chưa xem (r4)
        assert model.predict("u1", "a4") > model.predict("u1", "r4") + 2.0
        # u6 thuộc nhóm Romance -> phải dự đoán Romance chưa xem (r4) cao hơn Action chưa xem (a4)
        assert model.predict("u6", "r4") > model.predict("u6", "a4") + 2.0
        # Kiểm tra recommend(filter_interacted=True) đặt đúng phim hợp gu lên #1
        recs_u1 = model.recommend("u1", k=2, filter_interacted=True)
        recs_u6 = model.recommend("u6", k=2, filter_interacted=True)
        assert recs_u1[0][0] == "a4"
        assert recs_u6[0][0] == "r4"

    def test_runtime_error_handling_unknown_ids_and_invalid_k(
        self, two_topic_dataset: MovieLensDataset
    ) -> None:
        model = NMFRecommender(n_factors=3, n_epochs=10, random_state=42).fit(two_topic_dataset)
        with pytest.raises(UserNotFoundError):
            model.predict("ghost_user", "a1")
        with pytest.raises(ItemNotFoundError):
            model.predict("u1", "ghost_item")
        with pytest.raises(UserNotFoundError):
            model.recommend("ghost_user", k=3)
        with pytest.raises(InvalidParameterError):
            model.recommend("u1", k=0)
        with pytest.raises(InvalidParameterError):
            model.recommend("u1", k=-2)

    def test_observed_dot_products_matches_exact_dense_across_chunks(self) -> None:
        rng = np.random.RandomState(7)
        P = rng.uniform(0.0, 2.0, size=(6, 5)).astype(np.float32)
        Q = rng.uniform(0.0, 2.0, size=(8, 5)).astype(np.float32)
        dense_full = P @ Q.T

        # Trường hợp 1: nnz > chunk_size (chunk_size=7, nnz=19)
        u_idx = rng.randint(0, 6, size=19, dtype=np.int32)
        i_idx = rng.randint(0, 8, size=19, dtype=np.int32)
        out = NMFRecommender._observed_dot_products(P, Q, u_idx, i_idx, chunk_size=7)
        expected = dense_full[u_idx, i_idx]
        assert np.allclose(out, expected, atol=1e-5)

        # Trường hợp 2: nnz < chunk_size (chunk_size=64, nnz=4) và ghi trực tiếp vào buffer out
        u_small = np.array([0, 1, 3, 5], dtype=np.int32)
        i_small = np.array([2, 4, 1, 7], dtype=np.int32)
        pre_buf = np.empty(4, dtype=np.float32)
        returned = NMFRecommender._observed_dot_products(
            P, Q, u_small, i_small, out=pre_buf, chunk_size=64
        )
        assert returned is pre_buf
        assert np.allclose(pre_buf, dense_full[u_small, i_small], atol=1e-5)

    def test_l1_reg_preserves_invariants_and_increases_sparsity(
        self, two_topic_dataset: MovieLensDataset
    ) -> None:
        m_l2 = NMFRecommender(
            n_factors=4, n_epochs=40, reg=0.05, prior_count=2.0, l1_reg=0.0, random_state=42
        ).fit(two_topic_dataset)
        m_l1 = NMFRecommender(
            n_factors=4, n_epochs=40, reg=0.05, prior_count=2.0, l1_reg=0.5, random_state=42
        ).fit(two_topic_dataset)

        Q_l2 = m_l2.item_factors
        Q_l1 = m_l1.item_factors
        P_l1 = m_l1.user_factors
        assert P_l1 is not None and Q_l1 is not None and Q_l2 is not None
        assert np.all(np.isfinite(P_l1)) and np.all(np.isfinite(Q_l1))
        assert np.all(P_l1 >= 0.0) and np.all(Q_l1 >= 0.0)

        losses = m_l1.loss_history
        assert losses[-1] < losses[0]
        assert all(losses[i] <= losses[i - 1] + 1e-4 for i in range(1, len(losses)))
        assert float(np.sum(Q_l1)) < float(np.sum(Q_l2))

    def test_verbose_logging_outputs_progress(
        self, two_topic_dataset: MovieLensDataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        NMFRecommender(
            n_factors=2, n_epochs=10, reg=0.05, random_state=42, verbose=True
        ).fit(two_topic_dataset)
        captured = capsys.readouterr()
        assert "Epoch" in captured.out
        assert "RegLoss" in captured.out

    def test_explicit_zero_in_custom_csr_not_counted_as_observed(self) -> None:
        """CSR tùy chỉnh chứa số 0.0 tường minh không được đếm là tương tác đã quan sát."""
        raw_mat = sp.csr_matrix(
            (
                np.array([5.0, 0.0, 4.0], dtype=np.float32),
                np.array([0, 1, 0], dtype=np.int32),
                np.array([0, 2, 3], dtype=np.int32),
            ),
            shape=(2, 2),
        )
        for arr in (raw_mat.data, raw_mat.indices, raw_mat.indptr):
            arr.flags.writeable = False

        class ExplicitZeroCSRDataset:
            is_empty = False
            global_mean_rating = 4.5

            @staticmethod
            def to_csr_matrix() -> sp.csr_matrix:
                return raw_mat

        model = NMFRecommender(n_factors=2, n_epochs=10, reg=0.05, random_state=42).fit(
            ExplicitZeroCSRDataset()
        )
        # Item 1 chỉ có phần tử 0.0 tường minh nên item_counts[1] phải bằng 0 (cold item)
        assert model.user_counts is not None and model.item_counts is not None
        assert model.user_counts.tolist() == [1, 1]
        assert model.item_counts.tolist() == [2, 0]
        assert model._predict_one(0, 1) == pytest.approx(4.5, abs=1e-5)
        # CSR gốc vẫn giữ nguyên không bị chỉnh sửa
        assert raw_mat.nnz == 3
        assert raw_mat.data.flags.writeable is False


# =============================================================================
# 3. Cơ chế Cold-Item / Cold-User Fallback
# =============================================================================

class TestNMFColdStartFallback:
    """Kiểm thử cơ chế fallback global_mean khi user hoặc item có 0 tương tác trong train."""

    def test_cold_item_and_cold_user_fallback_to_global_mean_default_mode(
        self, dataset_with_cold_entities: MovieLensDataset
    ) -> None:
        """Mặc định (`cold_item_rank_fallback=False`):
        - predict() fallback về global_mean cho cold item & cold user.
        - _predict_all_items() trả về global_mean cho cold user, nhưng giữ 0.0 cho cold item
          của warm user để tránh đẩy phim 0 tương tác vào Top-K ranking.
        """
        ds = dataset_with_cold_entities
        model = NMFRecommender(n_factors=2, n_epochs=30, reg=0.05, random_state=42).fit(ds)

        expected_mean = ds.global_mean_rating
        assert model.global_mean == pytest.approx(expected_mean)

        cold_u_idx = ds.get_user_idx("cold_u")
        cold_i_idx = ds.get_item_idx("cold_i")
        warm_u_idx = ds.get_user_idx("u1")

        user_counts = model.user_counts
        item_counts = model.item_counts
        assert user_counts is not None and item_counts is not None
        assert user_counts[cold_u_idx] == 0
        assert item_counts[cold_i_idx] == 0

        # predict() cho cold item hoặc cold user KHÔNG được trả về 0.0 mà phải fallback về global_mean
        assert model.predict("u1", "cold_i") == pytest.approx(expected_mean, abs=1e-5)
        assert model.predict("cold_u", "i1") == pytest.approx(expected_mean, abs=1e-5)
        assert model.predict("cold_u", "cold_i") == pytest.approx(expected_mean, abs=1e-5)

        # Kiểm tra _predict_all_items cho warm user: cold item giữ điểm 0.0 (không chen vào Top-K)
        all_scores_warm = model._predict_all_items(warm_u_idx)
        assert all_scores_warm[cold_i_idx] == pytest.approx(0.0, abs=1e-6)
        for i_idx in range(ds.num_items):
            if i_idx != cold_i_idx:
                assert all_scores_warm[i_idx] == pytest.approx(
                    model._predict_one(warm_u_idx, i_idx), abs=1e-5
                )

        # Kiểm tra recommend() với k=1 cho u1 không gợi ý cold_i
        recs_u1 = model.recommend("u1", k=1, filter_interacted=True)
        assert [iid for iid, _ in recs_u1] == ["i3"]

        # Cold user vẫn nhận vector toàn global_mean
        all_scores_cold_user = model._predict_all_items(cold_u_idx)
        assert np.allclose(all_scores_cold_user, expected_mean, atol=1e-5)

        # Vector Q của cold item phải bằng 0 (không âm, không gây nhiễu chủ đề)
        assert model.item_factors is not None
        assert np.all(model.item_factors[cold_i_idx] == 0.0)

    def test_cold_item_rank_fallback_enabled_matches_predict_one(
        self, dataset_with_cold_entities: MovieLensDataset
    ) -> None:
        """Khi bật `cold_item_rank_fallback=True`, `_predict_all_items()` khớp `_predict_one()` mọi item."""
        ds = dataset_with_cold_entities
        model = NMFRecommender(
            n_factors=2,
            n_epochs=30,
            reg=0.05,
            cold_item_rank_fallback=True,
            random_state=42,
        ).fit(ds)

        expected_mean = ds.global_mean_rating
        cold_i_idx = ds.get_item_idx("cold_i")
        warm_u_idx = ds.get_user_idx("u1")

        all_scores_warm = model._predict_all_items(warm_u_idx)
        assert all_scores_warm[cold_i_idx] == pytest.approx(expected_mean, abs=1e-5)
        for i_idx in range(ds.num_items):
            assert all_scores_warm[i_idx] == pytest.approx(
                model._predict_one(warm_u_idx, i_idx), abs=1e-5
            )


# =============================================================================
# 4. Diễn giải Chủ đề Phim (top_items_per_factor)
# =============================================================================

class TestNMFTopicInterpretability:
    """Kiểm thử phương thức diễn giải nhân tố ẩn top_items_per_factor()."""

    def test_top_items_per_factor_structure_sorting_and_clusters(
        self, two_topic_dataset: MovieLensDataset
    ) -> None:
        model = NMFRecommender(
            n_factors=2,
            n_epochs=80,
            reg=0.02,
            prior_count=0.0,
            random_state=42,
        ).fit(two_topic_dataset)

        top_f0 = model.top_items_per_factor(factor_idx=0, top_n=4)
        top_f1 = model.top_items_per_factor(factor_idx=1, top_n=4)

        assert len(top_f0) == 4
        assert len(top_f1) == 4

        for top_list in (top_f0, top_f1):
            weights = [w for _, _, w in top_list]
            assert all(w >= 0.0 for w in weights)
            assert weights == sorted(weights, reverse=True)
            for item_id, title, _ in top_list:
                assert title == two_topic_dataset.get_item(item_id).title

        # Hai nhân tố ẩn phải tách được cụm Action và cụm Romance rõ ràng
        action_set = {"a1", "a2", "a3", "a4"}
        romance_set = {"r1", "r2", "r3", "r4"}
        f0_top2 = {iid for iid, _, _ in top_f0[:2]}
        f1_top2 = {iid for iid, _, _ in top_f1[:2]}
        assert (f0_top2 <= action_set and f1_top2 <= romance_set) or (
            f0_top2 <= romance_set and f1_top2 <= action_set
        ), f"NMF không tách rõ 2 chủ đề Action/Romance: F0={f0_top2}, F1={f1_top2}"

    def test_top_items_per_factor_min_interactions_filter(
        self, dataset_with_cold_entities: MovieLensDataset
    ) -> None:
        model = NMFRecommender(n_factors=2, n_epochs=20, random_state=42).fit(
            dataset_with_cold_entities
        )
        # Mọi warm item chỉ có 2 lượt đánh giá; cold_i có 0 lượt
        filtered = model.top_items_per_factor(0, top_n=10, min_interactions=1)
        returned_ids = [iid for iid, _, _ in filtered]
        assert "cold_i" not in returned_ids
        assert len(returned_ids) == 3

        # Ngưỡng quá cao trả về danh sách rỗng thay vì lỗi
        assert model.top_items_per_factor(0, top_n=5, min_interactions=999) == []

    @pytest.mark.parametrize("bad_factor_idx", [-1, 2, 10, True, False, 0.5, "0"])
    def test_top_items_invalid_factor_idx_raises(
        self, two_topic_dataset: MovieLensDataset, bad_factor_idx: Any
    ) -> None:
        model = NMFRecommender(n_factors=2, n_epochs=5, random_state=42).fit(two_topic_dataset)
        with pytest.raises(InvalidParameterError):
            model.top_items_per_factor(bad_factor_idx, top_n=3)

    @pytest.mark.parametrize("bad_top_n", [0, -3, True, False, 2.5, "5"])
    def test_top_items_invalid_top_n_raises(
        self, two_topic_dataset: MovieLensDataset, bad_top_n: Any
    ) -> None:
        model = NMFRecommender(n_factors=2, n_epochs=5, random_state=42).fit(two_topic_dataset)
        with pytest.raises(InvalidParameterError):
            model.top_items_per_factor(0, top_n=bad_top_n)

    @pytest.mark.parametrize("bad_min_inter", [-1, -10, True, False, 1.5, "2"])
    def test_top_items_invalid_min_interactions_raises(
        self, two_topic_dataset: MovieLensDataset, bad_min_inter: Any
    ) -> None:
        model = NMFRecommender(n_factors=2, n_epochs=5, random_state=42).fit(two_topic_dataset)
        with pytest.raises(InvalidParameterError):
            model.top_items_per_factor(0, top_n=3, min_interactions=bad_min_inter)

    def test_top_items_per_factor_accepts_numpy_integers(
        self, two_topic_dataset: MovieLensDataset
    ) -> None:
        model = NMFRecommender(n_factors=2, n_epochs=10, random_state=42).fit(two_topic_dataset)
        res = model.top_items_per_factor(
            factor_idx=np.int64(0),
            top_n=np.int32(3),
            min_interactions=np.int64(1),
        )
        assert len(res) == 3

    def test_top_items_per_factor_fallback_title_when_item_missing(
        self, two_topic_dataset: MovieLensDataset
    ) -> None:
        model = NMFRecommender(n_factors=2, n_epochs=10, random_state=42).fit(two_topic_dataset)

        class MissingItemMetadataProxy:
            def __init__(self, wrapped: MovieLensDataset) -> None:
                self._wrapped = wrapped

            def get_item_id(self, idx: int) -> Any:
                return self._wrapped.get_item_id(idx)

            @staticmethod
            def has_item(item_id: Any) -> bool:
                return False

        model.dataset = MissingItemMetadataProxy(two_topic_dataset)  # type: ignore[assignment]
        res = model.top_items_per_factor(0, top_n=2)
        assert len(res) == 2
        for item_id, title, _ in res:
            assert title == f"Item {item_id}"


# =============================================================================
# 5. Tích hợp với ExtendedModelEvaluator & RecommendationService
# =============================================================================

class TestNMFIntegrationWithEvaluatorAndService:
    """Kiểm thử khả năng cắm chạy đa hình của NMF trong Evaluator mở rộng và Service."""

    def test_extended_model_evaluator_computes_all_metrics_for_nmf(self) -> None:
        loader = DummyDataLoader(num_users=25, num_items=30, num_interactions=250, seed=42)
        ds = loader.load()
        train_ds, test_ds = ds.train_test_split(test_ratio=0.2, random_state=42, stratified=True)

        nmf = NMFRecommender(n_factors=8, n_epochs=25, reg=0.08, random_state=42).fit(train_ds)
        evaluator = ExtendedModelEvaluator()
        results = evaluator.evaluate(nmf, train_ds, test_ds, k=5, rating_threshold=3.5)

        for key in ("Precision@5", "Recall@5", "NDCG@5", "MAP@5", "HitRate@5", "AUC", "RMSE", "MSE", "MAE"):
            assert key in results
            assert np.isfinite(results[key]), f"Metric {key} không hữu hạn: {results[key]}"

        assert 0.0 <= results["AUC"] <= 1.0
        assert results["RMSE"] >= 0.0
        assert results["MSE"] == pytest.approx(results["RMSE"] ** 2, rel=1e-5)
        assert results["MAE"] <= results["RMSE"] + 1e-6

    def test_recommendation_service_switch_model_with_nmf(self) -> None:
        loader = DummyDataLoader(num_users=15, num_items=20, num_interactions=120, seed=42)
        ds = loader.load()

        pop = PopularityRecommender(strategy="count").fit(ds)
        service = RecommendationService(
            model=pop,
            dataset=ds,
            fallback_model=pop,
            allow_cold_start_fallback=True,
        )

        # Hoán đổi sang NMF chưa fit -> Service tự động fit và phục vụ gợi ý
        nmf = NMFRecommender(n_factors=6, n_epochs=15, reg=0.08, random_state=42)
        service.switch_model(nmf, fit_if_needed=True)

        assert service.model is nmf
        assert nmf.is_fitted is True

        sample_user = ds.user_ids[0]
        sample_item = ds.item_ids[0]
        rec_resp = service.recommend(user_id=sample_user, k=5)
        assert rec_resp.model_name == nmf.name
        assert rec_resp.is_cold_start is False
        assert len(rec_resp.items) > 0

        pred_resp = service.predict_rating(user_id=sample_user, item_id=sample_item)
        assert pred_resp.model_name == nmf.name
        assert np.isfinite(pred_resp.predicted_rating)

        # Kiểm tra người dùng mới vẫn fallback an toàn qua Popularity
        cold_resp = service.recommend(user_id="brand_new_guest_999", k=3)
        assert cold_resp.is_cold_start is True
        assert len(cold_resp.items) == 3


# =============================================================================
# 6. Kiểm chứng KPI Thực nghiệm trên MovieLens-100K (seed=42)
# =============================================================================

class TestNMFMovieLens100KBenchmarks:
    """Kiểm thử hiệu năng thực nghiệm của NMF trực tiếp trên MovieLens-100K."""

    def test_ml100k_kpi_speed_rmse_cold_items_and_topics(self, real_ml100k_dir: Path) -> None:
        ds = MovieLensDataLoader(data_dir=real_ml100k_dir).load()
        train_ds, test_ds = ds.train_test_split(test_ratio=0.2, random_state=42, stratified=True)

        nmf = NMFRecommender(random_state=42)
        t0 = time.perf_counter()
        nmf.fit(train_ds)
        train_time = time.perf_counter() - t0

        # KPI 1: Thời gian huấn luyện nhanh (giới hạn an toàn < 10.0s tránh flaky trên CI / CPU tải cao)
        assert train_time < 10.0, f"NMF train quá lâu: {train_time:.3f}s (ngưỡng an toàn < 10.0s)"

        # KPI 2: P >= 0, Q >= 0 và loss giảm đơn điệu
        assert nmf.user_factors is not None and nmf.item_factors is not None
        assert np.all(nmf.user_factors >= 0.0)
        assert np.all(nmf.item_factors >= 0.0)
        losses = nmf.loss_history
        assert losses[-1] < losses[0]
        assert all(losses[i] <= losses[i - 1] + 1e-4 for i in range(1, len(losses)))

        # KPI 3: Kiểm tra đủ cả 39/39 cold items trên ML-100K (seed=42) fallback đúng về global_mean
        item_counts = nmf.item_counts
        assert item_counts is not None
        cold_item_indices = np.flatnonzero(item_counts == 0)
        assert len(cold_item_indices) == 39
        cold_item_ids = {train_ds.get_item_id(int(idx)) for idx in cold_item_indices}
        warm_user_id = train_ds.get_user_id(0)
        for cold_item_id in cold_item_ids:
            assert nmf.predict(warm_user_id, cold_item_id) == pytest.approx(
                train_ds.global_mean_rating, abs=1e-5
            )

        # Kiểm tra cold items không lọt vào Top-10 gợi ý (nhờ cold_item_rank_fallback=False)
        for uid in train_ds.user_ids[::10]:
            top10_ids = {iid for iid, _ in nmf.recommend(uid, k=10, filter_interacted=True)}
            assert cold_item_ids.isdisjoint(top10_ids)

        # KPI 4: RMSE cạnh tranh MF cũ (~0.93–0.98) và AUC > 0.75
        evaluator = ExtendedModelEvaluator()
        metrics = evaluator.evaluate(nmf, train_ds, test_ds, k=10, rating_threshold=3.5)
        assert 0.90 <= metrics["RMSE"] <= 0.98, f"NMF RMSE ngoài vùng mục tiêu: {metrics['RMSE']:.4f}"
        assert metrics["MAE"] < 0.76
        assert metrics["AUC"] > 0.75

        # KPI 5: Diễn giải được ít nhất 3 chủ đề phim với tên phim thực
        for f_idx in range(3):
            top_movies = nmf.top_items_per_factor(f_idx, top_n=5, min_interactions=20)
            assert len(top_movies) == 5
            assert all(isinstance(title, str) and len(title) > 0 and w > 0.0 for _, title, w in top_movies)
