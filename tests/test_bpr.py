"""Bộ kiểm thử đơn vị và tích hợp cho `BPRRecommender`."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction
from recsys.evaluation.evaluator import ModelEvaluator
from recsys.evaluation.extended_evaluator import ExtendedModelEvaluator
from recsys.evaluation.metrics import HitRateAtK, NDCGAtK
from recsys.exceptions import (
    EmptyDatasetError,
    HyperparameterError,
    ItemNotFoundError,
    ModelNotTrainedError,
    UserNotFoundError,
)
from recsys.models.bpr import BPRRecommender
from recsys.models.latent_factor import BaseLatentFactorRecommender
from recsys.models.popularity import PopularityRecommender


@pytest.fixture
def clustered_dataset() -> MovieLensDataset:
    """Tạo dataset giả lập có cấu trúc 2 nhóm sở thích rõ rệt để kiểm tra khả năng học của BPR."""
    ds = MovieLensDataset("ClusteredTest")
    # Nhóm 1 (U1, U2, U3) thích phim hành động (M1, M2, M3)
    group1_pairs = [
        ("U1", "M1"), ("U1", "M2"),
        ("U2", "M1"), ("U2", "M3"),
        ("U3", "M2"), ("U3", "M3"),
    ]
    # Nhóm 2 (U4, U5, U6) thích phim tình cảm (M4, M5, M6)
    group2_pairs = [
        ("U4", "M4"), ("U4", "M5"),
        ("U5", "M4"), ("U5", "M6"),
        ("U6", "M5"), ("U6", "M6"),
    ]
    for u, i in group1_pairs + group2_pairs:
        ds.add_interaction(Interaction(user_id=u, item_id=i, rating=5.0))
    return ds


# ---------------------------------------------------------------------------
# 1. Kiểm tra khởi tạo và validate siêu tham số
# ---------------------------------------------------------------------------

def test_init_defaults_and_properties() -> None:
    model = BPRRecommender()
    assert isinstance(model, BaseLatentFactorRecommender)
    assert model.name == "BPR(factors=64, reg=0.005)"
    assert model.n_factors == 64
    assert model.lr == 0.03
    assert model.reg == 0.005
    assert model.n_epochs == 40
    assert model.batch_size == 256
    assert model.random_state == 42
    assert model.seed == model.random_state
    assert model.predicts_ratings is False
    assert model.user_factors is None
    assert model.item_factors is None
    assert model._P is None
    assert model._Q is None
    assert model.loss_history == []
    assert model.train_losses_ == []


def test_conflicting_random_state_and_seed_raises_hyperparameter_error() -> None:
    with pytest.raises(HyperparameterError):
        BPRRecommender(random_state=42, seed=7)
    with pytest.raises(HyperparameterError):
        BPRRecommender(random_state=None, seed=42)


def test_random_state_and_legacy_seed_alias() -> None:
    assert BPRRecommender(random_state=7).random_state == 7
    assert BPRRecommender(seed=7).random_state == 7
    assert BPRRecommender(seed=7).seed == 7
    assert BPRRecommender(seed=None).random_state is None
    with pytest.raises(HyperparameterError, match="random_state"):
        BPRRecommender(random_state=8, seed=7)


def test_init_allows_zero_regularization() -> None:
    model = BPRRecommender(reg=0)
    assert model.reg == 0.0
    assert isinstance(model.reg, float)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_factors": 0},
        {"n_factors": -10},
        {"n_factors": 16.5},
        {"n_factors": "32"},
        {"n_factors": True},
        {"lr": 0},
        {"lr": -0.01},
        {"lr": "0.05"},
        {"lr": False},
        {"lr": float("nan")},
        {"lr": float("inf")},
        {"reg": -0.001},
        {"reg": "0.01"},
        {"reg": True},
        {"reg": float("nan")},
        {"reg": float("inf")},
        {"n_epochs": 0},
        {"n_epochs": -5},
        {"n_epochs": 10.0},
        {"n_epochs": True},
        {"batch_size": 0},
        {"batch_size": -64},
        {"batch_size": 32.5},
        {"batch_size": False},
        {"random_state": -1},
        {"random_state": 3.5},
        {"random_state": "42"},
        {"random_state": True},
    ],
)
def test_init_invalid_parameters_raise_error(kwargs: dict) -> None:
    with pytest.raises(HyperparameterError):
        BPRRecommender(**kwargs)


def test_init_accepts_numpy_integer_hyperparameters() -> None:
    model = BPRRecommender(n_factors=np.int64(8), random_state=np.int64(3))
    assert model.n_factors == 8
    assert model.random_state == 3


# ---------------------------------------------------------------------------
# 2. Kiểm tra Negative Sampling với np.searchsorted
# ---------------------------------------------------------------------------

def test_negative_sampling_never_samples_positives() -> None:
    """Đảm bảo _sample_negatives không bao giờ lấy trúng item dương ở mọi vị trí biên."""
    # Ma trận 4 users x 6 items với các mẫu dương nằm ở đầu, giữa, cuối, và user chưa tương tác
    row = [0, 0, 0, 1, 1, 1, 1, 1, 3]
    col = [0, 2, 5, 0, 1, 2, 3, 4, 3]  # User 1 chỉ còn duy nhất item 5 là âm; User 2 không có tương tác nào
    data = np.ones(len(row), dtype=np.float32)
    csr = sp.csr_matrix((data, (row, col)), shape=(4, 6))

    model = BPRRecommender(seed=123)
    global_thresholds, indptr, n_neg_per_user = model._build_neg_sampling_index(csr)

    assert list(n_neg_per_user) == [3, 1, 6, 5]

    rng = np.random.default_rng(123)
    u_batch = np.repeat(np.array([0, 1, 2, 3], dtype=np.int64), 500)
    sampled_negs = model._sample_negatives(
        u_batch=u_batch,
        global_thresholds=global_thresholds,
        indptr=indptr,
        n_neg_per_user=n_neg_per_user,
        n_items=6,
        rng=rng,
    )

    assert sampled_negs.shape == u_batch.shape
    assert np.all((sampled_negs >= 0) & (sampled_negs < 6))

    positives_by_user = {
        0: {0, 2, 5},
        1: {0, 1, 2, 3, 4},
        2: set(),
        3: {3},
    }
    for u, neg_i in zip(u_batch, sampled_negs, strict=True):
        assert int(neg_i) not in positives_by_user[int(u)]
        if int(u) == 1:
            assert int(neg_i) == 5


def test_negative_sampling_canonicalizes_unsorted_csr_without_mutating_input() -> None:
    csr = sp.csr_matrix(
        (
            np.ones(2, dtype=np.float32),
            np.array([3, 0], dtype=np.int32),
            np.array([0, 2], dtype=np.int32),
        ),
        shape=(1, 5),
    )
    assert not csr.has_sorted_indices

    model = BPRRecommender()
    thresholds, indptr, n_neg_per_user = model._build_neg_sampling_index(csr)
    sampled = model._sample_negatives(
        u_batch=np.zeros(200, dtype=np.int64),
        global_thresholds=thresholds,
        indptr=indptr,
        n_neg_per_user=n_neg_per_user,
        n_items=5,
        rng=np.random.default_rng(42),
    )

    assert set(sampled).issubset({1, 2, 4})
    assert csr.indices.tolist() == [3, 0]
    assert not csr.has_sorted_indices


# ---------------------------------------------------------------------------
# 3. Kiểm tra cập nhật Mini-batch & cộng dồn trùng chỉ số (np.add.at)
# ---------------------------------------------------------------------------

def test_update_mini_batch_accumulates_duplicate_indices() -> None:
    model = BPRRecommender(n_factors=2, lr=0.1, reg=0.01, seed=42)
    model._P = np.array([[1.0, 0.5]], dtype=np.float64)
    model._Q = np.array(
        [
            [0.2, 0.1],  # item 0 (pos)
            [0.8, 0.4],  # item 1 (pos)
            [-0.3, 0.2],  # item 2 (neg)
        ],
        dtype=np.float64,
    )

    # User 0 xuất hiện 2 lần trong cùng một mini-batch
    u_batch = np.array([0, 0], dtype=np.int64)
    i_pos_batch = np.array([0, 1], dtype=np.int64)
    i_neg_batch = np.array([2, 2], dtype=np.int64)

    # Tính tay kết quả kỳ vọng
    p0 = model._P[0].copy()
    q0, q1, q2 = model._Q[0].copy(), model._Q[1].copy(), model._Q[2].copy()

    x0 = np.dot(p0, q0 - q2)
    x1 = np.dot(p0, q1 - q2)
    g0 = 1.0 / (1.0 + np.exp(x0))
    g1 = 1.0 / (1.0 + np.exp(x1))

    expected_p0 = p0 + 0.1 * (
        g0 * (q0 - q2) - model.reg * p0
        + g1 * (q1 - q2) - model.reg * p0
    )
    expected_q0 = q0 + 0.1 * (g0 * p0 - model.reg * q0)
    expected_q1 = q1 + 0.1 * (g1 * p0 - model.reg * q1)
    expected_q2 = q2 + 0.1 * (
        -g0 * p0 - model.reg * q2
        - g1 * p0 - model.reg * q2
    )
    expected_loss = float(np.logaddexp(0.0, -x0) + np.logaddexp(0.0, -x1))

    loss = model._update_mini_batch(u_batch, i_pos_batch, i_neg_batch)

    assert np.isclose(loss, expected_loss)
    np.testing.assert_allclose(model._P[0], expected_p0)
    np.testing.assert_allclose(model._Q[0], expected_q0)
    np.testing.assert_allclose(model._Q[1], expected_q1)
    np.testing.assert_allclose(model._Q[2], expected_q2)


# ---------------------------------------------------------------------------
# 4. Kiểm tra huấn luyện, hội tụ và tính tái lập (Seed)
# ---------------------------------------------------------------------------

def test_fit_convergence_and_reproducibility(clustered_dataset: MovieLensDataset) -> None:
    model_a = BPRRecommender(n_factors=8, lr=0.1, reg=0.001, n_epochs=25, batch_size=4, seed=42)
    model_b = BPRRecommender(n_factors=8, lr=0.1, reg=0.001, n_epochs=25, batch_size=4, seed=42)
    model_c = BPRRecommender(n_factors=8, lr=0.1, reg=0.001, n_epochs=25, batch_size=4, seed=99)

    model_a.fit(clustered_dataset)
    model_b.fit(clustered_dataset)
    model_c.fit(clustered_dataset)

    assert len(model_a.loss_history) == 25
    assert model_a.loss_history[-1] < model_a.loss_history[0]

    # Cùng seed phải cho kết quả giống hệt nhau
    assert model_a.loss_history == model_b.loss_history
    assert model_a._P is not None and model_b._P is not None and model_c._P is not None
    assert model_a._Q is not None and model_b._Q is not None
    np.testing.assert_array_equal(model_a._P, model_b._P)
    np.testing.assert_array_equal(model_a._Q, model_b._Q)

    # Khác seed phải cho trọng số khác nhau
    assert not np.allclose(model_a._P, model_c._P)

    exposed_history = model_a.loss_history
    exposed_history.clear()
    assert len(model_a.loss_history) == 25
    assert model_a.train_losses_ == model_a.loss_history


# ---------------------------------------------------------------------------
# 5. Kiểm tra các trường hợp biên (Edge cases)
# ---------------------------------------------------------------------------

def test_fit_empty_dataset_raises_error() -> None:
    empty_ds = MovieLensDataset("Empty")
    model = BPRRecommender(n_epochs=5)
    with pytest.raises(EmptyDatasetError):
        model.fit(empty_ds)

    assert not model.is_fitted


def test_fit_user_interacted_with_all_items() -> None:
    """User tương tác với toàn bộ item (không còn mẫu âm) phải được lọc an toàn."""
    ds = MovieLensDataset("SaturatedUser")
    # U1 tương tác hết 3 items M1, M2, M3
    for item in ["M1", "M2", "M3"]:
        ds.add_interaction(Interaction(user_id="U1", item_id=item, rating=5.0))
    # U2 chỉ tương tác với M1
    ds.add_interaction(Interaction(user_id="U2", item_id="M1", rating=5.0))

    model = BPRRecommender(n_factors=4, n_epochs=10, batch_size=2, seed=42)
    model.fit(ds)

    assert len(model.train_losses_) == 10
    assert all(np.isfinite(loss) for loss in model.train_losses_)


def test_fit_when_every_user_has_seen_every_item() -> None:
    ds = MovieLensDataset("NoNegativeSamples")
    for user_id in ("U1", "U2"):
        for item_id in ("M1", "M2"):
            ds.add_interaction(Interaction(user_id=user_id, item_id=item_id, rating=5.0))

    model = BPRRecommender(n_factors=2, n_epochs=3)
    model.fit(ds)

    assert model.is_fitted
    assert model.loss_history == []
    assert model._P is not None and model._Q is not None
    assert np.all(np.isfinite(model._P))
    assert np.all(np.isfinite(model._Q))


def test_fit_batch_size_larger_than_samples(clustered_dataset: MovieLensDataset) -> None:
    model = BPRRecommender(n_factors=4, n_epochs=5, batch_size=10000, seed=42)
    model.fit(clustered_dataset)
    assert len(model.train_losses_) == 5


def test_refit_reuses_canonical_read_only_dataset_csr(clustered_dataset: MovieLensDataset) -> None:
    csr_before = clustered_dataset.to_csr_matrix()
    assert not csr_before.data.flags.writeable
    assert not csr_before.indices.flags.writeable
    assert not csr_before.indptr.flags.writeable

    model = BPRRecommender(n_factors=4, n_epochs=3, random_state=42)
    model.fit(clustered_dataset)
    first_history = model.loss_history
    model.fit(clustered_dataset)

    assert model.loss_history == first_history
    assert clustered_dataset.to_csr_matrix() is csr_before
    assert not csr_before.data.flags.writeable


# ---------------------------------------------------------------------------
# 6. Kiểm tra dự đoán và chất lượng xếp hạng cá nhân hóa
# ---------------------------------------------------------------------------

def test_predict_one_and_predict_all_items_consistency(clustered_dataset: MovieLensDataset) -> None:
    model = BPRRecommender(n_factors=8, n_epochs=10, batch_size=4, seed=42)
    model.fit(clustered_dataset)

    all_scores = model._predict_all_items(0)
    assert all_scores.shape == (clustered_dataset.num_items,)

    for item_idx in range(clustered_dataset.num_items):
        one_score = model._predict_one(0, item_idx)
        assert isinstance(one_score, float)
        assert np.isclose(one_score, all_scores[item_idx])


def test_bpr_learns_personalized_clusters_over_popularity(clustered_dataset: MovieLensDataset) -> None:
    """Kiểm chứng BPR gợi ý đúng item cùng cụm cho từng nhóm user thay vì gợi ý đại trà."""
    # Thêm một item phổ biến chung chung mà hầu hết mọi người đều bấm thử nhưng không đặc trưng
    for u in ["U1", "U2", "U4", "U5"]:
        clustered_dataset.add_interaction(Interaction(user_id=u, item_id="M_POPULAR", rating=3.0))

    model = BPRRecommender(n_factors=8, lr=0.1, reg=0.001, n_epochs=40, batch_size=4, seed=42)
    model.fit(clustered_dataset)
    popularity = PopularityRecommender(strategy="count").fit(clustered_dataset)

    # U3/U6 chưa xem item phổ biến chung; BPR nên ưu tiên item cùng cụm.
    recs_u3 = model.recommend("U3", k=1)
    recs_u6 = model.recommend("U6", k=1)
    assert recs_u3[0][0] == "M1"
    assert recs_u6[0][0] == "M4"

    assert popularity.recommend("U3", k=1, filter_interacted=False)[0][0] == "M_POPULAR"
    assert popularity.recommend("U6", k=1, filter_interacted=False)[0][0] == "M_POPULAR"


def test_public_prediction_and_model_errors(clustered_dataset: MovieLensDataset) -> None:
    model = BPRRecommender(n_factors=4, n_epochs=3).fit(clustered_dataset)

    assert np.isfinite(model.predict("U1", "M1"))
    with pytest.raises(UserNotFoundError):
        model.predict("missing-user", "M1")
    with pytest.raises(ItemNotFoundError):
        model.predict("U1", "missing-item")

    untrained = BPRRecommender()
    with pytest.raises(ModelNotTrainedError):
        untrained.predict("U1", "M1")
    with pytest.raises(ModelNotTrainedError):
        untrained.recommend("U1")


def test_recommend_filter_interacted_flag(clustered_dataset: MovieLensDataset) -> None:
    model = BPRRecommender(n_factors=4, n_epochs=3).fit(clustered_dataset)

    filtered = model.recommend("U1", k=3, filter_interacted=True)
    unfiltered = model.recommend("U1", k=3, filter_interacted=False)
    assert all(item_id not in {"M1", "M2"} for item_id, _ in filtered)
    assert any(item_id in {"M1", "M2"} for item_id, _ in unfiltered)


def test_model_evaluator_accepts_bpr_recommender() -> None:
    train_ds = MovieLensDataset("BPRTrain")
    for user_id, item_id in [
        ("U1", "M1"),
        ("U2", "M1"),
        ("U2", "M2"),
        ("U2", "M3"),
    ]:
        train_ds.add_interaction(Interaction(user_id=user_id, item_id=item_id, rating=5.0))

    test_ds = MovieLensDataset("BPRValidation")
    test_ds.add_interaction(Interaction(user_id="U1", item_id="M2", rating=5.0))

    model = BPRRecommender(n_factors=4, n_epochs=3, random_state=42).fit(train_ds)
    evaluator = ModelEvaluator(metrics=[HitRateAtK(), NDCGAtK()])
    result = evaluator.evaluate(
        model=model,
        train_dataset=train_ds,
        test_dataset=test_ds,
        k=2,
    )

    assert set(result) == {"HitRate@2", "NDCG@2", "_num_eval_users"}
    assert result["_num_eval_users"] == 1
    assert 0.0 <= result["HitRate@2"] <= 1.0
    assert 0.0 <= result["NDCG@2"] <= 1.0

    ext_result = ExtendedModelEvaluator().evaluate(
        model=model,
        train_dataset=train_ds,
        test_dataset=test_ds,
        k=2,
    )
    assert np.isnan(ext_result["RMSE"])
    assert np.isnan(ext_result["MSE"])
    assert np.isnan(ext_result["MAE"])
    assert 0.0 <= ext_result["AUC"] <= 1.0

    p_copy = model.user_factors
    q_copy = model.item_factors
    assert p_copy is not None and q_copy is not None
    p_copy.fill(999.0)
    q_copy.fill(-999.0)
    uf_after = model.user_factors
    assert uf_after is not None
    assert not np.allclose(uf_after, 999.0)
