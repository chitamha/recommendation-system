"""Các tests cho Model Layer.

Bao gồm:
- Các điều kiện bất biến, vòng đời hoạt động và những trường hợp phát sinh lỗi của BaseRecommender.
- Các thuật toán cơ sở của PopularityRecommender (Đếm lượt đánh giá và Bayesian).
- MatrixFactorizationRecommender (Mô hình nhân tử tiềm ẩn sử dụng SGD).
- ItemKNNRecommender (Lọc cộng tác dựa trên độ tương đồng giữa các bộ phim).
"""

import pytest

from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction
from recsys.exceptions import (
    EmptyDatasetError,
    HyperparameterError,
    InvalidParameterError,
    ItemNotFoundError,
    ModelException,
    UserNotFoundError,
)
from recsys.models.item_knn import ItemKNNRecommender
from recsys.models.matrix_factorization import MatrixFactorizationRecommender
from recsys.models.popularity import PopularityRecommender


@pytest.fixture
def mini_dataset() -> MovieLensDataset:
    """Tập dữ liệu nhỏ có kiểm soát phục vụ kiểm thử thuật toán."""
    ds = MovieLensDataset("MiniDS")
    # Users: u1, u2, u3, u4
    # Items: i1, i2, i3, i4
    # i1: 4 ratings (most popular)
    # i2: 3 ratings
    # i3: 2 ratings
    # i4: 1 rating
    interactions = [
        Interaction("u1", "i1", 5.0),
        Interaction("u1", "i2", 4.0),
        Interaction("u2", "i1", 5.0),
        Interaction("u2", "i2", 3.0),
        Interaction("u2", "i3", 2.0),
        Interaction("u3", "i1", 4.0),
        Interaction("u3", "i3", 4.0),
        Interaction("u4", "i1", 5.0),
        Interaction("u4", "i2", 5.0),
        Interaction("u4", "i4", 1.0),
    ]
    for inter in interactions:
        ds.add_interaction(inter)
    return ds


class TestBaseRecommenderInvariants:
    """Tests ensuring BaseRecommender enforces state and parameter invariants."""

    def test_predict_before_fit_raises_model_not_trained(self) -> None:
        model = PopularityRecommender()
        assert model.is_fitted is False
        with pytest.raises(ModelException) as exc_info:
            model.predict("u1", "i1")
        assert "not been trained" in str(exc_info.value)

    def test_recommend_before_fit_raises_model_not_trained(self) -> None:
        """Gọi recommend() trước khi fit() phải raise ModelException."""
        model = MatrixFactorizationRecommender()
        with pytest.raises(ModelException):
            model.recommend("u1", k=5)

    def test_fit_on_empty_dataset_raises_empty_error(self) -> None:
        """Fit trên dataset rỗng phải raise EmptyDatasetError."""
        model = ItemKNNRecommender()
        empty_ds = MovieLensDataset("Empty")
        with pytest.raises(EmptyDatasetError):
            model.fit(empty_ds)

    def test_recommend_invalid_k_raises_error(self, mini_dataset: MovieLensDataset) -> None:
        """k <= 0 hoặc k không phải int phải raise InvalidParameterError."""
        model = PopularityRecommender().fit(mini_dataset)
        with pytest.raises(InvalidParameterError, match="must be a positive integer"):
            model.recommend("u1", k=0)
        with pytest.raises(InvalidParameterError):
            model.recommend("u1", k=-5)
        with pytest.raises(InvalidParameterError):
            model.recommend("u1", k="10")  # type: ignore

    def test_unknown_user_raises_user_not_found(self, mini_dataset: MovieLensDataset) -> None:
        model = PopularityRecommender().fit(mini_dataset)
        with pytest.raises(UserNotFoundError):
            model.recommend("ghost_user", k=3)
        with pytest.raises(UserNotFoundError):
            model.predict("ghost_user", "i1")

    def test_unknown_item_raises_item_not_found(self, mini_dataset: MovieLensDataset) -> None:
        model = PopularityRecommender().fit(mini_dataset)
        with pytest.raises(ItemNotFoundError):
            model.predict("u1", "ghost_item")


class TestPopularityRecommender:
    """Các bài kiểm thử cho PopularityRecommender."""

    def test_count_strategy_ranking(self, mini_dataset: MovieLensDataset) -> None:
        model = PopularityRecommender(strategy="count").fit(mini_dataset)
        recs = model.recommend(user_id="u3", k=4, filter_interacted=False)

        item_order = [item_id for item_id, _ in recs]
        assert item_order[0] == "i1"
        assert item_order[1] == "i2"

    def test_filtering_interacted_items(self, mini_dataset: MovieLensDataset) -> None:
        model = PopularityRecommender(strategy="count").fit(mini_dataset)
        recs = model.recommend(user_id="u3", k=4, filter_interacted=True)
        recommended_items = [item_id for item_id, _ in recs]

        assert "i1" not in recommended_items
        assert "i3" not in recommended_items
        assert "i2" in recommended_items

    def test_bayesian_strategy(self, mini_dataset: MovieLensDataset) -> None:
        model = PopularityRecommender(strategy="bayesian_rating", prior_weight=5.0).fit(
            mini_dataset
        )
        recs = model.recommend(user_id="u1", k=3, filter_interacted=False)
        assert len(recs) == 3

    def test_invalid_hyperparameters(self) -> None:
        with pytest.raises(HyperparameterError):
            PopularityRecommender(strategy="invalid_mode")
        with pytest.raises(HyperparameterError):
            PopularityRecommender(prior_weight=-2.0)
