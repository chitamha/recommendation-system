"""Bộ kiểm thử độ bền và các kịch bản đầu vào lỗi (Robustness & Negative Tests).

Bao phủ:
1. User/Item lạ (cold-start fallback vs báo lỗi nghiêm ngặt).
2. Tham số runtime không hợp lệ (`k <= 0`, `k` sai kiểu, `user_id` rỗng).
3. Dữ liệu rỗng hoặc thiếu cột/thiếu file.
4. Siêu tham số và cấu hình service sai lệch.
5. Gọi `predict`/`recommend` trước khi `fit()`.
6. Kiểm tra ép kiểu nghiêm ngặt tại Data Layer.
7. Chia dữ liệu theo thời gian và chống rò rỉ dữ liệu tương lai (`TimeBasedSplitter`).
8. Kiểm thử hồi quy xuyên tầng.
"""

import pytest

from recsys.data.dataset import Dataset
from recsys.data.entities import Interaction, Item, User
from recsys.data.loaders import CSVDataLoader, DummyDataLoader, MovieLensDataLoader
from recsys.data.splitters import TimeBasedSplitter
from recsys.evaluation.metrics import NDCGAtK, PrecisionAtK
from recsys.exceptions import (
    DataValidationError,
    EmptyDatasetError,
    HyperparameterError,
    InvalidMetricParameterError,
    InvalidParameterError,
    ItemNotFoundError,
    ModelNotTrainedError,
    ServiceConfigurationError,
    UserNotFoundError,
)
from recsys.models.item_knn import ItemKNNRecommender
from recsys.models.matrix_factorization import MatrixFactorizationRecommender
from recsys.models.popularity import PopularityRecommender
from recsys.service.service import RecommendationService


@pytest.fixture
def trained_system() -> tuple[RecommendationService, Dataset, PopularityRecommender]:
    """Provides a minimal fitted system with cold-start fallback enabled."""
    ds = Dataset("RobustnessDS")
    ds.add_user(User("u100"))
    ds.add_item(Item("i100", title="Test Item"))
    ds.add_interaction(Interaction("u100", "i100", 4.0, timestamp=1700000000))

    pop = PopularityRecommender(strategy="count").fit(ds)
    service = RecommendationService(
        model=pop,
        dataset=ds,
        fallback_model=pop,
        allow_cold_start_fallback=True,
    )
    return service, ds, pop


# =============================================================================
# Requirement 1: Unknown Users or Items
# =============================================================================
class TestUnknownUsersAndItems:
    """Verifies handling of unknown users and items across all layers."""

    def test_model_predict_unknown_user_raises_error(self, trained_system: tuple) -> None:
        _, _, model = trained_system
        with pytest.raises(UserNotFoundError) as exc_info:
            model.predict("ghost_user_999", "i100")
        assert exc_info.value.user_id == "ghost_user_999"

    def test_model_predict_unknown_item_raises_error(self, trained_system: tuple) -> None:
        _, _, model = trained_system
        with pytest.raises(ItemNotFoundError) as exc_info:
            model.predict("u100", "ghost_item_999")
        assert exc_info.value.item_id == "ghost_item_999"

    def test_model_recommend_unknown_user_raises_error(self, trained_system: tuple) -> None:
        _, _, model = trained_system
        with pytest.raises(UserNotFoundError):
            model.recommend("ghost_user_999", k=5)

    def test_service_recommend_unknown_user_strict_raises_error(self, trained_system: tuple) -> None:
        _, ds, model = trained_system
        strict_service = RecommendationService(
            model=model, dataset=ds, allow_cold_start_fallback=False
        )
        with pytest.raises(UserNotFoundError):
            strict_service.recommend("unknown_user_000", k=5)

    def test_service_recommend_unknown_user_fallback_graceful(self, trained_system: tuple) -> None:
        service, _, _ = trained_system
        # Should NOT raise an error; gracefully falls back to popularity
        response = service.recommend("unknown_user_000", k=1)
        assert response.is_cold_start is True
        assert len(response.items) == 1
        assert response.items[0].item_id == "i100"


# =============================================================================
# Requirement 2: Invalid Recommendation Parameters
# =============================================================================
class TestInvalidRecommendationParameters:
    """Verifies that non-positive, zero, or incorrect type parameters are rejected."""

    def test_model_recommend_zero_k_raises_error(self, trained_system: tuple) -> None:
        _, _, model = trained_system
        with pytest.raises(InvalidParameterError, match="positive integer"):
            model.recommend("u100", k=0)

    def test_model_recommend_negative_k_raises_error(self, trained_system: tuple) -> None:
        _, _, model = trained_system
        with pytest.raises(InvalidParameterError, match="positive integer"):
            model.recommend("u100", k=-10)

    def test_model_recommend_float_k_raises_error(self, trained_system: tuple) -> None:
        _, _, model = trained_system
        with pytest.raises(InvalidParameterError, match="positive integer"):
            model.recommend("u100", k=2.5)  # type: ignore

    def test_service_recommend_invalid_k_raises_error(self, trained_system: tuple) -> None:
        service, _, _ = trained_system
        with pytest.raises(InvalidParameterError):
            service.recommend("u100", k=-3)

    def test_service_empty_user_id_raises_error(self, trained_system: tuple) -> None:
        service, _, _ = trained_system
        with pytest.raises(InvalidParameterError, match="User ID cannot be empty"):
            service.recommend("   ", k=5)

    def test_metric_invalid_k_raises_error(self) -> None:
        with pytest.raises(InvalidMetricParameterError):
            PrecisionAtK().compute({1}, [1], k=0)
        with pytest.raises(InvalidMetricParameterError):
            NDCGAtK().compute({1}, [1], k=-1)


# =============================================================================
# Requirement 3: Empty or Incomplete Data
# =============================================================================
class TestEmptyOrIncompleteData:
    """Verifies system defense against empty datasets, null rows, and corrupted schemas."""

    def test_train_on_empty_dataset_raises_empty_dataset_error(self) -> None:
        empty_ds = Dataset("Empty")
        model = MatrixFactorizationRecommender()
        with pytest.raises(EmptyDatasetError):
            model.fit(empty_ds)

    def test_to_csr_matrix_on_empty_dataset_raises_error(self) -> None:
        empty_ds = Dataset("Empty")
        with pytest.raises(EmptyDatasetError):
            empty_ds.to_csr_matrix()

    def test_train_test_split_on_empty_dataset_raises_error(self) -> None:
        empty_ds = Dataset("Empty")
        with pytest.raises(EmptyDatasetError):
            empty_ds.train_test_split(0.2)

    def test_loader_on_empty_csv_raises_error(self, tmp_path) -> None:
        empty_file = tmp_path / "blank.csv"
        empty_file.write_text("")
        loader = CSVDataLoader(empty_file)
        with pytest.raises(EmptyDatasetError):
            loader.load()

    def test_loader_on_missing_required_columns(self, tmp_path) -> None:
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("random_col1,random_col2\n1,2\n")
        loader = CSVDataLoader(bad_csv, user_col="user_id", item_col="item_id")
        with pytest.raises(DataValidationError, match=r"(?i)(missing required columns|thiếu cột)"):
            loader.load()

    def test_entity_with_empty_or_nan_data(self) -> None:
        with pytest.raises(DataValidationError):
            User(user_id="")
        with pytest.raises(DataValidationError):
            Item(item_id=None, title="Valid Title")
        with pytest.raises(DataValidationError):
            Item(item_id="i1", title="   ")
        with pytest.raises(DataValidationError):
            Interaction(user_id="u1", item_id="i1", rating=float("nan"))


# =============================================================================
# Requirement 4: Invalid Configurations
# =============================================================================
class TestInvalidConfigurations:
    """Verifies hyperparameter validation and service configuration integrity."""

    def test_matrix_factorization_invalid_hyperparameters(self) -> None:
        with pytest.raises(HyperparameterError, match="n_factors"):
            MatrixFactorizationRecommender(n_factors=0)
        with pytest.raises(HyperparameterError, match="n_factors"):
            MatrixFactorizationRecommender(n_factors=-5)
        with pytest.raises(HyperparameterError, match="lr"):
            MatrixFactorizationRecommender(lr=0.0)
        with pytest.raises(HyperparameterError, match="lr"):
            MatrixFactorizationRecommender(lr=-0.01)
        with pytest.raises(HyperparameterError, match="reg"):
            MatrixFactorizationRecommender(reg=-0.05)
        with pytest.raises(HyperparameterError, match="n_epochs"):
            MatrixFactorizationRecommender(n_epochs=0)

    def test_item_knn_invalid_hyperparameters(self) -> None:
        with pytest.raises(HyperparameterError, match="k_neighbors"):
            ItemKNNRecommender(k_neighbors=0)
        with pytest.raises(HyperparameterError, match="shrinkage"):
            ItemKNNRecommender(shrinkage=-1.0)

    def test_popularity_invalid_strategy(self) -> None:
        with pytest.raises(HyperparameterError, match="strategy"):
            PopularityRecommender(strategy="unsupported_metric")

    def test_service_invalid_injection(self) -> None:
        with pytest.raises(ServiceConfigurationError):
            RecommendationService(model=12345, dataset=Dataset())  # type: ignore
        with pytest.raises(ServiceConfigurationError):
            RecommendationService(model=PopularityRecommender(), dataset=None)  # type: ignore


# =============================================================================
# Requirement 5: Requests Made Before Model Training
# =============================================================================
class TestRequestsMadeBeforeModelTraining:
    """Verifies that calling predict/recommend before fit() raises ModelNotTrainedError."""

    def test_popularity_predict_before_fit(self) -> None:
        model = PopularityRecommender()
        with pytest.raises(ModelNotTrainedError) as exc_info:
            model.predict("u1", "i1")
        assert exc_info.value.model_name.startswith("PopularityRecommender")

    def test_popularity_recommend_before_fit(self) -> None:
        model = PopularityRecommender()
        with pytest.raises(ModelNotTrainedError):
            model.recommend("u1", k=10)

    def test_matrix_factorization_predict_before_fit(self) -> None:
        model = MatrixFactorizationRecommender()
        with pytest.raises(ModelNotTrainedError):
            model.predict("u1", "i1")

    def test_matrix_factorization_recommend_before_fit(self) -> None:
        model = MatrixFactorizationRecommender()
        with pytest.raises(ModelNotTrainedError):
            model.recommend("u1", k=5)

    def test_item_knn_predict_before_fit(self) -> None:
        model = ItemKNNRecommender()
        with pytest.raises(ModelNotTrainedError):
            model.predict("u1", "i1")

    def test_item_knn_recommend_before_fit(self) -> None:
        model = ItemKNNRecommender()
        with pytest.raises(ModelNotTrainedError):
            model.recommend("u1", k=5)

    def test_service_with_unfitted_model_raises_error(self) -> None:
        ds = Dataset("DS")
        ds.add_interaction(Interaction("u1", "i1", 5.0))
        unfitted_model = MatrixFactorizationRecommender()
        service = RecommendationService(model=unfitted_model, dataset=ds)
        with pytest.raises(ModelNotTrainedError):
            service.recommend("u1", k=2)
        with pytest.raises(ModelNotTrainedError):
            service.predict_rating("u1", "i1")


# =============================================================================
# Requirement 6: Data Layer Type Coercion & Strict Exception Handling
# =============================================================================
class TestDataTypeCoercionAndExceptions:
    """Verifies type coercion rules and strict rejection of invalid data types."""

    def test_interaction_valid_type_coercion(self) -> None:
        # Coerce int rating -> float, numeric string rating -> float, numeric string timestamp -> int
        inter1 = Interaction(user_id=10, item_id=20, rating=5, timestamp=1700000000)
        assert isinstance(inter1.rating, float) and inter1.rating == 5.0
        assert isinstance(inter1.timestamp, int) and inter1.timestamp == 1700000000

        inter2 = Interaction(user_id="u1", item_id="i1", rating="3.5", timestamp="1700000500")  # type: ignore
        assert isinstance(inter2.rating, float) and inter2.rating == pytest.approx(3.5)
        assert isinstance(inter2.timestamp, int) and inter2.timestamp == 1700000500

    @pytest.mark.parametrize(
        "bad_rating",
        [True, False, "invalid_float", [4.0], {"r": 5}, float("-inf"), float("inf"), 0.4, 5.1],
    )
    def test_interaction_rejects_uncoercible_or_boolean_ratings(self, bad_rating) -> None:
        with pytest.raises(DataValidationError):
            Interaction(user_id="u1", item_id="i1", rating=bad_rating)

    @pytest.mark.parametrize(
        "bad_ts",
        [True, False, "not_a_timestamp", [100], {"ts": 100}, float("nan"), float("inf")],
    )
    def test_interaction_rejects_invalid_timestamps(self, bad_ts) -> None:
        with pytest.raises(DataValidationError):
            Interaction(user_id="u1", item_id="i1", rating=4.0, timestamp=bad_ts)  # type: ignore

    @pytest.mark.parametrize("bad_id", [True, False, float("nan"), float("inf"), None, "", "   "])
    def test_entities_reject_boolean_nan_or_empty_ids(self, bad_id) -> None:
        with pytest.raises(DataValidationError):
            User(user_id=bad_id)
        with pytest.raises(DataValidationError):
            Item(item_id=bad_id, title="Valid Movie")
        with pytest.raises(DataValidationError):
            Interaction(user_id=bad_id, item_id="i1", rating=4.0)
        with pytest.raises(DataValidationError):
            Interaction(user_id="u1", item_id=bad_id, rating=4.0)

    def test_item_rejects_non_string_title_and_invalid_genres(self) -> None:
        with pytest.raises(DataValidationError):
            Item(item_id=1, title=12345)  # type: ignore
        with pytest.raises(DataValidationError):
            Item(item_id=1, title="Valid", genres="Action")  # type: ignore

    def test_dataset_rejects_invalid_entity_instances(self) -> None:
        ds = Dataset("TypeCheckDS")
        with pytest.raises(DataValidationError):
            ds.add_user("not_a_user_object")  # type: ignore
        with pytest.raises(DataValidationError):
            ds.add_item({"item_id": 1})  # type: ignore
        with pytest.raises(DataValidationError):
            ds.add_interaction(("u1", "i1", 5.0))  # type: ignore

    def test_loaders_type_coercion_and_validation_exceptions(self, tmp_path) -> None:
        bad_ts_csv = tmp_path / "bad_ts.csv"
        bad_ts_csv.write_text("user_id,item_id,rating,ts\nu1,i1,4.0,not_an_int\n")
        with pytest.raises(DataValidationError):
            CSVDataLoader(bad_ts_csv, timestamp_col="ts").load()

        with pytest.raises(FileNotFoundError):
            MovieLensDataLoader(tmp_path / "missing_ml_dir").load()

        with pytest.raises(DataValidationError):
            DummyDataLoader(num_users=0, num_items=10, num_interactions=5).load()
        with pytest.raises(DataValidationError):
            DummyDataLoader(num_users=5, num_items=5, num_interactions=100).load()

    def test_dataset_lookup_and_index_bounds_exceptions(self, trained_system: tuple) -> None:
        _, ds, _ = trained_system
        with pytest.raises(UserNotFoundError):
            ds.get_user_idx("non_existent_user")
        with pytest.raises(ItemNotFoundError):
            ds.get_item_idx("non_existent_item")
        with pytest.raises(IndexError):
            ds.get_user_id(999)
        with pytest.raises(IndexError):
            ds.get_item_id(-1)


# =============================================================================
# Requirement 7: TimeBasedSplitter Robustness & Leakage Prevention
# =============================================================================
class TestTimeBasedSplitterRobustness:
    """Verifies temporal splitting prevents future data leakage and handles edge cases."""

    def test_time_based_splitter_prevents_future_leakage_by_user(self) -> None:
        ds = Dataset("TemporalDS")
        # Add interactions out of chronological order for user u1
        ds.add_interaction(Interaction("u1", "i3", 5.0, timestamp=300))
        ds.add_interaction(Interaction("u1", "i1", 3.0, timestamp=100))
        ds.add_interaction(Interaction("u1", "i4", 4.0, timestamp=400))
        ds.add_interaction(Interaction("u1", "i2", 4.0, timestamp=200))

        splitter = TimeBasedSplitter(test_ratio=0.5, min_user_interactions=2, by_user=True)
        train_ds, test_ds = splitter.split(ds)

        train_timestamps = [
            inter.timestamp for inter in train_ds.interactions if inter.timestamp is not None
        ]
        test_timestamps = [
            inter.timestamp for inter in test_ds.interactions if inter.timestamp is not None
        ]

        assert len(train_timestamps) == 2
        assert len(test_timestamps) == 2
        # All training interactions must occur strictly before or at the earliest test interaction
        assert max(train_timestamps) <= min(test_timestamps)
        assert {inter.item_id for inter in train_ds.interactions} == {"i1", "i2"}
        assert {inter.item_id for inter in test_ds.interactions} == {"i3", "i4"}
        assert train_ds.to_csr_matrix().shape == test_ds.to_csr_matrix().shape == (1, 4)

    def test_time_based_splitter_global_cutoff_and_missing_timestamp_fallback(self) -> None:
        ds = Dataset("GlobalTemporalDS")
        ds.add_interaction(Interaction("u1", "i1", 4.0, timestamp=None))
        ds.add_interaction(Interaction("u1", "i2", 5.0, timestamp=100))
        ds.add_interaction(Interaction("u2", "i1", 3.0, timestamp=250))

        splitter = TimeBasedSplitter(
            by_user=False,
            cutoff_timestamp=150,
            allow_missing_timestamps=True,
            default_timestamp=0,
        )
        train_ds, test_ds = splitter.split(ds)
        assert train_ds.num_interactions == 2
        assert test_ds.num_interactions == 1
        assert test_ds.interactions[0].user_id == "u2"

    def test_time_based_splitter_invalid_parameters_raise(self) -> None:
        with pytest.raises(DataValidationError):
            TimeBasedSplitter(test_ratio=0.0)
        with pytest.raises(DataValidationError):
            TimeBasedSplitter(test_ratio=1.0)
        with pytest.raises(DataValidationError):
            TimeBasedSplitter(test_ratio=-0.2)
        with pytest.raises(DataValidationError):
            TimeBasedSplitter(min_user_interactions=0)

    def test_time_based_splitter_on_empty_or_missing_timestamp_raises(self) -> None:
        splitter = TimeBasedSplitter(test_ratio=0.2, allow_missing_timestamps=False)
        with pytest.raises(EmptyDatasetError):
            splitter.split(Dataset("Empty"))

        ds_no_ts = Dataset("NoTimestampDS")
        ds_no_ts.add_interaction(Interaction("u1", "i1", 4.0, timestamp=None))
        ds_no_ts.add_interaction(Interaction("u1", "i2", 5.0, timestamp=200))
        with pytest.raises(DataValidationError):
            splitter.split(ds_no_ts)


# =============================================================================
# Requirement 8: Cross-Layer Regression Tests
# =============================================================================
class TestCrossLayerRegressions:
    """Kiểm thử hồi quy cho các ràng buộc logic, toán học và OOP xuyên tầng."""

    def test_item_knn_vectorized_matches_scalar_predict_and_rejects_bool(self) -> None:
        with pytest.raises(HyperparameterError):
            ItemKNNRecommender(k_neighbors=True)  # type: ignore[arg-type]
        with pytest.raises(HyperparameterError):
            ItemKNNRecommender(shrinkage=float("nan"))

        ds = DummyDataLoader(num_users=12, num_items=15, num_interactions=90, seed=42).load()
        knn = ItemKNNRecommender(k_neighbors=5, shrinkage=10.0).fit(ds)
        u_id = ds.get_user_id(0)
        u_idx = ds.get_user_idx(u_id)
        vec_scores = knn._predict_all_items(u_idx)
        for i_idx in range(ds.num_items):
            i_id = ds.get_item_id(i_idx)
            assert float(vec_scores[i_idx]) == pytest.approx(knn.predict(u_id, i_id), abs=1e-5)

    def test_mf_loss_history_defensive_copy_and_hyperparameter_validation(self) -> None:
        with pytest.raises(HyperparameterError):
            MatrixFactorizationRecommender(n_factors=True)  # type: ignore[arg-type]
        with pytest.raises(HyperparameterError):
            MatrixFactorizationRecommender(lr=float("nan"))

        ds = DummyDataLoader(num_users=8, num_items=10, num_interactions=30, seed=7).load()
        mf = MatrixFactorizationRecommender(n_factors=4, n_epochs=3, random_state=7).fit(ds)
        copied = mf.loss_history
        copied.clear()
        assert len(mf.loss_history) == 3

    def test_service_predict_rating_guards_and_dataset_mismatch(self) -> None:
        ds1 = DummyDataLoader(num_users=6, num_items=8, num_interactions=24, seed=1).load()
        ds2 = DummyDataLoader(num_users=5, num_items=7, num_interactions=20, seed=2).load()

        pop_count = PopularityRecommender(strategy="count").fit(ds1)
        service = RecommendationService(model=pop_count, dataset=ds1)

        with pytest.raises(InvalidParameterError):
            service.recommend("u_0", k=True)  # type: ignore[arg-type]

        # strategy="count" has predicts_ratings=False -> predict_rating for warm user must raise
        warm_u = ds1.get_user_id(0)
        warm_i = ds1.get_item_id(0)
        with pytest.raises(ServiceConfigurationError):
            service.predict_rating(warm_u, warm_i)

        # switch_model with fit_if_needed=False must reject model trained on another dataset
        other_model = PopularityRecommender(strategy="bayesian_rating").fit(ds2)
        with pytest.raises(ServiceConfigurationError):
            service.switch_model(other_model, fit_if_needed=False)

    def test_refit_failure_preserves_previous_fitted_state(self) -> None:
        ds_ok = DummyDataLoader(num_users=6, num_items=8, num_interactions=24, seed=1).load()
        model = PopularityRecommender(strategy="bayesian_rating").fit(ds_ok)
        u_id = ds_ok.get_user_id(0)
        i_id = ds_ok.get_item_id(0)
        before_pred = model.predict(u_id, i_id)

        class BrokenDataset:
            is_empty = False
            num_interactions = 5

            @property
            def num_items(self) -> int:
                raise RuntimeError("corrupted dataset")

        with pytest.raises(RuntimeError, match="corrupted dataset"):
            model.fit(BrokenDataset())

        assert model.is_fitted is True
        assert model.predict(u_id, i_id) == pytest.approx(before_pred)

    def test_ranking_metrics_do_not_double_count_duplicate_recommendations(self) -> None:
        from recsys.evaluation.metrics import MAPAtK, RecallAtK

        ground_truth = {"a", "b"}
        dup_recs = ["a", "a", "x"]
        assert PrecisionAtK().compute(ground_truth, dup_recs, k=2) == pytest.approx(0.5)
        assert RecallAtK().compute(ground_truth, dup_recs, k=2) == pytest.approx(0.5)
        assert NDCGAtK().compute(ground_truth, dup_recs, k=2) < 1.0
        assert MAPAtK().compute(ground_truth, dup_recs, k=2) == pytest.approx(0.5)
