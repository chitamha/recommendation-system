"""Bộ kiểm thử cho tầng dữ liệu (`recsys.data`).

Bao phủ:
1. Thực thể miền (`User`, `Item`, `Interaction`): khởi tạo, chuẩn hoá, bất biến, bắt lỗi.
2. `MovieLensDataset`: thống kê, đóng gói, ánh xạ chỉ số, khử trùng lặp và ma trận CSR.
3. Chia tập train/test: phân tầng, ngẫu nhiên toàn cục, tái lập theo seed.
4. Các bộ nạp dữ liệu (`CSVDataLoader`, `DummyDataLoader`, `MovieLensDataLoader`).
5. Lưu và khôi phục Checkpoint kèm kiểm tra toàn vẹn SHA-256.
"""

from __future__ import annotations

import gzip
import pickle
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from recsys.data.checkpoint import DataCheckpoint
from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction, Item, User
from recsys.data.loaders import (
    CSVDataLoader,
    DummyDataLoader,
    MovieLensDataLoader,
)
from recsys.exceptions import (
    CheckpointError,
    DataValidationError,
    EmptyDatasetError,
    ItemNotFoundError,
    UserNotFoundError,
)
from tests.data_checks import (
    assert_dataset_invariants,
    assert_valid_split,
    interaction_map,
)


# ===========================================================================
# 1. Thực thể miền (User, Item, Interaction)
# ===========================================================================
class TestDomainEntities:
    """Kiểm thử tính hợp lệ và tính bất biến của User, Item, Interaction."""

    def test_user_creation_and_immutability(self) -> None:
        user = User(user_id="u123", metadata={"age": 25, "gender": "M"})
        assert user.user_id == "u123"
        assert user.metadata == {"age": 25, "gender": "M"}
        assert "u123" in repr(user)

        attr = "user_id"
        with pytest.raises(FrozenInstanceError):
            setattr(user, attr, "other")

    @pytest.mark.parametrize("bad_id", [None, "", "   ", "\t\n"])
    def test_user_invalid_id_raises(self, bad_id: Any) -> None:
        with pytest.raises(DataValidationError):
            User(user_id=bad_id)

    def test_item_creation_and_immutability(self) -> None:
        item = Item(item_id=1, title="Inception", genres=["Action", "Sci-Fi"])
        assert item.item_id == 1
        assert item.title == "Inception"
        assert item.genres == ["Action", "Sci-Fi"]
        assert "Inception" in repr(item)

        attr = "title"
        with pytest.raises(FrozenInstanceError):
            setattr(item, attr, "Other")

    @pytest.mark.parametrize("bad_id", [None, "", "   "])
    def test_item_invalid_id_raises(self, bad_id: Any) -> None:
        with pytest.raises(DataValidationError):
            Item(item_id=bad_id, title="Valid Title")

    @pytest.mark.parametrize("bad_title", [None, "", "   "])
    def test_item_invalid_title_raises(self, bad_title: Any) -> None:
        with pytest.raises(DataValidationError):
            Item(item_id=1, title=bad_title)

    def test_interaction_creation_and_type_coercion(self) -> None:
        inter = Interaction(user_id="u1", item_id="i1", rating=4, timestamp=1600000000)
        assert inter.user_id == "u1"
        assert inter.item_id == "i1"
        assert isinstance(inter.rating, float) and inter.rating == 4.0
        assert inter.timestamp == 1600000000
        assert "u1" in repr(inter)

        attr = "rating"
        with pytest.raises(FrozenInstanceError):
            setattr(inter, attr, 2.0)

    @pytest.mark.parametrize(
        "bad_rating",
        [float("nan"), float("inf"), float("-inf"), 0.0, 0.99, 5.01, -3.0, "not_a_number", None],
    )
    def test_interaction_invalid_rating_raises(self, bad_rating: Any) -> None:
        with pytest.raises(DataValidationError):
            Interaction(user_id="u1", item_id="i1", rating=bad_rating)

    @pytest.mark.parametrize(
        "uid,iid",
        [(None, "i1"), ("", "i1"), ("  ", "i1"), ("u1", None), ("u1", ""), ("u1", "  ")],
    )
    def test_interaction_invalid_ids_raise(self, uid: Any, iid: Any) -> None:
        with pytest.raises(DataValidationError):
            Interaction(user_id=uid, item_id=iid, rating=3.0)


# ===========================================================================
# 2. Container MovieLensDataset & Ánh xạ chỉ số
# ===========================================================================
class TestDatasetContainer:
    """Kiểm thử MovieLensDataset: thống kê, ánh xạ 2 chiều, khử trùng lặp và CSR."""

    def test_empty_dataset_properties(self) -> None:
        ds = MovieLensDataset(name="Empty")
        assert ds.is_empty is True
        assert ds.num_users == 0
        assert ds.num_items == 0
        assert ds.num_interactions == 0
        assert ds.sparsity == 1.0
        assert ds.global_mean_rating == 0.0
        assert_dataset_invariants(ds)

    def test_dataset_statistics_and_invariants(self, small_dataset: MovieLensDataset) -> None:
        assert_dataset_invariants(small_dataset)
        assert small_dataset.num_users == 2
        assert small_dataset.num_items == 2
        assert small_dataset.num_interactions == 3
        assert small_dataset.is_empty is False
        assert small_dataset.global_mean_rating == pytest.approx(4.0)
        assert small_dataset.sparsity == pytest.approx(0.25)
        assert "TestDS" in repr(small_dataset)

    def test_encapsulation_defensive_copies(self, small_dataset: MovieLensDataset) -> None:
        """Sửa các danh sách/từ điển trả về từ property không được làm hỏng dữ liệu nội bộ."""
        small_dataset.user_ids.append("hacker")
        small_dataset.item_ids.append("fake_movie")
        small_dataset.users["hacker"] = User("hacker")
        small_dataset.items["fake_movie"] = Item("fake_movie", "Fake")
        small_dataset.interactions.clear()
        small_dataset.get_user_ratings(0)[999] = 1.0

        assert small_dataset.num_users == 2
        assert small_dataset.num_items == 2
        assert small_dataset.num_interactions == 3
        assert_dataset_invariants(small_dataset)

    def test_index_mapping_and_history(self, small_dataset: MovieLensDataset) -> None:
        u_idx = small_dataset.get_user_idx("alice")
        i_idx = small_dataset.get_item_idx("matrix")

        assert small_dataset.get_user_id(u_idx) == "alice"
        assert small_dataset.get_item_id(i_idx) == "matrix"
        assert small_dataset.get_user("alice").metadata["age"] == 30
        assert small_dataset.get_item("matrix").title == "The Matrix"
        assert dict(small_dataset.get_user_history_ids("alice")) == {
            "matrix": 5.0,
            "titanic": 3.0,
        }

    def test_out_of_range_index_raises(self, small_dataset: MovieLensDataset) -> None:
        with pytest.raises(IndexError):
            small_dataset.get_user_id(-1)
        with pytest.raises(IndexError):
            small_dataset.get_user_id(99)
        with pytest.raises(IndexError):
            small_dataset.get_item_id(-1)
        with pytest.raises(IndexError):
            small_dataset.get_item_id(99)

    def test_unknown_user_and_item_raise(self, small_dataset: MovieLensDataset) -> None:
        with pytest.raises(UserNotFoundError) as u_exc:
            small_dataset.get_user_idx("unknown_person")
        assert u_exc.value.user_id == "unknown_person"

        with pytest.raises(UserNotFoundError):
            small_dataset.get_user("unknown_person")

        with pytest.raises(ItemNotFoundError) as i_exc:
            small_dataset.get_item_idx("unknown_movie")
        assert i_exc.value.item_id == "unknown_movie"

        with pytest.raises(ItemNotFoundError):
            small_dataset.get_item("unknown_movie")

    def test_add_interaction_auto_registers_missing_entities(self) -> None:
        ds = MovieLensDataset()
        ds.add_interaction(Interaction("new_user", "new_item", 4.5))

        assert ds.has_user("new_user")
        assert ds.has_item("new_item")
        assert ds.get_item("new_item").title == "Unknown item new_item"
        assert_dataset_invariants(ds)

    def test_duplicate_interaction_timestamp_resolution(self) -> None:
        """Cặp (user, item) trùng: bản mới hơn ghi đè, bản cũ hơn bị bỏ qua."""
        ds = MovieLensDataset()
        ds.add_interaction(Interaction("u1", "i1", rating=2.0, timestamp=100))
        # Bản ghi cũ hơn -> phải bị bỏ qua, giữ nguyên rating=2.0
        ds.add_interaction(Interaction("u1", "i1", rating=5.0, timestamp=50))
        assert ds.num_interactions == 1
        assert ds.global_mean_rating == pytest.approx(2.0)

        # Bản ghi mới hơn -> ghi đè thành rating=4.0
        ds.add_interaction(Interaction("u1", "i1", rating=4.0, timestamp=200))
        assert ds.num_interactions == 1
        assert ds.global_mean_rating == pytest.approx(4.0)
        assert dict(ds.get_user_history_ids("u1")) == {"i1": 4.0}
        assert_dataset_invariants(ds)

    def test_sparse_matrix_caching_readonly_and_invalidation(
        self, small_dataset: MovieLensDataset
    ) -> None:
        csr = small_dataset.to_csr_matrix()
        assert csr.shape == (2, 2)
        assert csr.nnz == 3

        # Gọi lần 2 trả về cùng đối tượng trong cache
        assert small_dataset.to_csr_matrix() is csr

        # Ma trận CSR ở chế độ chỉ đọc để bảo vệ cache
        with pytest.raises(ValueError):
            csr.data[0] = 999.0

        # Thêm tương tác hoặc thực thể mới phải tự xoá cache cũ
        small_dataset.add_interaction(Interaction("bob", "titanic", 2.0))
        new_csr = small_dataset.to_csr_matrix()
        assert new_csr is not csr
        assert new_csr.nnz == 4

        small_dataset.add_user(User("charlie"))
        assert small_dataset.to_csr_matrix().shape == (3, 2)
        assert_dataset_invariants(small_dataset)

    def test_to_csr_on_empty_dataset_raises(self) -> None:
        with pytest.raises(EmptyDatasetError):
            MovieLensDataset("Empty").to_csr_matrix()


# ===========================================================================
# 3. Phân chia Train / Test
# ===========================================================================
class TestTrainTestSplit:
    """Kiểm thử chia tập huấn luyện/kiểm thử: phân tầng, ngẫu nhiên, tái lập."""

    def test_stratified_split_respects_min_user_interactions(
        self, dummy_dataset: MovieLensDataset
    ) -> None:
        # Thêm 1 user chỉ có 1 tương tác (< min_user_interactions=2)
        dummy_dataset.add_interaction(Interaction("lonely_user", 1, 5.0))

        train, test = dummy_dataset.train_test_split(
            test_ratio=0.25,
            random_state=42,
            stratified=True,
            min_user_interactions=2,
        )
        assert_valid_split(
            dummy_dataset,
            train,
            test,
            stratified=True,
            min_user_interactions=2,
        )
        # User có 1 tương tác phải nằm hoàn toàn ở train, không xuất hiện ở test
        assert len(train.get_user_history_ids("lonely_user")) == 1
        assert len(test.get_user_history_ids("lonely_user")) == 0

    def test_unstratified_global_split(self, dummy_dataset: MovieLensDataset) -> None:
        train, test = dummy_dataset.train_test_split(
            test_ratio=0.2, random_state=42, stratified=False
        )
        assert_valid_split(dummy_dataset, train, test, stratified=False)
        assert test.num_interactions == int(dummy_dataset.num_interactions * 0.2)

    @pytest.mark.parametrize("stratified", [True, False])
    def test_split_reproducibility(
        self, dummy_dataset: MovieLensDataset, stratified: bool
    ) -> None:
        train1, test1 = dummy_dataset.train_test_split(
            test_ratio=0.2, random_state=99, stratified=stratified
        )
        train2, test2 = dummy_dataset.train_test_split(
            test_ratio=0.2, random_state=99, stratified=stratified
        )
        _train_diff, test_diff = dummy_dataset.train_test_split(
            test_ratio=0.2, random_state=100, stratified=stratified
        )

        assert interaction_map(train1) == interaction_map(train2)
        assert interaction_map(test1) == interaction_map(test2)
        assert interaction_map(test1) != interaction_map(test_diff)

    @pytest.mark.parametrize("bad_ratio", [-0.1, 0.0, 1.0, 1.5])
    def test_split_invalid_ratio_raises(
        self, small_dataset: MovieLensDataset, bad_ratio: float
    ) -> None:
        with pytest.raises(DataValidationError):
            small_dataset.train_test_split(test_ratio=bad_ratio)

    def test_split_empty_dataset_raises(self) -> None:
        with pytest.raises(EmptyDatasetError):
            MovieLensDataset("Empty").train_test_split(0.2)


# ===========================================================================
# 4. Các bộ nạp dữ liệu (CSVDataLoader, DummyDataLoader, MovieLensDataLoader)
# ===========================================================================
class TestLoaders:
    """Kiểm thử toàn bộ các Data Loader trong `recsys.data.loaders`."""

    # --- CSVDataLoader -----------------------------------------------------
    def test_csv_loader_with_items_metadata_and_year_extraction(
        self, tmp_path: Path
    ) -> None:
        ratings_csv = tmp_path / "ratings.csv"
        ratings_csv.write_text(
            "userId,movieId,score,ts\n"
            "10,100,4.5,1700000001\n"
            "10,200,3.0,1700000002\n"
            "20,100,5.0,1700000003\n",
            encoding="utf-8",
        )
        items_csv = tmp_path / "movies.csv"
        items_csv.write_text(
            "movieId,title,genres\n"
            "100,Toy Story (1995),Animation|Comedy\n"
            "200,Unknown Genre Movie (2001),(no genres listed)\n"
            "300,,Action\n",  # Dòng thiếu title -> được bỏ qua an toàn
            encoding="utf-8",
        )

        loader = CSVDataLoader(
            file_path=ratings_csv,
            user_col="userId",
            item_col="movieId",
            rating_col="score",
            timestamp_col="ts",
            items_path=items_csv,
        )
        ds = loader.load()
        assert_dataset_invariants(ds)

        # Đảm bảo ID số nguyên không bị biến thành float (10.0)
        assert ds.user_ids == [10, 20]
        assert all(isinstance(uid, int) for uid in ds.user_ids)

        item_100 = ds.get_item(100)
        assert item_100.title == "Toy Story (1995)"
        assert item_100.genres == ["Animation", "Comedy"]
        assert item_100.metadata.get("year") == 1995

        item_200 = ds.get_item(200)
        assert item_200.genres == []
        assert item_200.metadata.get("year") == 2001

    def test_csv_loader_headerless(self, tmp_path: Path) -> None:
        csv_file = tmp_path / "no_header.csv"
        csv_file.write_text("u1\ti1\t4.0\t123456\nu2\ti2\t5.0\t123457\n")

        loader = CSVDataLoader(file_path=csv_file, sep="\t", has_header=False)
        ds = loader.load()
        assert_dataset_invariants(ds)
        assert ds.num_users == 2
        assert ds.interactions[0].timestamp == 123456

    def test_csv_loader_missing_columns_raises(self, tmp_path: Path) -> None:
        csv_file = tmp_path / "bad.csv"
        csv_file.write_text("col_a,col_b\n1,2\n")

        loader = CSVDataLoader(
            file_path=csv_file, user_col="user", item_col="item", rating_col="score"
        )
        with pytest.raises(DataValidationError):
            loader.load()

    def test_csv_loader_invalid_rating_raises(self, tmp_path: Path) -> None:
        csv_file = tmp_path / "bad_rating.csv"
        csv_file.write_text("user_id,item_id,rating\nu1,i1,9.5\n")

        with pytest.raises(DataValidationError):
            CSVDataLoader(file_path=csv_file).load()

    def test_csv_loader_empty_and_missing_files_raise(self, tmp_path: Path) -> None:
        empty_file = tmp_path / "empty.csv"
        empty_file.write_text("")
        with pytest.raises(EmptyDatasetError):
            CSVDataLoader(file_path=empty_file).load()

        with pytest.raises(FileNotFoundError):
            CSVDataLoader(file_path=tmp_path / "not_there.csv").load()

        valid_file = tmp_path / "valid.csv"
        valid_file.write_text("user_id,item_id,rating\nu1,i1,4.0\n")
        with pytest.raises(FileNotFoundError):
            CSVDataLoader(
                file_path=valid_file, items_path=tmp_path / "missing_items.csv"
            ).load()

    # --- DummyDataLoader ---------------------------------------------------
    def test_dummy_loader_invariants_and_reproducibility(
        self, dummy_params: dict
    ) -> None:
        ds1 = DummyDataLoader(**dummy_params).load()
        ds2 = DummyDataLoader(**dummy_params).load()
        ds_other = DummyDataLoader(**{**dummy_params, "seed": 999}).load()

        assert_dataset_invariants(ds1)
        assert ds1.num_users == dummy_params["num_users"]
        assert ds1.num_items == dummy_params["num_items"]
        assert ds1.num_interactions == dummy_params["num_interactions"]
        for uid in ds1.user_ids:
            assert (
                len(ds1.get_user_history_ids(uid))
                >= dummy_params["min_interactions_per_user"]
            )

        assert interaction_map(ds1) == interaction_map(ds2)
        assert interaction_map(ds1) != interaction_map(ds_other)

    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"num_users": 0},
            {"num_items": -5},
            {"min_interactions_per_user": 101, "num_items": 100},
            {"num_users": 10, "num_items": 10, "min_interactions_per_user": 5, "num_interactions": 20},
            {"num_users": 5, "num_items": 5, "num_interactions": 30},
            {"popularity_skew": -0.5},
            {"noise_std": -0.1},
        ],
    )
    def test_dummy_loader_invalid_params_raise(self, bad_kwargs: dict) -> None:
        with pytest.raises(DataValidationError):
            DummyDataLoader(**bad_kwargs).load()

    # --- MovieLensDataLoader -----------------------------------------------
    def test_movielens_loader_on_synthetic_ml100k(self, fake_ml100k) -> None:
        loader = MovieLensDataLoader(data_dir=fake_ml100k.path)
        ds = loader.load()

        assert_dataset_invariants(ds)
        assert ds.num_users == len(fake_ml100k.users)
        assert ds.num_items == len(fake_ml100k.items)
        assert ds.num_interactions == len(fake_ml100k.ratings)

        toy_story = ds.get_item(1)
        assert toy_story.title == "Toy Story (1995)"
        assert set(toy_story.genres) == {"Animation", "Children's", "Comedy"}
        assert ds.get_user(1).metadata["occupation"] == "technician"

    def test_movielens_loader_benchmark_fold_and_dynamic_split(
        self, fake_ml100k
    ) -> None:
        loader = MovieLensDataLoader(data_dir=fake_ml100k.path)
        full_ds = loader.load()

        # Chia theo fold chuẩn u1.base / u1.test
        train_fold, test_fold = loader.train_test_split(fold="u1")
        assert_valid_split(full_ds, train_fold, test_fold, stratified=None)
        assert train_fold.num_interactions == len(fake_ml100k.base)
        assert test_fold.num_interactions == len(fake_ml100k.test)

        # Chia động theo tỉ lệ
        train_dyn, test_dyn = loader.train_test_split(
            test_ratio=0.33, random_state=42, stratified=True
        )
        assert_valid_split(full_ds, train_dyn, test_dyn, stratified=True)

        # Fold không tồn tại phải báo FileNotFoundError
        with pytest.raises(FileNotFoundError):
            loader.train_test_split(fold=9)

    def test_movielens_loader_missing_dir_or_ratings_raises(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError):
            MovieLensDataLoader(data_dir=tmp_path / "nonexistent").load()

        empty_dir = tmp_path / "empty_ml"
        empty_dir.mkdir()
        with pytest.raises(FileNotFoundError):
            MovieLensDataLoader(data_dir=empty_dir).load()

    def test_movielens_loader_with_real_ml100k(self, real_ml100k_dir: Path) -> None:
        """Chạy trên bộ ML-100K thật nếu có mặt trên đĩa (tự skip nếu chưa tải)."""
        loader = MovieLensDataLoader(data_dir=real_ml100k_dir)
        ds = loader.load()
        assert_dataset_invariants(ds)
        assert ds.num_users == 943
        assert ds.num_items == 1682
        assert ds.num_interactions == 100000
        assert ds.get_item(1).title.startswith("Toy Story")


# ===========================================================================
# 5. Checkpoint Persistence (Lưu trữ & Toàn vẹn dữ liệu)
# ===========================================================================
class TestCheckpointPersistence:
    """Kiểm thử lưu/nạp checkpoint cho cả Dataset đơn và cặp Train/Test."""

    @pytest.mark.parametrize("compress", [True, False])
    def test_dataset_checkpoint_roundtrip_and_inspect(
        self, small_dataset: MovieLensDataset, tmp_path: Path, compress: bool
    ) -> None:
        ckpt_path = tmp_path / f"ds_{compress}.ckpt"
        small_dataset.save_checkpoint(
            ckpt_path, compress=compress, description="unit test"
        )

        info = DataCheckpoint.inspect(ckpt_path)
        assert info["checkpoint_type"] == "dataset"
        assert info["compressed"] is compress
        assert info["stats"]["num_interactions"] == small_dataset.num_interactions

        restored = MovieLensDataset.load_checkpoint(ckpt_path)
        assert_dataset_invariants(restored)
        assert interaction_map(restored) == interaction_map(small_dataset)
        assert restored.user_ids == small_dataset.user_ids
        assert restored.item_ids == small_dataset.item_ids

    def test_loader_checkpoint_caching(self, fake_ml100k, tmp_path: Path) -> None:
        loader = MovieLensDataLoader(data_dir=fake_ml100k.path)
        ds_ckpt = tmp_path / "loaded.ckpt"
        split_ckpt = tmp_path / "split.ckpt"

        ds1 = loader.load(checkpoint_path=ds_ckpt)
        assert ds_ckpt.exists()
        ds2 = loader.load(checkpoint_path=ds_ckpt)
        assert interaction_map(ds1) == interaction_map(ds2)

        tr1, te1 = loader.train_test_split(fold=1, checkpoint_path=split_ckpt)
        assert split_ckpt.exists()
        tr2, te2 = loader.train_test_split(fold=1, checkpoint_path=split_ckpt)
        assert interaction_map(tr1) == interaction_map(tr2)
        assert interaction_map(te1) == interaction_map(te2)

    def test_checkpoint_type_mismatch_and_corruption_raise(
        self, small_dataset: MovieLensDataset, tmp_path: Path
    ) -> None:
        ckpt_path = tmp_path / "ds.ckpt"
        DataCheckpoint.save_dataset(small_dataset, ckpt_path, compress=True)

        # Dùng load_split cho checkpoint kiểu dataset phải báo lỗi CheckpointError
        with pytest.raises(CheckpointError):
            DataCheckpoint.load_split(ckpt_path)

        # Giả lập sửa đổi payload để kiểm tra phát hiện sai lệch SHA-256
        with gzip.open(ckpt_path, "rb") as f:
            container = pickle.load(f)
        container["payload"] = container["payload"][:-1] + b"\x00"
        with gzip.open(ckpt_path, "wb") as f:
            pickle.dump(container, f)

        with pytest.raises(CheckpointError):
            DataCheckpoint.load_dataset(ckpt_path, verify_checksum=True)

    def test_empty_dataset_or_corrupt_file_checkpoint_raises(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(EmptyDatasetError):
            DataCheckpoint.save_dataset(MovieLensDataset(), tmp_path / "empty.ckpt")

        zero_byte = tmp_path / "zero.ckpt"
        zero_byte.write_bytes(b"")
        with pytest.raises(CheckpointError):
            DataCheckpoint.load_dataset(zero_byte)

        with pytest.raises(FileNotFoundError):
            DataCheckpoint.load_dataset(tmp_path / "missing.ckpt")


def test_dummy_loader_referential_integrity_and_reproducibility() -> None:
    """Kiểm tra tính toàn vẹn tham chiếu, không trùng lặp và tái lập theo seed của DummyDataLoader."""
    ds = DummyDataLoader(num_users=20, num_items=30, num_interactions=200, seed=1).load()

    assert isinstance(ds, MovieLensDataset)
    assert len(ds.users) == 20 and len(ds.items) == 30 and len(ds.interactions) == 200
    assert all(isinstance(u, User) for u in ds.users.values())
    assert all(isinstance(i, Item) for i in ds.items.values())
    assert all(isinstance(x, Interaction) for x in ds.interactions)

    pairs = [(x.user_id, x.item_id) for x in ds.interactions]
    assert len(set(pairs)) == len(pairs)
    assert all(u in ds.users and i in ds.items for u, i in pairs)

    ds2 = DummyDataLoader(num_users=20, num_items=30, num_interactions=200, seed=1).load()
    assert ds.interactions == ds2.interactions

    m = ds.to_csr_matrix()
    assert m.shape == (20, 30) and m.nnz == 200
    train, test = ds.train_test_split(0.2)
    assert len(train.interactions) + len(test.interactions) == 200
    assert train.to_csr_matrix().shape == test.to_csr_matrix().shape == (20, 30)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
