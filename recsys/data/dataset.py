"""Vùng chứa dữ liệu `MovieLensDataset` và ánh xạ chỉ số hai chiều.

Đóng gói toàn bộ thực thể (`User`, `Item`, `Interaction`), duy trì ánh xạ
2 chiều giữa `domain ID` <-> chỉ số ma trận nội bộ (`0..N-1`), và cung cấp
ma trận thưa CSR chỉ đọc cũng như phân chia tập huấn luyện/kiểm thử.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from recsys._validation import (
    is_valid_finite_float,
    is_valid_int,
    validate_random_state,
)
from recsys.data.entities import Interaction, Item, User
from recsys.exceptions import (
    DataValidationError,
    EmptyDatasetError,
    ItemNotFoundError,
    UserNotFoundError,
)


class MovieLensDataset:
    """Đóng gói dữ liệu tương tác, metadata thực thể và ánh xạ chỉ số ma trận."""

    def __init__(self, name: str = "MovieLens Dataset") -> None:
        self.name = name

        self._users: dict[Any, User] = {}
        self._items: dict[Any, Item] = {}
        self._interactions: list[Interaction] = []

        # Ánh xạ 2 chiều giữa domain ID bên ngoài và chỉ số ma trận nội bộ (0..N-1).
        self._user_to_idx: dict[Any, int] = {}
        self._idx_to_user: list[Any] = []
        self._item_to_idx: dict[Any, int] = {}
        self._idx_to_item: list[Any] = []

        # Chỉ mục đảo ngược để tra cứu lịch sử đánh giá trong O(1).
        self._user_interacted_items: dict[int, dict[int, float]] = defaultdict(dict)
        self._item_interacted_users: dict[int, dict[int, float]] = defaultdict(dict)
        # Lưu vị trí cặp (u_idx, i_idx) trong `_interactions` để khử trùng lặp trong O(1).
        self._pair_to_pos: dict[tuple[int, int], int] = {}

        self._cached_csr: sp.csr_matrix | None = None
        self._ratings_sum: float = 0.0

    # -------------------------------------------------------------------------
    # Properties & Encapsulation
    # -------------------------------------------------------------------------

    @property
    def num_users(self) -> int:
        """Tổng số người dùng đã được ánh xạ chỉ số."""
        return len(self._idx_to_user)

    @property
    def num_items(self) -> int:
        """Tổng số vật phẩm đã được ánh xạ chỉ số."""
        return len(self._idx_to_item)

    @property
    def num_interactions(self) -> int:
        """Tổng số lượt tương tác duy nhất theo cặp `(user, item)`."""
        return len(self._interactions)

    @property
    def is_empty(self) -> bool:
        """Trả về `True` nếu tập dữ liệu chưa có lượt tương tác nào."""
        return len(self._interactions) == 0

    @property
    def sparsity(self) -> float:
        """Độ thưa của ma trận tương tác trong đoạn `[0.0, 1.0]`."""
        if self.num_users == 0 or self.num_items == 0:
            return 1.0
        total_possible = self.num_users * self.num_items
        return 1.0 - (self.num_interactions / total_possible)

    @property
    def global_mean_rating(self) -> float:
        """Điểm đánh giá trung bình toàn cục của tập dữ liệu."""
        if not self._interactions:
            return 0.0
        return self._ratings_sum / len(self._interactions)

    @property
    def user_ids(self) -> list[Any]:
        """Bản sao danh sách User domain IDs theo thứ tự chỉ số nội bộ."""
        return list(self._idx_to_user)

    @property
    def item_ids(self) -> list[Any]:
        """Bản sao danh sách Item domain IDs theo thứ tự chỉ số nội bộ."""
        return list(self._idx_to_item)

    @property
    def users(self) -> dict[Any, User]:
        """Bản sao ánh xạ `{user_id: User}`."""
        return dict(self._users)

    @property
    def items(self) -> dict[Any, Item]:
        """Bản sao ánh xạ `{item_id: Item}`."""
        return dict(self._items)

    @property
    def interactions(self) -> list[Interaction]:
        """Bản sao danh sách tất cả tương tác."""
        return list(self._interactions)

    # -------------------------------------------------------------------------
    # Registration & Index Management
    # -------------------------------------------------------------------------

    def add_user(self, user: User) -> int:
        """Đăng ký thực thể `User` và trả về chỉ số nội bộ `user_idx`."""
        if not isinstance(user, User):
            raise DataValidationError(
                f"Expected a User instance, got {type(user).__name__}."
            )
        if user.user_id not in self._user_to_idx:
            self._user_to_idx[user.user_id] = len(self._idx_to_user)
            self._idx_to_user.append(user.user_id)
            # Thay đổi số hàng làm mất hiệu lực ma trận CSR đã cache.
            self._cached_csr = None
        self._users[user.user_id] = user
        return self._user_to_idx[user.user_id]

    def add_item(self, item: Item) -> int:
        """Đăng ký thực thể `Item` và trả về chỉ số nội bộ `item_idx`."""
        if not isinstance(item, Item):
            raise DataValidationError(
                f"Expected an Item instance, got {type(item).__name__}."
            )
        if item.item_id not in self._item_to_idx:
            self._item_to_idx[item.item_id] = len(self._idx_to_item)
            self._idx_to_item.append(item.item_id)
            # Thay đổi số cột làm mất hiệu lực ma trận CSR đã cache.
            self._cached_csr = None
        self._items[item.item_id] = item
        return self._item_to_idx[item.item_id]

    def _get_or_create_user_idx(self, user_id: Any) -> int:
        if user_id not in self._user_to_idx:
            if user_id not in self._users:
                self._users[user_id] = User(user_id=user_id)
            self._user_to_idx[user_id] = len(self._idx_to_user)
            self._idx_to_user.append(user_id)
        return self._user_to_idx[user_id]

    def _get_or_create_item_idx(self, item_id: Any) -> int:
        if item_id not in self._item_to_idx:
            if item_id not in self._items:
                self._items[item_id] = Item(
                    item_id=item_id, title=f"Unknown item {item_id}"
                )
            self._item_to_idx[item_id] = len(self._idx_to_item)
            self._idx_to_item.append(item_id)
        return self._item_to_idx[item_id]

    def add_interaction(self, interaction: Interaction) -> None:
        """Thêm tương tác mới hoặc cập nhật tương tác trùng `(user, item)`.

        Nếu cặp `(user, item)` đã tồn tại, bản ghi mới sẽ ghi đè bản ghi cũ,
        ngoại trừ trường hợp cả hai cùng có `timestamp` và bản ghi mới cũ hơn.
        """
        if not isinstance(interaction, Interaction):
            raise DataValidationError(
                f"Expected an Interaction instance, got {type(interaction).__name__}."
            )

        u_idx = self._get_or_create_user_idx(interaction.user_id)
        i_idx = self._get_or_create_item_idx(interaction.item_id)
        rating = float(interaction.rating)

        key = (u_idx, i_idx)
        pos = self._pair_to_pos.get(key)
        if pos is None:
            self._pair_to_pos[key] = len(self._interactions)
            self._interactions.append(interaction)
        else:
            old = self._interactions[pos]
            if (
                old.timestamp is not None
                and interaction.timestamp is not None
                and interaction.timestamp < old.timestamp
            ):
                return
            self._interactions[pos] = interaction
            self._ratings_sum -= float(old.rating)

        self._user_interacted_items[u_idx][i_idx] = rating
        self._item_interacted_users[i_idx][u_idx] = rating
        self._ratings_sum += rating
        self._cached_csr = None

    # -------------------------------------------------------------------------
    # Lookups & Queries
    # -------------------------------------------------------------------------

    def has_user(self, user_id: Any) -> bool:
        """Kiểm tra `user_id` đã tồn tại trong ánh xạ chỉ số hay chưa."""
        return user_id in self._user_to_idx

    def has_item(self, item_id: Any) -> bool:
        """Kiểm tra `item_id` đã tồn tại trong ánh xạ chỉ số hay chưa."""
        return item_id in self._item_to_idx

    def get_user_idx(self, user_id: Any) -> int:
        """Lấy chỉ số ma trận nội bộ tương ứng với `user_id`."""
        if user_id not in self._user_to_idx:
            raise UserNotFoundError(user_id)
        return self._user_to_idx[user_id]

    def get_item_idx(self, item_id: Any) -> int:
        """Lấy chỉ số ma trận nội bộ tương ứng với `item_id`."""
        if item_id not in self._item_to_idx:
            raise ItemNotFoundError(item_id)
        return self._item_to_idx[item_id]

    def get_user_id(self, user_idx: int) -> Any:
        """Lấy `user_id` domain từ chỉ số ma trận nội bộ `user_idx`."""
        if not (0 <= user_idx < len(self._idx_to_user)):
            raise IndexError(
                f"User index {user_idx} out of range (0..{len(self._idx_to_user) - 1})."
            )
        return self._idx_to_user[user_idx]

    def get_item_id(self, item_idx: int) -> Any:
        """Lấy `item_id` domain từ chỉ số ma trận nội bộ `item_idx`."""
        if not (0 <= item_idx < len(self._idx_to_item)):
            raise IndexError(
                f"Item index {item_idx} out of range (0..{len(self._idx_to_item) - 1})."
            )
        return self._idx_to_item[item_idx]

    def get_user(self, user_id: Any) -> User:
        """Truy xuất thực thể `User` theo `user_id`."""
        if user_id not in self._users:
            raise UserNotFoundError(user_id)
        return self._users[user_id]

    def get_item(self, item_id: Any) -> Item:
        """Truy xuất thực thể `Item` theo `item_id`."""
        if item_id not in self._items:
            raise ItemNotFoundError(item_id)
        return self._items[item_id]

    def get_user_ratings(self, user_idx: int) -> dict[int, float]:
        """Trả về bản sao ánh xạ `{item_idx: rating}` của người dùng."""
        return dict(self._user_interacted_items.get(user_idx, {}))

    def get_item_ratings(self, item_idx: int) -> dict[int, float]:
        """Trả về bản sao ánh xạ `{user_idx: rating}` của vật phẩm."""
        return dict(self._item_interacted_users.get(item_idx, {}))

    def get_user_history_ids(self, user_id: Any) -> list[tuple[Any, float]]:
        """Trả về danh sách `(item_id, rating)` mà người dùng đã tương tác."""
        u_idx = self.get_user_idx(user_id)
        ratings_dict = self._user_interacted_items.get(u_idx, {})
        return [(self._idx_to_item[i_idx], r) for i_idx, r in ratings_dict.items()]

    def to_csr_matrix(self) -> sp.csr_matrix:
        """Tạo (hoặc trả về từ cache) ma trận thưa CSR chỉ đọc `(num_users, num_items)`.

        Ma trận trả về có các mảng nội bộ đặt `writeable=False` để bảo vệ cache.
        Hãy gọi `.copy()` trước khi thực hiện thao tác chỉnh sửa tại chỗ.
        """
        if self._cached_csr is not None:
            return self._cached_csr
        if self.is_empty:
            raise EmptyDatasetError(
                "Không thể tạo ma trận tương tác từ tập dữ liệu trống."
            )

        rows = [self._user_to_idx[inter.user_id] for inter in self._interactions]
        cols = [self._item_to_idx[inter.item_id] for inter in self._interactions]
        data = [inter.rating for inter in self._interactions]

        csr = sp.csr_matrix(
            (data, (rows, cols)),
            shape=(self.num_users, self.num_items),
            dtype=np.float32,
        )
        # Chuẩn hóa thứ tự chỉ số trước khi khóa writeable=False để tránh lỗi khi scipy đọc.
        csr.sum_duplicates()
        csr.sort_indices()
        for arr in (csr.data, csr.indices, csr.indptr):
            arr.flags.writeable = False

        self._cached_csr = csr
        return self._cached_csr

    # -------------------------------------------------------------------------
    # Train / Test Splitting
    # -------------------------------------------------------------------------

    def _validate_split_args(
        self,
        test_ratio: float,
        random_state: int | None,
        min_user_interactions: int,
    ) -> tuple[float, int | None, int]:
        if not is_valid_finite_float(
            test_ratio,
            min_value=0.0,
            min_inclusive=False,
            max_value=1.0,
            max_inclusive=False,
        ):
            raise DataValidationError(
                f"test_ratio bắt buộc phải nằm trong khoảng (0, 1), nhận được: {test_ratio!r}"
            )
        if not is_valid_int(min_user_interactions, min_value=1):
            raise DataValidationError(
                f"min_user_interactions phải là số nguyên >= 1, nhận được: {min_user_interactions!r}"
            )
        seed_val = validate_random_state(
            random_state,
            on_error=lambda reason: DataValidationError(
                f"random_state {reason}, nhận được: {random_state!r}"
            ),
        )
        return float(test_ratio), seed_val, int(min_user_interactions)

    def _init_split_pair(self) -> tuple[MovieLensDataset, MovieLensDataset]:
        """Khởi tạo cặp `(train, test)` rỗng nhưng bảo toàn toàn bộ chỉ số User/Item."""
        train_ds = MovieLensDataset(name=f"{self.name}_train")
        test_ds = MovieLensDataset(name=f"{self.name}_test")

        for uid in self._idx_to_user:
            user = self._users[uid]
            train_ds.add_user(user)
            test_ds.add_user(user)
        for iid in self._idx_to_item:
            item = self._items[iid]
            train_ds.add_item(item)
            test_ds.add_item(item)
        return train_ds, test_ds

    def _split_random(
        self,
        train_ds: MovieLensDataset,
        test_ds: MovieLensDataset,
        ratio: float,
        rng: np.random.RandomState,
    ) -> None:
        shuffled_indices = rng.permutation(len(self._interactions))
        test_size = int(len(self._interactions) * ratio)
        test_idx_set = set(shuffled_indices[:test_size])

        for idx, inter in enumerate(self._interactions):
            target = test_ds if idx in test_idx_set else train_ds
            target.add_interaction(inter)

    def _split_stratified(
        self,
        train_ds: MovieLensDataset,
        test_ds: MovieLensDataset,
        ratio: float,
        min_inters: int,
        rng: np.random.RandomState,
    ) -> None:
        user_to_inters: dict[Any, list[Interaction]] = defaultdict(list)
        for inter in self._interactions:
            user_to_inters[inter.user_id].append(inter)

        for inter_list in user_to_inters.values():
            if len(inter_list) < min_inters:
                for inter in inter_list:
                    train_ds.add_interaction(inter)
                continue

            indices = np.arange(len(inter_list))
            rng.shuffle(indices)
            n_test = min(len(inter_list) - 1, max(1, round(len(inter_list) * ratio)))
            test_indices = set(indices[:n_test])

            for idx, inter in enumerate(inter_list):
                target = test_ds if idx in test_indices else train_ds
                target.add_interaction(inter)

    def train_test_split(
        self,
        test_ratio: float = 0.2,
        random_state: int | None = 42,
        stratified: bool = True,
        min_user_interactions: int = 2,
    ) -> tuple[MovieLensDataset, MovieLensDataset]:
        """Chia tập dữ liệu thành `(train_dataset, test_dataset)` đồng bộ không gian chỉ số."""
        if self.is_empty:
            raise EmptyDatasetError("Không thể phân chia dataset trống.")

        ratio, seed_val, min_inters = self._validate_split_args(
            test_ratio=test_ratio,
            random_state=random_state,
            min_user_interactions=min_user_interactions,
        )
        rng = np.random.RandomState(seed_val)
        train_ds, test_ds = self._init_split_pair()

        if stratified:
            self._split_stratified(train_ds, test_ds, ratio, min_inters, rng)
        else:
            self._split_random(train_ds, test_ds, ratio, rng)

        return train_ds, test_ds

    # -------------------------------------------------------------------------
    # Persistence Helpers
    # -------------------------------------------------------------------------

    def save_checkpoint(
        self,
        path: str | Path,
        compress: bool = True,
        description: str = "",
    ) -> None:
        """Lưu trạng thái `Dataset` ra tệp checkpoint kèm checksum SHA-256."""
        # Lazy import tránh phụ thuộc vòng tròn với `recsys.data.checkpoint`.
        from recsys.data.checkpoint import DataCheckpoint

        DataCheckpoint.save_dataset(
            self, path, compress=compress, description=description
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        verify_checksum: bool = True,
    ) -> MovieLensDataset:
        """Khôi phục `MovieLensDataset` từ tệp checkpoint."""
        from recsys.data.checkpoint import DataCheckpoint

        return DataCheckpoint.load_dataset(path, verify_checksum=verify_checksum)

    def __repr__(self) -> str:
        return (
            f"Dataset(name={self.name!r}, users={self.num_users}, "
            f"items={self.num_items}, interactions={self.num_interactions}, "
            f"sparsity={self.sparsity:.4%})"
        )


Dataset = MovieLensDataset
