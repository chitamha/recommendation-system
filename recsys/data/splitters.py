"""Các chiến lược phân chia tập dữ liệu (Strategy + Template Method Pattern).

Tách thuật toán chia Train/Test khỏi vùng chứa `Dataset`, đồng thời bảo toàn
không gian chỉ số chung `(num_users, num_items)` giữa tập huấn luyện và kiểm thử.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any

from recsys._validation import is_bool, is_valid_finite_float, is_valid_int
from recsys.data.dataset import Dataset
from recsys.data.entities import Interaction
from recsys.exceptions import DataValidationError, EmptyDatasetError


class BaseSplitter(ABC):
    """Lớp cơ sở trừu tượng cho mọi chiến lược phân chia tập dữ liệu."""

    def split(self, dataset: Dataset) -> tuple[Dataset, Dataset]:
        """Phân chia `dataset` thành cặp `(train_dataset, test_dataset)` đồng bộ chỉ số."""
        self._validate_dataset(dataset)
        train_ds, test_ds = self._init_empty_splits(dataset)
        self._perform_split(dataset, train_ds, test_ds)
        return train_ds, test_ds

    @staticmethod
    def _validate_dataset(dataset: Dataset) -> None:
        if dataset is None or not isinstance(dataset, Dataset):
            raise DataValidationError(
                "Đối tượng truyền vào bộ chia phải là một thực thể Dataset hợp lệ."
            )
        if dataset.is_empty:
            raise EmptyDatasetError("Không thể thực hiện phân chia trên một Dataset trống.")

    @staticmethod
    def _init_empty_splits(dataset: Dataset) -> tuple[Dataset, Dataset]:
        """Khởi tạo cặp `(train_ds, test_ds)` giữ nguyên thứ tự chỉ số User/Item."""
        train_ds = Dataset(name=f"{dataset.name}_train")
        test_ds = Dataset(name=f"{dataset.name}_test")

        users_map = dataset.users
        items_map = dataset.items
        for uid in dataset.user_ids:
            train_ds.add_user(users_map[uid])
            test_ds.add_user(users_map[uid])
        for iid in dataset.item_ids:
            train_ds.add_item(items_map[iid])
            test_ds.add_item(items_map[iid])

        return train_ds, test_ds

    @abstractmethod
    def _perform_split(
        self,
        dataset: Dataset,
        train_ds: Dataset,
        test_ds: Dataset,
    ) -> None:
        """Phân bổ các tương tác từ `dataset` vào `train_ds` và `test_ds`."""


class TimeBasedSplitter(BaseSplitter):
    """Bộ phân chia tập dữ liệu theo trình tự thời gian nhằm chống rò rỉ dữ liệu tương lai.

    Hỗ trợ 2 chế độ:
    - `by_user=True`: chia theo dòng thời gian riêng của từng người dùng (`t_train <= t_test`).
    - `by_user=False`: chia theo mốc thời gian toàn cục hoặc tại `cutoff_timestamp`.
    """

    def __init__(
        self,
        test_ratio: float = 0.2,
        min_user_interactions: int = 2,
        by_user: bool = True,
        cutoff_timestamp: int | None = None,
        allow_missing_timestamps: bool = False,
        default_timestamp: int = 0,
    ) -> None:
        self._validate_params(
            test_ratio=test_ratio,
            min_user_interactions=min_user_interactions,
            by_user=by_user,
            cutoff_timestamp=cutoff_timestamp,
            default_timestamp=default_timestamp,
        )

        self.test_ratio = float(test_ratio)
        self.min_user_interactions = int(min_user_interactions)
        self.by_user = bool(by_user)
        self.cutoff_timestamp = (
            None if cutoff_timestamp is None else int(cutoff_timestamp)
        )
        self.allow_missing_timestamps = bool(allow_missing_timestamps)
        self.default_timestamp = int(default_timestamp)

    @staticmethod
    def _validate_params(
        *,
        test_ratio: Any,
        min_user_interactions: Any,
        by_user: Any,
        cutoff_timestamp: Any,
        default_timestamp: Any,
    ) -> None:
        if not is_valid_finite_float(
            test_ratio,
            min_value=0.0,
            min_inclusive=False,
            max_value=1.0,
            max_inclusive=False,
        ):
            raise DataValidationError(
                f"test_ratio phải là số thực nằm trong khoảng (0.0, 1.0), nhận được: {test_ratio!r}."
            )
        if not is_valid_int(min_user_interactions, min_value=1):
            raise DataValidationError(
                f"min_user_interactions phải là số nguyên >= 1, nhận được: {min_user_interactions!r}."
            )
        if not is_bool(by_user):
            raise DataValidationError(
                f"by_user phải là kiểu bool, nhận được: {by_user!r}."
            )
        if cutoff_timestamp is not None:
            if not is_valid_int(cutoff_timestamp):
                raise DataValidationError(
                    f"cutoff_timestamp phải là số nguyên (int) hoặc None, nhận được: {cutoff_timestamp!r}."
                )
            if bool(by_user):
                raise DataValidationError(
                    "cutoff_timestamp chỉ được sử dụng khi by_user=False."
                )
        if not is_valid_int(default_timestamp):
            raise DataValidationError(
                f"default_timestamp phải là số nguyên (int), nhận được: {default_timestamp!r}."
            )

    def _get_timestamp_key(
        self, interaction: Interaction, original_idx: int
    ) -> tuple[int, int]:
        """Trích xuất khóa `(timestamp, original_idx)` để sắp xếp ổn định khi trùng mốc thời gian."""
        ts = interaction.timestamp
        if ts is None:
            if not self.allow_missing_timestamps:
                raise DataValidationError(
                    f"Phát hiện tương tác của user={interaction.user_id!r}, item={interaction.item_id!r} "
                    "không có giá trị timestamp (timestamp=None) khi sử dụng TimeBasedSplitter."
                )
            ts = self.default_timestamp
        return int(ts), original_idx

    def _perform_split(
        self,
        dataset: Dataset,
        train_ds: Dataset,
        test_ds: Dataset,
    ) -> None:
        # Kiểm tra trước toàn bộ timestamp theo nguyên tắc fail-fast.
        indexed_interactions = [
            (self._get_timestamp_key(inter, idx), inter)
            for idx, inter in enumerate(dataset.interactions)
        ]

        if self.by_user and self.cutoff_timestamp is None:
            self._split_by_user(indexed_interactions, train_ds, test_ds)
        else:
            self._split_global(indexed_interactions, train_ds, test_ds)

    def _append_chronological_slice(
        self,
        sorted_group: list[tuple[tuple[int, int], Interaction]],
        train_ds: Dataset,
        test_ds: Dataset,
    ) -> None:
        n_total = len(sorted_group)
        n_test = max(1, round(n_total * self.test_ratio))
        if n_test >= n_total > 1:
            n_test = n_total - 1
        split_point = n_total - n_test

        for _, inter in sorted_group[:split_point]:
            train_ds.add_interaction(inter)
        for _, inter in sorted_group[split_point:]:
            test_ds.add_interaction(inter)

    def _split_by_user(
        self,
        indexed_interactions: list[tuple[tuple[int, int], Interaction]],
        train_ds: Dataset,
        test_ds: Dataset,
    ) -> None:
        user_groups: dict[Any, list[tuple[tuple[int, int], Interaction]]] = defaultdict(
            list
        )
        for sort_key, inter in indexed_interactions:
            user_groups[inter.user_id].append((sort_key, inter))

        for group in user_groups.values():
            group.sort(key=lambda pair: pair[0])
            if len(group) < self.min_user_interactions:
                for _, inter in group:
                    train_ds.add_interaction(inter)
            else:
                self._append_chronological_slice(group, train_ds, test_ds)

    def _split_global(
        self,
        indexed_interactions: list[tuple[tuple[int, int], Interaction]],
        train_ds: Dataset,
        test_ds: Dataset,
    ) -> None:
        indexed_interactions.sort(key=lambda pair: pair[0])

        if self.cutoff_timestamp is None:
            self._append_chronological_slice(indexed_interactions, train_ds, test_ds)
            return

        for (ts, _), inter in indexed_interactions:
            target = train_ds if ts <= self.cutoff_timestamp else test_ds
            target.add_interaction(inter)

        if train_ds.is_empty or test_ds.is_empty:
            raise DataValidationError(
                f"cutoff_timestamp={self.cutoff_timestamp} làm một trong hai tập train/test bị rỗng "
                f"(train={train_ds.num_interactions}, test={test_ds.num_interactions})."
            )
