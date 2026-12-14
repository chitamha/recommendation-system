"""Các hàm kiểm tra bất biến của `MovieLensDataset` dùng chung giữa các module test."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from recsys.data.dataset import MovieLensDataset


def assert_dataset_invariants(ds: MovieLensDataset) -> None:
    """Kiểm tra các bất biến cấu trúc cơ bản của MovieLensDataset."""
    assert ds.num_users == len(ds.user_ids)
    assert ds.num_items == len(ds.item_ids)
    assert ds.num_interactions == len(ds.interactions)
    if ds.num_interactions > 0:
        assert 0.0 <= ds.sparsity <= 1.0
        assert 1.0 <= ds.global_mean_rating <= 5.0
    else:
        assert ds.sparsity == 1.0
        assert ds.global_mean_rating == 0.0


def assert_valid_split(
    full_ds: MovieLensDataset,
    train_ds: MovieLensDataset,
    test_ds: MovieLensDataset,
    stratified: Any = None,
    min_user_interactions: int = 2,
) -> None:
    """Kiểm tra tính hợp lệ của phân tách train/test."""
    assert train_ds.num_interactions + test_ds.num_interactions == full_ds.num_interactions
    train_pairs = {(inter.user_id, inter.item_id, inter.timestamp) for inter in train_ds.interactions}
    test_pairs = {(inter.user_id, inter.item_id, inter.timestamp) for inter in test_ds.interactions}
    assert train_pairs.isdisjoint(test_pairs)

    if stratified is True:
        full_counts: dict[Any, int] = defaultdict(int)
        train_counts: dict[Any, int] = defaultdict(int)
        test_counts: dict[Any, int] = defaultdict(int)
        for inter in full_ds.interactions:
            full_counts[inter.user_id] += 1
        for inter in train_ds.interactions:
            train_counts[inter.user_id] += 1
        for inter in test_ds.interactions:
            test_counts[inter.user_id] += 1

        split_threshold = max(2, min_user_interactions)
        for user_id, total in full_counts.items():
            assert train_counts[user_id] + test_counts[user_id] == total
            if total >= split_threshold:
                assert train_counts[user_id] >= 1
                assert test_counts[user_id] >= 1
            else:
                assert train_counts[user_id] == total
                assert test_counts[user_id] == 0


def interaction_map(ds: MovieLensDataset) -> dict[Any, set[tuple[Any, float]]]:
    """Tạo ánh xạ tương tác của dataset để so sánh tính bằng nhau."""
    mapping: dict[Any, set[tuple[Any, float]]] = defaultdict(set)
    for inter in ds.interactions:
        mapping[inter.user_id].add((inter.item_id, float(inter.rating)))
    return dict(mapping)
