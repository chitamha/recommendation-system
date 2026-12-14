"""Data Layer Package.

Cung cấp các thực thể miền (`User`, `Item`, `Interaction`), vùng chứa dữ liệu
(`MovieLensDataset` / `Dataset`), các bộ nạp dữ liệu (`BaseDataLoader`,
`CSVDataLoader`, `DummyDataLoader`, `MovieLensDataLoader`), các bộ phân chia
(`BaseSplitter`, `TimeBasedSplitter`) và tiện ích lưu trữ (`DataCheckpoint`).
"""

from recsys.data.checkpoint import DataCheckpoint
from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction, Item, User
from recsys.data.loaders import (
    BaseDataLoader,
    CSVDataLoader,
    DummyDataLoader,
    MovieLensDataLoader,
)
from recsys.data.splitters import BaseSplitter, TimeBasedSplitter

Dataset = MovieLensDataset

__all__ = [
    "BaseDataLoader",
    "BaseSplitter",
    "CSVDataLoader",
    "DataCheckpoint",
    "Dataset",
    "DummyDataLoader",
    "Interaction",
    "Item",
    "MovieLensDataLoader",
    "MovieLensDataset",
    "TimeBasedSplitter",
    "User",
]
