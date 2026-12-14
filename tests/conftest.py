"""Cấu hình pytest và các fixture dùng chung cho toàn bộ bộ kiểm thử."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction, Item, User
from recsys.data.loaders import DummyDataLoader


@pytest.fixture
def small_dataset() -> MovieLensDataset:
    """Tập dữ liệu nhỏ phục vụ unit test nhanh."""
    ds = MovieLensDataset(name="TestDS")
    ds.add_user(User("alice", metadata={"age": 30}))
    ds.add_user(User("bob", metadata={"age": 25}))
    ds.add_item(Item("matrix", title="The Matrix"))
    ds.add_item(Item("titanic", title="Titanic"))
    ds.add_interaction(Interaction("alice", "matrix", 5.0, timestamp=100))
    ds.add_interaction(Interaction("alice", "titanic", 3.0, timestamp=200))
    ds.add_interaction(Interaction("bob", "matrix", 4.0, timestamp=300))
    return ds


@pytest.fixture
def dummy_params() -> dict:
    """Tham số cấu hình DummyDataLoader cho test."""
    return {
        "num_users": 20,
        "num_items": 30,
        "num_interactions": 100,
        "min_interactions_per_user": 1,
        "seed": 42,
    }


@pytest.fixture
def dummy_dataset() -> MovieLensDataset:
    """Tập dữ liệu giả lập từ DummyDataLoader."""
    loader = DummyDataLoader(
        num_users=10,
        num_items=20,
        num_interactions=50,
        seed=42,
    )
    return loader.load()


@dataclass
class SyntheticML100K:
    path: Path
    users: list[Any]
    items: list[Any]
    ratings: list[Any]
    base: list[Any]
    test: list[Any]


@pytest.fixture
def fake_ml100k(tmp_path: Path) -> SyntheticML100K:
    """Thư mục MovieLens-100K tổng hợp mini cho unit test Loader."""
    ml_dir = tmp_path / "fake_ml100k"
    ml_dir.mkdir(parents=True, exist_ok=True)

    # u.user: id | age | gender | occupation | zip
    u_user_lines = [
        "1|24|M|technician|85711\n",
        "2|53|F|other|94043\n",
    ]
    (ml_dir / "u.user").write_text("".join(u_user_lines), encoding="latin-1")

    # u.item: 24 fields
    genres_19 = ["0"] * 19
    # Animation=3, Children's=4, Comedy=5 (0-indexed: index 3, 4, 5)
    genres_19[3] = "1"
    genres_19[4] = "1"
    genres_19[5] = "1"
    item1 = f"1|Toy Story (1995)|01-Jan-1995||http://toy.com|{'|'.join(genres_19)}\n"
    item2 = f"2|GoldenEye (1995)|01-Jan-1995||http://gold.com|{'|'.join(['0']*19)}\n"
    (ml_dir / "u.item").write_text(item1 + item2, encoding="latin-1")

    # u.genre
    u_genre = (
        "unknown|0\nAction|1\nAdventure|2\nAnimation|3\nChildren's|4\nComedy|5\n"
        "Crime|6\nDocumentary|7\nDrama|8\nFantasy|9\nFilm-Noir|10\nHorror|11\n"
        "Musical|12\nMystery|13\nRomance|14\nSci-Fi|15\nThriller|16\nWar|17\nWestern|18\n"
    )
    (ml_dir / "u.genre").write_text(u_genre, encoding="latin-1")

    # u.data
    u_data = (
        "1\t1\t5\t874724710\n"
        "1\t2\t3\t874724720\n"
        "2\t1\t4\t874724730\n"
    )
    (ml_dir / "u.data").write_text(u_data, encoding="latin-1")

    # u1.base & u1.test
    u1_base = "1\t1\t5\t874724710\n1\t2\t3\t874724720\n"
    u1_test = "2\t1\t4\t874724730\n"
    (ml_dir / "u1.base").write_text(u1_base, encoding="latin-1")
    (ml_dir / "u1.test").write_text(u1_test, encoding="latin-1")

    return SyntheticML100K(
        path=ml_dir,
        users=[1, 2],
        items=[1, 2],
        ratings=[(1, 1), (1, 2), (2, 1)],
        base=[(1, 1), (1, 2)],
        test=[(2, 1)],
    )


@pytest.fixture
def real_ml100k_dir() -> Path:
    """Đường dẫn đến tập MovieLens-100K thật trên đĩa."""
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent if current_dir.name == "tests" else current_dir
    candidates = [
        project_root / "data" / "ml-100k",
        project_root / "ml-100k",
        current_dir / "data" / "ml-100k",
    ]
    for p in candidates:
        if p.exists() and (p / "u.data").exists():
            return p
    pytest.skip("MovieLens 100K dataset directory not found.")
