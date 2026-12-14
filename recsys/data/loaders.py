"""Hệ thống nạp và chuẩn hóa dữ liệu theo mẫu Template Method.

Cung cấp:
- `BaseDataLoader`: Lớp cơ sở trừu tượng định nghĩa quy trình nạp & checkpoint.
- `MovieLensDataLoader`: Bộ nạp chuẩn cho MovieLens-100K (kèm metadata phim/người dùng).
- `CSVDataLoader`: Bộ nạp tổng quát cho dữ liệu dạng bảng CSV/TSV.
- `DummyDataLoader`: Bộ sinh dữ liệu giả lập có tín hiệu thể loại và phân phối Zipf.
"""

from __future__ import annotations

import heapq
import logging
import random
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from recsys._validation import is_valid_finite_float, is_valid_int
from recsys.data.dataset import MovieLensDataset
from recsys.data.entities import Interaction, Item, User
from recsys.exceptions import DataValidationError, EmptyDatasetError

logger = logging.getLogger(__name__)


class BaseDataLoader(ABC):
    """Lớp cơ sở cho mọi bộ nạp dữ liệu theo quy trình Template Method."""

    def __init__(self, dataset_name: str = "LoadedDataset") -> None:
        self.dataset_name = dataset_name

    def load(
        self,
        checkpoint_path: str | Path | None = None,
        force: bool = False,
    ) -> MovieLensDataset:
        """Nạp dữ liệu và xây dựng `MovieLensDataset`, hỗ trợ khôi phục qua checkpoint."""
        if checkpoint_path is not None and not force:
            cp = Path(checkpoint_path)
            if cp.exists():
                from recsys.data.checkpoint import DataCheckpoint

                return DataCheckpoint.load_dataset(cp)

        self._verify_source()
        records, items_metadata, users_metadata = self._read_records()
        self._validate_records(records)
        dataset = self._build_dataset(records, items_metadata, users_metadata)

        if checkpoint_path is not None:
            from recsys.data.checkpoint import DataCheckpoint

            DataCheckpoint.save_dataset(
                dataset,
                checkpoint_path,
                description=f"Auto-checkpoint from {self.__class__.__name__}",
            )

        return dataset

    def _resolve_split_with_checkpoint(
        self,
        *,
        checkpoint_path: str | Path | None,
        force: bool,
        description: str,
        split_fn: Callable[[], tuple[MovieLensDataset, MovieLensDataset]],
    ) -> tuple[MovieLensDataset, MovieLensDataset]:
        """Khôi phục cặp split từ checkpoint nếu có, ngược lại chạy `split_fn` và lưu mới."""
        if checkpoint_path is not None and not force:
            cp = Path(checkpoint_path)
            if cp.exists():
                from recsys.data.checkpoint import DataCheckpoint

                return DataCheckpoint.load_split(cp)

        train_ds, test_ds = split_fn()

        if checkpoint_path is not None:
            from recsys.data.checkpoint import DataCheckpoint

            DataCheckpoint.save_split(
                train_ds,
                test_ds,
                checkpoint_path,
                description=description,
            )

        return train_ds, test_ds

    def train_test_split(
        self,
        test_ratio: float = 0.2,
        random_state: int = 42,
        stratified: bool = True,
        min_user_interactions: int = 2,
        checkpoint_path: str | Path | None = None,
        force: bool = False,
    ) -> tuple[MovieLensDataset, MovieLensDataset]:
        """Nạp dữ liệu và phân chia thành `(train_dataset, test_dataset)`."""
        return self._resolve_split_with_checkpoint(
            checkpoint_path=checkpoint_path,
            force=force,
            description=f"Auto-split-checkpoint from {self.__class__.__name__}",
            split_fn=lambda: self.load().train_test_split(
                test_ratio=test_ratio,
                random_state=random_state,
                stratified=stratified,
                min_user_interactions=min_user_interactions,
            ),
        )

    @abstractmethod
    def _verify_source(self) -> None:
        """Xác minh nguồn dữ liệu hoặc tham số đầu vào hợp lệ."""

    @abstractmethod
    def _read_records(
        self,
    ) -> tuple[list[Interaction], dict[Any, Item], dict[Any, User]]:
        """Đọc bản ghi thô và trả về `(interactions, items_metadata, users_metadata)`."""

    def _validate_records(self, records: list[Interaction]) -> None:
        """Kiểm tra tập dữ liệu sau đọc không bị rỗng."""
        if not records:
            raise EmptyDatasetError(
                f"Tập dữ liệu '{self.dataset_name}' không chứa bất kỳ lượt tương tác nào."
            )

    def _build_dataset(
        self,
        records: list[Interaction],
        items_metadata: dict[Any, Item],
        users_metadata: dict[Any, User],
        dataset_name: str | None = None,
    ) -> MovieLensDataset:
        """Đóng gói thực thể và xây dựng ánh xạ chỉ số trong `MovieLensDataset`."""
        ds = MovieLensDataset(name=dataset_name or self.dataset_name)
        for user in users_metadata.values():
            ds.add_user(user)
        for item in items_metadata.values():
            ds.add_item(item)
        for inter in records:
            ds.add_interaction(inter)
        return ds


class MovieLensDataLoader(BaseDataLoader):
    """Bộ nạp chuyên dụng cho bộ dữ liệu chuẩn MovieLens-100K (`u.data`, `u.item`, `u.user`)."""

    GENRES_100K: tuple[str, ...] = (
        "unknown",
        "Action",
        "Adventure",
        "Animation",
        "Children's",
        "Comedy",
        "Crime",
        "Documentary",
        "Drama",
        "Fantasy",
        "Film-Noir",
        "Horror",
        "Musical",
        "Mystery",
        "Romance",
        "Sci-Fi",
        "Thriller",
        "War",
        "Western",
    )

    def __init__(
        self,
        data_dir: str | Path,
        dataset_name: str = "MovieLens-100K",
    ) -> None:
        super().__init__(dataset_name=dataset_name)
        self.data_dir = Path(data_dir)
        self.ratings_path = self.data_dir / "u.data"
        self.items_path = self.data_dir / "u.item"
        self.users_path = self.data_dir / "u.user"

    def _verify_source(self) -> None:
        if not self.data_dir.exists() or not self.data_dir.is_dir():
            raise FileNotFoundError(f"MovieLens directory not found: {self.data_dir}")
        if not self.ratings_path.exists():
            raise FileNotFoundError(
                f"MovieLens ratings file missing: {self.ratings_path}"
            )

    def _read_metadata(self) -> tuple[dict[Any, Item], dict[Any, User]]:
        """Đọc metadata tùy chọn từ `u.item` và `u.user` (mã hóa `latin-1`)."""
        items_dict: dict[Any, Item] = {}
        if self.items_path.exists():
            try:
                with open(self.items_path, encoding="latin-1") as f:
                    for line in f:
                        parts = line.strip().split("|")
                        if len(parts) < 24:
                            continue
                        item_id = int(parts[0])
                        genre_flags = parts[5:24]
                        active_genres = [
                            self.GENRES_100K[idx]
                            for idx, flag in enumerate(genre_flags)
                            if flag == "1" and idx < len(self.GENRES_100K)
                        ]
                        items_dict[item_id] = Item(
                            item_id=item_id,
                            title=parts[1],
                            genres=active_genres,
                            metadata={"release_date": parts[2]},
                        )
            except (OSError, ValueError, DataValidationError) as exc:
                logger.warning(
                    "Không thể đọc metadata phim từ %s: %r. Bỏ qua metadata phim.",
                    self.items_path,
                    exc,
                )
                items_dict = {}

        users_dict: dict[Any, User] = {}
        if self.users_path.exists():
            try:
                with open(self.users_path, encoding="latin-1") as f:
                    for line in f:
                        parts = line.strip().split("|")
                        if len(parts) < 5:
                            continue
                        u_id = int(parts[0])
                        users_dict[u_id] = User(
                            user_id=u_id,
                            metadata={
                                "age": int(parts[1]),
                                "gender": parts[2],
                                "occupation": parts[3],
                                "zip_code": parts[4],
                            },
                        )
            except (OSError, ValueError, DataValidationError) as exc:
                logger.warning(
                    "Không thể đọc metadata người dùng từ %s: %r. Bỏ qua metadata người dùng.",
                    self.users_path,
                    exc,
                )
                users_dict = {}

        return items_dict, users_dict

    def _read_interactions_file(self, path: Path) -> list[Interaction]:
        """Đọc các dòng tương tác phân tách bằng tab (`u.data`, `u1.base`, `u1.test`, ...)."""
        interactions: list[Interaction] = []
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                try:
                    u_id = int(parts[0])
                    i_id = int(parts[1])
                    rating = float(parts[2])
                    ts = int(parts[3]) if len(parts) > 3 else None
                except (ValueError, TypeError) as exc:
                    raise DataValidationError(
                        f"Lỗi ép kiểu tại dòng {line_no} trong tệp '{path}': {exc}"
                    ) from exc
                interactions.append(
                    Interaction(
                        user_id=u_id, item_id=i_id, rating=rating, timestamp=ts
                    )
                )
        return interactions

    def _read_records(
        self,
    ) -> tuple[list[Interaction], dict[Any, Item], dict[Any, User]]:
        items_dict, users_dict = self._read_metadata()
        interactions = self._read_interactions_file(self.ratings_path)
        return interactions, items_dict, users_dict

    def _load_benchmark_fold(
        self, fold: int | str
    ) -> tuple[MovieLensDataset, MovieLensDataset]:
        self._verify_source()
        fold_str = str(fold).strip().lower().removeprefix("u")

        base_path = self.data_dir / f"u{fold_str}.base"
        test_path = self.data_dir / f"u{fold_str}.test"
        if not base_path.exists() or not test_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy cặp tệp benchmark 'u{fold_str}.base' và 'u{fold_str}.test' trong '{self.data_dir}'."
            )

        items_dict, users_dict = self._read_metadata()
        train_records = self._read_interactions_file(base_path)
        test_records = self._read_interactions_file(test_path)

        self._validate_records(train_records)
        self._validate_records(test_records)

        train_ds = self._build_dataset(
            train_records,
            items_dict,
            users_dict,
            dataset_name=f"{self.dataset_name}_u{fold_str}_train",
        )
        test_ds = self._build_dataset(
            test_records,
            items_dict,
            users_dict,
            dataset_name=f"{self.dataset_name}_u{fold_str}_test",
        )
        return train_ds, test_ds

    def train_test_split(
        self,
        test_ratio: float = 0.2,
        random_state: int = 42,
        stratified: bool = True,
        min_user_interactions: int = 2,
        checkpoint_path: str | Path | None = None,
        force: bool = False,
        fold: int | str | None = None,
    ) -> tuple[MovieLensDataset, MovieLensDataset]:
        """Phân chia MovieLens-100K theo fold chuẩn (`u1..u5`, `ua`, `ub`) hoặc theo tỉ lệ."""
        if fold is None:
            return super().train_test_split(
                test_ratio=test_ratio,
                random_state=random_state,
                stratified=stratified,
                min_user_interactions=min_user_interactions,
                checkpoint_path=checkpoint_path,
                force=force,
            )

        fold_str = str(fold).strip().lower().removeprefix("u")
        return self._resolve_split_with_checkpoint(
            checkpoint_path=checkpoint_path,
            force=force,
            description=f"MovieLens benchmark split u{fold_str}",
            split_fn=lambda: self._load_benchmark_fold(fold),
        )


class CSVDataLoader(BaseDataLoader):
    """Bộ nạp dữ liệu tương tác và metadata phim tùy chọn từ tệp CSV/TSV."""

    NO_GENRES_MARKERS: frozenset[str] = frozenset({"(no genres listed)", ""})
    _YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")

    def __init__(
        self,
        file_path: str | Path,
        user_col: str = "user_id",
        item_col: str = "item_id",
        rating_col: str = "rating",
        timestamp_col: str | None = None,
        sep: str = ",",
        has_header: bool = True,
        dataset_name: str | None = None,
        items_path: str | Path | None = None,
        items_id_col: str | None = None,
        items_title_col: str = "title",
        items_genres_col: str | None = "genres",
        items_sep: str | None = None,
        genre_sep: str = "|",
    ) -> None:
        super().__init__(dataset_name=dataset_name or Path(file_path).stem)
        self.file_path = Path(file_path)
        self.user_col = user_col
        self.item_col = item_col
        self.rating_col = rating_col
        self.timestamp_col = timestamp_col
        self.sep = sep
        self.has_header = has_header

        self.items_path = Path(items_path) if items_path is not None else None
        self.items_id_col = items_id_col or item_col
        self.items_title_col = items_title_col
        self.items_genres_col = items_genres_col
        self.items_sep = items_sep or sep
        self.genre_sep = genre_sep

    def _verify_source(self) -> None:
        if not self.file_path.exists():
            raise FileNotFoundError(f"Data file does not exist: {self.file_path}")
        if self.file_path.stat().st_size == 0:
            raise EmptyDatasetError(f"Data file is empty: {self.file_path}")
        if self.items_path is not None and not self.items_path.exists():
            raise FileNotFoundError(f"Items file does not exist: {self.items_path}")

    def _read_records(
        self,
    ) -> tuple[list[Interaction], dict[Any, Item], dict[Any, User]]:
        header_opt = 0 if self.has_header else None
        try:
            df = pd.read_csv(self.file_path, sep=self.sep, header=header_opt)
        except (OSError, ValueError) as exc:
            raise DataValidationError(f"Failed to parse CSV file: {exc}") from exc

        t_col: str | None
        if not self.has_header:
            col_map: dict[int, str] = {0: "user_id", 1: "item_id", 2: "rating"}
            if len(df.columns) > 3:
                col_map[3] = "timestamp"
            df = df.rename(columns=col_map)
            u_col, i_col, r_col = "user_id", "item_id", "rating"
            t_col = "timestamp"
        else:
            u_col, i_col, r_col = self.user_col, self.item_col, self.rating_col
            t_col = self.timestamp_col

        required = [u_col, i_col, r_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise DataValidationError(
                f"Thiếu cột trong CSV: {missing}. Có: {list(df.columns)}"
            )

        selected_cols: list[str] = [u_col, i_col, r_col]
        has_ts = t_col is not None and t_col in df.columns
        if has_ts and t_col is not None:
            selected_cols.append(t_col)

        interactions: list[Interaction] = []
        # Dùng itertuples thay cho iterrows để bảo toàn kiểu dữ liệu gốc từng cột (tránh ép int -> float).
        for row in df[selected_cols].itertuples(index=False, name=None):
            u_id, i_id, rating = row[0], row[1], row[2]
            try:
                ts = int(row[3]) if has_ts and pd.notna(row[3]) else None
            except (ValueError, TypeError) as exc:
                raise DataValidationError(
                    f"Invalid timestamp value '{row[3]}' in CSV: {exc}"
                ) from exc
            interactions.append(
                Interaction(user_id=u_id, item_id=i_id, rating=rating, timestamp=ts)
            )

        items = self._read_items() if self.items_path is not None else {}
        return interactions, items, {}

    def _read_items(self) -> dict[Any, Item]:
        assert self.items_path is not None
        try:
            df = pd.read_csv(self.items_path, sep=self.items_sep, encoding="utf-8")
        except (OSError, ValueError) as exc:
            raise DataValidationError(f"Failed to parse items file: {exc}") from exc

        required = [self.items_id_col, self.items_title_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise DataValidationError(
                f"Thiếu cột trong file phim: {missing}. Có: {list(df.columns)}"
            )

        has_genres = bool(self.items_genres_col) and self.items_genres_col in df.columns
        cols = required + (
            [self.items_genres_col]
            if has_genres and self.items_genres_col is not None
            else []
        )

        items: dict[Any, Item] = {}
        skipped = 0
        for row in df[cols].itertuples(index=False, name=None):
            item_id, raw_title = row[0], row[1]
            if pd.isna(item_id) or pd.isna(raw_title) or not str(raw_title).strip():
                skipped += 1
                continue
            title = str(raw_title).strip()

            genres: list[str] = []
            if has_genres and pd.notna(row[2]):
                genres = [
                    g.strip()
                    for g in str(row[2]).split(self.genre_sep)
                    if g.strip() not in self.NO_GENRES_MARKERS
                ]

            metadata: dict[str, Any] = {}
            match = self._YEAR_PATTERN.search(title)
            if match:
                metadata["year"] = int(match.group(1))

            items[item_id] = Item(
                item_id=item_id, title=title, genres=genres, metadata=metadata
            )

        if skipped:
            logger.warning(
                "Bỏ qua %d dòng thiếu ID hoặc tên phim trong %s.",
                skipped,
                self.items_path,
            )
        return items


class DummyDataLoader(BaseDataLoader):
    """Sinh dữ liệu giả lập trong bộ nhớ với tín hiệu sở thích thể loại và phân phối Zipf."""

    GENDERS: tuple[str, ...] = ("M", "F")
    OCCUPATIONS: tuple[str, ...] = (
        "student",
        "engineer",
        "teacher",
        "artist",
        "doctor",
        "writer",
    )
    GENRES: tuple[str, ...] = (
        "Action",
        "Comedy",
        "Drama",
        "Horror",
        "Romance",
        "Sci-Fi",
        "Thriller",
    )
    AGE_RANGE: tuple[int, int] = (10, 70)
    TIMESTAMP_RANGE: tuple[int, int] = (874_000_000, 893_000_000)
    GLOBAL_MEAN: float = 3.0
    GENRE_AFFINITY: float = 0.75

    def __init__(
        self,
        num_users: int = 50,
        num_items: int = 100,
        num_interactions: int = 1000,
        seed: int | None = 42,
        min_interactions_per_user: int = 1,
        popularity_skew: float = 1.0,
        noise_std: float = 0.5,
        dataset_name: str = "Dummy Dataset",
    ) -> None:
        super().__init__(dataset_name=dataset_name)
        self.num_users = num_users
        self.num_items = num_items
        self.num_interactions = num_interactions
        self.seed = seed
        self.min_interactions_per_user = min_interactions_per_user
        self.popularity_skew = popularity_skew
        self.noise_std = noise_std

    def _verify_source(self) -> None:
        for name, val in (
            ("num_users", self.num_users),
            ("num_items", self.num_items),
            ("num_interactions", self.num_interactions),
            ("min_interactions_per_user", self.min_interactions_per_user),
        ):
            if not is_valid_int(val):
                raise DataValidationError(
                    f"{name} phải là số nguyên, nhận được {val!r}."
                )

        for float_name, float_val in (
            ("popularity_skew", self.popularity_skew),
            ("noise_std", self.noise_std),
        ):
            if not is_valid_finite_float(float_val):
                raise DataValidationError(
                    f"{float_name} phải là số thực hữu hạn, nhận được {float_val!r}."
                )

        if self.num_users <= 0 or self.num_items <= 0:
            raise DataValidationError("num_users và num_items phải > 0.")
        if not 0 <= self.min_interactions_per_user <= self.num_items:
            raise DataValidationError(
                "min_interactions_per_user phải nằm trong [0, num_items]."
            )

        low = self.num_users * self.min_interactions_per_user
        high = self.num_users * self.num_items
        if not low <= self.num_interactions <= high:
            raise DataValidationError(
                f"num_interactions phải nằm trong [{low}, {high}], nhận được {self.num_interactions}.",
                details={
                    "num_interactions": self.num_interactions,
                    "min": low,
                    "max": high,
                },
            )
        if self.popularity_skew < 0 or self.noise_std < 0:
            raise DataValidationError("popularity_skew và noise_std không được âm.")

    def _read_records(
        self,
    ) -> tuple[list[Interaction], dict[Any, Item], dict[Any, User]]:
        rng = random.Random(self.seed)
        users = self._generate_users(rng)
        items = self._generate_items(rng)
        interactions = self._generate_interactions(rng, users, items)
        return interactions, items, users

    def _generate_users(self, rng: random.Random) -> dict[Any, User]:
        return {
            uid: User(
                uid,
                metadata={
                    "age": rng.randint(*self.AGE_RANGE),
                    "gender": rng.choice(self.GENDERS),
                    "occupation": rng.choice(self.OCCUPATIONS),
                    "favorite_genres": tuple(rng.sample(self.GENRES, 2)),
                },
            )
            for uid in range(1, self.num_users + 1)
        }

    def _generate_items(self, rng: random.Random) -> dict[Any, Item]:
        return {
            iid: Item(iid, f"Movie {iid}", rng.sample(self.GENRES, rng.randint(1, 3)))
            for iid in range(1, self.num_items + 1)
        }

    def _generate_interactions(
        self,
        rng: random.Random,
        users: dict[Any, User],
        items: dict[Any, Item],
    ) -> list[Interaction]:
        user_bias = {u: rng.gauss(0, 0.3) for u in users}
        item_bias = {i: rng.gauss(0, 0.3) for i in items}

        ranked = list(items)
        rng.shuffle(ranked)
        popularity = {
            iid: 1.0 / rank**self.popularity_skew
            for rank, iid in enumerate(ranked, start=1)
        }

        interactions: list[Interaction] = []
        for uid, count in zip(users, self._allocate_counts(rng), strict=True):
            fav = set(users[uid].metadata["favorite_genres"])
            for iid in self._weighted_sample(rng, popularity, count):
                match = len(fav.intersection(items[iid].genres))
                score = (
                    self.GLOBAL_MEAN
                    + user_bias[uid]
                    + item_bias[iid]
                    + self.GENRE_AFFINITY * match
                    + rng.gauss(0, self.noise_std)
                )
                interactions.append(
                    Interaction(
                        uid,
                        iid,
                        rating=float(min(5, max(1, round(score)))),
                        timestamp=rng.randint(*self.TIMESTAMP_RANGE),
                    )
                )
        return interactions

    def _allocate_counts(self, rng: random.Random) -> list[int]:
        """Phân bổ số lượt đánh giá cho từng user trong `[min_interactions_per_user, num_items]`."""
        counts = [self.min_interactions_per_user] * self.num_users
        remaining = self.num_interactions - sum(counts)
        available = [u for u in range(self.num_users) if counts[u] < self.num_items]

        while remaining > 0:
            pos = rng.randrange(len(available))
            u = available[pos]
            counts[u] += 1
            remaining -= 1
            if counts[u] == self.num_items:
                # Loại user đã đạt trần bằng O(1) swap-and-pop.
                available[pos] = available[-1]
                available.pop()
        return counts

    @staticmethod
    def _weighted_sample(
        rng: random.Random, weights: dict[Any, float], k: int
    ) -> list[Any]:
        """Lấy mẫu `k` phần tử không lặp theo trọng số (thuật toán Efraimidis–Spirakis)."""
        if k == 0:
            return []
        keys = ((rng.random() ** (1.0 / w), iid) for iid, w in weights.items())
        return [iid for _, iid in heapq.nlargest(k, keys)]


def _run_smoke_check() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root_dir = Path(__file__).resolve().parent.parent.parent
    if str(root_dir) not in sys.path:
        sys.path.insert(0, str(root_dir))

    print("=" * 65)
    print("KIỂM TRA HOẠT ĐỘNG CỦA DATA LOADERS (recsys/data/loaders.py)")
    print("=" * 65)

    dummy_ds = DummyDataLoader(
        num_users=20, num_items=30, num_interactions=200, seed=42
    ).load()
    print(
        f"\n[1] DummyDataLoader -> users={dummy_ds.num_users}, "
        f"items={dummy_ds.num_items}, interactions={dummy_ds.num_interactions}, "
        f"sparsity={dummy_ds.sparsity:.2%}"
    )

    data_dir = root_dir / "data" / "ml-100k"
    if data_dir.exists():
        ml_ds = MovieLensDataLoader(data_dir=data_dir).load()
        print(
            f"[2] MovieLens-100K -> users={ml_ds.num_users:,}, "
            f"items={ml_ds.num_items:,}, interactions={ml_ds.num_interactions:,}, "
            f"mean={ml_ds.global_mean_rating:.2f}, sparsity={ml_ds.sparsity:.2%}"
        )
    else:
        print(f"[2] Bỏ qua MovieLens-100K (không tìm thấy thư mục {data_dir})")


if __name__ == "__main__":
    _run_smoke_check()
