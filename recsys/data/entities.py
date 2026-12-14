"""Các thực thể dữ liệu cốt lõi (`User`, `Item`, `Interaction`).

Sử dụng `@dataclass(frozen=True)` để đảm bảo tính bất biến và kiểm tra,
chuẩn hóa dữ liệu ngay tại thời điểm khởi tạo trong `__post_init__`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from recsys._validation import is_bool, is_valid_finite_float, is_valid_id, is_valid_int
from recsys.exceptions import DataValidationError


def _validate_domain_id(value: Any, error_msg: str) -> None:
    """Đảm bảo mã định danh thực thể không rỗng, `None`, `bool` hoặc `NaN`/`Inf`."""
    if not is_valid_id(value):
        raise DataValidationError(error_msg)


@dataclass(frozen=True)
class User:
    """Đại diện cho một người dùng trong hệ thống gợi ý."""

    user_id: Any
    metadata: dict[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        _validate_domain_id(
            self.user_id,
            "ID người dùng không được để trống, null, kiểu bool hoặc NaN.",
        )
        if not isinstance(self.metadata, dict):
            raise DataValidationError("Metadata của người dùng phải là một từ điển (dict).")
        # Sao chép phòng thủ để bảo toàn tính bất biến sau khi khởi tạo.
        object.__setattr__(self, "metadata", dict(self.metadata))

    def __repr__(self) -> str:
        return f"User(id={self.user_id!r}, metakeys={list(self.metadata.keys())})"


@dataclass(frozen=True)
class Item:
    """Đại diện cho một bộ phim/mục trong danh mục."""

    item_id: Any
    title: str
    genres: list[str] = field(default_factory=list, hash=False)
    metadata: dict[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        _validate_domain_id(
            self.item_id,
            "ID phim không được để trống, null, kiểu bool hoặc NaN.",
        )
        if not isinstance(self.title, str) or not self.title.strip():
            raise DataValidationError(
                "Tên phim phải là chuỗi ký tự không được để trống hoặc có giá trị null."
            )
        if not isinstance(self.genres, (list, tuple)) or not all(
            isinstance(g, str) for g in self.genres
        ):
            raise DataValidationError(
                "Danh sách thể loại (genres) phải là một list hoặc tuple chứa các chuỗi ký tự."
            )
        if not isinstance(self.metadata, dict):
            raise DataValidationError("Metadata của phim phải là một từ điển (dict).")

        object.__setattr__(self, "genres", list(self.genres))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def __repr__(self) -> str:
        name = self.title or str(self.item_id)
        return f"Item(id={self.item_id!r}, title={name!r}, genres={self.genres})"


@dataclass(frozen=True)
class Interaction:
    """Đại diện cho một lượt đánh giá của `User` đối với `Item`."""

    user_id: Any
    item_id: Any
    rating: float = 1.0
    timestamp: int | None = None

    def __post_init__(self) -> None:
        _validate_domain_id(
            self.user_id,
            "ID người dùng của tương tác không được để trống, null, kiểu bool hoặc NaN.",
        )
        _validate_domain_id(
            self.item_id,
            "ID phim của tương tác không được để trống, null, kiểu bool hoặc NaN.",
        )

        object.__setattr__(self, "rating", self._coerce_rating(self.rating))
        if self.timestamp is not None:
            object.__setattr__(self, "timestamp", self._coerce_timestamp(self.timestamp))

    @staticmethod
    def _coerce_rating(raw_rating: Any) -> float:
        """Ép kiểu và kiểm tra điểm đánh giá hữu hạn nằm trong đoạn `[1.0, 5.0]`."""
        if is_bool(raw_rating):
            raise DataValidationError(
                f"Invalid rating value '{raw_rating}': boolean values are not allowed.",
                details={"field": "rating", "value": raw_rating},
            )
        try:
            rating = float(raw_rating)
        except (ValueError, TypeError) as exc:
            raise DataValidationError(
                f"Invalid rating value '{raw_rating}': {exc}",
                details={"field": "rating", "value": raw_rating},
            ) from exc

        if not is_valid_finite_float(rating, min_value=1.0, max_value=5.0):
            raise DataValidationError(
                f"Invalid rating value '{raw_rating}': must be a finite number between 1.0 and 5.0.",
                details={"field": "rating", "value": raw_rating},
            )
        return rating

    @staticmethod
    def _coerce_timestamp(raw_ts: Any) -> int:
        """Ép kiểu và kiểm tra `timestamp` là số nguyên hợp lệ."""
        if is_bool(raw_ts):
            raise DataValidationError(
                f"Invalid timestamp value '{raw_ts}': boolean values are not allowed.",
                details={"field": "timestamp", "value": raw_ts},
            )
        # Chấp nhận float có giá trị nguyên (vd. 1700000000.0 từ CSV) nhưng từ chối số lẻ/NaN/Inf.
        if isinstance(raw_ts, float) or not is_valid_int(raw_ts):
            if isinstance(raw_ts, str):
                try:
                    return int(raw_ts)
                except ValueError as exc:
                    raise DataValidationError(
                        f"Invalid timestamp value '{raw_ts}': {exc}",
                        details={"field": "timestamp", "value": raw_ts},
                    ) from exc
            if is_valid_finite_float(raw_ts) and float(raw_ts).is_integer():
                return int(float(raw_ts))
            raise DataValidationError(
                f"Invalid timestamp value '{raw_ts}': must be a valid integer.",
                details={"field": "timestamp", "value": raw_ts},
            )
        return int(raw_ts)

    def __repr__(self) -> str:
        return f"Interaction(user={self.user_id!r}, item={self.item_id!r}, rating={self.rating})"
