"""Tiện ích lưu trữ và khôi phục an toàn (SHA-256 + Gzip) cho Dataset và Split."""

from __future__ import annotations

import gzip
import hashlib
import pickle
import zlib
from pathlib import Path
from typing import Any

from recsys.data.dataset import MovieLensDataset
from recsys.exceptions import CheckpointError, EmptyDatasetError

_GZIP_MAGIC = b"\x1f\x8b"


class DataCheckpoint:
    """Quản lý lưu trữ, kiểm tra toàn vẹn và nạp checkpoint cho `MovieLensDataset`."""

    @staticmethod
    def _calculate_checksum(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def _save_container(
        cls,
        *,
        checkpoint_type: str,
        payload_obj: Any,
        stats: dict[str, int],
        path: str | Path,
        compress: bool,
        description: str,
    ) -> None:
        """Đóng gói payload kèm checksum SHA-256 và ghi ra đĩa (tùy chọn nén gzip)."""
        target = Path(path)
        payload = pickle.dumps(payload_obj)
        container = {
            "checkpoint_type": checkpoint_type,
            "compressed": compress,
            "description": description,
            "checksum": cls._calculate_checksum(payload),
            "stats": stats,
            "payload": payload,
        }
        raw_bytes = pickle.dumps(container)

        target.parent.mkdir(parents=True, exist_ok=True)
        opener = gzip.open if compress else open
        with opener(target, "wb") as handle:
            handle.write(raw_bytes)

    @classmethod
    def _load_payload(
        cls,
        *,
        expected_type: str,
        path: str | Path,
        verify_checksum: bool,
    ) -> Any:
        """Kiểm tra loại checkpoint, xác thực checksum SHA-256 và giải tuần tự hóa payload."""
        container = cls.inspect(path)
        actual_type = container.get("checkpoint_type")
        if actual_type != expected_type:
            raise CheckpointError(
                f"Expected {expected_type} checkpoint, got: {actual_type}"
            )

        payload = container.get("payload")
        if not isinstance(payload, (bytes, bytearray)):
            raise CheckpointError("Checkpoint missing valid payload.")

        if verify_checksum:
            expected_checksum = container.get("checksum")
            actual_checksum = cls._calculate_checksum(bytes(payload))
            if expected_checksum != actual_checksum:
                raise CheckpointError(
                    "Checksum verification failed: checkpoint corrupted."
                )

        try:
            return pickle.loads(payload)
        except (pickle.PickleError, EOFError, ValueError, TypeError, AttributeError) as exc:
            raise CheckpointError(
                f"Failed to unpickle {expected_type}: {exc}"
            ) from exc

    @classmethod
    def inspect(cls, path: str | Path) -> dict[str, Any]:
        """Đọc metadata container của tệp checkpoint mà không giải nén payload chính."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {target}")
        if target.stat().st_size == 0:
            raise CheckpointError(f"Checkpoint file is empty: {target}")

        try:
            with open(target, "rb") as raw_handle:
                magic = raw_handle.read(2)
            opener = gzip.open if magic == _GZIP_MAGIC else open
            with opener(target, "rb") as handle:
                container = pickle.load(handle)
        except (
            OSError,
            EOFError,
            zlib.error,
            pickle.PickleError,
            ValueError,
            TypeError,
        ) as exc:
            raise CheckpointError(f"Failed to inspect checkpoint: {exc}") from exc

        if not isinstance(container, dict):
            raise CheckpointError("Invalid checkpoint container format.")
        return container

    @classmethod
    def save_dataset(
        cls,
        dataset: MovieLensDataset,
        path: str | Path,
        compress: bool = True,
        description: str = "",
    ) -> None:
        """Lưu một `MovieLensDataset` xuống tệp checkpoint."""
        if dataset.is_empty:
            raise EmptyDatasetError("Cannot save empty dataset to checkpoint.")

        cls._save_container(
            checkpoint_type="dataset",
            payload_obj=dataset,
            stats={
                "num_users": dataset.num_users,
                "num_items": dataset.num_items,
                "num_interactions": dataset.num_interactions,
            },
            path=path,
            compress=compress,
            description=description,
        )

    @classmethod
    def load_dataset(
        cls,
        path: str | Path,
        verify_checksum: bool = True,
    ) -> MovieLensDataset:
        """Khôi phục `MovieLensDataset` từ tệp checkpoint."""
        return cls._load_payload(
            expected_type="dataset",
            path=path,
            verify_checksum=verify_checksum,
        )

    @classmethod
    def save_split(
        cls,
        train_dataset: MovieLensDataset,
        test_dataset: MovieLensDataset,
        path: str | Path,
        compress: bool = True,
        description: str = "",
    ) -> None:
        """Lưu cặp `(train_dataset, test_dataset)` xuống tệp checkpoint."""
        if train_dataset.is_empty:
            raise EmptyDatasetError(
                "Cannot save split with an empty train_dataset to checkpoint."
            )

        cls._save_container(
            checkpoint_type="split",
            payload_obj=(train_dataset, test_dataset),
            stats={
                "train_interactions": train_dataset.num_interactions,
                "test_interactions": test_dataset.num_interactions,
            },
            path=path,
            compress=compress,
            description=description,
        )

    @classmethod
    def load_split(
        cls,
        path: str | Path,
        verify_checksum: bool = True,
    ) -> tuple[MovieLensDataset, MovieLensDataset]:
        """Khôi phục cặp `(train_dataset, test_dataset)` từ tệp checkpoint."""
        return cls._load_payload(
            expected_type="split",
            path=path,
            verify_checksum=verify_checksum,
        )
