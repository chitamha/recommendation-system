"""Hệ thống phân cấp ngoại lệ tùy chỉnh cho hệ thống gợi ý.

Cây kế thừa:
  RecSysException
  ├── DataException
  │   ├── EmptyDatasetError
  │   ├── CheckpointError
  │   ├── DataValidationError
  │   ├── UserNotFoundError
  │   └── ItemNotFoundError
  ├── EvaluationException
  │   └── InvalidMetricParameterError
  ├── ModelException
  │   ├── ModelNotTrainedError
  │   └── HyperparameterError
  └── ServiceException
      ├── ServiceConfigurationError
      └── InvalidParameterError
"""

from __future__ import annotations

from typing import Any


class RecSysException(Exception):
    """Lớp cơ sở cho mọi ngoại lệ trong hệ thống gợi ý."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


# =============================================================================
# Data Layer Exceptions
# =============================================================================


class DataException(RecSysException):
    """Lớp cơ sở cho các ngoại lệ phát sinh ở tầng dữ liệu."""


class EmptyDatasetError(DataException):
    """Ngoại lệ khi thao tác yêu cầu dữ liệu nhưng tập dữ liệu rỗng."""


class CheckpointError(DataException):
    """Ngoại lệ khi lưu, kiểm tra hoặc nạp checkpoint thất bại."""


class DataValidationError(DataException):
    """Ngoại lệ khi giá trị hoặc lược đồ dữ liệu không hợp lệ."""


class UserNotFoundError(DataException):
    """Ngoại lệ khi không tìm thấy `user_id` trong tập dữ liệu."""

    def __init__(self, user_id: Any) -> None:
        super().__init__(
            f"User '{user_id}' was not found in the dataset.",
            {"user_id": user_id},
        )
        self.user_id = user_id


class ItemNotFoundError(DataException):
    """Ngoại lệ khi không tìm thấy `item_id` trong tập dữ liệu."""

    def __init__(self, item_id: Any) -> None:
        super().__init__(
            f"Item '{item_id}' was not found in the dataset.",
            {"item_id": item_id},
        )
        self.item_id = item_id


# =============================================================================
# Evaluation Layer Exceptions
# =============================================================================


class EvaluationException(RecSysException):
    """Lớp cơ sở cho các ngoại lệ ở tầng đánh giá mô hình."""


class InvalidMetricParameterError(EvaluationException):
    """Ngoại lệ khi tham số độ đo đánh giá không hợp lệ (ví dụ: `k <= 0`)."""

    def __init__(self, message: str, k: Any | None = None) -> None:
        details = {"k": k} if k is not None else {}
        super().__init__(message, details)
        self.k = k


# =============================================================================
# Model Layer Exceptions
# =============================================================================


class ModelException(RecSysException):
    """Lớp cơ sở cho các ngoại lệ ở tầng mô hình gợi ý."""


class ModelNotTrainedError(ModelException):
    """Ngoại lệ khi gọi dự đoán/gợi ý trước khi huấn luyện mô hình bằng `fit()`."""

    def __init__(self, model_name: str) -> None:
        message = (
            f"Model '{model_name}' has not been trained. "
            "Please call .fit(dataset) before using it."
        )
        super().__init__(message, {"model_name": model_name})
        self.model_name = model_name


class HyperparameterError(ModelException):
    """Ngoại lệ khi siêu tham số cấu hình cho mô hình không hợp lệ."""

    def __init__(self, param_name: str, param_value: Any, reason: str) -> None:
        clean_name = param_name.strip()
        clean_reason = reason.strip().rstrip(".")
        super().__init__(
            f"Hyperparameter {clean_name} = {param_value} không hợp lệ: {clean_reason}.",
            {
                "param_name": clean_name,
                "param_value": param_value,
                "reason": clean_reason,
            },
        )
        self.param_name = clean_name
        self.param_value = param_value
        self.reason = clean_reason


# =============================================================================
# Service Layer Exceptions
# =============================================================================


class ServiceException(RecSysException):
    """Lớp cơ sở cho các ngoại lệ ở tầng dịch vụ."""


class ServiceConfigurationError(ServiceException):
    """Ngoại lệ khi cấu hình `RecommendationService` không hợp lệ."""


class InvalidParameterError(ServiceException):
    """Ngoại lệ khi tham số đầu vào lúc runtime ở tầng Service/Model không hợp lệ."""

    def __init__(self, param_name: str, param_value: Any, reason: str) -> None:
        clean_name = param_name.strip()
        clean_reason = reason.strip().rstrip(".")
        message = f"Parameter '{clean_name}' = {param_value!r} is invalid: {clean_reason}."
        super().__init__(message, {"param_name": clean_name, "param_value": param_value})
        self.param_name = clean_name
        self.param_value = param_value
        self.reason = clean_reason
