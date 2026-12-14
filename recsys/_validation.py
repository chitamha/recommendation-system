"""Internal validation helpers shared across recsys layers.

Centralizes repetitive runtime type/range checks (boolean exclusion, finite
numbers, domain IDs, random seeds, and homogeneous sequences) so each layer
raises its own domain-specific exception without duplicating guard logic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

_INT_TYPES = (int, np.integer)
_FLOAT_TYPES = (int, float, np.integer, np.floating)
_MAX_SEED = 2**32 - 1


def is_bool(value: Any) -> bool:
    """Return True if value is a Python or NumPy boolean."""
    return isinstance(value, (bool, np.bool_))


def is_valid_id(value: Any) -> bool:
    """Return True if value is a usable non-empty entity identifier."""
    if value is None or is_bool(value):
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (float, np.floating)):
        return math.isfinite(float(value))
    return True


def is_valid_int(
    value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> bool:
    """Return True if value is a non-boolean integer within optional bounds."""
    if is_bool(value) or not isinstance(value, _INT_TYPES):
        return False
    int_val = int(value)
    if min_value is not None and int_val < min_value:
        return False
    return max_value is None or int_val <= max_value


def is_valid_finite_float(
    value: Any,
    *,
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
    max_inclusive: bool = True,
) -> bool:
    """Return True if value is a non-boolean finite real number within bounds."""
    if is_bool(value) or not isinstance(value, _FLOAT_TYPES):
        return False
    num = float(value)
    if not math.isfinite(num):
        return False
    if min_value is not None:
        if min_inclusive and num < min_value:
            return False
        if not min_inclusive and num <= min_value:
            return False
    if max_value is not None:
        if max_inclusive and num > max_value:
            return False
        if not max_inclusive and num >= max_value:
            return False
    return True


def validate_random_state(
    value: Any,
    on_error: Callable[[str], Exception],
) -> int | None:
    """Validate seed for NumPy RandomState/Generator (`None` or `[0, 2**32 - 1]`)."""
    if value is None:
        return None
    if not is_valid_int(value, min_value=0, max_value=_MAX_SEED):
        raise on_error("must be None or an integer in [0, 2**32 - 1]")
    return int(value)


def validate_sequence_of(
    values: Any,
    expected_type: Any,
    *,
    field_name: str,
    on_error: Callable[[str], Exception],
) -> list[Any]:
    """Validate an ordered sequence (excluding str/bytes/dict) of `expected_type`."""
    type_name = getattr(expected_type, "__name__", str(expected_type))
    if isinstance(values, (str, bytes, dict)):
        raise on_error(
            f"{field_name} must be a sequence of {type_name} instances, got {type(values).__name__}."
        )
    try:
        items = list(values)
    except TypeError as exc:
        raise on_error(
            f"{field_name} must be a sequence of {type_name} instances, got {type(values).__name__}."
        ) from exc

    for item in items:
        if not isinstance(item, expected_type):
            raise on_error(f"Expected a {type_name} instance, got {type(item).__name__}.")
    return items
