"""Input validation utilities."""

from typing import Dict, Any, Tuple
import numpy as np

from src.config import FEATURE_CONSTRAINTS


def validate_inputs(inputs: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Validate input features.

    Args:
        inputs: Dictionary of input features

    Returns:
        Tuple of (is_valid, error_message)
    """
    required_fields = [
        "credit_score",
        "geography",
        "gender",
        "age",
        "tenure",
        "balance",
        "num_of_products",
        "has_cr_card",
        "is_active_member",
        "estimated_salary",
    ]

    # Check all required fields are present
    missing_fields = [field for field in required_fields if field not in inputs]
    if missing_fields:
        return False, f"Missing required fields: {', '.join(missing_fields)}"

    # Validate numeric constraints
    numeric_fields = ["credit_score", "age", "tenure", "balance", "num_of_products", "estimated_salary"]
    for field in numeric_fields:
        value = inputs[field]
        if not isinstance(value, (int, float)):
            return False, f"{field} must be numeric"

        constraints = FEATURE_CONSTRAINTS.get(field, {})
        min_val = constraints.get("min")
        max_val = constraints.get("max")

        if min_val is not None and value < min_val:
            return False, f"{field} must be >= {min_val}"
        if max_val is not None and value > max_val:
            return False, f"{field} must be <= {max_val}"

    # Validate boolean fields
    boolean_fields = ["has_cr_card", "is_active_member"]
    for field in boolean_fields:
        value = inputs[field]
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value in (0, 1):
            continue
        return False, f"{field} must be bool (or 0/1)"

    # Validate categorical fields
    if not isinstance(inputs["geography"], str):
        return False, "geography must be a string"
    if not isinstance(inputs["gender"], str):
        return False, "gender must be a string"

    return True, ""


def validate_feature_array(features: np.ndarray, expected_shape: Tuple[int, ...]) -> Tuple[bool, str]:
    """
    Validate feature array shape and values.

    Args:
        features: Feature array to validate
        expected_shape: Expected shape tuple

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(features, np.ndarray):
        return False, "Features must be a numpy array"

    if features.shape != expected_shape:
        return False, f"Features shape {features.shape} does not match expected {expected_shape}"

    if np.any(np.isnan(features)) or np.any(np.isinf(features)):
        return False, "Features contain NaN or Inf values"

    return True, ""

