"""Tests for input validation utilities."""

import pytest
import numpy as np

from src.utils.validators import validate_inputs, validate_feature_array


def test_validate_inputs_valid():
    """Test validation with valid inputs."""
    inputs = {
        "credit_score": 619,
        "geography": "France",
        "gender": "Male",
        "age": 42,
        "tenure": 2,
        "balance": 85000.0,
        "num_of_products": 1,
        "has_cr_card": True,
        "is_active_member": True,
        "estimated_salary": 50000.0,
    }
    is_valid, error_msg = validate_inputs(inputs)
    assert is_valid is True
    assert error_msg == ""


def test_validate_inputs_missing_field():
    """Test validation with missing required field."""
    inputs = {
        "credit_score": 619,
        "geography": "France",
        # Missing other fields
    }
    is_valid, error_msg = validate_inputs(inputs)
    assert is_valid is False
    assert "Missing required fields" in error_msg


def test_validate_inputs_invalid_credit_score():
    """Test validation with invalid credit score."""
    inputs = {
        "credit_score": 1000,  # Out of range
        "geography": "France",
        "gender": "Male",
        "age": 42,
        "tenure": 2,
        "balance": 85000.0,
        "num_of_products": 1,
        "has_cr_card": True,
        "is_active_member": True,
        "estimated_salary": 50000.0,
    }
    is_valid, error_msg = validate_inputs(inputs)
    assert is_valid is False
    assert "credit_score" in error_msg


def test_validate_feature_array_valid():
    """Test feature array validation with valid array."""
    features = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    is_valid, error_msg = validate_feature_array(features, (1, 3))
    assert is_valid is True
    assert error_msg == ""


def test_validate_feature_array_invalid_shape():
    """Test feature array validation with invalid shape."""
    features = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    is_valid, error_msg = validate_feature_array(features, (1, 5))
    assert is_valid is False
    assert "shape" in error_msg


def test_validate_feature_array_with_nan():
    """Test feature array validation with NaN values."""
    features = np.array([[1.0, np.nan, 3.0]], dtype=np.float32)
    is_valid, error_msg = validate_feature_array(features, (1, 3))
    assert is_valid is False
    assert "NaN" in error_msg

