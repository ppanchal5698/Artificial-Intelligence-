"""Tests for predictor model."""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch

from src.models.predictor import ChurnPredictor
from src.config import MODEL_PATH, GEO_ENCODER_PATH, GENDER_ENCODER_PATH, SCALER_PATH


@pytest.fixture
def sample_inputs():
    """Sample input data for testing."""
    return {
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


@pytest.mark.skipif(
    not all(
        [
            MODEL_PATH.exists(),
            GEO_ENCODER_PATH.exists(),
            GENDER_ENCODER_PATH.exists(),
            SCALER_PATH.exists(),
        ]
    ),
    reason="Model files not found",
)
def test_predictor_initialization():
    """Test predictor initialization with real model files."""
    predictor = ChurnPredictor()
    assert predictor.model is not None
    assert predictor.geo_encoder is not None
    assert predictor.gender_encoder is not None
    assert predictor.scaler is not None


@pytest.mark.skipif(
    not all(
        [
            MODEL_PATH.exists(),
            GEO_ENCODER_PATH.exists(),
            GENDER_ENCODER_PATH.exists(),
            SCALER_PATH.exists(),
        ]
    ),
    reason="Model files not found",
)
def test_predictor_predict(sample_inputs):
    """Test prediction with valid inputs."""
    predictor = ChurnPredictor()
    churn_probability, will_churn = predictor.predict(sample_inputs)

    assert 0.0 <= churn_probability <= 1.0
    assert isinstance(will_churn, bool)
    assert will_churn == (churn_probability >= 0.5)


def test_predictor_invalid_inputs(sample_inputs):
    """Test predictor with invalid inputs."""
    # This test requires model files, so we'll skip if they don't exist
    if not all(
        [
            MODEL_PATH.exists(),
            GEO_ENCODER_PATH.exists(),
            GENDER_ENCODER_PATH.exists(),
            SCALER_PATH.exists(),
        ]
    ):
        pytest.skip("Model files not found")

    predictor = ChurnPredictor()

    # Test with missing field
    invalid_inputs = sample_inputs.copy()
    del invalid_inputs["credit_score"]

    with pytest.raises(ValueError, match="Invalid inputs"):
        predictor.predict(invalid_inputs)


def test_predictor_file_not_found():
    """Test predictor initialization with non-existent files."""
    fake_path = Path("/fake/path/model.keras")

    with pytest.raises(FileNotFoundError):
        ChurnPredictor(
            model_path=fake_path,
            geo_encoder_path=GEO_ENCODER_PATH,
            gender_encoder_path=GENDER_ENCODER_PATH,
            scaler_path=SCALER_PATH,
        )

