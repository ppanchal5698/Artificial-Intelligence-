"""Model prediction utilities."""

import logging
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Sequence

import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model, Model
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.config import (
    MODEL_PATH,
    GEO_ENCODER_PATH,
    GENDER_ENCODER_PATH,
    SCALER_PATH,
)
from src.utils.validators import validate_inputs, validate_feature_array

logger = logging.getLogger(__name__)

_FALLBACK_FEATURE_ORDER: Sequence[str] = (
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Geography_France",
    "Geography_Germany",
    "Geography_Spain",
    "Gender",
)


class ChurnPredictor:
    """Customer churn prediction model wrapper."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        geo_encoder_path: Optional[Path] = None,
        gender_encoder_path: Optional[Path] = None,
        scaler_path: Optional[Path] = None,
    ):
        """
        Initialize predictor with model and preprocessors.

        Args:
            model_path: Path to Keras model file
            geo_encoder_path: Path to geography one-hot encoder
            gender_encoder_path: Path to gender label encoder
            scaler_path: Path to feature scaler
        """
        self.model_path = model_path or MODEL_PATH
        self.geo_encoder_path = geo_encoder_path or GEO_ENCODER_PATH
        self.gender_encoder_path = gender_encoder_path or GENDER_ENCODER_PATH
        self.scaler_path = scaler_path or SCALER_PATH

        self.model: Optional[Model] = None
        self.geo_encoder: Optional[OneHotEncoder] = None
        self.gender_encoder: Optional[LabelEncoder] = None
        self.scaler: Optional[StandardScaler] = None

        self._load_resources()

    def _load_resources(self) -> None:
        """Load model and preprocessors from disk."""
        try:
            logger.info(f"Loading model from {self.model_path}")
            if not self.model_path.exists():
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            self.model = load_model(str(self.model_path))

            logger.info(f"Loading geography encoder from {self.geo_encoder_path}")
            if not self.geo_encoder_path.exists():
                raise FileNotFoundError(f"Geography encoder not found: {self.geo_encoder_path}")
            self.geo_encoder = joblib.load(str(self.geo_encoder_path))

            logger.info(f"Loading gender encoder from {self.gender_encoder_path}")
            if not self.gender_encoder_path.exists():
                raise FileNotFoundError(f"Gender encoder not found: {self.gender_encoder_path}")
            self.gender_encoder = joblib.load(str(self.gender_encoder_path))

            logger.info(f"Loading scaler from {self.scaler_path}")
            if not self.scaler_path.exists():
                raise FileNotFoundError(f"Scaler not found: {self.scaler_path}")
            self.scaler = joblib.load(str(self.scaler_path))

            logger.info("All resources loaded successfully")
        except Exception as e:
            logger.error(f"Error loading resources: {e}", exc_info=True)
            raise

    def preprocess_features(self, inputs: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess input features for prediction.

        Args:
            inputs: Dictionary of input features

        Returns:
            Preprocessed feature array
        """
        # Validate inputs
        is_valid, error_msg = validate_inputs(inputs)
        if not is_valid:
            raise ValueError(f"Invalid inputs: {error_msg}")

        if self.geo_encoder is None or self.gender_encoder is None or self.scaler is None:
            raise RuntimeError("Resources not loaded")

        expected_cols = (
            list(getattr(self.scaler, "feature_names_in_", [])) or list(_FALLBACK_FEATURE_ORDER)
        )

        geo_names = list(self.geo_encoder.get_feature_names_out(["Geography"]))
        geo_arr = self.geo_encoder.transform(pd.DataFrame({"Geography": [inputs["geography"]]}))
        geo_df = pd.DataFrame(geo_arr, columns=geo_names)

        base_df = pd.DataFrame(
            [
                {
                    "CreditScore": int(inputs["credit_score"]),
                    "Age": int(inputs["age"]),
                    "Tenure": int(inputs["tenure"]),
                    "Balance": float(inputs["balance"]),
                    "NumOfProducts": int(inputs["num_of_products"]),
                    "HasCrCard": int(inputs["has_cr_card"]),
                    "IsActiveMember": int(inputs["is_active_member"]),
                    "EstimatedSalary": float(inputs["estimated_salary"]),
                    "Gender": int(self.gender_encoder.transform([inputs["gender"]])[0]),
                }
            ]
        )

        row = pd.concat([base_df, geo_df], axis=1)

        missing = [c for c in expected_cols if c not in row.columns]
        if missing:
            raise ValueError(f"Missing expected feature columns: {missing}")

        row = row[expected_cols]
        features = row.to_numpy(dtype=np.float32)
        is_valid, error_msg = validate_feature_array(features, (1, len(expected_cols)))
        if not is_valid:
            raise ValueError(f"Invalid feature array: {error_msg}")

        # Pass a DataFrame so sklearn can validate feature names/order consistently
        return self.scaler.transform(row)

    def predict(self, inputs: Dict[str, Any]) -> Tuple[float, bool]:
        """
        Predict churn probability for given inputs.

        Args:
            inputs: Dictionary of input features

        Returns:
            Tuple of (churn_probability, will_churn)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call _load_resources() first.")

        try:
            # Preprocess features
            features_scaled = self.preprocess_features(inputs)

            # Make prediction
            prediction = self.model.predict(features_scaled, verbose=0)
            churn_probability = float(prediction[0][0])

            # Ensure probability is in valid range
            churn_probability = max(0.0, min(1.0, churn_probability))

            will_churn = churn_probability >= 0.5

            logger.info(
                f"Prediction completed: probability={churn_probability:.4f}, "
                f"will_churn={will_churn}"
            )

            return churn_probability, will_churn

        except Exception as e:
            logger.error(f"Error during prediction: {e}", exc_info=True)
            raise

