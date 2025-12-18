"""Configuration management for the application."""

import os
from pathlib import Path
from typing import Dict, Any

# Base directory
BASE_DIR = Path(__file__).parent.parent

# Model paths
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "ann_model.keras"
GEO_ENCODER_PATH = MODELS_DIR / "joblib" / "geography_one_hot_encoder.joblib"
GENDER_ENCODER_PATH = MODELS_DIR / "joblib" / "gender_label_encoder.joblib"
SCALER_PATH = MODELS_DIR / "joblib" / "scaler.joblib"

# Environment variables
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
MODEL_PATH_ENV = os.getenv("MODEL_PATH")
GEO_ENCODER_PATH_ENV = os.getenv("GEO_ENCODER_PATH")
GENDER_ENCODER_PATH_ENV = os.getenv("GENDER_ENCODER_PATH")
SCALER_PATH_ENV = os.getenv("SCALER_PATH")

# Override paths if environment variables are set
if MODEL_PATH_ENV:
    MODEL_PATH = Path(MODEL_PATH_ENV)
if GEO_ENCODER_PATH_ENV:
    GEO_ENCODER_PATH = Path(GEO_ENCODER_PATH_ENV)
if GENDER_ENCODER_PATH_ENV:
    GENDER_ENCODER_PATH = Path(GENDER_ENCODER_PATH_ENV)
if SCALER_PATH_ENV:
    SCALER_PATH = Path(SCALER_PATH_ENV)

# Feature constraints
FEATURE_CONSTRAINTS: Dict[str, Dict[str, Any]] = {
    "credit_score": {"min": 300, "max": 900},
    "age": {"min": 18, "max": 100},
    "tenure": {"min": 0, "max": 10},
    "balance": {"min": 0.0, "max": 1_000_000.0},
    "num_of_products": {"min": 1, "max": 5},
    "estimated_salary": {"min": 0.0, "max": 1_000_000.0},
}

# Churn threshold
CHURN_THRESHOLD = 0.5

