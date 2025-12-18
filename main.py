"""Streamlit application for customer churn prediction."""

import streamlit as st

from src.config import CHURN_THRESHOLD
from src.models.predictor import ChurnPredictor
from src.utils.logger import setup_logger

# Setup logger
logger = setup_logger()

# App configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon=":chart_with_upwards_trend:",
    layout="centered",
)

# Initialize predictor
@st.cache_resource
def get_predictor() -> ChurnPredictor:
    """Load and cache the predictor model."""
    try:
        logger.info("Initializing predictor")
        predictor = ChurnPredictor()
        return predictor
    except Exception as e:
        logger.error(f"Failed to initialize predictor: {e}", exc_info=True)
        st.error(f"Failed to load model: {e}")
        st.stop()

predictor = get_predictor()

# App Title and Description
st.title("Customer Churn Prediction")
st.write(
    """
    This Streamlit app predicts the probability that a bank customer will churn (leave the bank)
    based on their demographic and account information. Adjust the customer features below and click
    'Predict Churn' to see the result.
    """
)

# User Input Section
st.header("Enter Customer Details")

with st.form("input_form"):
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=619,
        step=1,
        help="Customer's credit score (300-900)",
    )

    geography = st.selectbox(
        "Geography",
        predictor.geo_encoder.categories_[0],
        help="Customer's country of residence",
    )

    gender = st.selectbox(
        "Gender",
        predictor.gender_encoder.classes_,
        help="Customer's gender",
    )

    age = st.slider(
        "Age",
        min_value=18,
        max_value=100,
        value=42,
        step=1,
        help="Customer's age",
    )

    tenure = st.slider(
        "Tenure (years as customer)",
        min_value=0,
        max_value=10,
        value=2,
        step=1,
        help="Number of years the customer has been with the bank",
    )

    balance = st.number_input(
        "Balance (€)",
        min_value=0.0,
        max_value=1_000_000.0,
        value=85000.0,
        step=1000.0,
        format="%.2f",
        help="Customer's account balance in euros",
    )

    num_of_products = st.slider(
        "Number of Products",
        min_value=1,
        max_value=5,
        value=1,
        step=1,
        help="Number of bank products the customer uses",
    )

    has_cr_card = st.checkbox(
        "Has Credit Card",
        value=True,
        help="Whether the customer has a credit card",
    )

    is_active_member = st.checkbox(
        "Is Active Member",
        value=True,
        help="Whether the customer is an active member",
    )

    estimated_salary = st.number_input(
        "Estimated Salary (€)",
        min_value=0.0,
        max_value=1_000_000.0,
        value=50000.0,
        step=1000.0,
        format="%.2f",
        help="Customer's estimated salary in euros",
    )

    submitted = st.form_submit_button("Predict Churn", use_container_width=True)

if submitted:
    try:
        # Prepare inputs
        inputs = {
            "credit_score": credit_score,
            "geography": geography,
            "gender": gender,
            "age": age,
            "tenure": tenure,
            "balance": balance,
            "num_of_products": num_of_products,
            "has_cr_card": has_cr_card,
            "is_active_member": is_active_member,
            "estimated_salary": estimated_salary,
        }

        # Make prediction
        with st.spinner("Calculating prediction..."):
            churn_probability, will_churn = predictor.predict(inputs)

        # Display results
        st.subheader("Prediction Result")

        # Probability display
        st.metric(
            "Churn Probability",
            f"{churn_probability:.2%}",
            delta=f"{(churn_probability - CHURN_THRESHOLD):.2%}" if churn_probability >= CHURN_THRESHOLD else None,
        )

        # Status message
        if will_churn:
            st.error("⚠️ The model predicts this customer is likely to churn.")
        else:
            st.success("✅ The model predicts this customer will likely stay.")

        # Additional info
        with st.expander("View Details"):
            st.write(f"**Probability:** {churn_probability:.4f}")
            st.write(f"**Threshold:** {CHURN_THRESHOLD:.2%}")
            st.write(f"**Prediction:** {'Churn' if will_churn else 'Stay'}")

    except ValueError as e:
        st.error(f"Invalid input: {e}")
        logger.warning(f"Validation error: {e}")
    except Exception as e:
        st.error("An error occurred during prediction. Please try again.")
        logger.error(f"Prediction error: {e}", exc_info=True)

# Footer
st.markdown("---")
st.caption(
    "Model: Artificial Neural Network built with Keras | "
    "Encoders and Scaler: scikit-learn joblib files"
)
