"""
Shared pytest fixtures and test utilities.
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock


@pytest.fixture
def sample_uci_df() -> pd.DataFrame:
    """Sample cleaned UCI Online Retail data."""
    rng = np.random.default_rng(42)
    n = 500
    return pd.DataFrame({
        "customer_id": rng.integers(1000, 1200, n),
        "invoice_no": [f"INV{i:06d}" for i in range(n)],
        "stock_code": rng.integers(10000, 99999, n).astype(str),
        "description": "Test Product",
        "quantity": rng.integers(1, 10, n),
        "invoice_date": pd.date_range("2023-01-01", periods=n, freq="12h"),
        "unit_price": rng.uniform(1.0, 100.0, n).round(2),
        "country": "United Kingdom",
        "total_amount": rng.uniform(5.0, 500.0, n).round(2),
    })


@pytest.fixture
def sample_kaggle_df() -> pd.DataFrame:
    """Sample cleaned Kaggle event data."""
    rng = np.random.default_rng(42)
    n = 1000
    return pd.DataFrame({
        "user_id": rng.integers(10000, 10200, n),
        "product_id": rng.integers(100, 500, n),
        "event_type": rng.choice(["view", "cart", "purchase"], n, p=[0.6, 0.25, 0.15]),
        "price": rng.uniform(5.0, 300.0, n).round(2),
        "brand": rng.choice(["Nike", "Apple", "Samsung", "unknown"], n),
        "main_category": rng.choice(["electronics", "apparel", "sport"], n),
        "sub_category": "sub_test",
        "event_time": pd.date_range("2023-01-01", periods=n, freq="30min"),
        "event_hour": rng.integers(0, 24, n),
        "event_dow": rng.integers(0, 7, n),
        "event_month": rng.integers(1, 13, n),
        "is_weekend": rng.integers(0, 2, n),
        "user_session": [f"session_{i % 100}" for i in range(n)],
    })


@pytest.fixture
def sample_rfm_df() -> pd.DataFrame:
    """Sample RFM dataframe with churn label."""
    rng = np.random.default_rng(42)
    n = 300
    return pd.DataFrame({
        "customer_id": range(1000, 1000 + n),
        "recency": rng.integers(1, 365, n),
        "frequency": rng.integers(1, 50, n),
        "monetary": rng.exponential(300, n).round(2),
        "avg_order_value": rng.uniform(20, 200, n).round(2),
        "std_order_value": rng.uniform(0, 50, n).round(2),
        "customer_lifetime_days": rng.integers(30, 730, n),
        "purchase_rate": rng.uniform(0.001, 0.1, n).round(4),
        "is_churned": rng.choice([0, 1], n, p=[0.65, 0.35]),
        "rfm_score": rng.integers(3, 16, n),
    })


@pytest.fixture
def sample_X_y(sample_rfm_df):
    """Feature matrix and target for model training."""
    y = sample_rfm_df["is_churned"]
    X = sample_rfm_df.drop(columns=["customer_id", "is_churned"])
    return X, y


@pytest.fixture
def mock_churn_model():
    """Mocked churn model with predict_proba."""
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 0])
    model.predict_proba.return_value = np.array([[0.8, 0.2], [0.3, 0.7], [0.9, 0.1]])
    model.feature_names = ["recency", "frequency", "monetary"]
    model._is_trained = True
    return model
