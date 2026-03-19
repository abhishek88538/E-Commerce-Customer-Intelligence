"""
Unit tests for data loading and preprocessing modules.
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from src.data.data_preprocessor import DataPreprocessor
from src.data.feature_engineering import FeatureEngineer


class TestDataPreprocessor:
    """Tests for DataPreprocessor."""

    def setup_method(self):
        self.preprocessor = DataPreprocessor()

    def test_clean_uci_removes_null_customers(self, sample_uci_df):
        """Rows without customer_id should be dropped."""
        df_with_nulls = sample_uci_df.copy()
        df_with_nulls.iloc[:10, df_with_nulls.columns.get_loc("customer_id")] = None
        cleaned = self.preprocessor.clean_uci_data(df_with_nulls)
        assert cleaned["customer_id"].isnull().sum() == 0

    def test_clean_uci_removes_cancellations(self, sample_uci_df):
        """Invoices starting with 'C' are cancellations and should be removed."""
        df = sample_uci_df.copy()
        df.iloc[:5, df.columns.get_loc("invoice_no")] = "C123456"
        cleaned = self.preprocessor.clean_uci_data(df)
        assert not cleaned["invoice_no"].str.startswith("C").any()

    def test_clean_uci_removes_nonpositive_values(self, sample_uci_df):
        """Rows with non-positive quantity or price should be removed."""
        df = sample_uci_df.copy()
        df.iloc[0, df.columns.get_loc("quantity")] = -1
        df.iloc[1, df.columns.get_loc("unit_price")] = 0
        cleaned = self.preprocessor.clean_uci_data(df)
        assert (cleaned["quantity"] > 0).all()
        assert (cleaned["unit_price"] > 0).all()

    def test_clean_uci_adds_total_amount(self, sample_uci_df):
        """total_amount = quantity * unit_price."""
        cleaned = self.preprocessor.clean_uci_data(sample_uci_df)
        assert "total_amount" in cleaned.columns
        expected = cleaned["quantity"] * cleaned["unit_price"]
        pd.testing.assert_series_equal(
            cleaned["total_amount"].round(2), expected.round(2), check_names=False
        )

    def test_clean_kaggle_fills_nulls(self, sample_kaggle_df):
        """brand and category_code nulls should be filled."""
        df = sample_kaggle_df.copy()
        df.iloc[:5, df.columns.get_loc("brand")] = None
        cleaned = self.preprocessor.clean_kaggle_data(df)
        assert cleaned["brand"].isnull().sum() == 0

    def test_clean_kaggle_adds_time_features(self, sample_kaggle_df):
        """Should add event_hour, event_dow, is_weekend columns."""
        cleaned = self.preprocessor.clean_kaggle_data(sample_kaggle_df)
        for col in ["event_hour", "event_dow", "is_weekend", "main_category"]:
            assert col in cleaned.columns, f"Missing column: {col}"


class TestFeatureEngineer:
    """Tests for FeatureEngineer."""

    def setup_method(self):
        self.fe = FeatureEngineer()

    def test_build_rfm_correct_columns(self, sample_uci_df):
        """RFM output has all expected columns."""
        rfm = self.fe.build_rfm_features(
            sample_uci_df,
            customer_col="customer_id",
            date_col="invoice_date",
            amount_col="total_amount",
        )
        for col in ["customer_id", "recency", "frequency", "monetary",
                    "customer_lifetime_days", "rfm_score", "customer_segment"]:
            assert col in rfm.columns, f"Missing: {col}"

    def test_rfm_one_row_per_customer(self, sample_uci_df):
        """One RFM row per unique customer."""
        rfm = self.fe.build_rfm_features(
            sample_uci_df, customer_col="customer_id",
            date_col="invoice_date", amount_col="total_amount"
        )
        assert rfm["customer_id"].nunique() == len(rfm)

    def test_churn_label_binary(self, sample_rfm_df):
        """is_churned must be 0 or 1."""
        rfm = self.fe.create_churn_labels(sample_rfm_df)
        assert set(rfm["is_churned"].unique()).issubset({0, 1})

    def test_churn_label_high_recency(self, sample_rfm_df):
        """Customers with high recency should be marked as churned."""
        rfm = sample_rfm_df.copy()
        rfm["recency"] = 999
        result = self.fe.create_churn_labels(rfm, churn_days=90)
        assert result["is_churned"].all()

    def test_churn_label_low_recency(self, sample_rfm_df):
        """Customers with low recency should NOT be churned."""
        rfm = sample_rfm_df.copy()
        rfm["recency"] = 5
        result = self.fe.create_churn_labels(rfm, churn_days=90)
        assert not result["is_churned"].any()

    def test_feature_matrix_shape(self, sample_rfm_df):
        """Feature matrix X should have correct shape."""
        rfm = self.fe.create_churn_labels(sample_rfm_df)
        X, y = self.fe.build_churn_feature_matrix(rfm)
        assert len(X) == len(y)
        assert "is_churned" not in X.columns
        assert "customer_id" not in X.columns

    def test_rfm_segments_assigned(self, sample_uci_df):
        """All customers get a segment label."""
        rfm = self.fe.build_rfm_features(
            sample_uci_df, customer_col="customer_id",
            date_col="invoice_date", amount_col="total_amount"
        )
        valid = {"Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Lost Customers"}
        assert set(rfm["customer_segment"].unique()).issubset(valid)
