"""
Feature Engineering for E-Commerce Customer Intelligence.

Creates:
- RFM features (Recency, Frequency, Monetary)
- Behavioral features (session, category diversity, etc.)
- Temporal features (hourly patterns, weekday effects)
- Churn labels
- Purchase probability features
"""
from __future__ import annotations
from datetime import datetime, timedelta
from typing import Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import QuantileTransformer

from src.utils.logger import get_logger
from src.utils.helpers import load_config

log = get_logger(__name__)


class FeatureEngineer:
    """
    Builds ML-ready feature matrix from cleaned e-commerce transaction data.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.fe_config = self.config["feature_engineering"]
        self.rfm_scaler = QuantileTransformer(output_distribution="normal", random_state=42)

    # ── RFM Features ────────────────────────────────────────────────────────────

    def build_rfm_features(
        self,
        df: pd.DataFrame,
        customer_col: str = "customer_id",
        date_col: str = "invoice_date",
        amount_col: str = "total_amount",
        snapshot_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Compute Recency-Frequency-Monetary (RFM) features per customer.

        Args:
            df: Transaction-level dataframe.
            customer_col: Column with customer identifiers.
            date_col: Column with transaction dates.
            amount_col: Column with transaction monetary value.
            snapshot_date: Reference date for recency (default: max date + 1 day).

        Returns:
            Customer-level DataFrame with RFM features.
        """
        if snapshot_date is None:
            snapshot_date = df[date_col].max() + timedelta(days=1)

        log.info(f"Building RFM features | Snapshot: {snapshot_date}")

        rfm = df.groupby(customer_col).agg(
            recency=(date_col, lambda x: (snapshot_date - x.max()).days),
            frequency=(date_col, "count"),
            monetary=(amount_col, "sum"),
            avg_order_value=(amount_col, "mean"),
            std_order_value=(amount_col, "std"),
            first_purchase=(date_col, "min"),
            last_purchase=(date_col, "max"),
        ).reset_index()

        # Customer lifetime in days
        rfm["customer_lifetime_days"] = (
            rfm["last_purchase"] - rfm["first_purchase"]
        ).dt.days

        # Purchase rate: orders per active day
        rfm["purchase_rate"] = rfm["frequency"] / (rfm["customer_lifetime_days"] + 1)

        # Fill NaN (customers with single purchase have std=NaN)
        rfm["std_order_value"] = rfm["std_order_value"].fillna(0)

        # RFM Score (1-5 quantile bins)
        rfm["r_score"] = pd.qcut(rfm["recency"], q=5, labels=[5, 4, 3, 2, 1])
        rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5])
        rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"), q=5, labels=[1, 2, 3, 4, 5])
        rfm["rfm_score"] = (
            rfm["r_score"].astype(int)
            + rfm["f_score"].astype(int)
            + rfm["m_score"].astype(int)
        )

        # Customer segment based on RFM score
        rfm["customer_segment"] = rfm["rfm_score"].apply(self._rfm_segment)

        log.info(f"RFM features built for {len(rfm):,} customers")
        return rfm.drop(columns=["first_purchase", "last_purchase"])

    def _rfm_segment(self, score: int) -> str:
        """Map RFM total score to customer segment label."""
        if score >= 13:
            return "Champions"
        elif score >= 10:
            return "Loyal Customers"
        elif score >= 7:
            return "Potential Loyalists"
        elif score >= 5:
            return "At Risk"
        else:
            return "Lost Customers"

    # ── Churn Labels ────────────────────────────────────────────────────────────

    def create_churn_labels(
        self, rfm: pd.DataFrame, churn_days: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Create binary churn labels.

        A customer is considered churned if they haven't purchased
        within `churn_days` days from the snapshot date.

        Args:
            rfm: RFM DataFrame with 'recency' column.
            churn_days: Days threshold to define churn.

        Returns:
            rfm DataFrame with 'is_churned' binary column.
        """
        churn_days = churn_days or self.fe_config["churn"]["churn_threshold_days"]
        rfm["is_churned"] = (rfm["recency"] > churn_days).astype(int)
        churn_rate = rfm["is_churned"].mean() * 100
        log.info(
            f"Churn labels created | Threshold: {churn_days} days | "
            f"Churn rate: {churn_rate:.1f}%"
        )
        return rfm

    # ── Behavioral Features (Kaggle Dataset) ────────────────────────────────────

    def build_behavioral_features(
        self, df: pd.DataFrame, user_col: str = "user_id"
    ) -> pd.DataFrame:
        """
        Build behavioral features from event-level Kaggle data.

        Features:
        - Category diversity (unique categories visited)
        - Brand loyalty (unique brands purchased)
        - View-to-purchase conversion rate
        - Session count, avg session duration
        - Peak activity hour and day
        """
        log.info("Building behavioral features...")

        # Event type pivot
        event_counts = df.groupby([user_col, "event_type"]).size().unstack(fill_value=0)
        event_counts.columns = [f"event_{c}" for c in event_counts.columns]

        # Conversion rate
        views = event_counts.get("event_view", pd.Series(0, index=event_counts.index))
        purchases = event_counts.get("event_purchase", pd.Series(0, index=event_counts.index))
        event_counts["view_to_purchase_rate"] = (
            purchases / (views + 1)
        )

        # Category & brand diversity
        diversity = df.groupby(user_col).agg(
            n_unique_categories=("main_category", "nunique"),
            n_unique_brands=("brand", "nunique"),
            n_unique_products=("product_id", "nunique"),
            avg_price=(  "price", "mean"),
            max_price=("price", "max"),
            total_spend=("price", lambda x: (
                x[df.loc[x.index, "event_type"] == "purchase"].sum()
                if "event_type" in df.columns else x.sum()
            )),
        ).reset_index()

        # Session features
        session_features = self._compute_session_features(df, user_col)

        # Temporal patterns
        temporal_features = df.groupby(user_col).agg(
            peak_hour=("event_hour", lambda x: x.mode()[0] if len(x) > 0 else 12),
            peak_dow=("event_dow", lambda x: x.mode()[0] if len(x) > 0 else 1),
            weekend_activity_ratio=("is_weekend", "mean"),
        ).reset_index()

        # Merge all
        behavioral = diversity.merge(event_counts.reset_index(), on=user_col, how="left")
        behavioral = behavioral.merge(session_features, on=user_col, how="left")
        behavioral = behavioral.merge(temporal_features, on=user_col, how="left")

        log.info(
            f"Behavioral features built: {behavioral.shape[1]} features "
            f"for {len(behavioral):,} users"
        )
        return behavioral

    def _compute_session_features(
        self,
        df: pd.DataFrame,
        user_col: str,
        session_col: str = "user_session",
    ) -> pd.DataFrame:
        """Compute session-level aggregations per user."""
        if session_col not in df.columns:
            return pd.DataFrame({user_col: df[user_col].unique()})

        session_agg = df.groupby([user_col, session_col]).agg(
            session_events=("event_type", "count"),
            session_duration_min=(
                "event_time",
                lambda x: (x.max() - x.min()).total_seconds() / 60
            ),
        ).reset_index()

        return session_agg.groupby(user_col).agg(
            n_sessions=(session_col, "nunique"),
            avg_session_events=("session_events", "mean"),
            avg_session_duration_min=("session_duration_min", "mean"),
        ).reset_index()

    # ── Final Feature Matrix ────────────────────────────────────────────────────

    def build_churn_feature_matrix(
        self,
        rfm: pd.DataFrame,
        behavioral: Optional[pd.DataFrame] = None,
        customer_col: str = "customer_id",
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Build the final feature matrix for churn prediction.

        Returns:
            (X, y) where X is the feature DataFrame and y is the churn label series.
        """
        df = rfm.copy()

        if behavioral is not None:
            behavioral = behavioral.rename(columns={"user_id": customer_col})
            df = df.merge(behavioral, on=customer_col, how="left")

        target = "is_churned"
        drop_cols = [customer_col, target, "customer_segment", "rfm_score",
                     "r_score", "f_score", "m_score"]
        drop_cols = [c for c in drop_cols if c in df.columns]

        X = df.drop(columns=drop_cols).fillna(0)
        y = df[target]

        log.info(f"Feature matrix: {X.shape} | Churn rate: {y.mean():.2%}")
        return X, y
