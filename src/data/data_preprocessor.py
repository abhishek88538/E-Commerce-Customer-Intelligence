"""
Data preprocessing module: cleaning, validation, outlier removal, and encoding.
"""
from __future__ import annotations
from typing import Optional, Tuple
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils.logger import get_logger
from src.utils.helpers import load_config

log = get_logger(__name__)


class DataPreprocessor:
    """
    Comprehensive data preprocessor for e-commerce event data.

    Handles:
    - Missing value imputation
    - Outlier detection and removal (IQR method)
    - Data type normalization
    - Duplicate removal
    - Returns / cancellation filtering
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()

    # ── Kaggle Behavior Dataset ─────────────────────────────────────────────────

    def clean_kaggle_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the Kaggle ecommerce behavior dataset.

        Steps:
            1. Drop duplicates
            2. Handle nulls in brand/category
            3. Remove zero/negative prices
            4. Parse timestamps
            5. Add derived time features
        """
        log.info(f"Cleaning Kaggle data: {len(df):,} rows")
        original_len = len(df)

        # 1. Drop full duplicates
        df = df.drop_duplicates()

        # 2. Fill categorical nulls
        if "brand" in df.columns:
            df["brand"] = df["brand"].fillna("unknown")
        if "category_code" in df.columns:
            df["category_code"] = df["category_code"].fillna("unknown.unknown")

        # 3. Remove invalid prices
        df = df[df["price"] > 0]

        # 4. Price outlier removal (IQR per category)
        df = self._remove_price_outliers(df)

        # 5. Parse event_time if not already datetime
        if not pd.api.types.is_datetime64_any_dtype(df["event_time"]):
            df["event_time"] = pd.to_datetime(df["event_time"], utc=True)

        # 6. Derived time columns
        df["event_hour"] = df["event_time"].dt.hour
        df["event_dow"] = df["event_time"].dt.dayofweek  # 0=Mon
        df["event_month"] = df["event_time"].dt.month
        df["is_weekend"] = df["event_dow"].isin([5, 6]).astype(int)

        # 7. Split category_code into main and sub category if present
        if "category_code" in df.columns:
            cat_split = df["category_code"].str.split(".", expand=True)
            df["main_category"] = cat_split[0].fillna("unknown")
            df["sub_category"] = cat_split[1].fillna("unknown") if len(cat_split.columns) > 1 else "unknown"

        dropped = original_len - len(df)
        pct = dropped / original_len * 100
        log.info(f"Cleaned: {len(df):,} rows remain, {dropped:,} dropped ({pct:.1f}%)")
        return df.reset_index(drop=True)

    # ── UCI Retail Dataset ──────────────────────────────────────────────────────

    def clean_uci_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the UCI Online Retail II dataset.

        Steps:
            1. Remove rows without customer_id
            2. Remove cancellation transactions (invoice starts with C)
            3. Filter positive quantity and price
            4. Remove outliers
            5. Add total_amount column
        """
        log.info(f"Cleaning UCI data: {len(df):,} rows")
        original_len = len(df)

        # 1. Drop rows without customer ID
        df = df.dropna(subset=["customer_id"])
        df["customer_id"] = df["customer_id"].astype(int)

        # 2. Remove cancellations
        df = df[~df["invoice_no"].astype(str).str.startswith("C")]

        # 3. Positive quantity and price only
        df = df[(df["quantity"] > 0) & (df["unit_price"] > 0)]

        # 4. Revenue column
        df["total_amount"] = df["quantity"] * df["unit_price"]

        # 5. Filter extreme outliers (99.9th percentile)
        q_upper = df["total_amount"].quantile(0.999)
        df = df[df["total_amount"] <= q_upper]

        # 6. Normalize country
        df["country"] = df["country"].str.strip().str.title()

        dropped = original_len - len(df)
        pct = dropped / original_len * 100
        log.info(
            f"UCI cleaned: {len(df):,} rows remain | "
            f"{df['customer_id'].nunique():,} customers | "
            f"{dropped:,} dropped ({pct:.1f}%)"
        )
        return df.reset_index(drop=True)

    # ── Shared Utilities ────────────────────────────────────────────────────────

    def _remove_price_outliers(
        self, df: pd.DataFrame, price_col: str = "price", factor: float = 3.0
    ) -> pd.DataFrame:
        """Remove price outliers using IQR method."""
        q1 = df[price_col].quantile(0.25)
        q3 = df[price_col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        return df[(df[price_col] >= lower) & (df[price_col] <= upper)]

    def encode_categoricals(
        self, df: pd.DataFrame, columns: list[str]
    ) -> pd.DataFrame:
        """Label-encode categorical columns and store encoders."""
        for col in columns:
            if col not in df.columns:
                log.warning(f"Column not found for encoding: {col}")
                continue
            le = LabelEncoder()
            df[f"{col}_encoded"] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        return df

    def scale_features(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        fit: bool = True,
    ) -> pd.DataFrame:
        """Scale numerical features using StandardScaler."""
        if fit:
            df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        else:
            df[feature_cols] = self.scaler.transform(df[feature_cols])
        return df
