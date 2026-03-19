"""
Data loading module for Kaggle E-Commerce Behavior & UCI Online Retail datasets.
Handles download, validation, and initial quality checks.
"""
import os
import subprocess
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import numpy as np
from zipfile import ZipFile

from src.utils.logger import get_logger
from src.utils.helpers import load_config

log = get_logger(__name__)


class KaggleDataLoader:
    """
    Downloads and loads the Kaggle E-Commerce Behavior dataset.

    Dataset: ecommerce-behavior-data-from-multi-category-store
    Source:  https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store

    Schema:
        event_time, event_type, product_id, category_id, category_code,
        brand, price, user_id, user_session
    """

    DATASET_ID = "mkechinov/ecommerce-behavior-data-from-multi-category-store"
    FILES = ["2019-Oct.csv", "2019-Nov.csv"]
    REQUIRED_COLUMNS = [
        "event_time", "event_type", "product_id",
        "category_id", "brand", "price", "user_id", "user_session"
    ]

    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.raw_dir = Path(self.config["paths"]["data"]["raw"])
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def download(self, force: bool = False) -> None:
        """
        Download dataset using Kaggle API.

        Args:
            force: Re-download even if files already exist.
        """
        for fname in self.FILES:
            dest = self.raw_dir / fname
            if dest.exists() and not force:
                log.info(f"Already exists, skipping download: {fname}")
                continue

            log.info(f"Downloading {fname} from Kaggle...")
            try:
                subprocess.run(
                    [
                        "kaggle", "datasets", "download",
                        "-d", self.DATASET_ID,
                        "-f", fname,
                        "-p", str(self.raw_dir),
                        "--unzip"
                    ],
                    check=True, capture_output=True, text=True
                )
                log.info(f"Download complete: {fname}")
            except subprocess.CalledProcessError as e:
                log.error(f"Kaggle download failed: {e.stderr}")
                raise RuntimeError(
                    "Kaggle download failed. Make sure KAGGLE_USERNAME and "
                    "KAGGLE_KEY are set in your .env file."
                ) from e

    def load(
        self,
        months: Optional[list] = None,
        sample_frac: float = 1.0,
        event_types: Optional[list] = None,
    ) -> pd.DataFrame:
        """
        Load and merge Kaggle e-commerce behavior data.

        Args:
            months: List of file names to load. Defaults to all.
            sample_frac: Fraction of data to sample (0.0-1.0) for dev/testing.
            event_types: Filter specific event types e.g. ['purchase', 'view'].

        Returns:
            Combined DataFrame with validated schema.
        """
        files = months or self.FILES
        dfs = []

        for fname in files:
            path = self.raw_dir / fname
            if not path.exists():
                log.warning(f"File not found: {path}. Run download() first.")
                continue

            log.info(f"Loading {fname}...")
            df = pd.read_csv(
                path,
                parse_dates=["event_time"],
                dtype={
                    "product_id": "int64",
                    "category_id": "int64",
                    "user_id": "int64",
                    "price": "float32",
                },
                low_memory=False,
            )

            if sample_frac < 1.0:
                df = df.sample(frac=sample_frac, random_state=42)
                log.info(f"Sampled {sample_frac*100:.0f}%: {len(df):,} rows")

            dfs.append(df)

        if not dfs:
            raise FileNotFoundError("No data files found. Run download() first.")

        df = pd.concat(dfs, ignore_index=True)

        # Filter event types
        if event_types:
            df = df[df["event_type"].isin(event_types)]

        self._validate(df)
        log.info(f"Loaded Kaggle dataset: {len(df):,} rows, {df['user_id'].nunique():,} users")
        return df

    def _validate(self, df: pd.DataFrame) -> None:
        """Validate required columns and basic data quality."""
        missing = set(self.REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        null_pct = df.isnull().sum() / len(df) * 100
        high_null = null_pct[null_pct > 50]
        if not high_null.empty:
            log.warning(f"High null columns (>50%):\n{high_null}")

        log.info(
            f"Validation passed | "
            f"Shape: {df.shape} | "
            f"Date range: {df['event_time'].min()} → {df['event_time'].max()}"
        )


class UCIRetailLoader:
    """
    Loads the UCI Online Retail II dataset.

    Dataset: Online Retail II UCI (2009-2011)
    Source:  https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci

    Schema:
        InvoiceNo, StockCode, Description, Quantity, InvoiceDate,
        UnitPrice, CustomerID, Country
    """

    DATASET_ID = "mashlyn/online-retail-ii-uci"
    FILE_NAME = "online_retail_II.xlsx"
    REQUIRED_COLUMNS = [
        "Invoice", "StockCode", "Description", "Quantity",
        "InvoiceDate", "Price", "Customer ID", "Country"
    ]

    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.raw_dir = Path(self.config["paths"]["data"]["raw"])
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def download(self, force: bool = False) -> None:
        """Download UCI Online Retail dataset from Kaggle."""
        dest = self.raw_dir / self.FILE_NAME
        if dest.exists() and not force:
            log.info(f"UCI dataset already exists: {self.FILE_NAME}")
            return

        log.info("Downloading UCI Online Retail II from Kaggle...")
        try:
            subprocess.run(
                [
                    "kaggle", "datasets", "download",
                    "-d", self.DATASET_ID,
                    "-p", str(self.raw_dir),
                    "--unzip"
                ],
                check=True, capture_output=True, text=True
            )
            log.info("UCI download complete.")
        except subprocess.CalledProcessError as e:
            log.error(f"Download failed: {e.stderr}")
            raise

    def load(self, sheet: str = "Year 2009-2010") -> pd.DataFrame:
        """
        Load UCI Online Retail II Excel file.

        Args:
            sheet: Excel sheet name ('Year 2009-2010' or 'Year 2010-2011').

        Returns:
            Clean DataFrame with standardized column names.
        """
        path = self.raw_dir / self.FILE_NAME
        if not path.exists():
            raise FileNotFoundError(f"UCI file not found: {path}. Run download() first.")

        log.info(f"Loading UCI Online Retail II — Sheet: {sheet}")
        df = pd.read_excel(
            path,
            sheet_name=sheet,
            parse_dates=["InvoiceDate"],
            dtype={
                "StockCode": "str",
                "Description": "str",
                "Country": "str",
            }
        )

        # Standardize column names
        df = df.rename(columns={
            "Invoice": "invoice_no",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "quantity",
            "InvoiceDate": "invoice_date",
            "Price": "unit_price",
            "Customer ID": "customer_id",
            "Country": "country",
        })

        log.info(
            f"UCI dataset loaded: {len(df):,} rows, "
            f"{df['customer_id'].nunique():,} customers"
        )
        return df
