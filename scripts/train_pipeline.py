"""
End-to-end model training pipeline.
Orchestrates: data download → preprocessing → feature engineering → training → evaluation → save.
"""
import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from sklearn.model_selection import train_test_split
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from src.data.data_loader import UCIRetailLoader, KaggleDataLoader
from src.data.data_preprocessor import DataPreprocessor
from src.data.feature_engineering import FeatureEngineer
from src.models.churn_predictor import ChurnPredictor
from src.models.purchase_predictor import PurchasePredictor
from src.models.recommender import RecommenderEngine
from src.models.model_evaluator import ModelEvaluator
from src.utils.helpers import load_config, ensure_dirs, save_json
from src.utils.logger import get_logger
import joblib

log = get_logger("train_pipeline")
console = Console()


def run_pipeline():
    """Execute the full training pipeline."""
    start_total = time.time()
    config = load_config()

    console.print(Panel.fit(
        "[bold cyan]AI-Powered E-Commerce Customer Intelligence[/bold cyan]\n"
        "[dim]Training Pipeline v1.0.0[/dim]",
        border_style="cyan"
    ))

    # Create required directories
    ensure_dirs("models", "reports/figures", "logs", "data/processed")

    # ── Step 1: Load Data ───────────────────────────────────────────────────────
    console.print("\n[bold yellow]Step 1/6 — Loading Data[/bold yellow]")
    preprocessor = DataPreprocessor(config)

    try:
        uci_loader = UCIRetailLoader(config)
        raw_uci = uci_loader.load()
        uci_df = preprocessor.clean_uci_data(raw_uci)
        console.print(f"  ✅ UCI Retail loaded: {len(uci_df):,} transactions")
    except FileNotFoundError:
        console.print("  ⚠️  UCI data not found. Run: python scripts/download_data.py")
        console.print("  📝 Using synthetic data for demonstration...")
        uci_df = _generate_synthetic_uci(n_customers=2000)
        console.print(f"  ✅ Synthetic UCI data: {len(uci_df):,} rows")

    try:
        kaggle_loader = KaggleDataLoader(config)
        raw_kaggle = kaggle_loader.load(
            event_types=["view", "cart", "purchase"],
            sample_frac=0.1   # 10% sample for speed; remove in production
        )
        kaggle_df = preprocessor.clean_kaggle_data(raw_kaggle)
        console.print(f"  ✅ Kaggle data loaded: {len(kaggle_df):,} events")
    except FileNotFoundError:
        console.print("  ⚠️  Kaggle data not found. Using synthetic behavioral data...")
        kaggle_df = None

    # ── Step 2: Feature Engineering ────────────────────────────────────────────
    console.print("\n[bold yellow]Step 2/6 — Feature Engineering[/bold yellow]")
    fe = FeatureEngineer(config)

    # RFM features from UCI (transaction data)
    rfm = fe.build_rfm_features(
        uci_df,
        customer_col="customer_id",
        date_col="invoice_date",
        amount_col="total_amount",
    )
    rfm = fe.create_churn_labels(rfm)
    console.print(
        f"  ✅ RFM features: {rfm.shape} | "
        f"Churn rate: {rfm['is_churned'].mean():.1%}"
    )

    # Behavioral features from Kaggle data
    behavioral = None
    if kaggle_df is not None:
        behavioral = fe.build_behavioral_features(kaggle_df, user_col="user_id")
        console.print(f"  ✅ Behavioral features: {behavioral.shape}")

    X, y = fe.build_churn_feature_matrix(rfm, behavioral)

    # Save processed features
    rfm.to_parquet("data/processed/rfm_features.parquet", index=False)
    console.print("  ✅ Features saved to data/processed/")

    # ── Step 3: Train Churn Predictor ──────────────────────────────────────────
    console.print("\n[bold yellow]Step 3/6 — Training Churn Predictor (XGBoost)[/bold yellow]")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train2, X_val, y_train2, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )

    churn_model = ChurnPredictor(config, use_smote=True, optimize=False)
    churn_model.train(X_train2, y_train2, X_val, y_val)

    # Save model (joblib payload expected by API)
    churn_payload = {
        "model": churn_model.model,
        "feature_names": churn_model.feature_names,
        "model_name": "churn_predictor",
        "version": "1.0.0",
        "training_metadata": churn_model.training_metadata,
    }
    joblib.dump(churn_payload, "models/churn_model.joblib", compress=3)
    console.print("  ✅ Churn model saved → models/churn_model.joblib")

    # ── Step 4: Train Purchase Predictor ───────────────────────────────────────
    console.print("\n[bold yellow]Step 4/6 — Training Purchase Predictor (LightGBM)[/bold yellow]")

    # Create purchase labels: will customer purchase in next 30 days?
    rfm_purchase = rfm.copy()
    rfm_purchase["will_purchase"] = (rfm_purchase["recency"] <= 30).astype(int)
    X_p = rfm_purchase.drop(columns=["customer_id", "is_churned", "will_purchase",
                                      "customer_segment", "rfm_score", "r_score",
                                      "f_score", "m_score"], errors="ignore").fillna(0)
    y_p = rfm_purchase["will_purchase"]

    X_p_train, X_p_test, y_p_train, y_p_test = train_test_split(
        X_p, y_p, test_size=0.2, random_state=42, stratify=y_p
    )

    purchase_model = PurchasePredictor(config, optimize=False)
    purchase_model.train(X_p_train, y_p_train)

    purchase_payload = {
        "model": purchase_model.model,
        "feature_names": purchase_model.feature_names,
        "model_name": "purchase_predictor",
        "version": "1.0.0",
        "training_metadata": purchase_model.training_metadata,
    }
    joblib.dump(purchase_payload, "models/purchase_model.joblib", compress=3)
    console.print("  ✅ Purchase model saved → models/purchase_model.joblib")

    # ── Step 5: Train Recommender ──────────────────────────────────────────────
    console.print("\n[bold yellow]Step 5/6 — Training Recommender System (SVD)[/bold yellow]")
    if kaggle_df is not None and "event_type" in kaggle_df.columns:
        purchase_events = kaggle_df[kaggle_df["event_type"] == "purchase"].copy()
        purchase_events = purchase_events.rename(columns={"user_id": "customer_id"})
    else:
        purchase_events = _generate_synthetic_purchase_events()

    recommender = RecommenderEngine(n_factors=50, n_epochs=20, top_n=10)
    recommender.train(purchase_events)
    recommender.save("models/recommender_model.joblib")
    console.print("  ✅ Recommender saved → models/recommender_model.joblib")

    # ── Step 6: Evaluate All Models ────────────────────────────────────────────
    console.print("\n[bold yellow]Step 6/6 — Model Evaluation[/bold yellow]")
    evaluator = ModelEvaluator()

    churn_metrics = evaluator.evaluate_classifier(
        churn_model, X_test, y_test, model_name="churn_predictor"
    )
    purchase_metrics = evaluator.evaluate_classifier(
        purchase_model, X_p_test, y_p_test, model_name="purchase_predictor"
    )

    all_metrics = {"churn_predictor": churn_metrics, "purchase_predictor": purchase_metrics}
    save_json(all_metrics, "reports/model_metrics.json")

    # ── Summary ────────────────────────────────────────────────────────────────
    elapsed = time.time() - start_total
    console.print(Panel.fit(
        f"[bold green]✅ Training Complete in {elapsed:.1f}s[/bold green]\n\n"
        f"[cyan]Churn ROC-AUC   :[/cyan] {churn_metrics.get('roc_auc', 'N/A')}\n"
        f"[cyan]Purchase PR-AUC :[/cyan] {purchase_metrics.get('pr_auc', 'N/A')}\n\n"
        f"[dim]Models saved to: models/[/dim]\n"
        f"[dim]Reports in: reports/figures/[/dim]",
        title="Pipeline Summary",
        border_style="green"
    ))


def _generate_synthetic_uci(n_customers: int = 2000) -> pd.DataFrame:
    """Generate synthetic transaction data for demo/testing."""
    import numpy as np
    rng = np.random.default_rng(42)
    n_transactions = n_customers * 8
    base_date = pd.Timestamp("2023-01-01")
    rows = {
        "customer_id": rng.integers(1000, 1000 + n_customers, n_transactions),
        "invoice_no": [f"INV{i:06d}" for i in range(n_transactions)],
        "stock_code": rng.integers(10000, 99999, n_transactions),
        "description": "Product",
        "quantity": rng.integers(1, 20, n_transactions),
        "invoice_date": [base_date + pd.Timedelta(days=int(d))
                         for d in rng.integers(0, 400, n_transactions)],
        "unit_price": rng.uniform(1.0, 200.0, n_transactions).round(2),
        "country": "United Kingdom",
    }
    df = pd.DataFrame(rows)
    df["total_amount"] = df["quantity"] * df["unit_price"]
    return df


def _generate_synthetic_purchase_events() -> pd.DataFrame:
    """Generate synthetic purchase events for recommender."""
    import numpy as np
    rng = np.random.default_rng(42)
    n = 50000
    return pd.DataFrame({
        "customer_id": rng.integers(1000, 3000, n),
        "product_id": rng.integers(100, 2000, n),
        "event_type": "purchase",
        "price": rng.uniform(5.0, 500.0, n).round(2),
    })


if __name__ == "__main__":
    run_pipeline()
