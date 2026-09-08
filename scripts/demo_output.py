"""
Demo script to display live prediction outputs from trained models.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

def main():
    console.print("\n[bold cyan]🛒 Live AI Model Prediction Demo[/bold cyan]\n")

    # Load trained models
    churn_payload = joblib.load("models/churn_model.joblib")
    rec_model = joblib.load("models/recommender_model.joblib")

    churn_xgb = churn_payload["model"]
    feature_names = churn_payload["feature_names"]

    # 1. Churn Predictions
    console.print(Panel("[bold yellow]1. Churn Prediction & Risk Analysis (XGBoost)[/bold yellow]"))
    sample_customers = pd.DataFrame([
        {
            "recency": 120, "frequency": 2, "monetary": 150.0,
            "avg_order_value": 75.0, "std_order_value": 10.0,
            "customer_lifetime_days": 180, "purchase_rate": 0.011
        },
        {
            "recency": 12, "frequency": 35, "monetary": 4200.0,
            "avg_order_value": 120.0, "std_order_value": 25.0,
            "customer_lifetime_days": 450, "purchase_rate": 0.077
        }
    ])

    churn_probs = churn_xgb.predict_proba(sample_customers[feature_names])[:, 1]

    table1 = Table(title="Customer Churn Predictions")
    table1.add_column("Customer Profile", style="cyan")
    table1.add_column("Recency (Days)", justify="right")
    table1.add_column("Frequency", justify="right")
    table1.add_column("Total Spend ($)", justify="right")
    table1.add_column("Churn Probability", justify="center")
    table1.add_column("Risk Level", justify="center")

    profiles = ["Customer A (At-Risk / Inactive)", "Customer B (High-Value VIP)"]
    for idx, row in sample_customers.iterrows():
        prob = churn_probs[idx]
        risk = "[bold red]HIGH RISK (CHURN)[/bold red]" if prob > 0.5 else "[bold green]LOW RISK (ACTIVE)[/bold green]"
        table1.add_row(
            profiles[idx],
            str(int(row["recency"])),
            str(int(row["frequency"])),
            f"${row['monetary']:,.2f}",
            f"{prob:.1%}",
            risk
        )
    console.print(table1)

    # 2. Product Recommendations
    console.print()
    console.print(Panel("[bold yellow]2. Personalized Product Recommendations (SVD Matrix Factorization)[/bold yellow]"))
    recs = rec_model.recommend(customer_id=1005, top_n=5)
    
    table2 = Table(title="Top-5 Product Recommendations for Customer #1005")
    table2.add_column("Rank", justify="center", style="dim")
    table2.add_column("Product ID", style="bold green")
    table2.add_column("Predicted Score (1-5)", justify="right")

    for i, r in enumerate(recs, 1):
        table2.add_row(str(i), str(r["product_id"]), f"{r['predicted_score']:.4f}")
    console.print(table2)

if __name__ == "__main__":
    main()
