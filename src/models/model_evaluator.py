"""
Model evaluator: generates comprehensive evaluation reports with
metrics, plots, and business impact analysis.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
from sklearn.metrics import (
    RocCurveDisplay,
    PrecisionRecallDisplay,
    ConfusionMatrixDisplay,
)
from src.utils.logger import get_logger
from src.utils.metrics import classification_metrics, business_churn_metrics
from src.utils.helpers import load_config, save_json

log = get_logger(__name__)


class ModelEvaluator:
    """
    Generates evaluation reports for classification models.

    Plots:
    - ROC curve
    - Precision-Recall curve
    - Confusion matrix
    - Feature importance
    - SHAP summary (via churn predictor)
    """

    def __init__(self, reports_dir: str = "reports/figures"):
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_classifier(
        self,
        model,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = "model",
        customer_values: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Full evaluation for a binary classifier.

        Args:
            model: Trained model with predict() and predict_proba() methods.
            X_test: Test features.
            y_test: True labels.
            model_name: Name for report files.
            customer_values: Optional CLV array for business metrics.

        Returns:
            Full metrics dictionary.
        """
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = classification_metrics(y_test.values, y_pred, y_prob, model_name)

        if customer_values is not None:
            biz_metrics = business_churn_metrics(y_test.values, y_prob, customer_values)
            metrics["business"] = biz_metrics

        # Plot
        self._plot_roc_curve(y_test, y_prob, model_name)
        self._plot_pr_curve(y_test, y_prob, model_name)
        self._plot_confusion_matrix(y_test, y_pred, model_name)
        if hasattr(model, "get_feature_importance"):
            self._plot_feature_importance(model, model_name)

        # Save metrics JSON
        save_json(metrics, self.reports_dir / f"{model_name}_metrics.json")
        log.info(f"[{model_name}] Evaluation complete. Reports saved to {self.reports_dir}")
        return metrics

    def _plot_roc_curve(self, y_true, y_prob, name: str):
        fig, ax = plt.subplots(figsize=(8, 6))
        RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax, name=name)
        ax.plot([0, 1], [0, 1], "k--", label="Random")
        ax.set_title(f"ROC Curve — {name}", fontsize=14)
        ax.legend()
        fig.savefig(self.reports_dir / f"{name}_roc_curve.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_pr_curve(self, y_true, y_prob, name: str):
        fig, ax = plt.subplots(figsize=(8, 6))
        PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax, name=name)
        ax.set_title(f"Precision-Recall Curve — {name}", fontsize=14)
        fig.savefig(self.reports_dir / f"{name}_pr_curve.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_confusion_matrix(self, y_true, y_pred, name: str):
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, ax=ax,
            display_labels=["Active", "Churned"],
            colorbar=False,
        )
        ax.set_title(f"Confusion Matrix — {name}", fontsize=14)
        fig.savefig(self.reports_dir / f"{name}_confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _plot_feature_importance(self, model, name: str, top_n: int = 20):
        try:
            fi = model.get_feature_importance(top_n=top_n)
            fig, ax = plt.subplots(figsize=(10, 8))
            bars = ax.barh(fi["feature"][::-1], fi["importance"][::-1], color="#4C72B0")
            ax.set_xlabel("Importance Score", fontsize=12)
            ax.set_title(f"Top {top_n} Feature Importances — {name}", fontsize=14)
            ax.tick_params(labelsize=10)
            fig.tight_layout()
            fig.savefig(
                self.reports_dir / f"{name}_feature_importance.png",
                dpi=150, bbox_inches="tight"
            )
            plt.close(fig)
        except Exception as e:
            log.warning(f"Could not plot feature importance: {e}")
