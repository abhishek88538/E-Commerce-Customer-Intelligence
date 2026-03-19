"""
Custom metrics for ML model evaluation and business KPI tracking.
"""
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    root_mean_squared_error,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "model",
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.

    Returns:
        Dictionary with ROC-AUC, PR-AUC, precision, recall, F1, and more.
    """
    metrics = {
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "pr_auc": round(average_precision_score(y_true, y_prob), 4),
    }

    report = classification_report(y_true, y_pred, output_dict=True)
    for label, values in report.items():
        if isinstance(values, dict):
            for metric, value in values.items():
                metrics[f"{label}_{metric}"] = round(value, 4)
        else:
            metrics[label] = round(values, 4)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics.update({
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "specificity": round(tn / (tn + fp + 1e-9), 4),
    })

    log.info(
        f"[{model_name}] ROC-AUC={metrics['roc_auc']:.4f} | "
        f"PR-AUC={metrics['pr_auc']:.4f}"
    )
    return metrics


def business_churn_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    customer_values: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Compute business-focused churn metrics including revenue impact.

    Args:
        y_true: True churn labels.
        y_prob: Predicted churn probabilities.
        customer_values: CLV or average order value per customer.
        threshold: Decision threshold for churn classification.

    Returns:
        Dictionary with business KPI metrics.
    """
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Revenue saved by correctly identifying churners
    revenue_saved = customer_values[np.logical_and(y_pred == 1, y_true == 1)].sum()
    # Revenue missed by false negatives
    revenue_missed = customer_values[np.logical_and(y_pred == 0, y_true == 1)].sum()
    # Cost of false positives (unnecessary retention campaigns)
    false_positive_cost = fp * 50  # Assume $50 retention campaign cost

    return {
        "churn_rate": round(y_true.mean(), 4),
        "predicted_churn_rate": round(y_pred.mean(), 4),
        "customers_correctly_flagged": int(tp),
        "customers_missed": int(fn),
        "false_alarms": int(fp),
        "estimated_revenue_saved": round(float(revenue_saved), 2),
        "estimated_revenue_missed": round(float(revenue_missed), 2),
        "retention_campaign_cost": round(float(false_positive_cost), 2),
        "net_roi": round(float(revenue_saved - false_positive_cost), 2),
    }


def recommender_metrics(
    predicted: list[list],
    actual: list[list],
    k: int = 10,
) -> Dict[str, float]:
    """
    Compute Precision@K, Recall@K, and NDCG@K for recommender systems.

    Args:
        predicted: List of predicted item lists per user.
        actual: List of actual purchased item lists per user.
        k: Top-K cutoff.

    Returns:
        Dictionary with P@K, R@K, NDCG@K.
    """
    precisions, recalls, ndcgs = [], [], []

    for pred, act in zip(predicted, actual):
        if not act:
            continue
        pred_k = pred[:k]
        act_set = set(act)

        hits = [1 if item in act_set else 0 for item in pred_k]
        precision = sum(hits) / k
        recall = sum(hits) / len(act_set)
        precisions.append(precision)
        recalls.append(recall)

        # NDCG
        dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
        ideal_hits = min(len(act_set), k)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"precision_at_{k}": round(np.mean(precisions), 4),
        f"recall_at_{k}": round(np.mean(recalls), 4),
        f"ndcg_at_{k}": round(np.mean(ndcgs), 4),
    }
