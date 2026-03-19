"""
Prediction router: churn and purchase probability endpoints.
"""
import time
from typing import Any
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException

from src.api.schemas import (
    ChurnPredictionRequest,
    ChurnPredictionResponse,
    PurchasePredictionRequest,
    PurchasePredictionResponse,
    BatchChurnRequest,
    BatchChurnResponse,
    FeatureContribution,
)
from src.api.dependencies import get_churn_model, get_purchase_model
from src.utils.logger import get_logger

log = get_logger(__name__)
router = APIRouter()


def _churn_risk_label(prob: float) -> tuple[str, str]:
    if prob >= 0.70:
        return "HIGH", "Trigger retention campaign immediately — offer discount or loyalty points."
    elif prob >= 0.40:
        return "MEDIUM", "Send re-engagement email with personalised product recommendations."
    else:
        return "LOW", "Continue standard nurturing sequence — no urgent action needed."


@router.post(
    "/churn",
    response_model=ChurnPredictionResponse,
    summary="Predict customer churn probability",
    description=(
        "Returns churn probability (0-1), risk label (LOW/MEDIUM/HIGH), "
        "business recommendation, and top SHAP feature contributions."
    ),
)
async def predict_churn(
    request: ChurnPredictionRequest,
    model: Any = Depends(get_churn_model),
) -> ChurnPredictionResponse:
    """Predict churn probability for a single customer."""
    try:
        # Build feature row — exclude customer_id
        features = request.model_dump(exclude={"customer_id"})
        X = pd.DataFrame([features])

        # Filter to model's feature names if available
        payload = model if isinstance(model, dict) else {"model": model}
        actual_model = payload.get("model", model)
        feature_names = payload.get("feature_names", list(features.keys()))
        X = X.reindex(columns=feature_names, fill_value=0)

        prob = float(actual_model.predict_proba(X)[0, 1])
        risk_label, recommendation = _churn_risk_label(prob)

        # SHAP (best effort)
        top_factors = []
        try:
            import shap
            if hasattr(actual_model, "predict_proba"):
                explainer = shap.TreeExplainer(actual_model)
                shap_vals = explainer.shap_values(X)
                sv = shap_vals[0] if isinstance(shap_vals, list) else shap_vals[0]
                contributions = sorted(
                    [
                        FeatureContribution(
                            feature=feat,
                            value=float(X.iloc[0][feat]),
                            shap_value=float(sv[i]),
                            impact="increases_churn" if sv[i] > 0 else "decreases_churn",
                        )
                        for i, feat in enumerate(feature_names)
                    ],
                    key=lambda x: abs(x.shap_value),
                    reverse=True,
                )
                top_factors = contributions[:10]
        except Exception as e:
            log.warning(f"SHAP explanation failed (non-critical): {e}")

        log.info(
            f"Churn prediction | customer={request.customer_id} | "
            f"prob={prob:.4f} | risk={risk_label}"
        )

        return ChurnPredictionResponse(
            customer_id=request.customer_id,
            churn_probability=round(prob, 4),
            churn_risk_label=risk_label,
            recommendation=recommendation,
            top_factors=top_factors,
        )

    except Exception as e:
        log.error(f"Churn prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/churn/batch",
    response_model=BatchChurnResponse,
    summary="Batch churn prediction (up to 1000 customers)",
)
async def predict_churn_batch(
    request: BatchChurnRequest,
    model: Any = Depends(get_churn_model),
) -> BatchChurnResponse:
    """Batch prediction for multiple customers in one API call."""
    start = time.perf_counter()
    results = []

    payload = model if isinstance(model, dict) else {"model": model}
    actual_model = payload.get("model", model)
    feature_names = payload.get("feature_names", [])

    for customer in request.customers:
        features = customer.model_dump(exclude={"customer_id"})
        X = pd.DataFrame([features]).reindex(columns=feature_names, fill_value=0)
        prob = float(actual_model.predict_proba(X)[0, 1])
        risk_label, recommendation = _churn_risk_label(prob)
        results.append(
            ChurnPredictionResponse(
                customer_id=customer.customer_id,
                churn_probability=round(prob, 4),
                churn_risk_label=risk_label,
                recommendation=recommendation,
            )
        )

    high_risk = sum(1 for r in results if r.churn_risk_label == "HIGH")
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    log.info(f"Batch churn: {len(results)} customers | {high_risk} high risk | {elapsed_ms}ms")

    return BatchChurnResponse(
        results=results,
        total=len(results),
        high_risk_count=high_risk,
        processing_time_ms=elapsed_ms,
    )


@router.post(
    "/purchase",
    response_model=PurchasePredictionResponse,
    summary="Predict purchase probability",
)
async def predict_purchase(
    request: PurchasePredictionRequest,
    model: Any = Depends(get_purchase_model),
) -> PurchasePredictionResponse:
    """Predict likelihood of a customer purchasing in the next window."""
    try:
        features = request.model_dump(exclude={"customer_id"})
        payload = model if isinstance(model, dict) else {"model": model}
        actual_model = payload.get("model", model)
        feature_names = payload.get("feature_names", list(features.keys()))
        X = pd.DataFrame([features]).reindex(columns=feature_names, fill_value=0)

        prob = float(actual_model.predict_proba(X)[0, 1])

        if prob >= 0.6:
            label = "Likely to Purchase"
            action = "Send personalized product email with discount code."
        elif prob >= 0.3:
            label = "Uncertain"
            action = "Trigger browse-abandonment retargeting ads."
        else:
            label = "Unlikely to Purchase"
            action = "Add to long-term nurturing sequence."

        return PurchasePredictionResponse(
            customer_id=request.customer_id,
            purchase_probability=round(prob, 4),
            predicted_label=label,
            suggested_action=action,
        )

    except Exception as e:
        log.error(f"Purchase prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
