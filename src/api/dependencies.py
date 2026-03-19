"""
FastAPI dependency injection: model loading and registry access.
"""
from typing import Any
from fastapi import HTTPException

from src.api.main import get_model_registry
from src.utils.logger import get_logger

log = get_logger(__name__)


def get_churn_model() -> Any:
    registry = get_model_registry()
    model = registry.get("churn")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Churn model not loaded. Run training pipeline first.",
        )
    return model


def get_purchase_model() -> Any:
    registry = get_model_registry()
    model = registry.get("purchase")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Purchase model not loaded. Run training pipeline first.",
        )
    return model


def get_recommender() -> Any:
    registry = get_model_registry()
    model = registry.get("recommender")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Recommender model not loaded. Run training pipeline first.",
        )
    return model
