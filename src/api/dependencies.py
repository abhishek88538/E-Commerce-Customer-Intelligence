"""
FastAPI dependency injection: model loading and registry access.
"""
from typing import Any
from fastapi import HTTPException

from src.utils.logger import get_logger

log = get_logger(__name__)

_model_registry: dict = {}


def get_model_registry() -> dict:
    return _model_registry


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
