"""
Pydantic schemas for request/response validation in the FastAPI application.
"""
from __future__ import annotations
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator


# ── Shared ─────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = Field(..., example="ok")
    version: str = Field(..., example="1.0.0")
    environment: str = Field(..., example="production")


# ── Churn Prediction ───────────────────────────────────────────────────────────

class ChurnPredictionRequest(BaseModel):
    """Input features for churn prediction."""
    customer_id: int = Field(..., example=17850, description="Unique customer identifier")
    recency: float = Field(..., ge=0, example=45.0, description="Days since last purchase")
    frequency: int = Field(..., ge=1, example=12, description="Total number of orders")
    monetary: float = Field(..., ge=0, example=1250.50, description="Total spend (GBP/USD)")
    avg_order_value: float = Field(..., ge=0, example=104.21)
    customer_lifetime_days: int = Field(..., ge=0, example=365)
    purchase_rate: float = Field(..., ge=0, example=0.033)
    n_unique_categories: int = Field(default=3, ge=0, example=3)
    n_unique_brands: int = Field(default=5, ge=0, example=5)
    view_to_purchase_rate: float = Field(default=0.05, ge=0, le=1, example=0.05)
    avg_session_duration_min: float = Field(default=8.5, ge=0, example=8.5)
    weekend_activity_ratio: float = Field(default=0.3, ge=0, le=1, example=0.3)

    class Config:
        json_schema_extra = {
            "example": {
                "customer_id": 17850,
                "recency": 45.0,
                "frequency": 12,
                "monetary": 1250.50,
                "avg_order_value": 104.21,
                "customer_lifetime_days": 365,
                "purchase_rate": 0.033,
                "n_unique_categories": 3,
                "n_unique_brands": 5,
                "view_to_purchase_rate": 0.05,
                "avg_session_duration_min": 8.5,
                "weekend_activity_ratio": 0.3,
            }
        }


class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    impact: str  # 'increases_churn' | 'decreases_churn'


class ChurnPredictionResponse(BaseModel):
    customer_id: int
    churn_probability: float = Field(..., ge=0, le=1, example=0.73)
    churn_risk_label: str = Field(..., example="HIGH")
    recommendation: str = Field(..., example="Trigger retention campaign immediately")
    top_factors: List[FeatureContribution] = []
    model_version: str = "1.0.0"


# ── Purchase Probability ───────────────────────────────────────────────────────

class PurchasePredictionRequest(BaseModel):
    """Input features for purchase probability prediction."""
    customer_id: int = Field(..., example=17850)
    recency: float = Field(..., ge=0, example=7.0)
    frequency: int = Field(..., ge=1, example=12)
    monetary: float = Field(..., ge=0, example=1250.50)
    rfm_score: int = Field(..., ge=3, le=15, example=12)
    n_unique_products: int = Field(default=20, ge=0)
    avg_price: float = Field(default=50.0, ge=0)
    event_view: int = Field(default=100, ge=0)
    event_cart: int = Field(default=20, ge=0)
    peak_hour: int = Field(default=14, ge=0, le=23)
    is_weekend: int = Field(default=0, ge=0, le=1)


class PurchasePredictionResponse(BaseModel):
    customer_id: int
    purchase_probability: float = Field(..., ge=0, le=1, example=0.82)
    predicted_label: str = Field(..., example="Likely to Purchase")
    suggested_action: str = Field(..., example="Send personalized product email")
    model_version: str = "1.0.0"


# ── Batch Prediction ───────────────────────────────────────────────────────────

class BatchChurnRequest(BaseModel):
    customers: List[ChurnPredictionRequest] = Field(
        ..., min_length=1, max_length=1000
    )


class BatchChurnResponse(BaseModel):
    results: List[ChurnPredictionResponse]
    total: int
    high_risk_count: int
    processing_time_ms: float


# ── Recommendations ────────────────────────────────────────────────────────────

class ProductRecommendation(BaseModel):
    product_id: int
    predicted_score: float
    category: Optional[str] = None
    brand: Optional[str] = None
    price: Optional[float] = None


class RecommendationResponse(BaseModel):
    customer_id: int
    recommendations: List[ProductRecommendation]
    algorithm: str = "SVD Collaborative Filtering"
    model_version: str = "1.0.0"
