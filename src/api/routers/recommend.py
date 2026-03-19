"""
Recommendations router: product recommendation endpoint.
"""
from typing import Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.schemas import RecommendationResponse, ProductRecommendation
from src.api.dependencies import get_recommender
from src.utils.logger import get_logger

log = get_logger(__name__)
router = APIRouter()


@router.get(
    "/{customer_id}",
    response_model=RecommendationResponse,
    summary="Get product recommendations for a customer",
    description=(
        "Returns top-N product recommendations for a given customer "
        "using collaborative filtering (SVD). Already-purchased items are excluded by default."
    ),
)
async def get_recommendations(
    customer_id: int,
    top_n: int = Query(default=10, ge=1, le=50, description="Number of recommendations"),
    exclude_purchased: bool = Query(default=True, description="Exclude already-purchased items"),
    recommender: Any = Depends(get_recommender),
) -> RecommendationResponse:
    """Get top-N product recommendations for a customer."""
    try:
        raw_recs = recommender.recommend(
            customer_id=customer_id,
            top_n=top_n,
            exclude_purchased=exclude_purchased,
        )

        recommendations = [
            ProductRecommendation(
                product_id=rec["product_id"],
                predicted_score=rec["predicted_score"],
                category=rec.get("category_code"),
                brand=rec.get("brand"),
                price=rec.get("price"),
            )
            for rec in raw_recs
        ]

        log.info(
            f"Recommendations | customer={customer_id} | "
            f"returned={len(recommendations)} items"
        )

        return RecommendationResponse(
            customer_id=customer_id,
            recommendations=recommendations,
        )

    except Exception as e:
        log.error(f"Recommendation error for customer {customer_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
