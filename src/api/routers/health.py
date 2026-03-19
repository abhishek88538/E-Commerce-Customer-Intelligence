"""Health check router."""
import os
from fastapi import APIRouter
from src.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health_check() -> HealthResponse:
    """Returns API health status."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        environment=os.getenv("APP_ENV", "development"),
    )


@router.get("/ready", summary="Readiness probe")
async def readiness() -> dict:
    """Kubernetes/ECS readiness probe."""
    from src.api.main import get_model_registry
    registry = get_model_registry()
    loaded = list(registry.keys())
    return {
        "ready": len(loaded) > 0,
        "models_loaded": loaded,
    }
