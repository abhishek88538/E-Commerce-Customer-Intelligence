"""
FastAPI application factory for the E-Commerce Customer Intelligence API.
"""
import os
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routers import health, predict, recommend
from src.api.middleware import RequestIDMiddleware, TimingMiddleware
from src.utils.logger import get_logger
from src.utils.helpers import load_config

log = get_logger(__name__)

# ── Model Registry  (loaded once at startup) ───────────────────────────────────
_model_registry: dict = {}


def get_model_registry() -> dict:
    return _model_registry


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """Load ML models at startup, release at shutdown."""
    log.info("🚀 Starting E-Commerce Intelligence API...")

    import joblib
    from pathlib import Path

    model_paths = {
        "churn": os.getenv("CHURN_MODEL_PATH", "models/churn_model.joblib"),
        "purchase": os.getenv("PURCHASE_MODEL_PATH", "models/purchase_model.joblib"),
        "recommender": os.getenv("RECOMMENDER_MODEL_PATH", "models/recommender_model.joblib"),
    }

    for name, path in model_paths.items():
        if Path(path).exists():
            try:
                _model_registry[name] = joblib.load(path)
                log.info(f"✅ Loaded model: {name} from {path}")
            except Exception as e:
                log.error(f"❌ Failed to load model '{name}': {e}")
        else:
            log.warning(f"⚠️  Model not found: {path} — using mock mode")

    yield  # Application runs here

    log.info("🛑 Shutting down API...")
    _model_registry.clear()


def create_app() -> FastAPI:
    """Application factory — creates and configures the FastAPI app."""
    config = load_config()
    api_cfg = config.get("api", {})

    app = FastAPI(
        title=api_cfg.get("title", "E-Commerce Customer Intelligence API"),
        description=api_cfg.get(
            "description",
            "REST API for churn prediction, purchase probability, and product recommendations.",
        ),
        version=api_cfg.get("version", "1.0.0"),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── Middleware ─────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=api_cfg.get("cors_origins", ["*"]),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(TimingMiddleware)

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(health.router, tags=["Health"])
    app.include_router(predict.router, prefix="/predict", tags=["Predictions"])
    app.include_router(recommend.router, prefix="/recommend", tags=["Recommendations"])

    # ── Global Exception Handler ───────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        log.error(f"Unhandled exception: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "detail": str(exc) if os.getenv("APP_ENV") != "production" else "Contact support",
            },
        )

    return app


# ── Entry Point ────────────────────────────────────────────────────────────────
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=os.getenv("APP_ENV") == "development",
        workers=int(os.getenv("API_WORKERS", 1)),
    )
