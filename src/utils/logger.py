"""
Structured logger using Loguru for the E-Commerce Intelligence System.
Supports JSON logging in production and colored console logging in development.
"""
import sys
import os
from loguru import logger
from typing import Optional


def get_logger(name: Optional[str] = None) -> "logger":
    """
    Get a configured Loguru logger instance.

    Args:
        name: Optional logger name for contextual logging.

    Returns:
        Configured logger instance.

    Example:
        >>> log = get_logger(__name__)
        >>> log.info("Model training started", model="churn_predictor")
    """
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    app_env = os.getenv("APP_ENV", "development")

    # Remove default handler
    logger.remove()

    if app_env == "production":
        # JSON structured logging for production (CloudWatch compatible)
        logger.add(
            sys.stdout,
            level=log_level,
            format=(
                '{{"timestamp": "{time:YYYY-MM-DDTHH:mm:ss.SSSZ}", '
                '"level": "{level}", '
                '"logger": "{extra[name]}", '
                '"message": "{message}", '
                '"extra": {extra}}}'
            ),
            serialize=True,
        )
        # Also write to file when filesystem is writable
        try:
            os.makedirs("logs", exist_ok=True)
            logger.add(
                "logs/app_{time:YYYY-MM-DD}.log",
                level=log_level,
                rotation="00:00",
                retention="30 days",
                compression="zip",
                serialize=True,
            )
        except OSError:
            pass
    else:
        # Colored, human-readable for development
        logger.add(
            sys.stdout,
            level=log_level,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{extra[name]}</cyan> | "
                "<level>{message}</level>"
            ),
            colorize=True,
        )

    return logger.bind(name=name or "ecommerce")


# Module-level default logger
log = get_logger("ecommerce")
