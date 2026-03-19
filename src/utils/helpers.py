"""
Helper utilities: config loading, S3 operations, and common helpers.
"""
import os
import io
import json
from pathlib import Path
from typing import Any, Optional, Union
import yaml
import boto3
import joblib
from botocore.exceptions import ClientError, NoCredentialsError

from src.utils.logger import get_logger

log = get_logger(__name__)


# ─── Config ────────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config/config.yaml") -> dict:
    """
    Load YAML configuration file.

    Args:
        config_path: Path to the config YAML file.

    Returns:
        Dictionary containing all configuration values.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    log.info(f"Configuration loaded from {config_path}")
    return config


# ─── S3 Operations ─────────────────────────────────────────────────────────────

def get_s3_client() -> boto3.client:
    """Create and return an S3 client."""
    return boto3.client(
        "s3",
        region_name=os.getenv("AWS_DEFAULT_REGION", "ap-south-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )


def upload_to_s3(
    local_path: Union[str, Path],
    s3_key: str,
    bucket: Optional[str] = None,
) -> bool:
    """
    Upload a file to AWS S3.

    Args:
        local_path: Local file path to upload.
        s3_key: S3 object key (path in bucket).
        bucket: S3 bucket name. Defaults to AWS_S3_BUCKET env var.

    Returns:
        True if successful, False otherwise.
    """
    bucket = bucket or os.getenv("AWS_S3_BUCKET")
    if not bucket:
        log.error("S3 bucket not configured. Set AWS_S3_BUCKET env var.")
        return False

    try:
        s3 = get_s3_client()
        s3.upload_file(str(local_path), bucket, s3_key)
        log.info(f"Uploaded {local_path} → s3://{bucket}/{s3_key}")
        return True
    except (ClientError, NoCredentialsError) as e:
        log.error(f"S3 upload failed: {e}")
        return False


def download_from_s3(
    s3_key: str,
    local_path: Union[str, Path],
    bucket: Optional[str] = None,
) -> bool:
    """
    Download a file from AWS S3.

    Args:
        s3_key: S3 object key to download.
        local_path: Local path to save the file.
        bucket: S3 bucket name.

    Returns:
        True if successful, False otherwise.
    """
    bucket = bucket or os.getenv("AWS_S3_BUCKET")
    if not bucket:
        log.error("S3 bucket not configured.")
        return False

    try:
        s3 = get_s3_client()
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, s3_key, str(local_path))
        log.info(f"Downloaded s3://{bucket}/{s3_key} → {local_path}")
        return True
    except (ClientError, NoCredentialsError) as e:
        log.error(f"S3 download failed: {e}")
        return False


def save_model_to_s3(model: Any, model_name: str, local_dir: str = "models/") -> bool:
    """Save a trained model as joblib and upload to S3."""
    local_path = Path(local_dir) / f"{model_name}.joblib"
    local_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, local_path)
    log.info(f"Model saved locally: {local_path}")
    return upload_to_s3(local_path, f"models/{model_name}.joblib")


def load_model_from_s3(model_name: str, local_dir: str = "models/") -> Any:
    """Download model from S3 and load it."""
    local_path = Path(local_dir) / f"{model_name}.joblib"
    if not local_path.exists():
        download_from_s3(f"models/{model_name}.joblib", local_path)
    return joblib.load(local_path)


# ─── Misc Utilities ────────────────────────────────────────────────────────────

def ensure_dirs(*paths: str) -> None:
    """Create directories if they don't exist."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def load_json(path: Union[str, Path]) -> dict:
    """Load a JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def save_json(data: dict, path: Union[str, Path]) -> None:
    """Save data as JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    log.info(f"JSON saved to {path}")
