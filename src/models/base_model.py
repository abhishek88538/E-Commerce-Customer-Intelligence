"""
Abstract base model that all ML models inherit from.
Enforces a consistent train / predict / save / load interface.
"""
from __future__ import annotations
import abc
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.helpers import upload_to_s3

log = get_logger(__name__)


class BaseModel(abc.ABC):
    """
    Abstract base class for all ML models in the system.

    Subclasses must implement:
        - train(X, y) -> self
        - predict(X) -> np.ndarray
        - predict_proba(X) -> np.ndarray
    """

    def __init__(self, model_name: str, version: str = "1.0.0"):
        self.model_name = model_name
        self.version = version
        self.model: Any = None
        self.feature_names: list[str] = []
        self.training_metadata: Dict[str, Any] = {}
        self._is_trained = False

    @abc.abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series) -> "BaseModel":
        """Train the model."""
        ...

    @abc.abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return binary predictions."""
        ...

    @abc.abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability estimates."""
        ...

    def _check_trained(self) -> None:
        if not self._is_trained:
            raise RuntimeError(
                f"Model '{self.model_name}' is not trained. Call train() first."
            )

    def save(self, path: str, upload_s3: bool = True) -> str:
        """
        Serialize model to disk with joblib.

        Args:
            path: Local path to save the model.
            upload_s3: Whether to also upload to S3.

        Returns:
            Absolute path to saved model file.
        """
        self._check_trained()
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model": self.model,
            "model_name": self.model_name,
            "version": self.version,
            "feature_names": self.feature_names,
            "training_metadata": self.training_metadata,
        }
        joblib.dump(payload, save_path, compress=3)
        log.info(f"Model saved: {save_path} ({save_path.stat().st_size / 1024:.1f} KB)")

        if upload_s3:
            upload_to_s3(save_path, f"models/{save_path.name}")

        return str(save_path)

    @classmethod
    def load(cls, path: str) -> "BaseModel":
        """Load a serialized model from disk."""
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        payload = joblib.load(load_path)
        instance = cls.__new__(cls)
        instance.model = payload["model"]
        instance.model_name = payload["model_name"]
        instance.version = payload["version"]
        instance.feature_names = payload["feature_names"]
        instance.training_metadata = payload["training_metadata"]
        instance._is_trained = True
        log.info(f"Model loaded: {path} (v{instance.version})")
        return instance

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Return feature importances if the underlying model supports it."""
        self._check_trained()
        if not hasattr(self.model, "feature_importances_"):
            raise NotImplementedError(
                f"Model '{self.model_name}' does not support feature_importances_"
            )
        importance_df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False).head(top_n)
        return importance_df

    def _record_training_metadata(
        self, X: pd.DataFrame, y: pd.Series, train_time: float
    ) -> None:
        """Record training metadata for lineage tracking."""
        self.training_metadata = {
            "n_samples": len(X),
            "n_features": X.shape[1],
            "n_positive": int(y.sum()),
            "class_balance": round(float(y.mean()), 4),
            "train_time_seconds": round(train_time, 2),
            "feature_names": list(X.columns),
        }
        self.feature_names = list(X.columns)
