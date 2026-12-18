"""
Purchase Probability Predictor: LightGBM classifier.

Predicts the probability that a customer will make a purchase
within the next prediction window (configurable).
"""
from __future__ import annotations
import time
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
import shap
import optuna
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.models.base_model import BaseModel
from src.utils.logger import get_logger

log = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class PurchasePredictor(BaseModel):
    """
    LightGBM-based purchase probability predictor.

    Predicts likelihood of a customer making a purchase in the next
    N days based on behavioral, RFM, and temporal features.

    Example:
        >>> predictor = PurchasePredictor()
        >>> predictor.train(X_train, y_train)
        >>> purchase_prob = predictor.predict_proba(X_new)[:, 1]
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        optimize: bool = False,
        n_trials: int = 50,
    ):
        super().__init__(model_name="purchase_predictor")
        self.optimize = optimize
        self.n_trials = n_trials
        self.shap_explainer: Optional[shap.TreeExplainer] = None

        self.default_params = {
            "n_estimators": 500,
            "max_depth": 8,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_samples": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "PurchasePredictor":
        """
        Train LightGBM purchase predictor.

        Args:
            X: Feature DataFrame.
            y: Binary purchase labels (1=will purchase, 0=will not).
            X_val: Validation features for early stopping.
            y_val: Validation labels.

        Returns:
            self
        """
        start_time = time.time()
        log.info(
            f"Training PurchasePredictor | "
            f"Samples: {len(X):,} | Purchase rate: {y.mean():.2%}"
        )

        params = self.default_params.copy()
        if self.optimize:
            params = self._optimize_hyperparameters(X, y)

        self.model = LGBMClassifier(**params)

        if X_val is not None:
            self.model.fit(
                X, y,
                eval_set=[(X_val, y_val)],
                callbacks=[early_stopping(50), log_evaluation(100)],
            )
        else:
            self.model.fit(X, y)

        # SHAP
        self.shap_explainer = shap.TreeExplainer(self.model)
        self._is_trained = True

        # CV scoring
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_model = LGBMClassifier(**{**params, "verbose": -1})
        self.cv_scores = cross_val_score(
            cv_model, X, y, cv=cv, scoring="average_precision", n_jobs=1
        ).tolist()

        train_time = time.time() - start_time
        self._record_training_metadata(X, y, train_time)
        self.training_metadata["cv_pr_auc_mean"] = round(np.mean(self.cv_scores), 4)

        log.info(
            f"PurchasePredictor trained in {train_time:.1f}s | "
            f"CV PR-AUC: {np.mean(self.cv_scores):.4f} ± {np.std(self.cv_scores):.4f}"
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._check_trained()
        return self.model.predict(X[self.feature_names])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check_trained()
        return self.model.predict_proba(X[self.feature_names])

    def _optimize_hyperparameters(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, Any]:
        """Optuna study for LightGBM hyperparameter search."""
        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 255),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "class_weight": "balanced",
                "random_state": 42, "n_jobs": -1, "verbose": -1,
            }
            model = LGBMClassifier(**params)
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            scores = cross_val_score(
                model, X, y, cv=cv, scoring="average_precision", n_jobs=1
            )
            return scores.mean()

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.n_trials)
        log.info(f"Best PR-AUC: {study.best_value:.4f}")
        return {**study.best_params, "class_weight": "balanced",
                "random_state": 42, "n_jobs": -1, "verbose": -1}
