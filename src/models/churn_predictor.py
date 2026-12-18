"""
Churn Predictor: XGBoost classifier with SHAP explanations.

Predicts the probability that a customer will churn (stop purchasing)
within the next N days. Uses Optuna for hyperparameter optimization.
"""
from __future__ import annotations
import time
from typing import Optional, Dict, Any, Tuple
import numpy as np
import pandas as pd
import shap
import optuna
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

from src.models.base_model import BaseModel
from src.utils.logger import get_logger
from src.utils.metrics import classification_metrics, business_churn_metrics

log = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class ChurnPredictor(BaseModel):
    """
    XGBoost-based churn predictor with SHAP explainability.

    Features:
        - SMOTE class balancing for imbalanced churn data
        - Optuna hyperparameter optimization
        - SHAP values for individual prediction explanation
        - Business metrics (revenue impact)

    Example:
        >>> predictor = ChurnPredictor()
        >>> predictor.train(X_train, y_train)
        >>> churn_prob = predictor.predict_proba(X_new)[:, 1]
        >>> shap_explanation = predictor.explain(X_new.iloc[[0]])
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        use_smote: bool = True,
        optimize: bool = False,
        n_trials: int = 50,
    ):
        super().__init__(model_name="churn_predictor")
        self.use_smote = use_smote
        self.optimize = optimize
        self.n_trials = n_trials
        self.shap_explainer: Optional[shap.TreeExplainer] = None
        self.best_params: Dict[str, Any] = {}
        self.cv_scores: list[float] = []

        # Default hyperparameters
        self.default_params = {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 3,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "eval_metric": "auc",
            "use_label_encoder": False,
            "random_state": 42,
            "n_jobs": -1,
        }

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "ChurnPredictor":
        """
        Train the XGBoost churn predictor.

        Args:
            X: Feature DataFrame.
            y: Binary churn labels (1=churned, 0=active).
            X_val: Optional validation set for early stopping.
            y_val: Validation labels.

        Returns:
            self (for method chaining)
        """
        start_time = time.time()
        log.info(f"Training ChurnPredictor | Samples: {len(X):,} | Churn rate: {y.mean():.2%}")

        # Handle class imbalance with SMOTE
        X_train, y_train = X.copy(), y.copy()
        if self.use_smote and y.mean() < 0.3:
            log.info("Applying SMOTE for class imbalance...")
            smote = SMOTE(random_state=42)
            X_train, y_train = smote.fit_resample(X, y)
            log.info(f"After SMOTE: {len(X_train):,} samples | Churn rate: {y_train.mean():.2%}")

        # Hyperparameter optimization
        params = self.default_params.copy()
        if self.optimize:
            log.info(f"Running Optuna optimization ({self.n_trials} trials)...")
            params = self._optimize_hyperparameters(X_train, y_train)
            self.best_params = params

        # Train final model
        model_params = {k: v for k, v in params.items() if k not in ["eval_metric", "use_label_encoder"]}
        self.model = XGBClassifier(**model_params, eval_metric="auc")

        if X_val is not None:
            self.model.set_params(early_stopping_rounds=50)
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=100,
            )
        else:
            self.model.fit(X_train, y_train)

        # Build SHAP explainer
        log.info("Building SHAP TreeExplainer...")
        self.shap_explainer = shap.TreeExplainer(self.model)
        self._is_trained = True

        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        self.cv_scores = cross_val_score(
            XGBClassifier(**model_params), X, y, cv=cv, scoring="roc_auc", n_jobs=1
        ).tolist()
        log.info(
            f"CV ROC-AUC: {np.mean(self.cv_scores):.4f} ± {np.std(self.cv_scores):.4f}"
        )

        train_time = time.time() - start_time
        self._record_training_metadata(X, y, train_time)
        self.training_metadata["cv_roc_auc_mean"] = round(np.mean(self.cv_scores), 4)
        self.training_metadata["cv_roc_auc_std"] = round(np.std(self.cv_scores), 4)

        log.info(f"ChurnPredictor training complete in {train_time:.1f}s")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._check_trained()
        return self.model.predict(X[self.feature_names])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check_trained()
        return self.model.predict_proba(X[self.feature_names])

    def explain(
        self,
        X: pd.DataFrame,
        max_display: int = 15,
    ) -> Dict[str, Any]:
        """
        Get SHAP explanation for prediction(s).

        Args:
            X: Input DataFrame (one or more rows).
            max_display: Max features to include in explanation.

        Returns:
            Dict with shap_values, base_value, feature_names, and top_features.
        """
        self._check_trained()
        if self.shap_explainer is None:
            raise RuntimeError("SHAP explainer not initialized.")

        X_input = X[self.feature_names]
        shap_values = self.shap_explainer.shap_values(X_input)
        base_value = float(self.shap_explainer.expected_value)

        # For single prediction, return ranked feature contributions
        if len(X_input) == 1:
            sv = shap_values[0] if isinstance(shap_values, list) else shap_values[0]
            feature_contributions = [
                {
                    "feature": feat,
                    "value": float(X_input.iloc[0][feat]),
                    "shap_value": float(sv[i]),
                    "impact": "increases_churn" if sv[i] > 0 else "decreases_churn",
                }
                for i, feat in enumerate(self.feature_names)
            ]
            feature_contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
            return {
                "base_value": base_value,
                "prediction": float(self.predict_proba(X)[0, 1]),
                "top_features": feature_contributions[:max_display],
            }
        return {"shap_values": shap_values, "base_value": base_value}

    def _optimize_hyperparameters(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, Any]:
        """Run Optuna trial to find best XGBoost hyperparameters."""
        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "random_state": 42, "n_jobs": -1,
            }
            model = XGBClassifier(**params, eval_metric="auc")
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
            return scores.mean()

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.n_trials)
        log.info(f"Best ROC-AUC: {study.best_value:.4f} | Params: {study.best_params}")
        return {**study.best_params, "random_state": 42, "n_jobs": -1, "eval_metric": "auc"}
