"""
Unit tests for ML model classes (churn and purchase predictors).
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
from sklearn.datasets import make_classification


def make_binary_dataset(n=200, n_features=10):
    X, y = make_classification(
        n_samples=n, n_features=n_features, n_informative=6,
        n_redundant=2, random_state=42, weights=[0.65, 0.35]
    )
    X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(n_features)])
    y = pd.Series(y, name="target")
    return X, y


class TestChurnPredictor:
    def test_train_returns_self(self):
        from src.models.churn_predictor import ChurnPredictor
        X, y = make_binary_dataset()
        model = ChurnPredictor(use_smote=False, optimize=False)
        result = model.train(X, y)
        assert result is model

    def test_predict_proba_shape(self):
        from src.models.churn_predictor import ChurnPredictor
        X, y = make_binary_dataset()
        model = ChurnPredictor(use_smote=False, optimize=False)
        model.train(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_predict_binary_output(self):
        from src.models.churn_predictor import ChurnPredictor
        X, y = make_binary_dataset()
        model = ChurnPredictor(use_smote=False, optimize=False)
        model.train(X, y)
        preds = model.predict(X)
        assert set(preds).issubset({0, 1})

    def test_not_trained_raises(self):
        from src.models.churn_predictor import ChurnPredictor
        model = ChurnPredictor()
        X, _ = make_binary_dataset()
        with pytest.raises(RuntimeError, match="not trained"):
            model.predict(X)

    def test_feature_importance_returns_df(self):
        from src.models.churn_predictor import ChurnPredictor
        X, y = make_binary_dataset()
        model = ChurnPredictor(use_smote=False, optimize=False)
        model.train(X, y)
        fi = model.get_feature_importance()
        assert isinstance(fi, pd.DataFrame)
        assert set(fi.columns) == {"feature", "importance"}
        assert len(fi) <= 20

    def test_save_and_load(self, tmp_path):
        from src.models.churn_predictor import ChurnPredictor
        X, y = make_binary_dataset()
        model = ChurnPredictor(use_smote=False, optimize=False)
        model.train(X, y)
        path = str(tmp_path / "churn_test.joblib")
        model.save(path, upload_s3=False)
        loaded = ChurnPredictor.load(path)
        np.testing.assert_array_equal(model.predict(X), loaded.predict(X))


class TestPurchasePredictor:
    def test_train_predict_shape(self):
        from src.models.purchase_predictor import PurchasePredictor
        X, y = make_binary_dataset(n=200, n_features=8)
        model = PurchasePredictor(optimize=False)
        model.train(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)

    def test_cv_scores_populated(self):
        from src.models.purchase_predictor import PurchasePredictor
        X, y = make_binary_dataset(n=200)
        model = PurchasePredictor(optimize=False)
        model.train(X, y)
        assert hasattr(model, "cv_scores")
        assert len(model.cv_scores) == 5


class TestRecommenderEngine:
    def _make_purchase_df(self, n=500):
        rng = np.random.default_rng(42)
        return pd.DataFrame({
            "customer_id": rng.integers(100, 120, n),
            "product_id": rng.integers(1000, 1050, n),
            "event_type": "purchase",
            "price": rng.uniform(10, 200, n),
        })

    def test_train_sets_flag(self):
        from src.models.recommender import RecommenderEngine
        df = self._make_purchase_df()
        engine = RecommenderEngine(n_factors=10, n_epochs=5)
        engine.train(df)
        assert engine._is_trained

    def test_recommend_returns_list(self):
        from src.models.recommender import RecommenderEngine
        df = self._make_purchase_df()
        engine = RecommenderEngine(n_factors=10, n_epochs=5)
        engine.train(df)
        recs = engine.recommend(customer_id=105, top_n=5)
        assert isinstance(recs, list)
        assert len(recs) == 5

    def test_recommend_has_product_id(self):
        from src.models.recommender import RecommenderEngine
        df = self._make_purchase_df()
        engine = RecommenderEngine(n_factors=10, n_epochs=5)
        engine.train(df)
        recs = engine.recommend(customer_id=100, top_n=3)
        for rec in recs:
            assert "product_id" in rec
            assert "predicted_score" in rec

    def test_save_and_load(self, tmp_path):
        from src.models.recommender import RecommenderEngine
        df = self._make_purchase_df()
        engine = RecommenderEngine(n_factors=10, n_epochs=5)
        engine.train(df)
        path = str(tmp_path / "rec_test.pkl")
        engine.save(path)
        loaded = RecommenderEngine.load(path)
        recs = loaded.recommend(105, top_n=3)
        assert len(recs) == 3
