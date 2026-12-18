"""
Collaborative Filtering Recommender Engine using SVD (Surprise library).
Recommends top-N products for each customer based on purchase history.
"""
from __future__ import annotations
import time
import pickle
from pathlib import Path
from collections import defaultdict
from typing import Optional, Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

try:
    from surprise import SVD, Dataset, Reader
    _HAS_SURPRISE = True
except ImportError:
    SVD = Dataset = Reader = None
    _HAS_SURPRISE = False

from src.utils.logger import get_logger
from src.utils.metrics import recommender_metrics

log = get_logger(__name__)


class RecommenderEngine:
    """
    Product recommender system using matrix factorization (SVD).

    Uses the Surprise library for collaborative filtering on
    implicit feedback (purchase events treated as explicit ratings).

    Example:
        >>> engine = RecommenderEngine()
        >>> engine.train(purchase_df)
        >>> recs = engine.recommend(customer_id=12345, top_n=10)
    """

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        biased: bool = True,
        random_state: int = 42,
        top_n: int = 10,
        min_ratings: int = 3,
    ):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.biased = biased
        self.random_state = random_state
        self.top_n = top_n
        self.min_ratings = min_ratings

        self.model: Optional[Any] = None
        self.trainset = None
        self._backend: str = "surprise" if _HAS_SURPRISE else "sklearn_svd"
        self._user_index: Dict[Any, int] = {}
        self._item_index: Dict[Any, int] = {}
        self._user_factors: Optional[np.ndarray] = None
        self._item_factors: Optional[np.ndarray] = None
        self._item_means: Dict[Any, float] = {}
        self._global_mean: float = 1.0
        self._is_trained = False
        self.training_metadata: Dict[str, Any] = {}

        # Lookup tables
        self.user_items: Dict[int, set] = defaultdict(set)  # already purchased
        self.all_items: set = set()
        self.product_catalog: pd.DataFrame = pd.DataFrame()

    def _build_ratings_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert purchase transaction data to (user, item, rating) format.

        For implicit feedback, rating = log(1 + purchase_count).
        """
        ratings = (
            df.groupby(["customer_id", "product_id"])
            .size()
            .reset_index(name="purchase_count")
        )
        # Implicit rating: log-scaled frequency
        ratings["rating"] = np.log1p(ratings["purchase_count"])
        # Clip to 1-5 for Surprise
        ratings["rating"] = ratings["rating"].clip(1, 5)
        return ratings[["customer_id", "product_id", "rating"]]

    def train(self, df: pd.DataFrame) -> "RecommenderEngine":
        """
        Train SVD recommender on purchase transaction data.

        Args:
            df: DataFrame with columns [customer_id, product_id, ...].
                Must contain purchase events only.

        Returns:
            self
        """
        start_time = time.time()
        log.info(
            f"Training Recommender | "
            f"Users: {df['customer_id'].nunique():,} | "
            f"Products: {df['product_id'].nunique():,}"
        )

        # Build user-item lookup for filtering already-seen items
        for _, row in df.iterrows():
            self.user_items[row["customer_id"]].add(row["product_id"])
        self.all_items = set(df["product_id"].unique())

        # Build catalog if description available
        catalog_cols = [c for c in ["product_id", "category_code", "brand", "price"] if c in df.columns]
        if catalog_cols:
            self.product_catalog = (
                df[catalog_cols]
                .drop_duplicates("product_id")
                .set_index("product_id")
            )

        # Build ratings matrix
        ratings = self._build_ratings_df(df)

        # Filter users with min ratings
        user_counts = ratings.groupby("customer_id").size()
        active_users = user_counts[user_counts >= self.min_ratings].index
        filtered_ratings = ratings[ratings["customer_id"].isin(active_users)]
        if filtered_ratings.empty:
            filtered_ratings = ratings
        ratings = filtered_ratings

        log.info(
            f"Rating matrix: {len(ratings):,} entries | "
            f"Active users: {len(active_users):,}"
        )

        if _HAS_SURPRISE:
            self._backend = "surprise"
            reader = Reader(rating_scale=(1, 5))
            dataset = Dataset.load_from_df(ratings, reader)
            self.trainset = dataset.build_full_trainset()

            self.model = SVD(
                n_factors=self.n_factors,
                n_epochs=self.n_epochs,
                biased=self.biased,
                random_state=self.random_state,
                verbose=False,
            )
            self.model.fit(self.trainset)
        else:
            self._backend = "sklearn_svd"
            users = ratings["customer_id"].unique().tolist()
            items = ratings["product_id"].unique().tolist()
            self._user_index = {u: idx for idx, u in enumerate(users)}
            self._item_index = {i: idx for idx, i in enumerate(items)}
            self._global_mean = float(ratings["rating"].mean())
            self._item_means = ratings.groupby("product_id")["rating"].mean().to_dict()

            row_idx = ratings["customer_id"].map(self._user_index).to_numpy()
            col_idx = ratings["product_id"].map(self._item_index).to_numpy()
            vals = ratings["rating"].to_numpy(dtype=np.float32)
            mat = csr_matrix((vals, (row_idx, col_idx)), shape=(len(users), len(items)))

            max_components = max(1, min(self.n_factors, min(mat.shape) - 1))
            svd = TruncatedSVD(n_components=max_components, random_state=self.random_state)
            self._user_factors = svd.fit_transform(mat)
            self._item_factors = svd.components_.T
            self.model = svd

        self._is_trained = True

        train_time = time.time() - start_time
        self.training_metadata = {
            "backend": self._backend,
            "n_users": df["customer_id"].nunique(),
            "n_products": df["product_id"].nunique(),
            "n_interactions": len(ratings),
            "n_factors": self.n_factors,
            "n_epochs": self.n_epochs,
            "train_time_seconds": round(train_time, 2),
        }
        log.info(f"Recommender trained ({self._backend}) in {train_time:.1f}s")
        return self

    def recommend(
        self,
        customer_id: int,
        top_n: Optional[int] = None,
        exclude_purchased: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Generate top-N product recommendations for a customer.

        Args:
            customer_id: Customer identifier.
            top_n: Number of recommendations (default: self.top_n).
            exclude_purchased: Filter out already-purchased items.

        Returns:
            List of dicts with product_id, predicted_rating, and catalog info.
        """
        if not self._is_trained:
            raise RuntimeError("Recommender not trained. Call train() first.")

        top_n = top_n or self.top_n

        # Items the user hasn't bought yet
        if exclude_purchased:
            candidate_items = self.all_items - self.user_items.get(customer_id, set())
        else:
            candidate_items = self.all_items

        # Score all candidate items
        if self._backend == "surprise" and _HAS_SURPRISE:
            predictions = [
                (item_id, self.model.predict(customer_id, item_id).est)
                for item_id in candidate_items
            ]
        else:
            user_idx = self._user_index.get(customer_id)
            if user_idx is not None and self._user_factors is not None and self._item_factors is not None:
                user_vec = self._user_factors[user_idx]
                all_scores = self._item_factors @ user_vec
                predictions = [
                    (
                        item_id,
                        float(
                            np.clip(
                                1.0 + 4.0 / (1.0 + np.exp(-float(all_scores[self._item_index[item_id]]) * 6.0)),
                                1.0,
                                5.0,
                            )
                        )
                        if item_id in self._item_index
                        else self._global_mean,
                    )
                    for item_id in candidate_items
                ]
            else:
                predictions = [
                    (item_id, float(self._item_means.get(item_id, self._global_mean)))
                    for item_id in candidate_items
                ]
        predictions.sort(key=lambda x: x[1], reverse=True)

        # Build response with catalog metadata
        results = []
        for item_id, score in predictions[:top_n]:
            rec = {
                "product_id": int(item_id),
                "predicted_score": round(score, 4),
            }
            if not self.product_catalog.empty and item_id in self.product_catalog.index:
                catalog_row = self.product_catalog.loc[item_id]
                rec.update({
                    k: (
                        str(v) if not isinstance(v, (int, float)) else round(float(v), 2)
                    )
                    for k, v in catalog_row.items()
                })
            results.append(rec)

        return results

    def evaluate(self, test_df: pd.DataFrame) -> Dict[str, float]:
        """Evaluate recommendations using Precision@K and NDCG@K."""
        if not self._is_trained:
            raise RuntimeError("Recommender not trained.")

        users = test_df["customer_id"].unique()
        predicted = [
            [r["product_id"] for r in self.recommend(uid, top_n=self.top_n)]
            for uid in users
        ]
        actual = [
            test_df[test_df["customer_id"] == uid]["product_id"].tolist()
            for uid in users
        ]
        metrics = recommender_metrics(predicted, actual, k=self.top_n)
        log.info(f"Recommender metrics: {metrics}")
        return metrics

    def save(self, path: str) -> str:
        """Serialize recommender engine to disk."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(self, f)
        log.info(f"Recommender saved: {save_path}")
        return str(save_path)

    @staticmethod
    def load(path: str) -> "RecommenderEngine":
        """Load recommender from disk."""
        with open(path, "rb") as f:
            engine = pickle.load(f)
        log.info(f"Recommender loaded: {path}")
        return engine
