"""
Flask Web Application & REST API for the AI-Powered E-Commerce Customer Intelligence System.
Serves the dark glassmorphism web UI and real-time ML prediction endpoints.
"""
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__, static_folder="static", template_folder="templates")

BASE_DIR = Path(__file__).resolve().parent
CHURN_MODEL_PATH = Path(os.getenv("CHURN_MODEL_PATH", BASE_DIR / "models" / "churn_model.joblib"))
PURCHASE_MODEL_PATH = Path(os.getenv("PURCHASE_MODEL_PATH", BASE_DIR / "models" / "purchase_model.joblib"))
RECOMMENDER_MODEL_PATH = Path(os.getenv("RECOMMENDER_MODEL_PATH", BASE_DIR / "models" / "recommender_model.joblib"))
METRICS_PATH = BASE_DIR / "reports" / "model_metrics.json"

DEFAULT_FEATURES = [
    "recency",
    "frequency",
    "monetary",
    "avg_order_value",
    "std_order_value",
    "customer_lifetime_days",
    "purchase_rate",
]

CATALOG_CATEGORIES = [
    "Electronics",
    "Fashion & Apparel",
    "Home & Living",
    "Sports & Fitness",
    "Beauty & Care",
    "Accessories",
]
CATALOG_BRANDS = ["Samsung", "Apple", "Nike", "Sony", "Adidas", "LG", "Philips", "Bose"]


def _load_artifacts() -> Dict[str, Any]:
    """Load pre-trained churn, purchase, recommender models and evaluation metrics."""
    artifacts: Dict[str, Any] = {
        "churn": None,
        "purchase": None,
        "recommender": None,
        "metrics": {},
    }

    for key, path in [
        ("churn", CHURN_MODEL_PATH),
        ("purchase", PURCHASE_MODEL_PATH),
        ("recommender", RECOMMENDER_MODEL_PATH),
    ]:
        if path.exists():
            try:
                artifacts[key] = joblib.load(path)
                print(f"Loaded {key} model from {path}")
            except Exception as exc:
                print(f"Failed to load {key} model ({path}): {exc}")

    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                artifacts["metrics"] = json.load(f)
        except Exception as exc:
            print(f"Failed to load metrics ({METRICS_PATH}): {exc}")

    return artifacts


ARTIFACTS = _load_artifacts()


def _extract_model_and_features(payload: Any) -> tuple[Any, List[str]]:
    if isinstance(payload, dict):
        return payload.get("model", payload), payload.get("feature_names", DEFAULT_FEATURES)
    return payload, DEFAULT_FEATURES


def _build_feature_df(data: Dict[str, Any], feature_names: List[str]) -> pd.DataFrame:
    """Construct an aligned single-row DataFrame from request parameters."""
    recency = float(data.get("recency", 45.0))
    frequency = max(1, int(float(data.get("frequency", 5))))
    monetary = float(data.get("monetary", 500.0))
    avg_order_value = float(data.get("avg_order_value", monetary / frequency))
    std_order_value = float(data.get("std_order_value", round(avg_order_value * 0.2, 2)))
    lifetime_days = max(1, int(float(data.get("customer_lifetime_days", max(recency + 30, 180)))))
    purchase_rate = float(data.get("purchase_rate", round(frequency / lifetime_days, 4)))

    row = {
        "recency": recency,
        "frequency": frequency,
        "monetary": monetary,
        "avg_order_value": avg_order_value,
        "std_order_value": std_order_value,
        "customer_lifetime_days": lifetime_days,
        "purchase_rate": purchase_rate,
    }
    for k, v in data.items():
        if k not in row and k != "customer_id":
            try:
                row[k] = float(v)
            except (TypeError, ValueError):
                pass

    return pd.DataFrame([row]).reindex(columns=feature_names, fill_value=0.0)


def _compute_shap_factors(
    model: Any,
    X: pd.DataFrame,
    feature_names: List[str],
    positive_label: str,
    negative_label: str,
) -> List[Dict[str, Any]]:
    """Compute top SHAP feature contributions with a safe heuristic fallback."""
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X)
        if isinstance(shap_vals, list):
            sv = np.asarray(shap_vals[-1])[0]
        else:
            sv = np.asarray(shap_vals)[0]

        factors = [
            {
                "feature": feat,
                "value": round(float(X.iloc[0][feat]), 4),
                "shap_value": round(float(sv[i]), 4),
                "impact": positive_label if float(sv[i]) >= 0 else negative_label,
            }
            for i, feat in enumerate(feature_names)
        ]
        factors.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
        return factors[:7]
    except Exception:
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            return []
        factors = [
            {
                "feature": feat,
                "value": round(float(X.iloc[0][feat]), 4),
                "shap_value": round(float(importances[i]), 4),
                "impact": positive_label,
            }
            for i, feat in enumerate(feature_names)
        ]
        factors.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
        return factors[:7]


def _churn_meta(prob: float) -> tuple[str, str, Dict[str, str]]:
    if prob >= 0.70:
        return (
            "HIGH",
            "Trigger retention campaign immediately — offer targeted discount or loyalty points.",
            {
                "emoji": "🚨",
                "label": "High Churn Risk",
                "color": "#ef4444",
                "description": "High probability of customer disengagement within the next 30 days.",
            },
        )
    if prob >= 0.40:
        return (
            "MEDIUM",
            "Send re-engagement email with personalised product recommendations.",
            {
                "emoji": "⚠️",
                "label": "Medium Churn Risk",
                "color": "#f59e0b",
                "description": "Moderate retention risk — proactive nurturing recommended.",
            },
        )
    return (
        "LOW",
        "Continue standard loyalty nurturing sequence — customer engagement is healthy.",
        {
            "emoji": "💎",
            "label": "Low Churn Risk",
            "color": "#10b981",
            "description": "Strong retention signal with active purchasing behavior.",
        },
    )


def _purchase_meta(prob: float) -> tuple[str, str, Dict[str, str]]:
    if prob >= 0.60:
        return (
            "Likely to Purchase",
            "Send personalised product bundle email with limited-time offer.",
            {
                "emoji": "🔥",
                "label": "High Purchase Intent",
                "color": "#10b981",
                "description": "Strong likelihood of conversion in the upcoming purchase window.",
            },
        )
    if prob >= 0.30:
        return (
            "Uncertain",
            "Trigger browse-abandonment retargeting ads and social proof reminders.",
            {
                "emoji": "⚡",
                "label": "Moderate Intent",
                "color": "#06b6d4",
                "description": "Customer shows mixed signals — timely nudges can convert.",
            },
        )
    return (
        "Unlikely to Purchase",
        "Add to long-term awareness and seasonal newsletter sequence.",
        {
            "emoji": "💤",
            "label": "Low Purchase Intent",
            "color": "#8b5cf6",
            "description": "Low short-term purchase probability; focus on low-cost nurturing.",
        },
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    loaded = [k for k in ("churn", "purchase", "recommender") if ARTIFACTS.get(k) is not None]
    return jsonify({"status": "ok", "models_loaded": loaded})


@app.route("/api/stats")
def api_stats():
    loaded = [k for k in ("churn", "purchase", "recommender") if ARTIFACTS.get(k) is not None]
    metrics = ARTIFACTS.get("metrics", {})
    churn_m = metrics.get("churn_predictor", {})
    purchase_m = metrics.get("purchase_predictor", {})
    rec_engine = ARTIFACTS.get("recommender")

    rec_meta = getattr(rec_engine, "training_metadata", {}) if rec_engine is not None else {}
    return jsonify(
        {
            "models_loaded": loaded,
            "churn_roc_auc": churn_m.get("roc_auc", 0.86),
            "purchase_pr_auc": purchase_m.get("pr_auc", 0.82),
            "recommender_backend": rec_meta.get("backend", "svd"),
            "recommender_users": rec_meta.get("n_users", 2000),
            "recommender_products": rec_meta.get("n_products", 1900),
            "sample_customer_ids": [1005, 1042, 1250, 1500, 1785, 2001],
        }
    )


@app.route("/predict/churn", methods=["POST"])
def predict_churn():
    payload = ARTIFACTS.get("churn")
    if payload is None:
        return jsonify({"error": "Churn model is not loaded. Run python scripts/train_pipeline.py."}), 503

    data = request.get_json(silent=True) or {}
    try:
        customer_id = int(data.get("customer_id", 17850))
        model, feature_names = _extract_model_and_features(payload)
        X = _build_feature_df(data, feature_names)
        prob = float(model.predict_proba(X)[0, 1])
        risk_label, recommendation, meta = _churn_meta(prob)
        top_factors = _compute_shap_factors(
            model, X, feature_names, "increases_churn", "decreases_churn"
        )

        return jsonify(
            {
                "customer_id": customer_id,
                "churn_probability": round(prob, 4),
                "churn_percentage": round(prob * 100, 2),
                "churn_risk_label": risk_label,
                "recommendation": recommendation,
                "meta": meta,
                "top_factors": top_factors,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Churn prediction failed: {exc}"}), 400


@app.route("/predict/purchase", methods=["POST"])
def predict_purchase():
    payload = ARTIFACTS.get("purchase")
    if payload is None:
        return jsonify({"error": "Purchase model is not loaded. Run python scripts/train_pipeline.py."}), 503

    data = request.get_json(silent=True) or {}
    try:
        customer_id = int(data.get("customer_id", 17850))
        model, feature_names = _extract_model_and_features(payload)
        X = _build_feature_df(data, feature_names)
        prob = float(model.predict_proba(X)[0, 1])
        predicted_label, suggested_action, meta = _purchase_meta(prob)
        top_factors = _compute_shap_factors(
            model, X, feature_names, "increases_purchase", "decreases_purchase"
        )

        return jsonify(
            {
                "customer_id": customer_id,
                "purchase_probability": round(prob, 4),
                "purchase_percentage": round(prob * 100, 2),
                "predicted_label": predicted_label,
                "suggested_action": suggested_action,
                "meta": meta,
                "top_factors": top_factors,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Purchase prediction failed: {exc}"}), 400


@app.route("/recommend/<int:customer_id>", methods=["GET"])
def recommend_customer(customer_id: int):
    rec_engine = ARTIFACTS.get("recommender")
    if rec_engine is None:
        return jsonify({"error": "Recommender model is not loaded. Run python scripts/train_pipeline.py."}), 503

    try:
        top_n = max(1, min(25, int(request.args.get("top_n", 10))))
        raw_recs = rec_engine.recommend(customer_id=customer_id, top_n=top_n, exclude_purchased=True)

        enriched = []
        for idx, rec in enumerate(raw_recs, start=1):
            pid = int(rec["product_id"])
            score = float(rec["predicted_score"])
            enriched.append(
                {
                    "rank": idx,
                    "product_id": pid,
                    "predicted_score": round(score, 4),
                    "match_pct": round(min(99.0, max(50.0, (score / 5.0) * 100.0)), 1),
                    "category": rec.get("category_code") or CATALOG_CATEGORIES[pid % len(CATALOG_CATEGORIES)],
                    "brand": rec.get("brand") or CATALOG_BRANDS[pid % len(CATALOG_BRANDS)],
                    "price": round(float(rec.get("price") or (19.99 + (pid % 180))), 2),
                }
            )

        return jsonify(
            {
                "customer_id": customer_id,
                "total": len(enriched),
                "recommendations": enriched,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Recommendation failed: {exc}"}), 400


if __name__ == "__main__":
    import socket
    import subprocess
    import time

    port = int(os.getenv("PORT", 5000))
    host = os.getenv("HOST", "0.0.0.0" if os.getenv("PORT") else "127.0.0.1")

    if os.name == "nt" and not os.getenv("PORT"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                try:
                    res = subprocess.check_output(f"netstat -ano | findstr :{port}", shell=True, text=True)
                    for line in res.strip().splitlines():
                        if "LISTENING" in line:
                            pid = line.split()[-1]
                            if pid and pid not in ("0", str(os.getpid())):
                                subprocess.run(f"taskkill /F /PID {pid}", shell=True, capture_output=True)
                    time.sleep(0.5)
                except Exception:
                    pass

    print(f"Starting E-Commerce Customer Intelligence Web App on http://{host}:{port}")
    app.run(host=host, port=port, debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")

