# Changelog

All notable changes to the E-Commerce Customer Intelligence System are documented here.

This project follows [Semantic Versioning](https://semver.org/) and [Keep a Changelog](https://keepachangelog.com/).

---

## [1.0.0] — 2026-03-15

### 🎉 Initial Release

### Added
- **Data Pipeline**
  - Kaggle E-Commerce Behavior dataset loader (2019-Oct/Nov)
  - UCI Online Retail II dataset loader
  - `DataPreprocessor`: cleaning, outlier removal (IQR), encoding
  - `FeatureEngineer`: RFM scoring, behavioral features, session analysis, churn labels

- **ML Models**
  - `ChurnPredictor`: XGBoost + SMOTE + SHAP + Optuna hyperparameter tuning
  - `PurchasePredictor`: LightGBM + Optuna + early stopping
  - `RecommenderEngine`: SVD collaborative filtering (Surprise)
  - `ModelEvaluator`: ROC/PR curves, confusion matrix, feature importance plots
  - Business metrics: revenue impact, ROI of retention campaigns

- **API (FastAPI)**
  - `POST /predict/churn` — single customer churn prediction + SHAP explanation
  - `POST /predict/churn/batch` — batch prediction (up to 1,000 customers)
  - `POST /predict/purchase` — purchase probability with action recommendation
  - `GET /recommend/{customer_id}` — top-N product recommendations
  - `GET /health` + `GET /ready` — health and readiness probes

- **Dashboard (Streamlit)**
  - Business Overview: KPIs, segment distribution, RFM scatter, churn histogram
  - Churn Analysis: risk breakdown, SHAP importance, gauge chart, high-risk list with CSV export
  - Recommendations: personalized product list, confidence scoring, category overlap

- **Infrastructure**
  - Multi-stage Dockerfile + Docker Compose (API + Dashboard + PostgreSQL)
  - Terraform: VPC, ECS Fargate, ECR, ALB, S3, RDS, IAM, CloudWatch, Secrets Manager, Auto Scaling
  - GitHub Actions: CI (lint+test+coverage on Python 3.10/3.11) + CD (ECR build+push+ECS deploy)
  - `scripts/deploy.sh` — one-command AWS deployment

- **Testing**
  - Unit tests for `DataPreprocessor`, `FeatureEngineer`, `ChurnPredictor`, `PurchasePredictor`, `RecommenderEngine`
  - Pytest fixtures with synthetic data

- **Developer Experience**
  - `Makefile` with 20+ commands (setup, train, test, api, dashboard, deploy)
  - `pyproject.toml` with Black, isort, Ruff, mypy, pytest config
  - `.env.example` with all required environment variables
  - Structured JSON logging (Loguru) — CloudWatch compatible

---

## Upcoming

- [ ] MLflow experiment tracking integration
- [ ] Data drift detection with Evidently AI
- [ ] A/B testing framework for model comparison
- [ ] Real-time streaming with Kafka
- [ ] Power BI embedded dashboard connector
