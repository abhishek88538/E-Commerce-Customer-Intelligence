# Architecture

## System Overview

The E-Commerce Customer Intelligence System is a three-tier ML platform:

1. **Data Layer** — Ingests raw Kaggle event data and UCI transactions, cleans, and engineers features
2. **ML Layer** — Three specialized models (churn, purchase probability, recommendations)
3. **Serving Layer** — FastAPI REST API + Streamlit dashboard, deployed on AWS ECS Fargate

## Data Flow

```
Kaggle API → data/raw/ → DataPreprocessor → FeatureEngineer → Parquet (S3)
                                                      ↓
                                              Model Training
                                       XGBoost │ LightGBM │ SVD
                                                      ↓
                                         models/ (joblib) → S3
                                                      ↓
                                     FastAPI loads models at startup
                                    POST /predict → JSON response
```

## Model Architecture

### Churn Predictor
- Input: 12 engineered features (RFM + behavioral + temporal)
- Algorithm: XGBoost (gradient boosted trees)
- Class balancing: SMOTE oversampling
- Explainability: SHAP TreeExplainer (per-prediction feature attributions)
- Output: Binary class + probability score

### Purchase Predictor
- Input: 11 features (RFM + event counts)
- Algorithm: LightGBM (leaf-wise boosted trees)
- Optimization: Optuna Bayesian search (PR-AUC objective)
- Output: Binary class + probability score

### Recommender Engine
- Algorithm: SVD matrix factorization (Surprise library)
- Feedback type: Implicit (log-scaled purchase frequency → 1-5 rating)
- Output: Top-N product list with predicted scores + catalog metadata

## AWS Infrastructure

```
Internet → Route53 → ALB (HTTPS) → ECS Fargate tasks
                                        ↕
                                   S3 (models, data)
                                   RDS PostgreSQL
                                   CloudWatch Logs
                                   Secrets Manager
```

- **Compute**: ECS Fargate (serverless, no EC2 management)
- **Scaling**: App Auto Scaling 1–10 tasks at 70% CPU
- **Security**: Non-root container user, VPC private subnets, Secrets Manager for DB creds
- **Observability**: Structured JSON logs → CloudWatch, X-Request-ID tracing
