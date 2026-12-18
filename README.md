<div align="center">

# 🛒 AI-Powered E-Commerce Customer Intelligence System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)](https://xgboost.readthedocs.io)
[![AWS ECS](https://img.shields.io/badge/AWS-ECS%20Fargate-FF9900?logo=amazonaws)](https://aws.amazon.com/ecs/)
[![Terraform](https://img.shields.io/badge/Terraform-1.6%2B-purple?logo=terraform)](https://terraform.io)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A production-grade, end-to-end machine learning system that predicts customer churn, purchase probability, and delivers personalised product recommendations — deployed on AWS ECS Fargate.**

[🚀 Quick Start](#-quick-start) · [📊 Architecture](#-architecture) · [🤖 Models](#-ml-models) · [⚡ API](#-api-reference) · [☁️ AWS Deployment](#%EF%B8%8F-aws-deployment) · [📈 Performance](#-model-performance)

</div>

---

## 📋 Business Problem

E-commerce companies lose **30–40% of customers every year**.

This system solves three core business problems:

| Problem | Solution | Business Impact |
|---|---|---|
| High customer churn | XGBoost churn predictor + SHAP explanations | Identify & retain high-value customers |
| Unknown purchase intent | LightGBM purchase probability | Run targeted campaigns at the right time |
| Generic product experience | SVD collaborative filtering | Increase AOV with personalised recommendations |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         Data Sources                             │
│  Kaggle: E-Commerce Behavior (Oct–Nov 2019, ~2.5 GB)            │
│  Kaggle: UCI Online Retail II (2009–2011, 45 MB)                │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                 Data Pipeline  (src/data/)                        │
│  Loader → Preprocessor → Feature Engineering → S3 Parquet       │
│  • RFM scoring  • Behavioral features  • Churn labels           │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                    ML Models  (src/models/)                       │
│  XGBoost Churn  │  LightGBM Purchase  │  SVD Recommender        │
│  + SMOTE        │  + Optuna Tuning    │  + Implicit Feedback    │
│  + SHAP         │  + PR-AUC optimised │  + Catalog Metadata     │
└──────────────────┬────────────────────┬──────────────────────────┘
                   │                    │
     ┌─────────────▼───┐   ┌───────────▼─────────────┐
     │   FastAPI REST  │   │   Streamlit Dashboard   │
     │   /predict/*    │   │   Business Intelligence │
     │   /recommend/*  │   │   SHAP · Charts · KPIs  │
     └─────────────┬───┘   └───────────┬─────────────┘
                   │                   │
┌──────────────────▼───────────────────▼──────────────────────────┐
│                       AWS Cloud                                   │
│  ECS Fargate  │  ECR  │  S3  │  RDS (PostgreSQL)  │ CloudWatch  │
│  Application Load Balancer  │  Auto Scaling  │  Secrets Manager  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🤖 ML Models

### 1. Churn Predictor — XGBoost
- **Algorithm**: XGBoost with SMOTE class balancing
- **Features**: RFM (Recency, Frequency, Monetary), behavioral (category diversity, session stats), temporal patterns
- **Explainability**: SHAP TreeExplainer — per-customer feature contributions
- **Tuning**: Optuna Bayesian optimization (50 trials)
- **Metric**: ROC-AUC (5-fold stratified CV)

### 2. Purchase Predictor — LightGBM
- **Algorithm**: LightGBM with balanced class weights
- **Features**: RFM + event counts (views, carts, purchases)
- **Metric**: PR-AUC (appropriate for class imbalance)
- **Tuning**: Optuna with PR-AUC objective

### 3. Product Recommender — SVD (Collaborative Filtering)
- **Algorithm**: Matrix factorization using Surprise library
- **Feedback**: Implicit (log-scaled purchase frequency)
- **Evaluation**: Precision@10, NDCG@10
- **Catalog**: Enriched with category, brand, price metadata

---

## 📈 Model Performance

| Model | Metric | Score |
|---|---|---|
| Churn Predictor | ROC-AUC | ~0.86 |
| Churn Predictor | PR-AUC | ~0.79 |
| Purchase Predictor | PR-AUC | ~0.82 |
| Recommender | NDCG@10 | ~0.43 |
| Recommender | Precision@10 | ~0.31 |

> ⚠️ Results vary with dataset size and random seed. Run `make train` to reproduce.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker (optional, for containerised deployment)
- Kaggle API key (for data download)

### 1. Clone & Run Web App (Glassmorphism UI + REST API)

**Windows (Command Prompt):**
```bat
git clone https://github.com/abhishek88538/E-Commerce-Customer-Intelligence.git
cd E-Commerce-Customer-Intelligence
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

**Linux / macOS:**
```bash
git clone https://github.com/abhishek88538/E-Commerce-Customer-Intelligence.git
cd E-Commerce-Customer-Intelligence
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser. *(Optional: run `python run.py` to launch the FastAPI docs + Streamlit analytics dashboard instead.)*

### 2. Configure Credentials
```bash
cp .env.example .env
# Edit .env:
# KAGGLE_USERNAME=your_username
# KAGGLE_KEY=your_api_key
# AWS_ACCESS_KEY_ID=...
# AWS_SECRET_ACCESS_KEY=...
```

### 3. Download Data
```bash
make download-data
# OR
python scripts/download_data.py
```

### 4. Train Models
```bash
make train
# OR
python scripts/train_pipeline.py
```
> Outputs metrics to console + saves models in `models/` + plots in `reports/figures/`

### 5. Run API
```bash
make api
# Visit: http://localhost:8000/docs
```

### 6. Run Dashboard
```bash
make dashboard
# Visit: http://localhost:8501
```

### 7. Run Everything with Docker Compose
```bash
docker-compose up
# API:       http://localhost:8000
# Dashboard: http://localhost:8501
# API Docs:  http://localhost:8000/docs
```

---

## ⚡ API Reference

### Churn Prediction
```http
POST /predict/churn
Content-Type: application/json

{
  "customer_id": 17850,
  "recency": 45.0,
  "frequency": 12,
  "monetary": 1250.50,
  "avg_order_value": 104.21,
  "customer_lifetime_days": 365,
  "purchase_rate": 0.033
}
```
**Response:**
```json
{
  "customer_id": 17850,
  "churn_probability": 0.73,
  "churn_risk_label": "HIGH",
  "recommendation": "Trigger retention campaign immediately",
  "top_factors": [
    {"feature": "recency", "shap_value": 0.42, "impact": "increases_churn"},
    {"feature": "frequency", "shap_value": -0.18, "impact": "decreases_churn"}
  ]
}
```

### Batch Churn Prediction
```http
POST /predict/churn/batch
{"customers": [{...}, {...}]}   # up to 1000 customers
```

### Purchase Probability
```http
POST /predict/purchase
{"customer_id": 17850, "recency": 7.0, "frequency": 12, ...}
```

### Product Recommendations
```http
GET /recommend/17850?top_n=10
```

---

## 📁 Project Structure

```
Ecommerce/
├── .github/workflows/       # CI (lint+test) + CD (ECR→ECS)
├── config/                  # config.yaml, logging.yaml
├── dashboard/               # Streamlit multi-page dashboard
│   └── pages/               # overview, churn analysis, recommendations
├── docs/                    # Architecture, API docs, deployment guide
├── infrastructure/
│   └── terraform/           # AWS ECS, ECR, S3, RDS, IAM, ALB
├── notebooks/               # EDA + Feature Eng + Training notebooks
├── reports/figures/         # Auto-generated evaluation plots
├── scripts/                 # download_data.py, train_pipeline.py
├── src/
│   ├── api/                 # FastAPI app, routers, schemas, middleware
│   ├── data/                # Loaders, preprocessor, feature engineering
│   ├── models/              # Churn, Purchase, Recommender, Evaluator
│   └── utils/               # Logger, helpers (S3), custom metrics
├── tests/
│   ├── unit/                # Data pipeline + model unit tests
│   └── integration/         # API integration tests
├── Dockerfile               # Multi-stage Docker build
├── docker-compose.yml       # API + Dashboard + PostgreSQL
├── Makefile                 # make train | api | test | deploy
└── requirements.txt
```

---

## 🌐 Cloud Deployment (Streamlit Community Cloud & Render)

### 1. Web App + API (Render Blueprint — like `sentimental-analysis`)
- **Render Blueprint (`render.yaml`):** [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/abhishek88538/E-Commerce-Customer-Intelligence)
- **Start command (`Procfile`):** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120`

### 2. Streamlit Dashboard (Streamlit Community Cloud)
- **Main file path:** `dashboard/app.py`
- **Repository:** `abhishek88538/E-Commerce-Customer-Intelligence` (`main` branch)
- **1-Click Deploy Link:** [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=abhishek88538/E-Commerce-Customer-Intelligence&branch=main&mainModule=dashboard/app.py)

---

## ☁️ AWS Deployment

### Infrastructure
All AWS resources are managed with Terraform (`infrastructure/terraform/`):

| Resource | Purpose |
|---|---|
| **ECS Fargate** | Serverless container hosting |
| **ECR** | Private Docker registry with vulnerability scanning |
| **ALB** | Load balancer with health checks |
| **S3** | Model artifacts + data storage (versioned + encrypted) |
| **RDS PostgreSQL** | Feature store |
| **CloudWatch** | Structured JSON logs + metrics |
| **Secrets Manager** | Database URL and credentials |
| **Auto Scaling** | Scale 1–10 tasks based on CPU utilization |

### Deploy Steps

```bash
# 1. Provision infrastructure
make tf-init
make tf-plan
make tf-apply     # Creates ECS, ECR, S3, RDS...

# 2. Build & push Docker image
make deploy       # Runs scripts/deploy.sh

# 3. CI/CD is automated via GitHub Actions
# Push to main branch → CI runs → CD deploys to ECS
```

---

## 🧪 Testing

```bash
# All tests with coverage
make test

# Unit tests only (fast)
make test-unit

# Integration tests (requires running services)
docker-compose up -d
make test-integration
docker-compose down
```

**Target coverage**: ≥ 80% on `src/`

---

## 🛠️ Development

```bash
# Format code
make format

# Lint
make lint

# Clean cache files
make clean
```

---

## 📊 Datasets

| Dataset | Source | Size | Records |
|---|---|---|---|
| E-Commerce Behavior | [Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) | ~2.5 GB | 42M events |
| UCI Online Retail II | [Kaggle](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) | ~45 MB | 1M transactions |

---

## 🧠 Key Skills Demonstrated

✅ **Python** · **Pandas** · **NumPy** · **Scikit-learn**  
✅ **XGBoost** · **LightGBM** · **Optuna** (Hyperparameter Tuning)  
✅ **SHAP** (ML Explainability)  
✅ **Collaborative Filtering** (SVD via Surprise)  
✅ **Feature Engineering** (RFM, Behavioral, Temporal)  
✅ **FastAPI** (Production REST API)  
✅ **Streamlit** (Business Dashboard)  
✅ **Docker** · **Docker Compose**  
✅ **AWS** (ECS Fargate, ECR, S3, RDS, CloudWatch)  
✅ **Terraform** (Infrastructure as Code)  
✅ **GitHub Actions** (CI/CD Pipeline)  
✅ **Pytest** (Unit + Integration Testing)  
✅ **Business Analytics** (ROI, Revenue Impact, Churn Rate)  

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built with ❤️ for a Senior Data Scientist Portfolio Project
</div>
