# API Documentation

The E-Commerce Customer Intelligence API is built with FastAPI and runs on port 8000 by default.

Interactive Swagger documentation is available at `/docs` when the API is running.

## Base URL
`http://localhost:8000` (Local)
`https://api.your-ecommerce-domain.com` (Production)

---

## 🟢 1. Health & Readiness

### `GET /health`
Returns the health status of the API. Does not check model loading.
**Response:**
```json
{
  "status": "ok",
  "version": "1.0.0",
  "environment": "production"
}
```

### `GET /ready`
Used by Kubernetes/ECS to verify models are loaded into memory and the API is ready to serve traffic.
**Response:**
```json
{
  "ready": true,
  "models_loaded": ["churn", "purchase", "recommender"]
}
```

---

## 🔮 2. Predictions

### `POST /predict/churn`
Predicts the probability of a customer churning based on their RFM and behavioral metrics.

**Request Body:**
```json
{
  "customer_id": 17850,
  "recency": 45.0,
  "frequency": 12,
  "monetary": 1250.50,
  "avg_order_value": 104.21,
  "customer_lifetime_days": 365,
  "purchase_rate": 0.033,
  "n_unique_categories": 3,
  "n_unique_brands": 5,
  "view_to_purchase_rate": 0.05,
  "avg_session_duration_min": 8.5,
  "weekend_activity_ratio": 0.3
}
```

**Response:**
```json
{
  "customer_id": 17850,
  "churn_probability": 0.73,
  "churn_risk_label": "HIGH",
  "recommendation": "Trigger retention campaign immediately — offer discount or loyalty points.",
  "top_factors": [
    { "feature": "recency", "value": 45.0, "shap_value": 0.42, "impact": "increases_churn" },
    { "feature": "frequency", "value": 12.0, "shap_value": -0.18, "impact": "decreases_churn" }
  ],
  "model_version": "1.0.0"
}
```

### `POST /predict/churn/batch`
Batch prediction for up to 1,000 customers in a single request.
**Request Body:**
```json
{
  "customers": [
    { ...churn request object 1... },
    { ...churn request object 2... }
  ]
}
```

### `POST /predict/purchase`
Predicts the likelihood of a customer purchasing in the next 30 days.

**Request Body:**
```json
{
  "customer_id": 17850,
  "recency": 7.0,
  "frequency": 12,
  "monetary": 1250.50,
  "rfm_score": 12,
  "n_unique_products": 20,
  "avg_price": 50.0,
  "event_view": 100,
  "event_cart": 20,
  "peak_hour": 14,
  "is_weekend": 0
}
```

**Response:**
```json
{
  "customer_id": 17850,
  "purchase_probability": 0.82,
  "predicted_label": "Likely to Purchase",
  "suggested_action": "Send personalized product email with discount code.",
  "model_version": "1.0.0"
}
```

---

## 🎯 3. Recommendations

### `GET /recommend/{customer_id}`
Returns top-N product recommendations for a specific customer using SVD collaborative filtering.

**Parameters:**
- `customer_id` (path): Customer ID
- `top_n` (query, optional): Number of recommendations to return (default: 10, max: 50)
- `exclude_purchased` (query, optional): Exclude items the customer has already bought (default: true)

**Response:**
```json
{
  "customer_id": 17850,
  "recommendations": [
    {
      "product_id": 10452,
      "predicted_score": 4.85,
      "category": "electronics",
      "brand": "samsung",
      "price": 299.99
    },
    {
      "product_id": 8921,
      "predicted_score": 4.62,
      "category": "accessories",
      "brand": "apple",
      "price": 49.99
    }
  ],
  "algorithm": "SVD Collaborative Filtering",
  "model_version": "1.0.0"
}
```
