# Data Dictionary

## 1. Raw Data

### Kaggle: E-Commerce Behavior (Multi-category store)
Logs user events on an e-commerce website.
- `event_time` (datetime): Time of event (UTC).
- `event_type` (str): Type of event (`view`, `cart`, `purchase`).
- `product_id` (int): Unique identifier representing the product.
- `category_id` (int): Unique identifier representing the category.
- `category_code` (str): Taxonomy of the category (e.g., `electronics.smartphone`).
- `brand` (str): Brand name.
- `price` (float): Price of a product.
- `user_id` (int): Unique identifier representing the customer.
- `user_session` (str): UUID for the user's current session.

### UCI: Online Retail II
Transactions occurring for a UK-based registered non-store online retail.
- `InvoiceNo` (str): Invoice number. A 6-digit integral number uniquely assigned to each transaction. If starting with 'C', it indicates a cancellation.
- `StockCode` (str): Product (item) code.
- `Description` (str): Product (item) name.
- `Quantity` (int): The quantities of each product (item) per transaction.
- `InvoiceDate` (datetime): Invoice Date and time.
- `UnitPrice` (float): Unit price. Product price per unit in sterling (£).
- `CustomerID` (int): Customer number.
- `Country` (str): Country name.

---

## 2. Engineered Features

### RFM & Temporal Features
- `recency` (float): Days since customer's last purchase.
- `frequency` (int): Total number of independent transactions/purchases.
- `monetary` (float): Total lifetime spend.
- `avg_order_value` (float): `monetary / frequency`.
- `customer_lifetime_days` (int): Days between first and last purchase.
- `purchase_rate` (float): `frequency / customer_lifetime_days`.
- `is_churned` (int/bool): 1 if `recency > churn_threshold` (e.g., 90 days), else 0.

### Behavioral Features (from Events)
- `n_unique_categories` (int): Number of distinct categories viewed/bought.
- `n_unique_brands` (int): Number of distinct brands viewed/bought.
- `total_sessions` (int): Total unique sessions for the user.
- `view_to_purchase_rate` (float): Ratio of `purchase` events to `view` events.
- `cart_abandonment_rate` (float): Ratio of `cart` events that do not result in a `purchase`.
- `avg_session_duration_min` (float): Average duration of a user session in minutes.
- `weekend_activity_ratio` (float): Percentage of events occurring on weekends (0-1).
