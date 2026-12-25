import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]

# Load dataset
df = pd.read_csv(ROOT / "data" / "ecommerce_return_abuse_dataset.csv")

# Prepare the same 10 features used by the API
orders = df["total_orders_lifetime"].replace(0, 1)
avg_value = df["avg_order_value_usd"].replace(0, 1)

X = pd.DataFrame({
    "total_orders_lifetime": df["total_orders_lifetime"],
    "total_returns_lifetime": df["total_returns_lifetime"],
    "return_rate_pct": (
        df["total_returns_lifetime"] / orders * 100
    ),
    "customer_support_contacts": df["customer_support_contacts"],
    "previous_dispute_count": df["previous_dispute_count"],
    "wishlist_to_cart_time_hrs": df["wishlist_to_cart_time_hrs"],
    "refund_to_order_ratio": (
        df["refund_amount_requested_usd"] / avg_value
    ),
    "returns_per_order": (
        df["total_returns_lifetime"] / orders
    ),
    "disputes_per_order": (
        df["previous_dispute_count"] / orders
    ),
    "support_contacts_per_order": (
        df["customer_support_contacts"] / orders
    )
}).fillna(0)

# Train model
model = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=42
)

model.fit(X)

# Save model
model_path = ROOT / "models" / "isolation_forest_return_abuse.pkl"
joblib.dump(model, model_path)

print("Isolation Forest model trained and saved successfully!")
print("Features:", list(X.columns))
print("Saved at:", model_path)