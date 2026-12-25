
# ============================================================
# CUSTOMER HISTORY ANALYZER
# MongoDB integration with imported e-commerce dataset
# ============================================================

from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient
import os


# ============================================================
# LOAD ENVIRONMENT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

MONGODB_URI = os.getenv(
    "MONGODB_URI",
    "mongodb://localhost:27017"
)

DB_NAME = os.getenv("DB_NAME", "return_abuse")


# ============================================================
# MONGODB CONNECTION
# ============================================================

client = MongoClient(
    MONGODB_URI,
    serverSelectionTimeoutMS=5000
)

db = client[DB_NAME]

# All imported CSV order records are currently in this collection.
customers_collection = db["customers"]

client.admin.command("ping")

print("Customer analyzer connected to:", DB_NAME)
print("Dataset collection:", customers_collection.full_name)


# ============================================================
# ANALYZE CUSTOMER HISTORY
# ============================================================

def get_customer_history(customer_id):

    print("\n========== CUSTOMER HISTORY ==========")
    print("Searching customer:", customer_id)

    # --------------------------------------------------------
    # FIND ALL ORDER RECORDS FOR THIS CUSTOMER
    # --------------------------------------------------------

    orders = list(
        customers_collection.find(
            {"customer_id": customer_id}
        )
    )

    print("Matching order records:", len(orders))

    if not orders:
        print("Customer not found:", customer_id)
        print("=====================================\n")
        return None

    # --------------------------------------------------------
    # CUSTOMER-LEVEL FEATURES
    # These fields are repeated across order records.
    # Read them from one record instead of summing them.
    # --------------------------------------------------------

    customer = orders[0]

    total_orders = int(
        customer.get("total_orders_lifetime", len(orders)) or 0
    )

    total_returns = int(
        customer.get("total_returns_lifetime", 0) or 0
    )

    support_contacts = int(
        customer.get("customer_support_contacts", 0) or 0
    )

    previous_disputes = int(
        customer.get("previous_dispute_count", 0) or 0
    )

    wishlist_to_cart_time = float(
        customer.get("wishlist_to_cart_time_hrs", 0) or 0
    )

    # --------------------------------------------------------
    # ORDER-LEVEL REFUND AMOUNTS
    # Sum refund requests across this customer's records.
    # --------------------------------------------------------

    total_refund_amount = sum(
        float(order.get("refund_amount_requested_usd", 0) or 0)
        for order in orders
    )

    # --------------------------------------------------------
    # ESTIMATE TOTAL ORDER VALUE
    # avg_order_value_usd is an average, not an individual
    # order's actual value. Use the customer's average value
    # multiplied by lifetime orders as an estimate.
    # --------------------------------------------------------

    average_order_value = float(
        customer.get("avg_order_value_usd", 0) or 0
    )

    total_order_value = average_order_value * total_orders

    # --------------------------------------------------------
    # RETURN CUSTOMER HISTORY
    # --------------------------------------------------------

    customer_history = {

        "customer_id": customer_id,

        "total_orders_lifetime": total_orders,

        "total_returns_lifetime": total_returns,

        "total_refund_amount": round(
            total_refund_amount, 2
        ),

        "total_order_value": round(
            total_order_value, 2
        ),

        "customer_support_contacts": support_contacts,

        "previous_dispute_count": previous_disputes,

        "wishlist_to_cart_time_hrs": wishlist_to_cart_time

    }

    print("CUSTOMER HISTORY:", customer_history)
    print("========== ANALYSIS COMPLETE ==========\n")

    return customer_history
