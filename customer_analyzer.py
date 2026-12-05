# ============================================================
# CUSTOMER HISTORY ANALYZER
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

MONGODB_URI = os.getenv("MONGODB_URI")

if not MONGODB_URI:
    raise RuntimeError("MONGODB_URI not found in .env")


# ============================================================
# MONGODB CONNECTION
# ============================================================

from pymongo import MongoClient
import os
from dotenv import load_dotenv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "return_abuse")

client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
db = client[DB_NAME]

customers_collection = db["customers"]
orders_collection = db["orders"]

client.admin.command("ping")

print("Customer analyzer database:", DB_NAME)
print("Customer analyzer orders collection:", orders_collection.full_name)


# ============================================================
# ANALYZE CUSTOMER HISTORY
# ============================================================

def get_customer_history(customer_id):

    # --------------------------------------------------------
    # Find customer
    # --------------------------------------------------------

    customer = customers_collection.find_one({
        "customer_id": customer_id
    })

    if not customer:
        return None


    # --------------------------------------------------------
    # Find all orders belonging to customer
    # --------------------------------------------------------

    orders = list(
        orders_collection.find({
            "customer_id": customer_id
        })
    )
    print("DEBUG ORDER COUNT:", len(orders))
    print("DEBUG FIRST ORDER:", orders[0] if orders else "NO ORDERS FOUND")


    # --------------------------------------------------------
    # Basic order statistics
    # --------------------------------------------------------

    total_orders = len(orders)

    total_returns = sum(
        1
        for order in orders
        if order.get("returned", False)
    )


    # --------------------------------------------------------
    # Refund amount
    # --------------------------------------------------------

    total_refund_amount = sum(
        order.get("refund_amount", 0)
        for order in orders
    )


    # --------------------------------------------------------
    # Order value
    # --------------------------------------------------------

    total_order_value = sum(
        order.get("order_value", 0)
        for order in orders
    )


    # --------------------------------------------------------
    # Customer-level information
    # --------------------------------------------------------

    support_contacts = customer.get(
        "customer_support_contacts",
        0
    )

    previous_disputes = customer.get(
        "previous_dispute_count",
        0
    )

    wishlist_to_cart_time = customer.get(
        "wishlist_to_cart_time_hrs",
        0
    )


    # --------------------------------------------------------
    # Return customer history
    # --------------------------------------------------------

    return {

        "customer_id": customer_id,

        "total_orders_lifetime":
            total_orders,

        "total_returns_lifetime":
            total_returns,

        "total_refund_amount":
            round(total_refund_amount, 2),

        "total_order_value":
            round(total_order_value, 2),

        "customer_support_contacts":
            support_contacts,

        "previous_dispute_count":
            previous_disputes,

        "wishlist_to_cart_time_hrs":
            wishlist_to_cart_time

    }