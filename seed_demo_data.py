# ============================================================
# DEMO CUSTOMER + ORDER DATA GENERATOR
# ============================================================

from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient
import os
import random
from datetime import datetime, timedelta


# ============================================================
# LOAD ENVIRONMENT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

MONGODB_URI = os.getenv("MONGODB_URI")

if not MONGODB_URI:
    raise RuntimeError("MONGODB_URI not found in .env")


# ============================================================
# CONNECT TO MONGODB
# ============================================================

client = MongoClient(MONGODB_URI)

db = client["return_abuse"]

customers_collection = db["customers"]
orders_collection = db["orders"]

client.admin.command("ping")

print("MongoDB Atlas connected successfully")


# ============================================================
# CLEAR PREVIOUS DEMO DATA
# ============================================================

customers_collection.delete_many({
    "demo_customer": True
})

orders_collection.delete_many({
    "demo_customer": True
})

print("Old demo data cleared")


# ============================================================
# HELPER FUNCTION
# ============================================================

def create_orders(
    customer_id,
    number_of_orders,
    return_probability,
    refund_probability,
    average_order_value
):

    orders = []

    for i in range(number_of_orders):

        order_date = datetime.now() - timedelta(
            days=random.randint(1, 700)
        )

        order_value = round(
            random.uniform(
                average_order_value * 0.7,
                average_order_value * 1.3
            ),
            2
        )

        is_returned = (
            random.random() < return_probability
        )

        refund_amount = 0

        if is_returned:

            if random.random() < refund_probability:

                refund_amount = order_value

            else:

                refund_amount = round(
                    order_value * random.uniform(
                        0.5,
                        0.9
                    ),
                    2
                )

        order = {

            "customer_id": customer_id,

            "order_id": f"{customer_id}_ORD_{i+1:03d}",

            "order_value": order_value,

            "returned": is_returned,

            "refund_amount": refund_amount,

            "order_date": order_date,

            "demo_customer": True
        }

        orders.append(order)

    return orders


# ============================================================
# CUSTOMER 1 — NORMAL
# ============================================================

normal_customer = {

    "customer_id": "DEMO_NORMAL_001",

    "customer_name": "Demo Normal Customer",

    "customer_support_contacts": 1,

    "previous_dispute_count": 0,

    "wishlist_to_cart_time_hrs": 48,

    "demo_customer": True
}

customers_collection.insert_one(normal_customer)


normal_orders = create_orders(

    customer_id="DEMO_NORMAL_001",

    number_of_orders=30,

    return_probability=0.08,

    refund_probability=0.80,

    average_order_value=100
)

orders_collection.insert_many(normal_orders)


# ============================================================
# CUSTOMER 2 — HIGH RISK
# ============================================================

high_customer = {

    "customer_id": "DEMO_HIGH_001",

    "customer_name": "Demo High Risk Customer",

    "customer_support_contacts": 6,

    "previous_dispute_count": 4,

    "wishlist_to_cart_time_hrs": 12,

    "demo_customer": True
}

customers_collection.insert_one(high_customer)


high_orders = create_orders(

    customer_id="DEMO_HIGH_001",

    number_of_orders=30,

    return_probability=0.70,

    refund_probability=0.95,

    average_order_value=150
)

orders_collection.insert_many(high_orders)


# ============================================================
# CUSTOMER 3 — MEDIUM RISK
# ============================================================

medium_customer = {

    "customer_id": "DEMO_MEDIUM_001",

    "customer_name": "Demo Medium Risk Customer",

    "customer_support_contacts": 3,

    "previous_dispute_count": 1,

    "wishlist_to_cart_time_hrs": 24,

    "demo_customer": True
}

customers_collection.insert_one(medium_customer)


medium_orders = create_orders(

    customer_id="DEMO_MEDIUM_001",

    number_of_orders=25,

    return_probability=0.30,

    refund_probability=0.85,

    average_order_value=120
)

orders_collection.insert_many(medium_orders)


# ============================================================
# SUMMARY
# ============================================================

print()
print("==============================================")
print("DEMO DATA CREATED SUCCESSFULLY")
print("==============================================")

print("Normal customer : DEMO_NORMAL_001")
print("High-risk customer: DEMO_HIGH_001")
print("Medium customer : DEMO_MEDIUM_001")

print()
print("Customers created:",
      customers_collection.count_documents(
          {"demo_customer": True}
      ))

print("Orders created:",
      orders_collection.count_documents(
          {"demo_customer": True}
      ))

print("==============================================")