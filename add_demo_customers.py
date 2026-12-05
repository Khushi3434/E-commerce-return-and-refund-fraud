from datetime import datetime, timedelta

from customer_analyzer import customers_collection, orders_collection


def add_customer(customer_id, orders, returns, refund_amount,
                  order_value, support_contacts, disputes, wishlist_time):

    # Remove this demo customer if it already exists
    customers_collection.delete_one({
        "customer_id": customer_id
    })

    orders_collection.delete_many({
        "customer_id": customer_id
    })

    # Add customer
    customers_collection.insert_one({
        "customer_id": customer_id,
        "demo_customer": True
    })

    # Create order history
    for i in range(1, orders + 1):

        is_returned = i <= returns

        # Spread refund amount across returned orders
        individual_refund = (
            refund_amount / returns
            if is_returned and returns > 0
            else 0
        )

        order = {
            "customer_id": customer_id,
            "order_id": f"{customer_id}_ORD_{i:03d}",
            "order_value": round(order_value / orders, 2),
            "returned": is_returned,
            "refund_amount": round(individual_refund, 2),
            "order_date": datetime.utcnow() - timedelta(days=i * 7),
            "demo_customer": True
        }

        orders_collection.insert_one(order)

    
    # Store lifetime statistics and behavioral information
    customers_collection.update_one(
        {"customer_id": customer_id},
        {
            "$set": {
                "orders": orders,
                "returns": returns,
                "refund_amount": refund_amount,
                "order_value": order_value,
                "customer_support_contacts": support_contacts,
                "previous_dispute_count": disputes,
                "wishlist_to_cart_time_hrs": wishlist_time
            }
        }
    )


    print(f"Added {customer_id}")


# --------------------------------------------------
# MEDIUM-RISK DEMO CUSTOMER
# --------------------------------------------------

add_customer(
    customer_id="DEMO_MEDIUM_001",
    orders=30,
    returns=8,
    refund_amount=850,
    order_value=3000,
    support_contacts=3,
    disputes=1,
    wishlist_time=24
)

print("Medium-risk demo customer added successfully.")
# -----------------------------------------------------
# LOW-RISK DEMO CUSTOMER
# -----------------------------------------------------

add_customer(
    customer_id="DEMO_LOW_001",
    orders=40,
    returns=2,
    refund_amount=150,
    order_value=5000,
    support_contacts=1,
    disputes=0,
    wishlist_time=48
)

print("Low-risk demo customer added successfully.")