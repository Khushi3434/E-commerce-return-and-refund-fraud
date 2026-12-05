# ============================================================
# AUTOMATIC BEHAVIORAL FEATURE ENGINEERING
# ============================================================

def calculate_behavioral_features(customer_data):

    total_orders = customer_data["total_orders_lifetime"]
    total_returns = customer_data["total_returns_lifetime"]
    total_refund_amount = customer_data["total_refund_amount"]
    total_order_value = customer_data["total_order_value"]
    support_contacts = customer_data["customer_support_contacts"]
    previous_disputes = customer_data["previous_dispute_count"]
    wishlist_to_cart_time = customer_data["wishlist_to_cart_time_hrs"]

    # --------------------------------------------------------
    # Avoid division by zero
    # --------------------------------------------------------

    if total_orders > 0:
        return_rate = (total_returns / total_orders) * 100
        returns_per_order = total_returns / total_orders
        disputes_per_order = previous_disputes / total_orders
        support_per_order = support_contacts / total_orders
    else:
        return_rate = 0
        returns_per_order = 0
        disputes_per_order = 0
        support_per_order = 0

    if total_order_value > 0:
        refund_to_order_ratio = (
            total_refund_amount / total_order_value
        )
    else:
        refund_to_order_ratio = 0

    # --------------------------------------------------------
    # Final features expected by ML model
    # --------------------------------------------------------

    features = {
        "total_orders_lifetime": total_orders,
        "total_returns_lifetime": total_returns,
        "return_rate_pct": return_rate,
        "customer_support_contacts": support_contacts,
        "previous_dispute_count": previous_disputes,
        "wishlist_to_cart_time_hrs": wishlist_to_cart_time,
        "refund_to_order_ratio": refund_to_order_ratio,
        "returns_per_order": returns_per_order,
        "disputes_per_order": disputes_per_order,
        "support_contacts_per_order": support_per_order
    }

    return features