async function placeOrder(productName, price) {

    const customerId = "DEMO_CUSTOMER_001";

    const orderData = {
        customer_id: customerId,
        product_name: productName,
        amount: price
    };

    const message = document.getElementById("message");

    // Show processing message
    message.style.display = "block";
    message.innerHTML = "⏳ Processing your order...";

    try {

        const response = await fetch(
            "http://127.0.0.1:8000/store/order",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(orderData)
            }
        );

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Order failed");
        }

        // Show successful order
        message.innerHTML = `
            <strong>✅ Order Placed Successfully!</strong><br><br>

            Order ID: <strong>${result.order_id}</strong><br>
            Product: ${result.product_name}<br>
            Amount: $${result.amount}<br>
            Customer: ${result.customer_id}
        `;

        // Automatically hide after 5 seconds
        setTimeout(() => {
            message.style.display = "none";
        }, 5000);

    } catch (error) {

        console.error(error);

        message.innerHTML =
            "❌ Unable to place order. Please try again.";

        setTimeout(() => {
            message.style.display = "none";
        }, 5000);
    }
}