"""Hand-written meaning of the data. Combined with live facts from the database
(types, row counts, allowed values) by schema_card.py to build the model's prompt.
A test checks this file lists exactly the columns the database has, so it cannot drift."""

TABLES = {
    "customers": {
        "description": "One row per registered customer. Customers are identified ONLY by customer_id.",
        "columns": {
            "customer_id": "primary key",
            "city": "may be NULL (not on file for ~4% of customers)",
            "state": "may be NULL when city is NULL",
            "signup_date": "ISO date YYYY-MM-DD",
            "tier": "loyalty tier",
            "acquisition_channel": "how the customer found the shop",
        },
    },
    "products": {
        "description": "Catalogue of products.",
        "columns": {
            "product_id": "primary key",
            "product_name": "display name",
            "category": "product category",
            "brand": "may be NULL or empty for a few products",
            "list_price": "current catalogue price in INR",
            "cost_price": "what the shop pays per unit, in INR",
            "is_active": "1 = currently on sale, 0 = discontinued",
        },
    },
    "orders": {
        "description": "One row per order placed.",
        "columns": {
            "order_id": "primary key",
            "customer_id": "FK -> customers.customer_id",
            "order_date": "ISO date YYYY-MM-DD",
            "status": "order lifecycle state",
            "payment_method": "how the customer paid",
            "shipping_fee": "INR charged for shipping; NOT part of revenue",
        },
    },
    "order_items": {
        "description": "One row per product line inside an order.",
        "columns": {
            "order_item_id": "primary key",
            "order_id": "FK -> orders.order_id",
            "product_id": "FK -> products.product_id",
            "quantity": "units bought on this line",
            "unit_price": "price actually paid per unit in INR (may be below list_price during sales)",
        },
    },
}

# Columns whose distinct values are listed in the prompt so the model uses exact spellings.
ENUM_COLUMNS = [
    ("orders", "status"), ("orders", "payment_method"), ("customers", "tier"),
    ("customers", "acquisition_channel"), ("products", "category"),
]

BUSINESS_RULES = [
    "All money is in Indian rupees (INR).",
    "Line total = order_items.quantity * order_items.unit_price. Use unit_price, not products.list_price, for revenue.",
    "Revenue counts only orders with status 'delivered' or 'shipped'. Orders that are 'cancelled', 'returned' or 'pending' are not revenue. shipping_fee is never revenue.",
    "Order value = sum of its line totals (shipping_fee excluded).",
    "Gross margin of a line = quantity * (unit_price - products.cost_price).",
    "Dates are ISO text, so strftime('%Y-%m', order_date) gives the month and string comparison works for ranges.",
    "Treat the most recent order_date in the data as 'today' for relative dates such as 'last month' or 'this year'.",
]
