"""Generate the synthetic shop data as raw CSV files (deterministic, seed 42).

The raw customers file contains fake personal data (name, email, phone, street,
pincode) so that the privacy design has something real to protect. The agent
never reads these raw files: `agent/db.py` copies only allow-listed columns
into the database the agent can query.

Run:  python -m data.generate
"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
N_CUSTOMERS = 600
FIRST_ORDER_DAY = date(2025, 1, 1)
LAST_ORDER_DAY = date(2026, 11, 30)  # "today" for the data is the day after this

CITIES = [  # (city, state, weight)
    ("Mumbai", "Maharashtra", 14), ("Delhi", "Delhi", 13), ("Bengaluru", "Karnataka", 13),
    ("Hyderabad", "Telangana", 9), ("Chennai", "Tamil Nadu", 8), ("Kolkata", "West Bengal", 7),
    ("Pune", "Maharashtra", 8), ("Ahmedabad", "Gujarat", 6), ("Jaipur", "Rajasthan", 5),
    ("Lucknow", "Uttar Pradesh", 4), ("Kochi", "Kerala", 4), ("Chandigarh", "Chandigarh", 3),
]
FIRST = ["Aarav", "Vivaan", "Aditya", "Ishaan", "Rohan", "Kabir", "Arjun", "Rahul", "Karan", "Neha",
         "Priya", "Ananya", "Diya", "Isha", "Kavya", "Meera", "Riya", "Sneha", "Tanvi", "Zoya"]
LAST = ["Sharma", "Verma", "Gupta", "Iyer", "Nair", "Reddy", "Patel", "Shah", "Khan", "Singh",
        "Das", "Banerjee", "Mehta", "Joshi", "Kulkarni", "Menon", "Bose", "Chopra", "Rao", "Malhotra"]
DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "proton.me"]

# category -> (brands, [(product type, base price in INR)])
CATALOG = {
    "Electronics": (["Zenix", "Boltr", "Auralis", "Kiwi"],
                    [("Wireless Earbuds", 2499), ("Bluetooth Speaker", 1999), ("Smart Watch", 4999),
                     ("Power Bank 20000mAh", 1599), ("Webcam HD", 2199), ("Mechanical Keyboard", 3499),
                     ("USB-C Hub", 1299)]),
    "Home & Kitchen": (["Hearth", "Cookwell", "Nestle&Co"],
                       [("Air Fryer", 5999), ("Mixer Grinder", 3299), ("Non-stick Pan Set", 2499),
                        ("Electric Kettle", 1199), ("Dinner Set 24pc", 3999), ("Vacuum Flask", 899),
                        ("Storage Containers", 799)]),
    "Fashion": (["Urbane", "Threadly", "Kora"],
                [("Cotton T-Shirt", 799), ("Slim Fit Jeans", 1999), ("Running Shoes", 3499),
                 ("Hooded Sweatshirt", 1799), ("Backpack", 1499), ("Sunglasses", 1299),
                 ("Leather Wallet", 999)]),
    "Beauty": (["Glowa", "Veda", "Lumi"],
               [("Vitamin C Serum", 699), ("Sunscreen SPF 50", 499), ("Hair Oil", 349),
                ("Face Wash", 299), ("Perfume 50ml", 1499), ("Moisturiser", 599), ("Lip Balm Set", 249)]),
    "Sports": (["Stridex", "Fitora", "Kinetic"],
               [("Yoga Mat", 999), ("Dumbbell Set 10kg", 1899), ("Badminton Racket", 1599),
                ("Resistance Bands", 599), ("Skipping Rope", 299), ("Football", 799),
                ("Gym Gloves", 549)]),
    "Books": (["Pagewise", "Inkwell"],
              [("Productivity Handbook", 399), ("Startup Playbook", 499), ("Cookbook Collection", 599),
               ("Mystery Novel Box Set", 899), ("Data Science Primer", 749), ("Kids Story Pack", 449)]),
}


def _round_price(x):
    """Prices end in 9 (e.g. 1499) like a real retail catalogue."""
    return max(9, int(round(x / 10.0)) * 10 - 1)


def _weighted_day(rng, start, end):
    """Random day in [start, end]; festive months (Oct, Nov) are busier."""
    month_weight = {10: 1.7, 11: 1.9, 12: 1.3, 1: 0.9, 2: 0.9, 3: 1.0, 4: 1.0, 5: 1.0,
                    6: 0.95, 7: 0.95, 8: 1.0, 9: 1.1}
    span = (end - start).days
    while True:
        d = start + timedelta(days=rng.randint(0, span))
        if rng.random() < month_weight[d.month] / 1.9:
            return d


def generate(out_dir):
    rng = random.Random(SEED)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- products
    products = []
    pid = 1
    for category, (brands, types) in CATALOG.items():
        for i, (ptype, base) in enumerate(types):
            brand = brands[i % len(brands)]
            list_price = _round_price(base * rng.uniform(0.92, 1.12))
            products.append({
                "product_id": pid,
                "product_name": f"{brand} {ptype}",
                "category": category,
                "brand": brand,
                "list_price": list_price,
                "cost_price": round(list_price * rng.uniform(0.45, 0.75), 2),
                "is_active": 0 if rng.random() < 0.1 else 1,
            })
            pid += 1
    for p in rng.sample(products, 3):  # a few products have no brand recorded
        p["brand"] = ""
    # popularity: a few bestsellers, a long tail (Zipf-like) so top-N questions are not ties
    ranks = list(range(1, len(products) + 1))
    rng.shuffle(ranks)
    popularity = [1.0 / (r ** 0.9) for r in ranks]

    # ---- customers (raw, with fake personal data)
    city_pool = [(c, s) for c, s, w in CITIES for _ in range(w)]
    customers = []
    for cid in range(1, N_CUSTOMERS + 1):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        city, state = rng.choice(city_pool)
        if rng.random() < 0.04:  # some customers have no city on file
            city, state = "", ""
        signup = date(2024, 6, 1) + timedelta(days=rng.randint(0, (date(2026, 11, 15) - date(2024, 6, 1)).days))
        customers.append({
            "customer_id": cid,
            "name": f"{first} {last}",
            "email": f"{first}.{last}{rng.randint(1, 999)}@{rng.choice(DOMAINS)}".lower(),
            "phone": f"{rng.choice('6789')}{rng.randint(0, 999999999):09d}",
            "street": f"{rng.randint(1, 300)}, {rng.choice(LAST)} Nagar",
            "pincode": f"{rng.randint(110001, 700099)}",
            "city": city,
            "state": state,
            "signup_date": signup.isoformat(),
            "tier": rng.choices(["standard", "gold", "platinum"], [70, 22, 8])[0],
            "acquisition_channel": rng.choices(
                ["organic", "instagram", "google_ads", "referral"], [40, 22, 20, 18])[0],
        })

    # ---- orders and order_items
    pending_orders = []  # (date, customer_id, items)
    for c in customers:
        signup = date.fromisoformat(c["signup_date"])
        start = max(signup, FIRST_ORDER_DAY)
        if start > LAST_ORDER_DAY:
            continue
        n_orders = rng.choices([0, 1, 2, 4, 8, 15], [15, 20, 18, 22, 20, 5])[0]
        for _ in range(n_orders):
            d = _weighted_day(rng, start, LAST_ORDER_DAY)
            n_items = rng.choices([1, 2, 3, 4], [50, 30, 14, 6])[0]
            chosen = set()
            while len(chosen) < n_items:
                chosen.add(rng.choices(range(len(products)), popularity)[0])
            items = []
            for idx in sorted(chosen):
                p = products[idx]
                discount = rng.choice([0.8, 0.85, 0.9]) if d.month in (10, 11) else rng.choice([1, 1, 1, 0.9])
                items.append({
                    "product_id": p["product_id"],
                    "quantity": rng.choices([1, 2, 3], [70, 22, 8])[0],
                    "unit_price": round(p["list_price"] * discount, 2),
                })
            pending_orders.append((d, c["customer_id"], items))
    pending_orders.sort(key=lambda t: (t[0], t[1]))

    orders, order_items = [], []
    item_id = 1
    for oid, (d, cust, items) in enumerate(pending_orders, start=1):
        if (LAST_ORDER_DAY - d).days < 7:
            status = rng.choices(["pending", "shipped"], [30, 70])[0]
        else:
            status = rng.choices(["delivered", "cancelled", "returned"], [84, 8, 8])[0]
        subtotal = sum(i["quantity"] * i["unit_price"] for i in items)
        orders.append({
            "order_id": oid,
            "customer_id": cust,
            "order_date": d.isoformat(),
            "status": status,
            "payment_method": rng.choices(["upi", "card", "cod", "netbanking"], [50, 25, 15, 10])[0],
            "shipping_fee": 0 if subtotal >= 999 else rng.choice([49, 79]),
        })
        for i in items:
            order_items.append({"order_item_id": item_id, "order_id": oid, **i})
            item_id += 1

    def write(name, rows):
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write("customers", customers)
    write("products", products)
    write("orders", orders)
    write("order_items", order_items)
    return {"customers": len(customers), "products": len(products),
            "orders": len(orders), "order_items": len(order_items)}


if __name__ == "__main__":
    from agent.config import Config
    counts = generate(Config().raw_dir)
    print("wrote raw CSVs to", Config().raw_dir, counts)
